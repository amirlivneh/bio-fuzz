#!/usr/bin/env python3
"""Fuzz anndata with the array types it supports besides NumPy and SciPy: Dask arrays, Awkward
arrays and lazily read objects (``read_lazy``, whose ``obs`` and ``var`` are xarray datasets).

Each input builds a random AnnData in memory and a twin that holds the same data in one of
these forms: every matrix as a Dask array (dense or sparse chunks of fuzzed sizes), ragged and
record Awkward arrays in ``obsm``, ``varm`` and ``uns``, or the object written to an h5ad or
zarr file and opened with ``read_lazy``. The twin must behave like the in-memory object:

1. Subsets by slices, positions, masks and names, and subsets of subsets, hold the same values
   once loaded with ``to_memory()``; Awkward rows follow their cells.
2. ``copy()``, ``to_memory()`` and ``T`` keep the data.
3. Files: a Dask or Awkward object written to h5ad or zarr reads back as the in-memory object.
4. ``anndata.concat`` of two twins, over axis, ``join``, ``merge``, ``index_unique``,
   ``fill_value`` and ``pairwise``, equals ``concat`` of the two in-memory objects.
5. The lazy ``obs`` (``Dataset2D``): columns, ``iloc``, column selection, new columns, ``copy``
   and ``to_memory`` agree with the pandas DataFrame.
"""

import os
import shutil
import tempfile
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing()
with harness.instrumented_imports("anndata"):
    import anndata as ad
    from anndata.experimental import read_lazy

import awkward as ak  # noqa: E402
import dask  # noqa: E402
import dask.array as da  # noqa: E402
import h5py  # noqa: E402

import adgen  # noqa: E402

warnings.filterwarnings("ignore")
dask.config.set(scheduler="synchronous")  # threads would make runs differ
TMP = tempfile.mkdtemp(prefix="anndata-arrays-")
IMPORTS = adgen.IMPORTS + ["import dask.array as da", "import awkward as ak", "import h5py"]
WHY = "Large data sets are handled as Dask arrays or read lazily; a different result there silently changes the analysis."


def to_dask(p, x, expr: str):
    """``x`` as a Dask array with random chunks, and the code that builds it from ``expr``."""
    n, m = x.shape
    c0, c1 = p.int(1, max(n, 1)), p.int(1, max(m, 1))
    if sp.issparse(x):
        fmt = "csr" if x.format != "csc" else "csc"
        chunks = (c0, -1) if fmt == "csr" else (-1, c1)
        ctor = sp.csr_matrix if fmt == "csr" else sp.csc_matrix
        arr = da.from_array(x.toarray(), chunks=chunks).map_blocks(ctor, meta=ctor((0, 0), dtype=x.dtype))
        return arr, f"da.from_array({expr}.toarray(), chunks={chunks}).map_blocks(sp.{fmt}_matrix, meta=sp.{fmt}_matrix((0, 0), dtype={str(x.dtype)!r}))"
    return da.from_array(np.asarray(x), chunks=(c0, c1)), f"da.from_array({expr}, chunks={(c0, c1)})"


def make_dask(p, mem, name: str):
    twin, lines = mem.copy(), [f"{name} = {name}.copy()"]
    if mem.X is not None and p.int(0, 5):
        twin.X, s = to_dask(p, mem.X, f"{name}.X")
        lines.append(f"{name}.X = {s}")
    for slot in ("layers", "obsm", "varm", "obsp", "varp"):
        for k, v in list(getattr(mem, slot).items()):
            if k is None or isinstance(v, pd.DataFrame) or not p.int(0, 3):
                continue
            getattr(twin, slot)[k], s = to_dask(p, v, f"{name}.{slot}[{k!r}]")
            lines.append(f"{name}.{slot}[{k!r}] = {s}")
    return twin, lines


def draw_awkward(p, n: int):
    """A ragged or record Awkward array with ``n`` rows, as Python lists."""
    kind = p.pick(["ragged", "records", "regular", "strings", "nested"])
    if kind == "ragged":
        return [[p.int(-5, 5) for _ in range(p.int(0, 3))] for _ in range(n)]
    if kind == "records":
        return [{"a": p.int(0, 9), "b": [p.int(0, 3) for _ in range(p.int(0, 2))]} for _ in range(n)]
    if kind == "regular":
        return [[p.int(0, 9), p.int(0, 9)] for _ in range(n)]
    if kind == "strings":
        return [[p.pick(["a", "bc", ""]) for _ in range(p.int(0, 2))] for _ in range(n)]
    return [[[p.int(0, 3) for _ in range(p.int(0, 2))] for _ in range(p.int(0, 2))] for _ in range(n)]


def add_awkward(p, mem, name: str):
    """Awkward arrays in obsm, varm and uns; returns the lists they were built from."""
    lists, lines = {}, []
    for _ in range(p.int(1, 3)):
        slot = p.pick(["obsm", "obsm", "varm", "uns"])
        key = p.pick(["awk", "ragged", "a"])
        n = mem.n_obs if slot == "obsm" else mem.n_vars if slot == "varm" else p.int(0, 3)
        if n == 0 and slot != "uns":
            continue  # an empty Awkward array has no type to align
        v = draw_awkward(p, n)
        getattr(mem, slot)[key] = ak.Array(v)
        lists[(slot, key)] = v
        lines.append(f"{name}.{slot}[{key!r}] = ak.Array({v!r})")
    return lists, lines


def make_lazy(p, mem, name: str, tag: str):
    fmt = p.pick(["zarr", "h5ad"])
    path = os.path.join(TMP, f"{tag}.{fmt}")
    shutil.rmtree(path, ignore_errors=True) if os.path.isdir(path) else (os.path.exists(path) and os.remove(path))
    with harness.rejects(strict=True) as r:
        mem.write_zarr(path) if fmt == "zarr" else mem.write_h5ad(path)
    if not r.ok:
        return None, [], None
    load_index = p.int(0, 4) != 0
    lines = [f"{name}.write_{fmt}('{tag}.{fmt}')"]
    if fmt == "zarr":
        twin = read_lazy(path, load_annotation_index=load_index)
        lines.append(f"{name} = ad.experimental.read_lazy('{tag}.{fmt}', load_annotation_index={load_index})")
        handle = None
    else:
        handle = h5py.File(path, "r")
        twin = read_lazy(handle, load_annotation_index=load_index)
        lines.append(f"{name} = ad.experimental.read_lazy(h5py.File('{tag}.{fmt}', 'r'), load_annotation_index={load_index})")
    harness.note("read_lazy", f"{fmt}, load_annotation_index={load_index}")
    return twin, lines, (handle, load_index)


def draw_index(p, n: int, names, by_name: bool = True):
    kind = p.pick(["all", "slice", "positions", "unsorted", "mask", "names", "int", "step", "empty"])
    harness.feature("index", kind)
    pos = np.arange(n)
    if kind == "all" or n == 0:
        return slice(None), "slice(None)", pos
    if kind == "slice":
        a, b = sorted((p.int(0, n), p.int(0, n)))
        return slice(a, b), f"slice({a}, {b})", pos[a:b]
    if kind == "step":
        s = slice(None, None, p.pick([2, 3, -1]))
        return s, repr(s), pos[s]
    if kind == "int":
        i = p.int(0, n - 1)
        return [i], repr([i]), pos[[i]]
    if kind == "mask":
        mask = [p.bool() for _ in range(n)]
        return np.array(mask), f"np.array({mask!r})", pos[np.array(mask)]
    if kind == "empty":
        return [], "[]", pos[[]]
    idx = list(dict.fromkeys(p.int(0, n - 1) for _ in range(p.int(1, n + 1))))
    if kind == "positions":
        idx = sorted(idx)
    if kind == "names" and by_name and len(set(names)) == len(names):
        sel = [names[i] for i in idx]
        return sel, repr(sel), pos[idx]
    return idx, repr(idx), pos[idx]


def loaded(x):
    """An AnnData with every array in memory."""
    return x.to_memory() if hasattr(x, "to_memory") else x


def same(want, got, what: str, check_uns: bool = True, lazy_index: bool = True):
    got = loaded(got)
    if not lazy_index:  # the names were not loaded: positions stand in for them
        got = got.copy()
        if got.shape == want.shape:
            got.obs_names, got.var_names = want.obs_names, want.var_names
            for slot, names in (("obsm", want.obs_names), ("varm", want.var_names)):
                for k, v in getattr(got, slot).items():
                    if isinstance(v, pd.DataFrame):
                        v.index = names
    diffs = adgen.differences(want, got, check_uns=check_uns, check_raw=False, strict_dtypes=False)
    harness.check(not diffs, f"{what} differs from the same step on the in-memory object", check=what,
                  expected="the values of the in-memory object", got="; ".join(diffs)[:1500], why=WHY)


def check_awkward(obj, lists, opos, vpos, what: str):
    for (slot, key), v in lists.items():
        if key not in getattr(obj, slot):
            harness.check(False, f"{what} loses an Awkward array", check=f"{what} keeps awkward", got=f"{slot}[{key!r}] is missing")
        got = getattr(obj, slot)[key]
        want = [v[i] for i in opos] if slot == "obsm" else [v[j] for j in vpos] if slot == "varm" else v
        got_list = ak.to_list(got)
        harness.check(got_list == want, f"{what} changes an Awkward array", check=f"{what} awkward", expected=want, got=got_list,
                      why="Ragged per-cell data (such as receptor sequences) would be attached to the wrong cells.")


def dataset2d(p, twin, mem, lazy_index: bool):
    """The lazy obs behaves like the pandas DataFrame."""
    dim = p.pick(["obs", "var"])
    ds, df = getattr(twin, dim), getattr(mem, dim)
    harness.note("Dataset2D", dim)
    harness.check(type(ds).__name__ == "Dataset2D", f"read_lazy gives {dim} as {type(ds).__name__}", check="lazy frame type", priority=harness.LOW)
    harness.check(sorted(map(str, ds.columns)) == sorted(map(str, df.columns)), "The lazy frame has other columns than the DataFrame",
                  check="lazy frame columns", expected=sorted(df.columns), got=sorted(ds.columns))
    harness.check(ds.shape == df.shape, "The lazy frame reports another shape than the DataFrame", check="lazy frame shape",
                  expected=df.shape, got=ds.shape, priority=harness.LOW)
    if lazy_index:
        harness.check(list(ds.index) == list(df.index) and list(ds.true_index) == list(df.index), "The lazy frame has another index",
                      check="lazy frame index", expected=list(df.index), got=list(ds.index))
    repr(ds)
    action = p.pick(["to_memory", "iloc", "columns", "set", "copy", "column"])
    harness.feature("dataset2d", action)

    def frames_equal(want, got, what):
        if not lazy_index:
            got = got.copy()
            got.index = want.index
        got = got[list(want.columns)] if set(got.columns) == set(want.columns) else got
        diffs = adgen.frame_differences(want, got, dim, strict_dtypes=False)
        harness.check(not diffs, f"{what} of the lazy frame differs from the DataFrame", check=f"lazy frame {what}",
                      expected="the DataFrame's values", got="; ".join(diffs)[:1500], why=WHY)

    if action == "to_memory":
        harness.code(f"df = adata.{dim}.to_memory()")
        frames_equal(df, ds.to_memory(), "to_memory()")
    elif action == "iloc":
        o, osrc, opos = draw_index(p, len(df), list(df.index), by_name=False)
        harness.code(f"df = adata.{dim}.iloc[{osrc}].to_memory()")
        with harness.rejects(strict=True) as r:
            got = ds.iloc[o].to_memory()
        if r.ok:
            frames_equal(df.iloc[opos], got, "iloc[...]")
    elif action == "columns":
        cols = [c for c in df.columns if p.bool()]
        harness.code(f"df = adata.{dim}[{cols!r}].to_memory()")
        with harness.rejects(strict=True) as r:
            got = ds[cols].to_memory()
        if r.ok:
            frames_equal(df[cols], got, "column selection")
    elif action == "set":
        value = np.array([p.int(-3, 3) for _ in range(len(df))])
        c = ds.copy()
        harness.code(f"c = adata.{dim}.copy()", f"c['new'] = np.array({value.tolist()!r})", "df = c.to_memory()")
        how = p.pick(["array", "array", "tuple", "nested tuple", "data array", "variable", "other dimension", "long tuple", "other name", "two dimensions", "index key",
                      "same columns", "other columns"])
        harness.feature("dataset2d set", how)
        import xarray as xr

        dim_name = c.index_dim
        why_set = ("The lazy frame documents which values a new column accepts. A column that is stored along another dimension, or under "
                   "another name, no longer lines up with the cells.")
        if how in ("same columns", "other columns"):
            names = list(c.columns)[::-1] if how == "same columns" else list(c.columns) + ["extra"]
            harness.code(f"c.columns = {names!r}")
            with harness.rejects(ValueError) as r, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                c.columns = names
            harness.check(r.ok == (how == "same columns") and sorted(map(str, c.columns)) == sorted(map(str, df.columns)),
                          "Assigning the columns of the lazy frame renames a column or accepts new names", check="lazy frame columns setter",
                          expected="the same columns; ValueError for new names", got=[r.ok, sorted(map(str, c.columns))], why=why_set)
            return
        forms = {
            "array": lambda: value,
            "tuple": lambda: (dim_name, value),
            "nested tuple": lambda: ((dim_name,), value),
            "data array": lambda: xr.DataArray(value, dims=[dim_name], coords={dim_name: c.ds[dim_name].values}, name=p.pick([None, "new"])),
            "variable": lambda: xr.Variable([dim_name], value),
            "other dimension": lambda: ("another", value),
            "long tuple": lambda: ((dim_name, "another"), value),
            "other name": lambda: xr.DataArray(value, dims=[dim_name], coords={dim_name: c.ds[dim_name].values}, name="older"),
            "two dimensions": lambda: xr.DataArray(np.stack([value, value], axis=1), dims=[dim_name, "another"]),
            "index key": lambda: value,
        }
        key = dim_name if how == "index key" else "new"
        accepted = how in ("array", "tuple", "nested tuple", "data array", "variable")
        harness.note("set form", how)
        with harness.rejects(ValueError, KeyError) as r:
            c[key] = forms[how]()
        if not accepted:
            harness.check(not r.ok, f"The lazy frame accepts a new column given as: {how}", check="lazy frame refuses a column",
                          expected="ValueError or KeyError", got="the column is set", why=why_set)
            return
        harness.check(r.ok, f"The lazy frame refuses a new column given as: {how}", check="lazy frame accepts a column", expected="the column is set",
                      got=repr(r.error), why=why_set)
        if r.ok:
            want = df.copy()
            want["new"] = value
            frames_equal(want, c.to_memory(), "a new column")
            harness.check("new" not in ds.columns, "Setting a column on a copy of the lazy frame changes the original", check="lazy frame copy is separate")
    elif action == "copy":
        frames_equal(df, ds.copy().to_memory(), "copy()")
        harness.check(ds.equals(ds.copy()), "A copy of the lazy frame does not equal it", check="lazy frame equals", priority=harness.LOW)
    elif len(df.columns):
        col = p.pick(list(df.columns))
        harness.code(f"values = adata.{dim}[{col!r}].to_numpy()")
        got = adgen._norm_col(pd.Series(np.asarray(ds[col].to_numpy(), dtype=object)))
        want = adgen._norm_col(df[col])
        harness.check([str(x) for x in got] == [str(x) for x in want], "A column of the lazy frame differs from the DataFrame's column",
                      check="lazy frame column", expected=want, got=got, why=WHY)


def awkward_axis(p):
    """axis_len gives the length of an Awkward array along an axis, or None where the rows differ."""
    from anndata.utils import axis_len

    rows, width = p.int(1, 4), p.int(1, 3)
    kind = p.pick(["regular", "ragged", "numpy", "record", "strings", "negative", "too deep"])
    harness.feature("awkward axis", kind)
    values = [[p.int(0, 9) for _ in range(width)] for _ in range(rows)]
    if kind == "regular":
        array, want = ak.to_regular(ak.Array(values), axis=1), width
    elif kind == "ragged":
        array, want = ak.Array([row[: 1 + (i % 2)] if width > 1 else row for i, row in enumerate(values)] + [[]]), None
    elif kind == "numpy":
        array, want = ak.from_numpy(np.array(values)), width
    elif kind == "record":
        array, want = ak.Array([{"a": row[0], "b": float(row[0])} for row in values]), 2
    elif kind == "strings":
        array, want = ak.Array(["".join("xyz"[v % 3] for v in row) for row in values]), TypeError
    elif kind == "negative":
        array, want = ak.Array(values), NotImplementedError
    else:
        array, want = ak.from_numpy(np.array(values)), TypeError
    axis = -1 if kind == "negative" else 2 if kind == "too deep" else 1
    harness.note("awkward array", dict(type=str(array.type), axis=axis))
    harness.code(f"array = ak.Array({ak.to_list(array)!r})  # type: {array.type}", "from anndata.utils import axis_len",
                 f"print(len(array), axis_len(array, {axis}))", imports=IMPORTS)
    why = ("anndata uses this length to check that an Awkward array fits the cells and genes of the object. A wrong length "
           "refuses a fitting array or accepts one that does not fit.")
    harness.check(axis_len(array, 0) == len(array), "axis_len along axis 0 is not the number of rows", check="awkward axis 0", expected=len(array),
                  got=axis_len(array, 0), why=why)
    with harness.rejects(TypeError, NotImplementedError) as r:
        got = axis_len(array, axis)
    if isinstance(want, type):
        harness.check(not r.ok and isinstance(r.error, want), "axis_len returns a length for an axis that an Awkward array does not have",
                      check="awkward axis refused", expected=want.__name__, got=got if r.ok else repr(r.error), why=why)
    else:
        harness.check(r.ok and got == want, "axis_len gives another length than the rows of the Awkward array have", check="awkward axis length",
                      expected=want, got=got if r.ok else repr(r.error), why=why)


def write_files(p, twin, mem, lists):
    fmt = p.pick(["h5ad", "zarr"])
    path = os.path.join(TMP, f"out.{fmt}")
    shutil.rmtree(path, ignore_errors=True) if os.path.isdir(path) else (os.path.exists(path) and os.remove(path))
    harness.note("write", fmt)
    harness.code(f"adata.write_{fmt}('out.{fmt}')", f"back = ad.read_{fmt}('out.{fmt}')")
    with harness.rejects(strict=True) as r:
        twin.write_h5ad(path) if fmt == "h5ad" else twin.write_zarr(path)
    if not r.ok:
        return
    back = ad.read_h5ad(path) if fmt == "h5ad" else ad.read_zarr(path)
    same(mem, back, f"write_{fmt} then read_{fmt}")
    check_awkward(back, lists, np.arange(mem.n_obs), np.arange(mem.n_vars), f"write_{fmt} then read_{fmt}")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    form = p.pick(["dask", "awkward", "lazy"])
    action = p.pick(["subset", "subset_twice", "copy", "transpose", "write", "concat", "frame", "vectors"])
    harness.feature("form", form, action)
    if form == "awkward" and p.int(0, 3) == 0:
        awkward_axis(p)
    count = 2 if action == "concat" else 1
    mems, twins, lists_all, lazy_index, handles = [], [], [], True, []
    for i in range(count):
        mem, lines = adgen.build(p, max_obs=6, max_vars=5, allow_raw=False)
        name = "adata" if count == 1 else f"a{i}"
        harness.code(*lines, *([f"a{i} = adata"] if count > 1 else []), imports=IMPORTS)
        lists = {}
        if form == "dask":
            twin, more = make_dask(p, mem, name)
        elif form == "awkward":
            lists, more = add_awkward(p, mem, name)
            twin = mem.copy()
            if p.bool() and mem.X is not None:
                twin.X, s = to_dask(p, mem.X, f"{name}.X")
                more.append(f"{name}.X = {s}")
        else:
            if any("/" in str(k) for k in mem.uns):
                return
            twin, more, extra = make_lazy(p, mem, name, f"in{i}")
            if twin is None:
                return
            handles.append(extra[0])
            lazy_index = lazy_index and extra[1]
        harness.code(*more)
        mems.append(mem)
        twins.append(twin)
        lists_all.append(lists)
    mem, twin, lists = mems[0], twins[0], lists_all[0]
    harness.note("object", repr(twin))
    harness.note("then", action)
    names_ok = lazy_index
    try:
        if action in ("subset", "subset_twice"):
            o, osrc, opos = draw_index(p, mem.n_obs, list(mem.obs_names), by_name=names_ok)
            v, vsrc, vpos = draw_index(p, mem.n_vars, list(mem.var_names), by_name=names_ok)
            harness.code(f"sub = adata[{osrc}, {vsrc}]")
            with harness.rejects(strict=True) as r:
                want = mem[o, v].copy()
            if not r.ok:
                return
            with harness.rejects(strict=True) as r:
                sub = twin[o, v]
                got = loaded(sub)
            if not r.ok:
                return
            same(want, got, "A subset", check_uns=form != "lazy", lazy_index=lazy_index)
            check_awkward(got, lists, opos, vpos, "A subset")
            if action == "subset_twice":
                o2, o2src, o2pos = draw_index(p, len(opos), [mem.obs_names[i] for i in opos], by_name=names_ok)
                v2, v2src, v2pos = draw_index(p, len(vpos), [mem.var_names[j] for j in vpos], by_name=names_ok)
                harness.code(f"sub2 = sub[{o2src}, {v2src}]")
                with harness.rejects(strict=True) as r:
                    want2 = want[o2, v2].copy()
                    got2 = loaded(sub[o2, v2])
                if r.ok:
                    same(want2, got2, "A subset of a subset", check_uns=form != "lazy", lazy_index=lazy_index)
                    check_awkward(got2, lists, opos[o2pos], vpos[v2pos], "A subset of a subset")
        elif action == "copy":
            harness.code("c = adata.copy()")
            c = twin.copy()
            same(mem, c, "copy()", check_uns=form != "lazy", lazy_index=lazy_index)
            check_awkward(loaded(c), lists, np.arange(mem.n_obs), np.arange(mem.n_vars), "copy()")
        elif action == "transpose":
            harness.code("t = adata.T")
            with harness.rejects(strict=True) as r:
                t = twin.T
                want = mem.T
            if r.ok:
                same(want, t, "T", check_uns=form != "lazy", lazy_index=lazy_index)
                flipped = {(("varm" if s == "obsm" else "obsm" if s == "varm" else s), k): v for (s, k), v in lists.items()}
                check_awkward(loaded(t), flipped, np.arange(mem.n_vars), np.arange(mem.n_obs), "T")
        elif action == "write":
            if form == "lazy":
                with harness.rejects(strict=True):
                    twin.write_zarr(os.path.join(TMP, "lazy-out.zarr"))
                shutil.rmtree(os.path.join(TMP, "lazy-out.zarr"), ignore_errors=True)
                return
            write_files(p, twin, mem, lists)
        elif action == "frame":
            if form == "lazy":
                dataset2d(p, twin, mem, lazy_index)
            else:
                same(mem, twin, "to_memory()")
        elif action == "vectors":
            if mem.X is None or not mem.n_obs or not mem.n_vars or not lazy_index:
                return
            j = p.int(0, mem.n_vars - 1)
            name = mem.var_names[j]
            if name in mem.obs.columns:
                return
            harness.code(f"vec = adata.obs_vector({name!r})", "df = adata.to_df()")
            with harness.rejects(strict=True) as r:
                vec = twin.obs_vector(name)
            if r.ok:
                want = adgen._dense(mem.X)[:, j]
                harness.check(adgen.same_array(want, np.asarray(adgen._dense(vec)).ravel()), "obs_vector of a gene is not its column of X",
                              check="obs_vector", expected=want.tolist(), got=np.asarray(adgen._dense(vec)).ravel().tolist(), why=WHY)
            with harness.rejects(strict=True) as r:
                df = twin.to_df()
            if r.ok:
                harness.check(adgen.same_array(adgen._dense(mem.X), np.asarray(df)), "to_df does not hold X", check="to_df", why=WHY)
        else:
            axis = harness.setting("axis", p.pick(["obs", "var"]), "obs")
            kw = {"join": harness.setting("join", p.pick(["inner", "outer"]), "inner")}
            if p.bool():
                kw["merge"] = p.pick(["same", "unique", "first", "only"])
            if p.bool():
                kw["index_unique"] = p.pick(["-", "_"])
            if p.bool():
                kw["fill_value"] = p.pick([0, -1, 7])
            if p.bool():
                kw["pairwise"] = p.bool()
            if p.bool():
                kw["label"] = "batch_key"
            harness.note("concat", {"axis": axis, **kw})
            harness.code(f"out = ad.concat([a0, a1], axis={axis!r}, " + ", ".join(f"{k}={v!r}" for k, v in kw.items()) + ")")
            with harness.rejects() as r:
                want = ad.concat(mems, axis=axis, **kw)
            if not r.ok:
                return
            with harness.rejects(strict=True) as r:
                out = ad.concat(twins, axis=axis, **kw)
                got = loaded(out)
            if not r.ok:
                return
            if not lazy_index and "index_unique" not in kw:
                return  # the names were not loaded, so the cells cannot be matched
            same(want, got, "concat", check_uns=form != "lazy", lazy_index=lazy_index)
            if axis == "obs" and all(set(l) == set(lists) for l in lists_all):
                joined = {(s, k): lists_all[0][(s, k)] + lists_all[1][(s, k)] for (s, k) in lists if s == "obsm"}
                check_awkward(got, joined, np.arange(want.n_obs), np.arange(want.n_vars), "concat")
    finally:
        for h in handles:
            if h is not None:
                h.close()


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: adgen.seeds(3, 8))
