#!/usr/bin/env python3
"""Fuzz the ways of combining AnnData objects that need every input to have the same layout.

``anndata.experimental.concat_on_disk``, lazy concatenation and Dask concatenation refuse inputs whose
matrices are of different kinds, so objects that are built independently (the ``concat`` target) rarely
get past the first check. Here one input builds a *family*: two to four objects with the same kind of X,
layers and annotation arrays, and gene names that overlap in random ways. The last byte picks the mode:

* ``disk``: write the family to h5ad or zarr and call ``concat_on_disk`` with a fuzzed
  ``max_loaded_elems`` (small values take the chunked code), ``axis``, ``join``, ``merge``, ``label``,
  ``keys`` (also as a mapping), ``index_unique`` and ``fill_value``. Check: the file reads back equal
  to ``anndata.concat`` of the same objects in memory. One input file is copied.
* ``dask``: turn X, layers and annotation arrays into Dask arrays with fuzzed chunks and concatenate.
  Checks: the computed result equals the in-memory result; it survives a write and a read.
* ``lazy``: write the family, open each file with ``read_lazy``, concatenate, load. Check: equal to
  concatenating the same files read into memory.
* ``awkward``: ragged arrays in ``obsm``. Checks: each block's rows are the input's rows; cells of an
  input without the array are missing values.
* ``strategies``: annotation arrays and ``uns`` entries that agree in some inputs and differ in others,
  with every ``merge`` and ``uns_merge`` strategy. Checks: ``uns`` equals a reference merge of the nested
  dictionaries; with equal gene names, ``varm`` and ``varp`` keep exactly the arrays the strategy names.
* ``jax``: every dense array as a JAX array (the library of anndata's own array API tests). Checks: the
  result equals ``concat`` of the NumPy twins, X and layers stay JAX arrays, and the result can be written.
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
    from anndata.experimental import concat_on_disk, read_lazy

import adgen  # noqa: E402

warnings.filterwarnings("ignore")
TMP = tempfile.mkdtemp(prefix="anndata-merge-")
MODES = ["disk", "dask", "lazy", "awkward", "strategies", "jax"]
GENES = ["g0", "g1", "g2", "g3", "g4", "g5"]
STRATEGIES = [None, "same", "unique", "first", "only"]
WHY = "Combining data sets is the first step of most studies; a wrong value here reaches every later result."


def _fail(what, diffs, why=WHY):
    harness.check(not diffs, f"{what}", check=what, expected="the values of anndata.concat in memory",
                  got="; ".join(diffs)[:1500], why=why)


def uns_leaf(p):
    kind = p.int(0, 4)
    if kind == 0:
        v = p.int(1, 3)
        return v, repr(v)
    if kind == 1:
        v = p.pick(["x", "y", ""])
        return v, repr(v)
    if kind == 2:
        v = [p.int(1, 3), p.int(1, 3)]
        return np.array(v, dtype="int64"), f"np.array({v!r}, dtype='int64')"
    if kind == 3:
        v = [p.pick(["a", "b"]), p.pick(["a", "b"])]
        return np.array(v, dtype=object), f"np.array({v!r}, dtype=object)"
    v = p.pick([0.5, 1.5, 2.5])
    return v, repr(v)


def uns_tree(p, depth=0):
    d, src = {}, []
    for key in ["a", "b", "c"]:
        if p.int(0, 2) == 0:
            continue
        if depth < 2 and p.int(0, 3) == 0:
            v, s = uns_tree(p, depth + 1)
        else:
            v, s = uns_leaf(p)
        d[key] = v
        src.append(f"{key!r}: {s}")
    return d, "{" + ", ".join(src) + "}"


def family(p, mode):
    """Objects with one layout, and the source lines that build them as ``a0``, ``a1``, ..."""
    count = p.int(2, 4) if mode != "disk" else p.int(1, 4)
    xkind = p.pick(["dense", "dense", "dense", "none"] if mode == "jax" else ["dense", "csr", "csc", "none"] if mode != "lazy" else ["dense", "csr", "csc"])
    dtype = p.pick(["float32", "float64", "int64", "int32", "bool"])
    same_genes = p.bool()
    layer = p.bool()
    mkinds = {slot: p.pick(["none", "dense", "dense", "frame"] if mode == "jax" else ["none", "dense", "sparse", "frame"]) for slot in ("obsm", "varm")}
    pairwise = {slot: p.bool() for slot in ("obsp", "varp")}
    obs_kinds = [p.pick(adgen.COLUMN_KINDS) for _ in range(p.int(0, 3))]
    var_kinds = [p.pick(adgen.COLUMN_KINDS) for _ in range(p.int(0, 2))]
    with_uns = p.bool()
    base = [g for g in GENES if p.bool()]
    base = base if len(base) > 1 else GENES[:2]
    objects, lines = [], []
    kinds = [xkind] if xkind != "none" else ["dense"]
    for i in range(count):
        n = max(p.int(0, 4), 2)  # empty and one-row inputs only show findings that no user meets
        genes = list(base) if same_genes else ([g for g in GENES if p.int(0, 2)] or GENES[i:i + 2])
        if not same_genes and p.bool():
            genes = genes[::-1]
        m = len(genes)
        cells = [f"c{i}_{j}" for j in range(n)] if p.int(0, 7) else [f"c{j}" for j in range(n)]
        cols, src = {}, []
        for c, kind in enumerate(obs_kinds):
            if p.int(0, 5) == 0:
                continue  # this object lacks the column
            v, s = adgen.column(p, n, kinds=[kind])
            cols[f"o{c}"] = v
            src.append(f"'o{c}': {s}")
        obs = pd.DataFrame(cols, index=pd.Index(cells, dtype=object))
        obs_src = "pd.DataFrame({" + ", ".join(src) + f"}}, index={cells!r})"
        cols, src = {}, []
        for c, kind in enumerate(var_kinds):
            if p.int(0, 5) == 0:
                continue
            v, s = adgen.column(p, m, kinds=[kind])
            cols[f"v{c}"] = v
            src.append(f"'v{c}': {s}")
        var = pd.DataFrame(cols, index=pd.Index(genes, dtype=object))
        var_src = "pd.DataFrame({" + ", ".join(src) + f"}}, index={genes!r})"
        if xkind == "none":
            X, xs = None, "None"
        else:
            X, xs = adgen.matrix(p, (n, m), kinds=kinds, dtypes=[dtype], nan=False)
        a = ad.AnnData(X=X, obs=obs, var=var)
        lines.append(f"a{i} = ad.AnnData(X={xs}, obs={obs_src}, var={var_src})")
        if layer and p.int(0, 5):
            v, s = adgen.matrix(p, (n, m), kinds=kinds, dtypes=[dtype], nan=False)
            a.layers["l"] = v
            lines.append(f"a{i}.layers['l'] = {s}")
        for slot, size, names in (("obsm", n, cells), ("varm", m, genes)):
            kind = mkinds[slot]
            if kind == "none" or p.int(0, 5) == 0:
                continue
            if kind == "frame":
                v, s = adgen.column(p, size, kinds=["float", "category", "int"])
                v = pd.DataFrame({"k": v}, index=pd.Index(names, dtype=object))
                s = f"pd.DataFrame({{'k': {s}}}, index={names!r})"
            else:
                v, s = adgen.matrix(p, (size, 2), kinds=["dense"] if kind == "dense" else ["csr"],
                                    dtypes=["float64", "int64"], nan=False)
            getattr(a, slot)["e"] = v
            lines.append(f"a{i}.{slot}['e'] = {s}")
        for slot, size in (("obsp", n), ("varp", m)):
            if pairwise[slot] and p.int(0, 5):
                v, s = adgen.matrix(p, (size, size), kinds=["dense"] if mode == "jax" else ["csr", "dense"], dtypes=["float64"], nan=False)
                getattr(a, slot)["d"] = v
                lines.append(f"a{i}.{slot}['d'] = {s}")
        if with_uns:
            v, s = uns_tree(p)
            a.uns.update(v)
            lines.append(f"a{i}.uns.update({s})")
        objects.append(a)
    if any("_explicit_zero(" in line for line in lines):
        lines = adgen.HELPERS + lines
    return objects, lines


def settings(p, count, on_disk=False):
    kw = {}
    axis = harness.setting("axis", p.pick(["obs", "var"]), "obs")
    kw["join"] = harness.setting("join", p.pick(["inner", "outer"]), "inner")
    if p.bool():
        kw["merge"] = p.pick(STRATEGIES)
    if p.bool():
        kw["uns_merge"] = p.pick(STRATEGIES)
    if p.bool():
        kw["label"] = p.pick(["batch", "o0", "x"])
    if p.bool():
        kw["keys"] = [p.pick(["a", "b", "0", "x y"]) + str(i) for i in range(count)]
    if p.bool():
        kw["index_unique"] = p.pick(["-", "_", ""])
    if p.bool():
        kw["fill_value"] = p.pick([0, -1, np.nan, 7])
    if not on_disk and p.bool():
        kw["pairwise"] = p.bool()
    return axis, kw


def _kw_src(kw):
    return ", ".join(f"{k}={v!r}".replace("nan", "np.nan") for k, v in kw.items())


def _names(count):
    return ", ".join(f"a{i}" for i in range(count))


def _write(a, path, fmt):
    a.write_h5ad(path) if fmt == "h5ad" else a.write_zarr(path)


def _read(path, fmt):
    return ad.read_h5ad(path) if fmt == "h5ad" else ad.read_zarr(path)


def _fresh():
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)


def mode_disk(p, objects):
    count = len(objects)
    axis, kw = settings(p, count, on_disk=True)
    fmt = p.pick(["h5ad", "zarr"])
    loaded = harness.setting("max_loaded_elems", p.pick([100_000_000, 1, 2, 5, 16]), 100_000_000)
    as_mapping = "keys" in kw and p.bool()
    _fresh()
    paths = [os.path.join(TMP, f"in{i}.{fmt}") for i in range(count)]
    out_path = os.path.join(TMP, f"out.{fmt}")
    with harness.rejects(strict=True) as r:
        for a, path in zip(objects, paths):
            _write(a, path, fmt)
    if not r.ok:
        return
    disk_kw = dict(kw)
    files = paths
    if as_mapping:
        if len(set(kw["keys"])) != count:
            return
        files = dict(zip(disk_kw.pop("keys"), paths))
    harness.note("concat_on_disk", {"axis": axis, "format": fmt, "max_loaded_elems": loaded, "mapping": as_mapping, **kw})
    harness.code(f"for i, a in enumerate([{_names(count)}]):",
                 f"    a.write_{fmt}(f'in{{i}}.{fmt}')",
                 f"files = [f'in{{i}}.{fmt}' for i in range({count})]" if not as_mapping else
                 f"files = dict(zip({kw['keys']!r}, [f'in{{i}}.{fmt}' for i in range({count})]))",
                 f"concat_on_disk(files, 'out.{fmt}', axis={axis!r}, max_loaded_elems={loaded}, {_kw_src(disk_kw)})",
                 f"back = ad.read_{fmt}('out.{fmt}')",
                 imports=["from anndata.experimental import concat_on_disk"])
    with harness.rejects(strict=True) as r:
        concat_on_disk(files, out_path, axis=axis, max_loaded_elems=loaded, **disk_kw)
    if not r.ok:
        return
    back = _read(out_path, fmt)
    stored = [_read(path, fmt) for path in paths]
    if count == 1:
        _fail("concat_on_disk of one file is a copy of it", adgen.differences(stored[0], back, strict_dtypes=False))
        return
    with harness.rejects(strict=True) as r:
        want = ad.concat(stored, axis=axis, **kw)
    if not r.ok:
        return
    harness.code(f"want = ad.concat([ad.read_{fmt}(f) for f in [f'in{{i}}.{fmt}' for i in range({count})]], axis={axis!r}, {_kw_src(kw)})")
    # concat_on_disk documents that it does not write uns; raw is not concatenated on disk either.
    _fail("concat_on_disk equals concat in memory",
          adgen.differences(want, back, check_uns=False, check_raw=False, strict_dtypes=False))


def _to_dask(p, a, name, lines):
    import dask.array as da

    def conv(v, where):
        if isinstance(v, pd.DataFrame) or v is None:
            return v
        chunks = tuple(max(1, p.int(1, 3)) for _ in v.shape)
        lines.append(f"{name}.{where} = da.from_array({name}.{where}, chunks={chunks!r})")
        return da.from_array(v, chunks=chunks)

    if a.X is not None and p.int(0, 5):
        a.X = conv(a.X, "X")
    for slot in ("layers", "obsm", "varm", "obsp", "varp"):
        mapping = getattr(a, slot)
        for key in [k for k in mapping.keys() if k is not None]:
            if p.int(0, 3):
                mapping[key] = conv(mapping[key], f"{slot}[{key!r}]")


def _computed(a):
    b = a.copy()
    if b.X is not None and type(b.X).__module__.startswith("dask"):
        b.X = b.X.compute()
    for slot in ("layers", "obsm", "varm", "obsp", "varp"):
        mapping = getattr(b, slot)
        for key in [k for k in mapping.keys() if k is not None]:
            if type(mapping[key]).__module__.startswith("dask"):
                mapping[key] = mapping[key].compute()
    return b


def mode_dask(p, objects):
    count = len(objects)
    axis, kw = settings(p, count)
    with harness.rejects(strict=True) as r:
        want = ad.concat(objects, axis=axis, **kw)
    if not r.ok:
        return
    lazy, lines = [a.copy() for a in objects], []
    for i, a in enumerate(lazy):
        _to_dask(p, a, f"a{i}", lines)
    harness.note("concat", {"axis": axis, **kw})
    harness.code(f"want = ad.concat([{_names(count)}], axis={axis!r}, {_kw_src(kw)})", *lines,
                 f"out = ad.concat([{_names(count)}], axis={axis!r}, {_kw_src(kw)})", imports=["import dask.array as da"])
    with harness.rejects(strict=True) as r:
        out = ad.concat(lazy, axis=axis, **kw)
        got = _computed(out)
    if not r.ok:
        return
    _fail("concat of Dask arrays equals concat in memory", adgen.differences(want, got, strict_dtypes=False))
    fmt = p.pick(["none", "h5ad", "zarr"])
    if fmt == "none":
        return
    _fresh()
    path = os.path.join(TMP, f"dask.{fmt}")
    with harness.rejects(strict=True) as r:
        _write(out, path, fmt)
    if not r.ok:
        return
    harness.code(f"out.write_{fmt}('dask.{fmt}')", f"back = ad.read_{fmt}('dask.{fmt}')")
    with harness.rejects(strict=True) as r:
        stored = ad.concat(objects, axis=axis, **kw)  # what writing the in-memory result stores
        ref_path = os.path.join(TMP, f"ref.{fmt}")
        _write(stored, ref_path, fmt)
    if not r.ok:
        return
    _fail("a concatenated Dask object reads back as written",
          adgen.differences(_read(ref_path, fmt), _read(path, fmt), strict_dtypes=False),
          why="The file on disk no longer holds the data that was in memory.")


def mode_lazy(p, objects):
    count = len(objects)
    axis, kw = settings(p, count)
    kw.pop("pairwise", None)
    fmts = [p.pick(["h5ad", "zarr"]) for _ in objects]
    _fresh()
    paths = [os.path.join(TMP, f"in{i}.{fmt}") for i, fmt in enumerate(fmts)]
    with harness.rejects(strict=True) as r:
        for a, path, fmt in zip(objects, paths, fmts):
            _write(a, path, fmt)
    if not r.ok:
        return
    stored = [_read(path, fmt) for path, fmt in zip(paths, fmts)]
    with harness.rejects(strict=True) as r:
        want = ad.concat(stored, axis=axis, **kw)
    if not r.ok:
        return
    harness.note("concat", {"axis": axis, "formats": fmts, **kw})
    harness.code(*[f"a{i}.write_{fmt}('in{i}.{fmt}')" for i, fmt in enumerate(fmts)],
                 f"files = {[f'in{i}.{fmt}' for i, fmt in enumerate(fmts)]!r}",
                 f"want = ad.concat([ad.read_h5ad(f) if f.endswith('h5ad') else ad.read_zarr(f) for f in files], axis={axis!r}, {_kw_src(kw)})",
                 f"out = ad.concat([read_lazy(f) for f in files], axis={axis!r}, {_kw_src(kw)}).to_memory()",
                 imports=["from anndata.experimental import read_lazy"])
    with harness.rejects(strict=True) as r:
        opened = [read_lazy(path) for path in paths]
        out = ad.concat(opened, axis=axis, **kw)
        got = out.to_memory()
    if not r.ok:
        return
    # Known difference, checked last so that it does not hide the others: without a merge strategy the
    # lazy result keeps the columns of the other axis that the in-memory result drops.
    alt = "var" if axis == "obs" else "obs"
    extra = [] if kw.get("merge") is not None else [c for c in getattr(got, alt).columns if c not in getattr(want, alt).columns]
    if extra:
        setattr(got, alt, getattr(got, alt).drop(columns=extra))
    _fail("concat of lazily read objects equals concat in memory",
          adgen.differences(want, got, check_uns=False, check_raw=False, strict_dtypes=False))
    if p.bool():  # a slice of the lazy result
        rows = [i for i in range(out.n_obs) if p.bool()]
        with harness.rejects(strict=True) as r:
            part = out[rows].to_memory()
        if r.ok:
            harness.code(f"part = ad.concat([read_lazy(f) for f in files], axis={axis!r}, ...)[{rows!r}].to_memory()")
            if extra:
                setattr(part, alt, getattr(part, alt).drop(columns=extra))
            _fail("a slice of a lazy concat equals the slice in memory",
                  adgen.differences(want[rows].copy(), part, check_uns=False, check_raw=False, strict_dtypes=False))
    harness.check(not extra, f"concat of lazily read objects keeps {alt} columns that concat in memory drops",
                  check="lazy concat without merge drops the other axis' columns", expected=f"no {alt} columns (merge=None)",
                  got=extra, priority="mid", why="The same call returns different annotation columns for lazy and loaded objects.")


def mode_awkward(p, objects):
    import awkward as ak

    count = len(objects)
    axis, kw = settings(p, count)
    slot = "obsm" if axis == "obs" else "varm"
    held = []
    for i, a in enumerate(objects):
        size = a.n_obs if axis == "obs" else a.n_vars
        if p.int(0, 4) == 0:
            held.append(None)
            continue
        rows = [[p.pick([1, 2, 3, 1.5]) for _ in range(p.int(0, 3))] for _ in range(size)]
        if p.int(0, 4) == 0:
            rows = [[{"x": v} for v in row] for row in rows]  # records
        getattr(a, slot)["rag"] = ak.Array(rows) if size else ak.Array(np.zeros((0, 0)))
        held.append(rows)
        harness.code(f"a{i}.{slot}['rag'] = ak.Array({rows!r})" if size else f"a{i}.{slot}['rag'] = ak.Array(np.zeros((0, 0)))",
                     imports=["import awkward as ak"])
    harness.note("concat", {"axis": axis, **kw})
    harness.code(f"out = ad.concat([{_names(count)}], axis={axis!r}, {_kw_src(kw)})", f"print(out.{slot}['rag'].to_list())")
    with harness.rejects(strict=True) as r:
        out = ad.concat(objects, axis=axis, **kw)
    if not r.ok:
        return
    present = [h is not None for h in held]
    mapping = getattr(out, slot)
    if "rag" not in mapping:
        expected = all(present) or (kw["join"] == "outer" and any(present))
        harness.check(not expected, "concat drops a ragged array that the inputs hold",
                      check="concat keeps awkward arrays", expected="obsm['rag'] in the result", got=sorted(mapping.keys()), why=WHY)
        return
    got = mapping["rag"].to_list()
    want = []
    for a, rows in zip(objects, held):
        size = a.n_obs if axis == "obs" else a.n_vars
        want += rows if rows is not None else [None] * size
    harness.check(got == want, "concat changes the rows of a ragged array", check="concat awkward rows",
                  expected=want, got=got, why=WHY)


def _eq(a, b):
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and all(_eq(a[k], b[k]) for k in a)
    if isinstance(a, pd.DataFrame) or isinstance(b, pd.DataFrame):
        return isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame) and a.equals(b)
    if sp.issparse(a) or sp.issparse(b):
        if not (sp.issparse(a) and sp.issparse(b)) or a.shape != b.shape:
            return False
        return bool(np.array_equal(a.toarray(), b.toarray()))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape and bool(np.all(a == b))
    return type(a) is type(b) and a == b


def reference_merge(ds, strategy):
    """The documented result of each strategy on nested dictionaries."""
    if strategy is None:
        return {}
    keys = [k for d in ds for k in d]
    keys = list(dict.fromkeys(keys))
    if strategy == "same":
        keys = [k for k in keys if all(k in d for d in ds)]
    out = {}
    for k in keys:
        vals = [d[k] for d in ds if k in d]
        if all(isinstance(v, dict) for v in vals):
            sub = reference_merge(vals, strategy)
            if sub:
                out[k] = sub
        elif strategy in ("same", "unique"):
            if all(_eq(vals[0], v) for v in vals[1:]):
                out[k] = vals[0]
        elif strategy == "first":
            out[k] = vals[0]
        elif len(vals) == 1:
            out[k] = vals[0]
    return out


def _tree_diff(want, got, where):
    out = []
    for k in sorted(set(want) | set(got)):
        if k not in got:
            out.append(f"{where}[{k!r}] is missing, expected {want[k]!r}")
        elif k not in want:
            out.append(f"{where}[{k!r}] = {got[k]!r} should not be kept")
        elif isinstance(want[k], dict) and isinstance(got[k], dict):
            out += _tree_diff(want[k], got[k], f"{where}[{k!r}]")
        elif not _eq(want[k], np.asarray(got[k]) if isinstance(want[k], np.ndarray) else got[k]):
            out.append(f"{where}[{k!r}] = {got[k]!r}, expected {want[k]!r}")
    return out


def _mixed_kinds(arrays):
    """Whether arrays differ in class or in number type."""
    return len({(type(a), str(getattr(a, "dtype", ""))) for a in arrays}) > 1


def mode_strategies(p, objects):
    count = len(objects)
    axis, kw = settings(p, count)
    kw["merge"] = p.pick(STRATEGIES[1:])
    kw["uns_merge"] = p.pick(STRATEGIES[1:])
    # Copies of one object's arrays into the others, so that "same" and "unique" have something to keep.
    alt, altp = ("varm", "varp") if axis == "obs" else ("obsm", "obsp")
    for i in range(1, count):
        j = p.int(0, i - 1)
        src, dst = objects[j], objects[i]
        same_axis = list(src.var_names) == list(dst.var_names) if axis == "obs" else list(src.obs_names) == list(dst.obs_names)
        if same_axis and p.bool():
            for slot in (alt, altp):
                for key in getattr(src, slot).keys():
                    getattr(dst, slot)[key] = getattr(src, slot)[key].copy()
                    harness.code(f"a{i}.{slot}[{key!r}] = a{j}.{slot}[{key!r}].copy()")
        if p.bool():
            dst.uns.clear()
            dst.uns.update({k: v for k, v in src.uns.items() if p.int(0, 3)})
            harness.code(f"a{i}.uns.clear(); a{i}.uns.update({{k: a{j}.uns[k] for k in {list(dst.uns)!r}}})")
    harness.note("concat", {"axis": axis, **kw})
    harness.code(f"out = ad.concat([{_names(count)}], axis={axis!r}, {_kw_src(kw)})", "print(out)", "print(out.uns)")
    with harness.rejects(strict=True) as r:
        out = ad.concat(objects, axis=axis, **kw)
    if not r.ok:
        return
    want = reference_merge([dict(a.uns) for a in objects], kw["uns_merge"])
    diffs = _tree_diff(want, dict(out.uns), "uns")
    harness.check(not diffs, f"concat(uns_merge={kw['uns_merge']!r}) keeps the wrong entries of uns",
                  check=f"uns_merge={kw['uns_merge']!r}", expected=want, got="; ".join(diffs)[:1200],
                  why="Settings and results stored in uns are lost or mixed up between data sets.")
    names = [list(a.var_names if axis == "obs" else a.obs_names) for a in objects]
    if any(n != names[0] for n in names[1:]) or len(set(names[0])) != len(names[0]):
        return  # arrays are reindexed first; only the simple case has an obvious answer
    for slot in (alt, altp):
        want = reference_merge([dict(getattr(a, slot)) for a in objects], kw["merge"])
        got = dict(getattr(out, slot))
        diffs = []
        for k in sorted(set(want) | set(got)):
            if kw["merge"] in ("same", "unique") and _mixed_kinds([getattr(a, slot)[k] for a in objects if k in getattr(a, slot)]):
                continue  # equal values in another type: whether they count as the same is not documented
            if (k in want) != (k in got):
                diffs.append(f"{slot}[{k!r}] is {'missing' if k in want else 'kept'}")
            elif not (isinstance(want[k], pd.DataFrame) or adgen.same_array(want[k], got[k])):
                diffs.append(f"{slot}[{k!r}] = {adgen._show(got[k])!r}, expected {adgen._show(want[k])!r}")
        harness.check(not diffs, f"concat(merge={kw['merge']!r}) keeps the wrong arrays of {slot}",
                      check=f"merge={kw['merge']!r} on {slot}", expected=sorted(want), got="; ".join(diffs)[:1200], why=WHY)


def _each_array(a):
    if a.X is not None:
        yield "X", None, a.X
    for slot in ("layers", "obsm", "varm", "obsp", "varp"):
        mapping = getattr(a, slot)
        for key in [k for k in mapping.keys() if k is not None]:
            yield slot, key, mapping[key]


def _to_jax(a):
    """Every NumPy array of the object as a JAX array (64-bit types are on, so no value changes)."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    for slot, key, v in list(_each_array(a)):
        if isinstance(v, np.ndarray) and v.dtype.kind in "fiub":
            if slot == "X":
                a.X = jnp.asarray(v)
            else:
                getattr(a, slot)[key] = jnp.asarray(v)
    return a


def _from_jax(a):
    b = a.copy()
    for slot, key, v in list(_each_array(b)):
        if type(v).__module__.startswith("jax"):
            if slot == "X":
                b.X = np.asarray(v)
            else:
                getattr(b, slot)[key] = np.asarray(v)
    return b


def mode_jax(p, objects):
    """Concatenate objects whose arrays are JAX arrays (the array library that anndata's tests use for the Python array API standard)."""
    count = len(objects)
    axis, kw = settings(p, count)
    with harness.rejects(strict=True) as r:
        want = ad.concat(objects, axis=axis, **kw)
    if not r.ok:
        return
    others = [_to_jax(a.copy()) for a in objects]
    harness.note("concat", {"axis": axis, **kw})
    harness.code("import jax", "jax.config.update('jax_enable_x64', True)", f"want = ad.concat([{_names(count)}], axis={axis!r}, {_kw_src(kw)})",
                 f"for a in [{_names(count)}]:", "    a.X = None if a.X is None else jax.numpy.asarray(a.X)",
                 "    for m in (a.layers, a.obsm, a.varm, a.obsp, a.varp):", "        for k in [k for k in m if k is not None and isinstance(m[k], np.ndarray)]:", "            m[k] = jax.numpy.asarray(m[k])",
                 f"out = ad.concat([{_names(count)}], axis={axis!r}, {_kw_src(kw)})")
    why = "A pipeline on another array library (for example on a GPU) must combine data sets to the same values as NumPy does."
    try:
        out = ad.concat(others, axis=axis, **kw)
        got = _from_jax(out)
    except Exception as e:  # noqa: BLE001 - any error is the finding: the same objects with NumPy arrays were combined
        harness.check(False, f"concat works on NumPy arrays and fails on JAX arrays: {type(e).__name__}", check="concat of JAX arrays runs", expected="the result of the NumPy arrays",
                      got=f"{type(e).__name__}: {str(e)[:300]}", why=why)
        return
    _fail("concat of JAX arrays equals concat of NumPy arrays", adgen.differences(want, got, strict_dtypes=False), why=why)
    lost = [f"{slot}[{key!r}]" if key else slot for slot, key, v in _each_array(out)
            if isinstance(v, np.ndarray) and all(type(w).__module__.startswith("jax") for a in others for s2, k2, w in _each_array(a) if (s2, k2) == (slot, key))
            and any((s2, k2) == (slot, key) for a in others for s2, k2, w in _each_array(a)) and kw.get("join", "inner") == "inner" and slot in ("X", "layers")]
    harness.check(not lost, "concat of JAX arrays returns NumPy arrays", check="concat of JAX arrays keeps the library", expected="JAX arrays", got=lost,
                  why="A matrix on another device or library must stay there; a silent change to NumPy moves data off its device.")
    fmt = p.pick(["none", "h5ad", "zarr"])
    if fmt == "none":
        return
    _fresh()
    path, ref_path = os.path.join(TMP, f"jax.{fmt}"), os.path.join(TMP, f"ref.{fmt}")
    with harness.rejects(strict=True) as r:
        _write(want, ref_path, fmt)
    if not r.ok:
        return
    harness.code(f"out.write_{fmt}('jax.{fmt}')", f"back = ad.read_{fmt}('jax.{fmt}')")
    try:
        _write(out, path, fmt)
        back = _read(path, fmt)
    except Exception as e:  # noqa: BLE001 - the NumPy twin was written just above
        harness.check(False, f"an object with JAX arrays cannot be written as {fmt}: {type(e).__name__}", check="write of JAX arrays runs", expected="a file", got=f"{type(e).__name__}: {str(e)[:300]}",
                      why="The result of a pipeline on another array library must be storable.")
        return
    _fail("an object with JAX arrays reads back as its NumPy twin", adgen.differences(_read(ref_path, fmt), back, strict_dtypes=False),
          why="The file on disk no longer holds the data that was in memory.")


RUN = {"jax": mode_jax, "disk": mode_disk, "dask": mode_dask, "lazy": mode_lazy, "awkward": mode_awkward, "strategies": mode_strategies}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode)
    harness.note("mode", mode)
    objects, lines = family(p, mode)
    harness.code(*lines, imports=adgen.IMPORTS)
    for i, a in enumerate(objects):
        harness.note(f"input {i}", repr(a))
    RUN[mode](p, objects)


def seeds():
    """Per mode, a few inputs of different lengths: the last byte picks the mode."""
    out = []
    for m in range(len(MODES)):
        for k, fill in enumerate([b"", b"\x01" * 40, bytes(range(1, 120)), bytes((i * 37 + 11) % 251 for i in range(200)),
                                  bytes((i * 101 + 7) % 256 for i in range(300))]):
            out.append(fill + bytes([m]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
