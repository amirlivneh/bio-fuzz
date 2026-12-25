#!/usr/bin/env python3
"""Fuzz the many kinds of index that select cells and genes, the global settings, and small utilities.

The last byte picks the mode:

* ``index``: ``adata[rows, columns]`` where each index is one of more than twenty kinds: positions or names
  as a list, NumPy array (several dtypes, also whole-number floats), pandas Index, Series, extension array
  or Categorical; a Boolean mask as an array, list, Series, ``np.matrix`` or sparse matrix; an xarray
  DataArray; a slice of positions or names; one position or one name. Checks: X, the names and every
  annotation array of the result equal NumPy indexing with the positions that the index stands for; an
  index that names no valid cell is refused.
* ``backed``: the same indexes on an h5ad file opened with ``backed="r"`` (h5py wants sorted, unique
  positions, so anndata reorders them). Check: the loaded subset equals the subset of the object in memory.
* ``settings``: write and read under random values of anndata's global settings (sparse arrays on read,
  smallest index dtype, nullable strings, zarr shards, chunked copy, unused categories). Check: the object
  that is read holds the data that was written, whatever the settings.
* ``names``: ``obs_names_make_unique`` / ``var_names_make_unique`` and ``utils.make_index_unique`` with a
  fuzzed joiner. Checks: all names are unique afterwards; first occurrences keep their name; each renamed
  entry is its old name, the joiner and a number.
* ``tables``: ``to_df``, ``obs_vector``/``var_vector``-style frames, ``write_csvs`` and the dictionary helpers.
  Checks: ``to_df`` holds X or the layer; the CSV files read back to the annotation tables.
* ``loader``: ``AnnLoader`` (PyTorch) over one or two objects with a fuzzed batch size, ``shuffle`` and
  ``drop_last``. Checks: every cell is loaded once with its own row of X; without ``shuffle`` in order.
* ``frame``: the lazy annotation table of ``read_lazy`` (``Dataset2D``): columns, ``iloc``, ``reindex``,
  column assignment and ``to_memory``. Check: each result equals the same operation on the pandas table.
* ``array_api``: indexes that are arrays of another array library (JAX, which anndata's own tests use
  for the Python array API standard): integers, masks, whole-number floats, a column vector, and
  invalid ones. Also X, a layer and an ``obsm`` array as arrays of that library. Checks: the subset equals NumPy indexing,
  invalid indexes are refused, and the matrix stays an array of its library.
* ``forms``: every place an ellipsis can take in an index, indexes with too many entries, the raw copy
  (``ad.Raw(adata)``, ``adata.raw = other``, removal), and array kinds that a slot takes or refuses.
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
    from anndata import utils as ad_utils
    from anndata.experimental import read_lazy

import adgen  # noqa: E402
import jax.numpy as xp  # noqa: E402

warnings.filterwarnings("ignore")
TMP = tempfile.mkdtemp(prefix="anndata-indexing-")
MODES = ["index", "backed", "settings", "names", "tables", "frame", "loader", "array_api", "forms"]
WHY = "Selecting cells or genes is the most common operation; a wrong row silently pairs data with the wrong cell."

INDEX_KINDS = ["all", "int_list", "int_array", "small_int_array", "float_array", "bool_array", "bool_list", "bool_series",
               "name_list", "name_array", "name_index", "name_series", "string_array", "categorical", "nullable_int",
               "nullable_bool", "matrix_bool", "matrix_int", "sparse_bool", "xarray_int", "xarray_bool", "slice",
               "name_slice", "one_int", "one_name", "numpy_int", "range", "empty", "ellipsis"]


def make_index(p, names, kind):
    """An index of ``kind`` over an axis with ``names``: (index, its source, the positions it stands for).

    Positions are ``None`` when the index selects one entry and anndata keeps the axis (length one).
    """
    n = len(names)
    unique = len(set(names)) == n
    if kind in ("name_list", "name_array", "name_index", "name_series", "string_array", "categorical", "name_slice", "one_name") and (not unique or n == 0):
        kind = "int_list"
    if kind in ("one_int", "numpy_int") and n == 0:
        kind = "empty"
    if kind == "all":
        return slice(None), "slice(None)", list(range(n))
    if kind == "ellipsis":
        return slice(None), "slice(None)", list(range(n))
    if kind == "empty":
        return [], "[]", []
    if kind == "range":
        a, b = sorted([p.int(0, n), p.int(0, n)])
        return range(a, b), f"range({a}, {b})", list(range(a, b))
    if kind == "slice":
        start = p.pick([None] + list(range(-n, n + 1)))
        stop = p.pick([None] + list(range(-n, n + 1)))
        step = p.pick([None, 1, 2, -1, -2, 3])
        s = slice(start, stop, step)
        return s, repr(s), list(range(n))[s]
    count = p.int(0, min(n, 5) + 1) if n else 0
    pos = [p.int(0, n - 1) for _ in range(count)] if n else []
    if kind in ("one_int", "numpy_int"):
        i = p.int(-n, n - 1)
        if kind == "one_int":
            return i, repr(i), [i % n]
        return np.int64(i), f"np.int64({i})", [i % n]
    if kind == "one_name":
        i = p.int(0, n - 1)
        return names[i], repr(names[i]), [i]
    if kind == "name_slice":
        a, b = sorted([p.int(0, n - 1), p.int(0, n - 1)])
        s = slice(names[a], names[b])
        return s, repr(s), list(range(a, b + 1))
    mask = [p.bool() for _ in range(n)]
    mask_pos = [i for i, m in enumerate(mask) if m]
    if kind == "int_list":
        return pos, repr(pos), pos
    if kind == "int_array":
        neg = [i - n if p.bool() else i for i in pos]
        return np.array(neg, dtype="int64"), f"np.array({neg!r}, dtype='int64')", pos
    if kind == "small_int_array":
        dt = p.pick(["uint8", "int8", "uint16", "int32", "uint64"])
        return np.array(pos, dtype=dt), f"np.array({pos!r}, dtype={dt!r})", pos
    if kind == "float_array":
        return np.array(pos, dtype="float64"), f"np.array({pos!r}, dtype='float64')", pos
    if kind == "nullable_int":
        return pd.array(pos, dtype="Int64"), f"pd.array({pos!r}, dtype='Int64')", pos
    if kind == "bool_array":
        return np.array(mask, dtype=bool), f"np.array({mask!r}, dtype=bool)", mask_pos
    if kind == "bool_list":
        if not mask:
            return [], "[]", []
        return mask, repr(mask), mask_pos
    if kind == "bool_series":
        return pd.Series(mask, index=names, dtype=bool), f"pd.Series({mask!r}, index={names!r}, dtype=bool)", mask_pos
    if kind == "nullable_bool":
        return pd.array(mask, dtype="boolean"), f"pd.array({mask!r}, dtype='boolean')", mask_pos
    if kind == "matrix_bool":
        col = p.bool()
        shape = (n, 1) if col else (1, n)
        return np.matrix(mask, dtype=bool).reshape(shape), f"np.matrix({mask!r}, dtype=bool).reshape({shape!r})", mask_pos
    if kind == "matrix_int":
        return np.matrix(pos, dtype="int64"), f"np.matrix({pos!r}, dtype='int64')", (pos if len(pos) != 1 or n == 1 else pos)
    if kind == "sparse_bool":
        ctor = p.pick(["csr_matrix", "csc_matrix", "csr_array"])
        return getattr(sp, ctor)(np.array([mask], dtype=bool)), f"sp.{ctor}(np.array([{mask!r}], dtype=bool))", mask_pos
    if kind == "xarray_int":
        import xarray as xr

        return xr.DataArray(np.array(pos, dtype="int64")), f"xr.DataArray(np.array({pos!r}, dtype='int64'))", pos
    if kind == "xarray_bool":
        import xarray as xr

        return xr.DataArray(np.array(mask, dtype=bool)), f"xr.DataArray(np.array({mask!r}, dtype=bool))", mask_pos
    picked = [names[i] for i in pos]
    if kind == "name_list":
        return picked, repr(picked), pos
    if kind == "name_array":
        dt = p.pick(["object", "str"]) if picked else "object"
        dts = "object" if dt == "object" else "str"
        return np.array(picked, dtype=dts), f"np.array({picked!r}, dtype={dts})", pos
    if kind == "name_index":
        return pd.Index(picked, dtype=object), f"pd.Index({picked!r}, dtype=object)", pos
    if kind == "name_series":
        return pd.Series(picked, dtype=object), f"pd.Series({picked!r}, dtype=object)", pos
    if kind == "string_array":
        return pd.array(picked, dtype="string"), f"pd.array({picked!r}, dtype='string')", pos
    return pd.Categorical(picked), f"pd.Categorical({picked!r})", pos


def expected_subset(adata, rows, cols):
    """The subset by positions, built with NumPy and pandas only."""
    X = None if adata.X is None else adgen._dense(adata.X)[np.ix_(rows, cols)] if True else None
    out = {"X": X, "obs_names": [adata.obs_names[i] for i in rows], "var_names": [adata.var_names[j] for j in cols]}
    out["obs"] = adata.obs.iloc[rows]
    out["var"] = adata.var.iloc[cols]
    out["maps"] = {}
    for slot, r, c in (("layers", rows, cols), ("obsm", rows, None), ("varm", cols, None), ("obsp", rows, rows), ("varp", cols, cols)):
        for key in getattr(adata, slot).keys():
            if key is None:
                continue
            v = getattr(adata, slot)[key]
            if isinstance(v, pd.DataFrame):
                continue
            d = adgen._dense(v)
            out["maps"][slot, key] = d[np.ix_(r, c)] if c is not None else d[r]
    return out


def subset_differences(want, got):
    diffs = []
    if list(got.obs_names) != want["obs_names"]:
        diffs.append(f"obs_names {list(got.obs_names)!r}, expected {want['obs_names']!r}")
    if list(got.var_names) != want["var_names"]:
        diffs.append(f"var_names {list(got.var_names)!r}, expected {want['var_names']!r}")
    if diffs:
        return diffs
    if want["X"] is not None:
        if got.X is None or not adgen.same_array(want["X"], adgen._dense(got.X).reshape(want["X"].shape)):
            diffs.append(f"X {None if got.X is None else adgen._dense(got.X).tolist()!r}, expected {want['X'].tolist()!r}")
    diffs += adgen.frame_differences(want["obs"], got.obs, "obs", strict_dtypes=False)
    diffs += adgen.frame_differences(want["var"], got.var, "var", strict_dtypes=False)
    for (slot, key), v in want["maps"].items():
        if key not in getattr(got, slot):
            diffs.append(f"{slot}[{key!r}] is missing")
        else:
            g = adgen._dense(getattr(got, slot)[key])
            if g.shape != v.shape or not adgen.same_array(v, g):
                diffs.append(f"{slot}[{key!r}] {g.tolist()!r}, expected {v.tolist()!r}")
    return diffs


def draw_indexes(p, adata):
    okind = harness.setting("row index", p.pick(INDEX_KINDS), "all")
    vkind = harness.setting("column index", p.pick(INDEX_KINDS), "all")
    oi, os_, rows = make_index(p, list(adata.obs_names), okind)
    vi, vs, cols = make_index(p, list(adata.var_names), vkind)
    harness.feature("index", okind, vkind)
    return (okind, oi, os_, rows), (vkind, vi, vs, cols)


def mode_index(p, adata):
    (okind, oi, os_, rows), (vkind, vi, vs, cols) = draw_indexes(p, adata)
    style = p.pick(["both", "rows", "ellipsis", "chained", "copy"])
    if okind == "ellipsis" and style in ("both", "chained", "copy"):
        expr, call = f"adata[..., {vs}]", lambda: adata[..., vi]
    elif style == "rows":
        expr, call, cols = f"adata[{os_}]", lambda: adata[oi], list(range(adata.n_vars))
    elif style == "ellipsis":
        expr, call, cols = f"adata[{os_}, ...]", lambda: adata[oi, ...], list(range(adata.n_vars))
    elif style == "chained":
        expr, call = f"adata[{os_}][:, {vs}]", lambda: adata[oi][:, vi]
    else:
        expr, call = f"adata[{os_}, {vs}]", lambda: adata[oi, vi]
    harness.code(f"sub = {expr}", "print(sub.obs_names.tolist(), sub.var_names.tolist(), sub.X)", imports=["import xarray as xr"])
    want = expected_subset(adata, rows, cols)
    with harness.rejects(strict=True) as r:
        sub = call()
        if style == "copy":
            sub = sub.copy()
        diffs = subset_differences(want, sub)
    if not r.ok:
        return
    harness.check(not diffs, f"{expr.split('=')[0].strip()} with a {okind} row index and a {vkind} column index selects the wrong data",
                  check="indexing equals NumPy indexing", expected="the rows and columns at the index's positions",
                  got="; ".join(diffs)[:1500], why=WHY)


def mode_backed(p, adata):
    (okind, oi, os_, rows), (vkind, vi, vs, cols) = draw_indexes(p, adata)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    path = os.path.join(TMP, "b.h5ad")
    with harness.rejects(strict=True) as r:
        adata.write_h5ad(path)
    if not r.ok:
        return
    stored = ad.read_h5ad(path)
    want = expected_subset(stored, rows, cols)
    harness.code("adata.write_h5ad('b.h5ad')", "backed = ad.read_h5ad('b.h5ad', backed='r')",
                 f"sub = backed[{os_}, {vs}].to_memory()", "print(sub.obs_names.tolist(), sub.var_names.tolist(), sub.X)",
                 imports=["import xarray as xr"])
    backed = None
    try:
        with harness.rejects(strict=True) as r:
            backed = ad.read_h5ad(path, backed="r")
            sub = backed[oi, vi].to_memory()
            diffs = subset_differences(want, sub)
    finally:
        if backed is not None and backed.file.is_open:
            backed.file.close()
    if not r.ok:
        return
    harness.check(not diffs, f"A backed file indexed with a {okind} row index and a {vkind} column index loads the wrong data",
                  check="backed indexing equals NumPy indexing", expected="the rows and columns at the index's positions",
                  got="; ".join(diffs)[:1500], why=WHY)


SETTINGS = {
    "use_sparse_array_on_read": [False, True],
    "write_csr_csc_indices_with_min_possible_dtype": [False, True],
    "allow_write_nullable_strings": [None, True, False],
    "auto_shard_zarr_v3": [None, True, False],
    "min_rows_for_chunked_h5_copy": [1000, 1, 2],
    "remove_unused_categories": [True, False],
    "check_uniqueness": [True, False],
}


def mode_settings(p, adata):
    chosen = {}
    for name, options in SETTINGS.items():
        if hasattr(ad.settings, name) and p.int(0, 2) == 0:
            chosen[name] = harness.setting(name, p.pick(options), options[0])
    fmt = p.pick(["h5ad", "zarr"])
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    path, plain = os.path.join(TMP, f"s.{fmt}"), os.path.join(TMP, f"plain.{fmt}")
    write = (lambda a, f: a.write_h5ad(f)) if fmt == "h5ad" else (lambda a, f: a.write_zarr(f))
    read = ad.read_h5ad if fmt == "h5ad" else ad.read_zarr
    with harness.rejects(strict=True) as r:
        write(adata, plain)
        want = read(plain)
    if not r.ok:
        return
    harness.code(f"with ad.settings.override(**{chosen!r}):", f"    adata.write_{fmt}('s.{fmt}')", f"    back = ad.read_{fmt}('s.{fmt}')",
                 f"adata.write_{fmt}('plain.{fmt}')", f"want = ad.read_{fmt}('plain.{fmt}')")
    with harness.rejects(strict=True) as r:
        with ad.settings.override(**chosen):
            write(adata, path)
            back = read(path)
            again = adata.copy()
            again.strings_to_categoricals() if p.bool() else None
            sub = again[: max(0, again.n_obs - 1)].copy() if p.bool() else again
            repr(sub)
        reread = read(path)  # with default settings
    if not r.ok:
        return
    strict = not chosen.get("use_sparse_array_on_read") and chosen.get("remove_unused_categories", True)
    diffs = adgen.differences(want, back, strict_dtypes=False) if strict else adgen.differences(want, back, strict_dtypes=False, check_uns=False)
    harness.check(not diffs, f"A {fmt} file written and read with settings {chosen!r} holds other data than with default settings",
                  check="settings do not change the data", expected="the data read with default settings", got="; ".join(diffs)[:1500],
                  why="A global option that should only change the storage layout changes the data.")
    diffs = adgen.differences(want, reread, strict_dtypes=False)
    harness.check(not diffs, f"A {fmt} file written with settings {chosen!r} reads back differently with default settings",
                  check="files written under settings read back", expected="the data that was written", got="; ".join(diffs)[:1500],
                  why="Files written by one user's configuration are read wrongly by another's.")


def mode_names(p, adata):
    pool = ["a", "b", "a-1", "a-2", "b-1", "a_1", "", "1", "a-1-1"]
    join = harness.setting("join", p.pick(["-", "_", "", ".", "-1"]), "-")
    n = p.int(0, 8)
    names = [p.pick(pool) for _ in range(n)]
    which = p.pick(["utils", "obs", "var"])
    harness.code(f"names = {names!r}")
    with harness.rejects(strict=True) as r:
        if which == "utils":
            harness.code(f"out = list(ad.utils.make_index_unique(pd.Index(names), join={join!r}))")
            out = list(ad_utils.make_index_unique(pd.Index(names, dtype=object), join))
        else:
            size = (n, 1) if which == "obs" else (1, n)
            a = ad.AnnData(np.zeros(size, dtype="float32"))
            setattr(a, f"{which}_names", names)
            getattr(a, f"{which}_names_make_unique")(join)
            harness.code(f"a = ad.AnnData(np.zeros({size!r}, dtype='float32'))", f"a.{which}_names = names",
                         f"a.{which}_names_make_unique({join!r})", f"out = list(a.{which}_names)")
            out = list(getattr(a, f"{which}_names"))
    if not r.ok:
        return
    problems = []
    if len(out) != n:
        problems.append(f"{len(out)} names for {n}")
    elif len(set(out)) != n:
        problems.append("names are still duplicated")
    else:
        seen = set()
        for old, new in zip(names, out):
            if old not in seen:
                seen.add(old)
                if new != old:
                    problems.append(f"first {old!r} was renamed to {new!r}")
            elif not (new.startswith(old + join) and new[len(old + join):].isdigit()):
                problems.append(f"duplicate {old!r} became {new!r}")
    harness.check(not problems, f"make_index_unique(join={join!r}) returns wrong names", check="make_index_unique",
                  expected="unique names; first occurrences unchanged", got=f"{out!r}: " + "; ".join(problems),
                  why="Cells or genes keep duplicate names, or data is matched to a renamed first entry.")


def mode_tables(p, adata):
    what = p.pick(["to_df", "csvs", "struct", "helpers", "vectors"])
    harness.feature("tables", what)
    if what == "to_df":
        layer = p.pick([None] + [k for k in adata.layers.keys() if k is not None])
        src = adata.X if layer is None else adata.layers[layer]
        if src is None:
            return
        harness.code(f"df = adata.to_df(layer={layer!r})", "print(df)")
        with harness.rejects(strict=True) as r:
            df = adata.to_df(layer=layer)
        if not r.ok:
            return
        ok = list(df.index) == list(adata.obs_names) and list(df.columns) == list(adata.var_names) and \
            adgen.same_array(adgen._dense(src).astype("float64"), df.to_numpy().astype("float64").reshape(adata.shape))
        harness.check(ok, f"to_df(layer={layer!r}) does not hold the matrix", check="to_df equals the matrix",
                      expected=adgen._dense(src).tolist(), got=df.to_numpy().tolist(), why="The table shown to the user is not the data.")
    elif what == "csvs":
        shutil.rmtree(TMP, ignore_errors=True)
        os.makedirs(TMP)
        skip, sep = p.bool(), p.pick([",", "\t", ";"])
        target = os.path.join(TMP, p.pick(["out", "out.csv"]))
        harness.code(f"adata.write_csvs('out', skip_data={skip}, sep={sep!r})", "print(pd.read_csv('out/obs.csv', index_col=0))")
        with harness.rejects(strict=True) as r:
            adata.write_csvs(target, skip_data=skip, sep=sep)
        if not r.ok:
            return
        folder = os.path.join(TMP, "out")
        plain = all(not any(ch in str(x) for ch in '",;\t\n\r') and str(x).strip() == str(x) and str(x) != "" for x in list(adata.obs_names) + list(adata.var_names))
        if plain and adata.n_obs and len(set(adata.obs_names)) == adata.n_obs:
            back = pd.read_csv(os.path.join(folder, "obs.csv"), sep=sep, index_col=0, dtype=str, keep_default_na=False)
            harness.check([str(x) for x in back.index] == [str(x) for x in adata.obs_names],
                          "write_csvs writes other cell names to obs.csv", check="write_csvs keeps obs names",
                          expected=list(adata.obs_names), got=list(back.index), why="The exported table no longer matches the cells.")
            harness.check(list(back.columns) == [str(c) for c in adata.obs.columns], "write_csvs writes other columns to obs.csv",
                          check="write_csvs keeps obs columns", expected=list(adata.obs.columns), got=list(back.columns),
                          why="The exported table lost or renamed annotation columns.")
        if not skip and adata.X is not None and adata.n_obs and adata.n_vars and not np.isnan(adgen._dense(adata.X).astype("float64")).any():
            data = pd.read_csv(os.path.join(folder, "X.csv"), sep=sep, header=None)
            want = adgen._dense(adata.X).astype("float64")
            harness.check(data.shape == want.shape and np.allclose(data.to_numpy().astype("float64"), want, rtol=1e-6, atol=1e-9),
                          "write_csvs(skip_data=False) writes other values to X.csv", check="write_csvs keeps X",
                          expected=want.tolist(), got=data.to_numpy().tolist(), why="The exported matrix is not the data.")
    elif what == "struct":
        n = p.int(1, 4)
        source = {}
        for name in ["names", "scores", "pvals"][: p.int(1, 3)]:
            kind = p.pick(["str", "float", "int"])
            width = p.int(1, 2)
            source[name] = [[p.pick(["a", "bb", "c"]) if kind == "str" else (p.float(-5, 5) if kind == "float" else p.int(-3, 3))
                             for _ in range(width)] for _ in range(n)]
        harness.code(f"arr = ad.utils.convert_dictionary_to_structured_array({source!r})", "print(arr)")
        with harness.rejects(strict=True) as r:
            arr = ad_utils.convert_dictionary_to_structured_array(source)
        if not r.ok:
            return
        for name, col in source.items():
            harness.check(np.asarray(arr[name]).tolist() == np.asarray(col).tolist(),
                          "convert_dictionary_to_structured_array changes a column", check="structured array keeps columns",
                          expected=col, got=np.asarray(arr[name]).tolist(), why="Ranked gene tables are stored this way.")
    elif what == "helpers":
        words = [p.pick(["a", "b", "c", ""]) for _ in range(p.int(0, 4))]
        with harness.rejects(strict=True):
            text = ad_utils.join_english(words, p.pick(["or", "and"]))
            harness.check(all(w in text for w in words), "join_english drops a word", check="join_english keeps words",
                          expected=words, got=text, why="Error messages name the wrong options.")
        why = "Readers, writers and tests go through these helpers."
        wanted = {"anndata.AnnData": ad.AnnData, "anndata.utils.asarray": ad_utils.asarray, "numpy.linalg.norm": np.linalg.norm, "anndata.AnnData.shape": ad.AnnData.shape}
        full = p.pick(["anndata.AnnData", "anndata.utils.asarray", "anndata.nope", "numpy.linalg.norm", "nope", "anndata.AnnData.shape"])
        with harness.rejects() as r:
            found = ad_utils.import_name(full)
        harness.check(r.ok == (full in wanted) and (not r.ok or found is wanted[full]), "import_name does not return the object of that name, or accepts a name that does not exist",
                      check="import_name", expected=repr(wanted.get(full, "an error")), got=repr(found) if r.ok else "an error", why=why)
        for value in (adata.X, adata.obs, None, np.zeros((2, 3)), sp.csr_matrix(np.eye(2))):
            with harness.rejects():
                axis = p.int(0, 1) if value is not None else 0
                size = ad_utils.axis_len(value, axis) if value is not None else None
                harness.check(value is None or size == value.shape[axis], "axis_len returns another length than the shape", check="axis_len", expected=np.shape(value), got=size, why=why)
                if value is not None and not isinstance(value, pd.DataFrame):
                    dense = ad_utils.asarray(value)
                    direct = value.toarray() if sp.issparse(value) else np.asarray(value)
                    harness.check(type(dense) is np.ndarray and np.array_equal(dense, direct, equal_nan=direct.dtype.kind == "f"), "asarray changes the values of a matrix",
                                  check="asarray keeps values", expected=direct.tolist(), got=np.asarray(dense).tolist(), why=why)
        table = np.array([(0.5, 1), (1.5, 2)], dtype=[("x", "f8"), ("y", "i8")])
        given, want = p.pick([(None, {}), ({"a": 1}, {"a": 1}), ([("a", 1)], {"a": 1}), (table, {"x": [0.5, 1.5], "y": [1, 2]})])
        with harness.rejects(strict=True) as r:
            got = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in ad_utils.convert_to_dict(given).items()}
        harness.check(not r.ok or got == want, "convert_to_dict changes the content", check="convert_to_dict", expected=want, got=got if r.ok else None, why=why)
    else:
        cols = [c for c in adata.obs.columns]
        key = p.pick(cols + list(adata.var_names[:3])) if cols or adata.n_vars else None
        if key is None:
            return
        layer = p.pick([None] + [k for k in adata.layers.keys() if k is not None])
        harness.code(f"v = adata.obs_vector({key!r}, layer={layer!r})", "print(v)")
        with harness.rejects(strict=True) as r:
            v = adata.obs_vector(key, layer=layer)
        if not r.ok or key in cols and key in set(adata.var_names) or len(set(adata.var_names)) != adata.n_vars:
            return
        if key in cols:
            want = adata.obs[key].to_numpy()
            same = [str(x) for x in want] == [str(x) for x in np.asarray(v)]
        else:
            src = adata.X if layer is None else adata.layers[layer]
            if src is None:
                return
            want = adgen._dense(src)[:, list(adata.var_names).index(key)]
            same = adgen.same_array(np.asarray(want, dtype="float64"), np.asarray(v, dtype="float64").reshape(-1))
        harness.check(same, f"obs_vector({key!r}, layer={layer!r}) returns other values", check="obs_vector",
                      expected=np.asarray(want).tolist(), got=np.asarray(v).tolist(), why="Plots and statistics read values through this call.")


def mode_frame(p, adata):
    if not adata.n_obs or len(set(adata.obs_names)) != adata.n_obs:
        return
    fmt = p.pick(["h5ad", "zarr"])
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    path = os.path.join(TMP, f"f.{fmt}")
    with harness.rejects(strict=True) as r:
        adata.write_h5ad(path) if fmt == "h5ad" else adata.write_zarr(path)
    if not r.ok:
        return
    obs = (ad.read_h5ad(path) if fmt == "h5ad" else ad.read_zarr(path)).obs
    harness.code(f"adata.write_{fmt}('f.{fmt}')", f"obs = read_lazy('f.{fmt}').obs", imports=["from anndata.experimental import read_lazy"])
    op = p.pick(["to_memory", "column", "columns", "iloc", "reindex", "set", "shape", "equals"])
    harness.feature("frame", op)
    with harness.rejects(strict=True) as r:
        with_index = p.bool()
        lazy = read_lazy(path, load_annotation_index=with_index).obs
        cols = list(obs.columns)
        if not with_index and op in ("reindex", "set", "equals"):
            op = "to_memory"  # without the index there are no names to reindex or align by
        if op == "to_memory":
            got, want, what = lazy.to_memory(), obs, "to_memory()"
        elif op == "column":
            if not cols:
                return
            c = p.pick(cols)
            got, want, what = pd.DataFrame({c: np.asarray(lazy[c].to_numpy())}, index=obs.index), obs[[c]], f"[{c!r}]"
        elif op == "columns":
            sel = [c for c in cols if p.bool()]
            got, want, what = lazy[sel].to_memory(), obs[sel], f"[{sel!r}].to_memory()"
        elif op == "iloc":
            rows = [p.int(0, len(obs) - 1) for _ in range(p.int(0, 4))]
            idx = p.pick([rows, slice(p.int(0, len(obs)), None), np.array([p.bool() for _ in range(len(obs))])])
            got, want, what = lazy.iloc[idx].to_memory(), obs.iloc[idx], f".iloc[{idx!r}].to_memory()"
        elif op == "reindex":
            new = [n for n in obs.index if p.bool()][::-1 if p.bool() else 1]
            got, want, what = lazy.reindex(pd.Index(new, dtype=object)).to_memory(), obs.reindex(pd.Index(new, dtype=object)), f".reindex(pd.Index({new!r})).to_memory()"
        elif op == "set":
            value = np.arange(len(obs), dtype="float64") * p.pick([1.0, -2.5])
            form = p.pick(["array", "tuple", "dataarray", "nested tuple", "variable", "named", "refused"])
            if form == "refused":
                import xarray as xr

                dim = lazy.index_dim
                square = np.zeros((len(obs), len(obs)))
                bad = {
                    "the index name as a column": (dim, value),
                    "a tuple with another dimension": ("new", ("other", value)),
                    "a nested tuple with another dimension": ("new", (("other",), value)),
                    "a nested tuple with two dimensions": ("new", ((dim, "other"), square)),
                    "a DataArray with another name": ("new", xr.DataArray(value, dims=[dim], coords={dim: lazy.index}, name="other")),
                    "a DataArray with two dimensions": ("new", xr.DataArray(square, dims=[dim, "other"], coords={dim: lazy.index})),
                    "a DataArray with another dimension": ("new", xr.DataArray(value, dims=["other"])),
                    "a DataArray without the index coordinate": ("new", xr.DataArray(value, dims=[dim])),
                    "a Variable with another dimension": ("new", xr.Variable(("other",), value)),
                }
                name = p.pick(sorted(bad))
                key, val = bad[name]
                harness.note("refused set", name)
                before = lazy.to_memory()
                try:
                    with harness.rejects(ValueError, KeyError) as refusal:
                        lazy[key] = val
                except StopIteration as e:
                    harness.check(False, f"A lazy annotation table refuses {name} with a bare StopIteration", check="Dataset2D refused set: error type",
                                  expected="ValueError that names the missing coordinate", got=repr(e), priority=harness.LOW)
                    raise
                harness.check(not refusal.ok, f"A lazy annotation table accepts {name}", check="Dataset2D refused set", expected="ValueError or KeyError", got="accepted",
                              priority=harness.LOW)
                got, want, what = lazy.to_memory(), before, f"[...] = {name} (refused); .to_memory()"
            elif form == "array":
                lazy["new"] = value
            elif form == "nested tuple":
                lazy["new"] = ((lazy.index_dim,), value)
            elif form == "variable":
                import xarray as xr

                lazy["new"] = xr.Variable((lazy.index_dim,), value)
            elif form == "named":
                import xarray as xr

                lazy["new"] = xr.DataArray(value, dims=[lazy.index_dim], coords={lazy.index_dim: lazy.index}, name="new")
            elif form == "tuple":
                lazy["new"] = (lazy.index_dim, value)
            else:
                import xarray as xr

                lazy["new"] = xr.DataArray(value, dims=[lazy.index_dim], coords={lazy.index_dim: lazy.index})
            if form != "refused":
                want = obs.copy()
                want["new"] = value
                got, what = lazy.to_memory(), f"['new'] = ... ({form}); .to_memory()"
        elif op == "shape":
            # The column count without the index is a known difference (the arrays target reports it).
            ok = lazy.shape[0] == len(obs) and sorted(map(str, lazy.columns)) == sorted(map(str, cols))
            if with_index:
                ok = ok and list(lazy.index) == list(obs.index)
            harness.check(ok, "The lazy annotation table reports another length, columns or index than the pandas table",
                          check="Dataset2D length, columns and index", expected=(len(obs), cols), got=(tuple(lazy.shape), list(lazy.columns)),
                          priority="mid", why="Code that sizes arrays from the table allocates the wrong size.")
            return
        else:
            harness.check(lazy.equals(lazy) and lazy.equals(lazy.ds), "A lazy annotation table does not equal itself",
                          check="Dataset2D equals itself", expected=True, got=False, why="Equality checks on lazy tables cannot be trusted.")
            return
        harness.code(f"print(obs{what})")
        if sorted(map(str, got.columns)) == sorted(map(str, want.columns)):
            got = got[list(want.columns)]  # a Dataset2D documents that its columns have no order
        diffs = adgen.frame_differences(want, got, "obs", strict_dtypes=False)
    if not r.ok:
        return
    harness.check(not diffs, f"The lazy annotation table gives other values than pandas for {what.split('(')[0]}",
                  check=f"Dataset2D {op} equals pandas", expected="the pandas result", got="; ".join(diffs)[:1500],
                  why="Annotations read lazily differ from the same annotations read into memory.")


def mode_loader(p, adata):
    try:
        import torch  # noqa: F401
        from anndata.experimental.pytorch import AnnLoader
    except ImportError:
        return
    if adata.X is None or not adata.n_obs or not adata.n_vars or len(set(adata.obs_names)) != adata.n_obs:
        return
    count = p.int(1, 2)
    objects = [adata]
    if count == 2:
        other = adata.copy()
        other.obs_names = [f"{n}-2" for n in adata.obs_names]
        objects.append(other)
        harness.code("other = adata.copy()", "other.obs_names = [f'{n}-2' for n in adata.obs_names]")
    batch = harness.setting("batch_size", p.pick([1, 2, 3, 4, 100]), 1)
    shuffle = harness.setting("shuffle", p.bool(), False)
    kw = {}
    if p.bool():
        kw["drop_last"] = p.bool()
    if p.bool():
        kw["use_default_converter"] = p.bool()
    given = objects[0] if count == 1 and p.bool() else objects
    harness.code(f"loader = AnnLoader({'adata' if given is adata else ('[adata, other]' if count == 2 else '[adata]')}, batch_size={batch}, shuffle={shuffle}, {', '.join(f'{k}={v}' for k, v in kw.items())})",
                 "rows = [np.asarray(b.X).reshape(-1, adata.n_vars) for b in loader]", "print(np.vstack(rows))",
                 imports=["from anndata.experimental.pytorch import AnnLoader"])
    with harness.rejects(strict=True) as r:
        loader = AnnLoader(given, batch_size=batch, shuffle=shuffle, **kw)
        rows, names = [], []
        try:
            first = next(iter(loader), None)
        except TypeError as e:  # raised inside PyTorch, so it would be filed under the harness's name
            if "default_collate" not in str(e):
                raise
            harness.check(False, f"AnnLoader(batch_size={batch}) cannot be iterated: PyTorch gets a view object that it cannot put in a batch",
                          check="AnnLoader can be iterated", expected="batches of cells", got=f"TypeError: {e}"[:300], priority="mid",
                          why="The loader fails at its default batch size before it returns any data.")
        del first
        for b in loader:
            x = b.X
            x = x.to_dense() if hasattr(x, "to_dense") and getattr(x, "is_sparse", False) else x
            rows.append(np.asarray(adgen._dense(x) if not hasattr(x, "numpy") else x.numpy(), dtype="float64").reshape(-1, adata.n_vars))
            names += list(b.obs_names)
        size = len(loader)
    if not r.ok:
        return
    want = np.vstack([adgen._dense(a.X).astype("float64") for a in objects])
    want_names = [n for a in objects for n in a.obs_names]
    total = len(want_names)
    batch = min(batch, total)  # AnnLoader documents no larger batch than the data
    kept = total - total % batch if kw.get("drop_last") and batch > 1 else total
    got = np.vstack(rows) if rows else np.zeros((0, adata.n_vars))
    problems = []
    if len(names) != kept:
        problems.append(f"{len(names)} cells in all batches, expected {kept}")
    elif len(set(names)) != len(names):
        problems.append(f"a cell is loaded twice: {names!r}")
    else:
        pos = {n: i for i, n in enumerate(want_names)}
        if any(n not in pos for n in names):
            problems.append(f"unknown cell names {names!r}")
        elif not shuffle and names != want_names[:kept]:
            problems.append(f"cells out of order without shuffle: {names!r}")
        elif not adgen.same_array(want[[pos[n] for n in names]], got):
            problems.append(f"X rows {got.tolist()!r} are not the rows of cells {names!r}: {want[[pos[n] for n in names]].tolist()!r}")
    harness.check(not problems, "AnnLoader yields batches that are not the cells of the data", check="AnnLoader batches",
                  expected="every cell once, with its own row of X", got="; ".join(problems)[:1500],
                  why="A model is trained on rows paired with the wrong cells, or on a part of the data.")
    expected_len = kept // batch + (1 if kept % batch else 0) if batch > 1 else total
    harness.check(size == expected_len, "len(AnnLoader) is not the number of batches", check="AnnLoader length",
                  expected=expected_len, got=size, priority="mid", why="Progress bars and learning-rate schedules use this number.")

def _xp_index(p, n, names):
    """One index along an axis of length n as an array API array (or a plain form). Returns (index, source text, positions or None for a refusal)."""
    kind = p.pick(["int", "int", "bool", "small int", "unsigned", "column", "whole float", "fraction", "outside", "short bool", "all", "names"])
    pos = [p.int(-n, n - 1) for _ in range(p.int(0, min(n + 1, 5)))] if n else []
    norm = [i % n for i in pos]
    if kind == "all" or n == 0:
        return slice(None), ":", list(range(n)), "all"
    if kind == "names":
        return [names[i] for i in norm], repr([names[i] for i in norm]), norm, kind
    if kind == "bool":
        mask = [p.bool() for _ in range(n)]
        return xp.asarray(mask), f"xp.asarray({mask!r})", [i for i, m in enumerate(mask) if m], kind
    if kind == "short bool":
        mask = [True] * (n + 1)
        return xp.asarray(mask), f"xp.asarray({mask!r})", None, kind
    if kind == "outside":
        return xp.asarray([n + p.int(0, 3)]), f"xp.asarray([{n}+])", None, kind
    if kind == "fraction":
        return xp.asarray([0.5]), "xp.asarray([0.5])", None, kind
    if kind == "whole float":
        return xp.asarray([float(i) for i in norm], dtype=xp.float32), f"xp.asarray({[float(i) for i in norm]!r})", norm, kind
    if kind == "column" and n > 1:
        mask = [p.bool() for _ in range(n)]
        return xp.reshape(xp.asarray(mask), (n, 1)), f"xp.reshape(xp.asarray({mask!r}), ({n}, 1))", [i for i, m in enumerate(mask) if m], kind
    if kind == "unsigned":
        return xp.asarray(norm, dtype=xp.uint8), f"xp.asarray({norm!r}, dtype=xp.uint8)", norm, kind
    dtype = "int16" if kind == "small int" else "int32"
    return xp.asarray(pos, dtype=getattr(xp, dtype)), f"xp.asarray({pos!r}, dtype=xp.{dtype})", norm, kind


def _to_numpy(x):
    return np.asarray(x)


def mode_array_api(p, adata):
    """Indexes that are arrays of another array library (the Python array API standard), and a matrix of that library."""
    oi, os_, rows, okind = _xp_index(p, adata.n_obs, list(adata.obs_names))
    vi, vs, cols, vkind = _xp_index(p, adata.n_vars, list(adata.var_names))
    harness.feature("array API index", okind, vkind)
    own = p.pick([False, True]) and adata.X is not None
    if own:
        # X, one layer and one obsm array as arrays of the other library
        dense = adgen._dense(adata.X).astype(np.float32)
        adata = ad.AnnData(X=xp.asarray(dense), obs=adata.obs.copy(), var=adata.var.copy())
        adata.layers["twice"] = xp.asarray(dense * 2)
        adata.obsm["first"] = xp.asarray(dense[:, :1])
        harness.code("adata = ad.AnnData(X=xp.asarray(np.asarray(adata.X, dtype='float32')), obs=adata.obs, var=adata.var)", "adata.layers['twice'] = adata.X * 2",
                     "adata.obsm['first'] = adata.X[:, :1]")
    style = p.pick(["both", "rows", "copy", "chained", "chained slice"])
    if style == "chained slice" and rows is not None:
        part = slice(p.pick([None, 0, 1, -1, -2, 2]), p.pick([None, -1, 1, 2, 3]))
        expr, call, cols, rows = f"adata[{os_}][{part.start}:{part.stop}]", lambda: adata[oi][part], list(range(adata.n_vars)), rows[part]
    elif style == "rows":
        expr, call, cols = f"adata[{os_}]", lambda: adata[oi], list(range(adata.n_vars))
    elif style == "chained":
        expr, call = f"adata[{os_}][:, {vs}]", lambda: adata[oi][:, vi]
    else:
        expr, call = f"adata[{os_}, {vs}]", lambda: adata[oi, vi]
    harness.code(f"sub = {expr}{'.copy()' if style == 'copy' else ''}", "print(sub.obs_names.tolist(), sub.var_names.tolist(), sub.X)", imports=["import jax.numpy as xp"])
    refused = rows is None or cols is None
    # a view that a mask of the other library selects, then a slice of its rows: a known finding with its own check name
    known = " (a slice of a mask view)" if style in ("chained", "chained slice") and okind in ("bool", "column") else ""
    try:
        sub = call()
        if style == "copy":
            sub = sub.copy()
        X = None if sub.X is None else _to_numpy(sub.X) if own else adgen._dense(sub.X)
        twice = _to_numpy(sub.layers["twice"]) if own else None
        first = _to_numpy(sub.obsm["first"]) if own else None
    except (IndexError, KeyError, TypeError, ValueError) as e:
        harness.check(refused, f"{expr} with array API indexes ({okind}, {vkind}) is refused: {type(e).__name__}: {str(e)[:200]}",
                      check="array API index: valid indexes are accepted" + known, expected="the selected rows and columns", got=f"{type(e).__name__}: {str(e)[:300]}", why=WHY)
        return
    harness.check(not refused, f"{expr} accepts an array API index that selects no valid position ({okind}, {vkind})", check="array API index: invalid indexes are refused",
                  expected="IndexError", got=f"an object of shape {sub.shape}", why=WHY)
    if own:
        want = dense[np.ix_(rows, cols)]
        diffs = []
        if list(sub.obs_names) != [adata.obs_names[i] for i in rows] or list(sub.var_names) != [adata.var_names[j] for j in cols]:
            diffs.append(f"names {list(sub.obs_names)!r} x {list(sub.var_names)!r}")
        if X.shape != want.shape or not adgen.same_array(want, X):
            diffs.append(f"X {X.tolist()!r}, expected {want.tolist()!r}")
        if twice.shape != want.shape or not adgen.same_array(want * 2, twice):
            diffs.append(f"layer {twice.tolist()!r}, expected {(want * 2).tolist()!r}")
        if first.shape != dense[rows][:, :1].shape or not adgen.same_array(dense[rows][:, :1], first):
            diffs.append(f"obsm {first.tolist()!r}, expected {dense[rows][:, :1].tolist()!r}")
        harness.check(not diffs, f"{expr} on a matrix of another array library selects the wrong data", check="array API matrix: indexing equals NumPy indexing" + known, got="; ".join(diffs)[:1500], why=WHY)
        harness.check(type(sub.X) is type(adata.X), f"{expr} changes the matrix of another array library into {type(sub.X).__name__}", check="array API matrix: the subset keeps the library",
                      expected=type(adata.X).__name__, got=type(sub.X).__name__, why="A matrix on another device or library must stay there; a silent change to NumPy moves data off its device.")
        return
    diffs = subset_differences(expected_subset(adata, rows, cols), sub)
    harness.check(not diffs, f"{expr} with array API indexes ({okind}, {vkind}) selects the wrong data", check="array API index: indexing equals NumPy indexing" + known,
                  expected="the rows and columns at the index's positions", got="; ".join(diffs)[:1500], why=WHY)


def mode_forms(p, adata):
    """The places an ellipsis can take in an index, the raw copy made from an object, and array kinds that annotation slots take or refuse."""
    part = p.pick(["ellipsis", "ellipsis", "refused index", "raw", "raw", "array kinds"])
    harness.feature("forms", part)
    if part in ("ellipsis", "refused index"):
        rows = [p.int(0, adata.n_obs - 1) for _ in range(p.int(0, 3))] if adata.n_obs else []
        cols = [p.int(0, adata.n_vars - 1) for _ in range(p.int(0, 3))] if adata.n_vars else []
        every_row, every_col = list(range(adata.n_obs)), list(range(adata.n_vars))
        if part == "ellipsis":
            forms = [("adata[...]", lambda: adata[...], every_row, every_col), (f"adata[..., {cols}]", lambda: adata[..., cols], every_row, cols),
                     (f"adata[{rows}, ...]", lambda: adata[rows, ...], rows, every_col), (f"adata[{rows}, ..., {cols}]", lambda: adata[rows, ..., cols], rows, cols),
                     (f"adata[..., {rows}, {cols}]", lambda: adata[..., rows, cols], rows, cols), (f"adata[{rows}, {cols}, ...]", lambda: adata[rows, cols, ...], rows, cols),
                     (f"adata[({rows},)]", lambda: adata[(rows,)], rows, every_col), ("adata[(...,)]", lambda: adata[(...,)], every_row, every_col)]
            expr, call, want_rows, want_cols = forms[p.int(0, len(forms) - 1)]
            harness.code(f"sub = {expr}", "print(sub.obs_names.tolist(), sub.var_names.tolist(), sub.X)")
            want = expected_subset(adata, want_rows, want_cols)
            with harness.rejects(strict=True) as r:
                diffs = subset_differences(want, call())
            harness.check(r.ok, f"{expr} is refused though the ellipsis stands for the axes that are not given", check="forms: an ellipsis is accepted", expected="a subset",
                          got=str(r.error)[:300], why=WHY)
            harness.check(not diffs, f"{expr} selects other data than the same index without the ellipsis", check="forms: an ellipsis changes nothing", expected="the rows and columns at the positions",
                          got="; ".join(diffs)[:1500], why=WHY)
            return
        forms = [("adata[..., ...]", lambda: adata[..., ...], ""), (f"adata[{rows}, ..., ...]", lambda: adata[rows, ..., ...], ""), (f"adata[{rows}, {cols}, {rows}]", lambda: adata[rows, cols, rows], ""),
                 ("adata[()]", lambda: adata[()], ""), (f"adata[{rows}, {cols}, ..., {rows}]", lambda: adata[rows, cols, ..., rows], " (four entries)"),
                 (f"adata[..., {rows}, {cols}, {cols}]", lambda: adata[..., rows, cols, cols], " (four entries)")]
        expr, call, known = forms[p.int(0, len(forms) - 1)]
        harness.code(expr)
        try:
            got = f"an object of shape {call().shape}"
        except IndexError:
            got = "IndexError"
        except Exception as e:  # noqa: BLE001
            got = f"{type(e).__name__}: {str(e)[:200]}"
        harness.check(got == "IndexError", f"{expr} does not raise IndexError, the error of every other index with too many entries", check="forms: an index with too many entries is refused" + known,
                      expected="IndexError", got=got, why="An index with more entries than axes is a mistake of the caller. The error must say so.", priority=harness.LOW)
        return
    if part == "raw":
        how = p.pick(["Raw(adata)", "adata.raw = other", "columns", "wrong rows", "not an object", "removed"])
        harness.feature("raw form", how)
        why = "`.raw` keeps the unfiltered counts for later statistics. A raw copy that follows later changes, or holds other values, gives wrong statistics."
        if how == "Raw(adata)":
            harness.code("raw = ad.Raw(adata)", "print(raw.X, raw.var, list(raw.varm))")
            with harness.rejects(NotImplementedError, strict=True) as r:
                raw = ad.Raw(adata)
            if not r.ok:
                return
            diffs = []
            if (adata.X is None) != (raw.X is None) or (adata.X is not None and not adgen.same_array(adgen._dense(adata.X), adgen._dense(raw.X))):
                diffs.append("X differs")
            if list(raw.var_names) != list(adata.var_names) or raw.shape != adata.shape:
                diffs.append(f"var_names {list(raw.var_names)!r} or shape {raw.shape}")
            diffs += adgen.frame_differences(adata.var, raw.var, "var", strict_dtypes=False)
            if sorted(map(str, raw.varm.keys())) != sorted(map(str, adata.varm.keys())):
                diffs.append(f"varm keys {list(raw.varm.keys())!r}")
            harness.check(not diffs, "ad.Raw(adata) holds other data than the object", check="forms: raw from an object", expected="X, var and varm of the object", got="; ".join(diffs)[:800],
                          why=why)
            harness.check(raw.X is None or raw.X is not adata.X, "ad.Raw(adata) shares X with the object instead of a copy", check="forms: raw holds a copy", expected="a copy", got="the same array",
                          why=why)
        elif how in ("adata.raw = other", "columns"):
            cols = sorted({p.int(0, adata.n_vars - 1) for _ in range(p.int(1, 3))}) if adata.n_vars and how == "columns" else list(range(adata.n_vars))
            other = adata[:, cols].copy() if how == "columns" else adata.copy()
            target = adata.copy()
            harness.code(f"other = adata[:, {cols}].copy()", "target = adata.copy()", "target.raw = other", "print(target.raw.X, target.raw.var_names.tolist())")
            with harness.rejects(strict=True) as r:
                target.raw = other
            if not r.ok:
                return
            want = None if adata.X is None else adgen._dense(adata.X)[:, cols]
            got = None if target.raw.X is None else adgen._dense(target.raw.X)
            harness.check(list(target.raw.var_names) == [adata.var_names[j] for j in cols] and target.raw.shape == (adata.n_obs, len(cols))
                          and ((want is None and got is None) or (want is not None and got is not None and adgen.same_array(want, got.reshape(want.shape)))),
                          "adata.raw = other does not hold the matrix and the genes of the other object" + (" (an object without X gets the genes of the target)" if want is None else ""),
                          check="forms: raw from another object" + (" (without X)" if want is None else ""), expected=[adata.var_names[j] for j in cols],
                          got=list(target.raw.var_names), why=why, priority=harness.LOW if want is None else harness.MID)
            again = target.copy()
            harness.check(again.raw is not None and again.raw.shape == target.raw.shape and list(again.raw.var_names) == list(target.raw.var_names), "A copy of an object loses or changes its raw data",
                          check="forms: copy keeps raw", expected=target.raw.shape, got=None if again.raw is None else again.raw.shape, why=why)
        elif how == "wrong rows":
            if adata.n_obs < 2:
                return
            other, target = adata[: adata.n_obs - 1].copy(), adata.copy()
            harness.code("target = adata.copy()", "target.raw = adata[:-1].copy()")
            with harness.rejects(ValueError) as r:
                target.raw = other
            harness.check(not r.ok or other.X is None, "adata.raw accepts an object with another number of cells", check="forms: raw with other cells is refused", expected="ValueError",
                          got=None if target.raw is None else target.raw.shape, why=why)
        elif how == "not an object":
            value = p.pick(["text", 5, "matrix", "dict"])
            target = adata.copy()
            given = {"text": "raw", 5: 5, "matrix": np.zeros(adata.shape), "dict": {"X": np.zeros(adata.shape)}}[value]
            harness.code("target = adata.copy()", f"target.raw = ...  # {value}")
            with harness.rejects(ValueError) as r:
                target.raw = given
            harness.check(not r.ok and target.raw is None, "adata.raw accepts something that is not an AnnData object", check="forms: raw from another kind is refused", expected="ValueError",
                          got=type(target.raw).__name__, why=why)
        else:
            target = adata.copy()
            target.raw = adata.copy()
            by = p.pick(["None", "del"])
            harness.code("target = adata.copy()", "target.raw = adata.copy()", "target.raw = None" if by == "None" else "del target.raw", "print(target.raw)")
            with harness.rejects(strict=True) as r:
                if by == "None":
                    target.raw = None
                else:
                    del target.raw
            if not r.ok:
                return
            harness.check(target.raw is None and target.copy().raw is None, "The raw data stays after it was removed", check="forms: raw removed", expected=None, got=type(target.raw).__name__,
                          why=why)
        return
    # array kinds
    kind = p.pick(["matrix", "coo matrix", "coo array", "dia matrix", "lil matrix", "csr array", "csc matrix"])
    slot = p.pick(["layers", "obsp", "X"])
    harness.feature("array kind", kind, slot)
    shape = (adata.n_obs, adata.n_obs) if slot == "obsp" else adata.shape
    values = np.arange(shape[0] * shape[1], dtype=np.float64).reshape(shape) % 3
    made = {"matrix": np.matrix, "coo matrix": sp.coo_matrix, "coo array": sp.coo_array, "dia matrix": sp.dia_matrix, "lil matrix": sp.lil_matrix, "csr array": sp.csr_array,
            "csc matrix": sp.csc_matrix}[kind](values)
    target = adata.copy()
    harness.code("target = adata.copy()", f"value = ...  # a {kind} of shape {shape}", {"layers": "target.layers['new'] = value", "obsp": "target.obsp['new'] = value",
                                                                                        "X": "target = ad.AnnData(value, obs=adata.obs, var=adata.var)"}[slot])
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with harness.rejects(ValueError) as r:
            if slot == "layers":
                target.layers["new"] = made
                held = target.layers["new"]
            elif slot == "obsp":
                target.obsp["new"] = made
                held = target.obsp["new"]
            else:
                target = ad.AnnData(made, obs=adata.obs.copy(), var=adata.var.copy())
                held = target.X
    why = "anndata documents which array kinds its slots hold. A kind that is stored unchanged breaks later slicing and writing; a refused supported kind blocks the user."
    supported = kind in ("matrix", "csr array", "csc matrix")
    harness.check(r.ok == supported, f"A {kind} in {slot} is {'refused' if supported else 'accepted'}; only arrays, CSR and CSC are supported", check="forms: array kinds", expected=supported,
                  got=str(r.error)[:200] if not r.ok else type(held).__name__, why=why)
    if r.ok:
        harness.check(adgen.same_array(values, adgen._dense(held).reshape(values.shape)), f"A {kind} stored in {slot} holds other values", check="forms: stored array values",
                      expected=values.tolist(), got=adgen._dense(held).tolist(), why=why)
        if kind == "matrix" and slot != "X":
            harness.check(type(held) is np.ndarray and any("np.matrix" in str(w.message) for w in seen), "An np.matrix is stored as it is, or converted without the documented warning",
                          check="forms: np.matrix becomes an array", expected="ndarray and a warning", got=[type(held).__name__, len(seen)], why=why, priority=harness.LOW)


RUN = {"forms": mode_forms, "array_api": mode_array_api, "loader": mode_loader, "index": mode_index, "backed": mode_backed, "settings": mode_settings, "names": mode_names, "tables": mode_tables,
       "frame": mode_frame}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode)
    harness.note("mode", mode)
    adata, lines = adgen.build(p, max_obs=6, max_vars=5, allow_raw=mode in ("settings",))
    harness.code(*lines, imports=adgen.IMPORTS)
    harness.note("adata", repr(adata))
    RUN[mode](p, adata)


def seeds():
    """Per mode, inputs of several lengths: the last byte picks the mode."""
    out = []
    fills = [b"", b"\x01" * 40, b"\x02" * 90, bytes(range(1, 120)), bytes((i * 37 + 11) % 251 for i in range(200)),
             bytes((i * 101 + 7) % 256 for i in range(300)), bytes((i * 53 + 3) % 256 for i in range(160))]
    for m in range(len(MODES)):
        out += [fill + bytes([m]) for fill in fills]
    return out


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
