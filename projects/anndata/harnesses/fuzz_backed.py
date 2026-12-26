#!/usr/bin/env python3
"""Fuzz anndata's on-disk access: sparse datasets and backed AnnData objects, against SciPy.

1. ``anndata.io.sparse_dataset`` over a CSR or CSC matrix stored in HDF5 or zarr: indexing with
   slices (any step), integers, sorted, unsorted or repeated position arrays and boolean masks,
   on either axis or both, equals SciPy indexing of the same matrix; ``to_memory()`` equals the
   matrix; ``append`` of a second matrix equals ``scipy.sparse.vstack`` / ``hstack``.
2. Backed AnnData (``read_h5ad(backed="r")``): views read the same values as in memory;
   ``chunked_X`` yields every row once, in order; ``chunk_X`` returns the selected rows;
   ``obs_vector`` reads the right column; writing a backed object to a new file keeps the data.
"""

import os
import shutil
import tempfile
import warnings

import h5py
import numpy as np
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing()
with harness.instrumented_imports("anndata"):
    import anndata as ad
    from anndata import io as adio

import zarr  # noqa: E402

import adgen  # noqa: E402

warnings.filterwarnings("ignore")
TMP = tempfile.mkdtemp(prefix="anndata-backed-")


def axis_index(p, n):
    kind = p.pick(["slice", "int", "sorted", "unsorted", "repeated", "mask", "all", "all", "step_slice"])
    harness.feature("index", kind)
    pos = np.arange(n)
    if n == 0 or kind == "all":
        return slice(None), ":", pos
    if kind == "slice":
        a, b = sorted((p.int(0, n), p.int(0, n)))
        a, b = (a, b) if a < b else (0, n)  # an empty selection is not worth a finding
        return slice(a, b), f"{a}:{b}", pos[a:b]
    if kind == "step_slice":
        a, b, s = p.int(-n, n), p.int(-n, n), p.pick([2, 3, -1, -2])
        if not len(pos[a:b:s]):
            a, b = None, None
        return slice(a, b, s), f"slice({a}, {b}, {s})", pos[a:b:s]
    if kind == "int":
        i = p.int(0, n - 1)
        return i, str(i), pos[[i]]
    if kind == "empty":
        return np.array([], dtype=np.int64), "np.array([], dtype=np.int64)", pos[[]]
    if kind == "mask":
        m = np.array([p.bool() for _ in range(n)])
        m[0] |= not m.any()
        return m, f"np.array({m.tolist()!r})", pos[m]
    k = p.int(1, n + 2)
    idx = [p.int(0, n - 1) for _ in range(k)]
    if kind == "sorted":
        idx = sorted(set(idx))
    elif kind == "unsorted":
        idx = list(dict.fromkeys(idx))
    arr = np.array(idx, dtype=np.int64)
    return arr, f"np.array({idx!r})", pos[arr]


def open_store(p, path):
    kind = harness.setting("store", p.pick(["h5", "zarr"]), "h5")
    if kind == "h5":
        return kind, h5py.File(path + ".h5", "w")
    return kind, zarr.open_group(path + ".zarr", mode="w")


def sparse_ds(p):
    n, m = max(p.int(0, 12), 2), max(p.int(0, 10), 2)
    fmt = harness.setting("format", p.pick(["csr", "csc"]), "csr")
    dtype = p.pick(["float32", "float64", "int64", "int32", "bool"])
    dense = adgen.values(p, (n, m), dtype)
    mat = (sp.csr_matrix if fmt == "csr" else sp.csc_matrix)(dense)
    harness.code(f"mat = sp.{fmt}_matrix({adgen._lit(dense)})", imports=adgen.IMPORTS + ["import h5py", "from anndata.io import sparse_dataset, write_elem"])
    harness.note("matrix", f"{fmt} {n}x{m} {dtype}, {mat.nnz} stored values")
    path = os.path.join(TMP, "ds")
    shutil.rmtree(path + ".zarr", ignore_errors=True)
    kind, f = open_store(p, path)
    try:
        cache = p.bool()
        adio.write_elem(f, "m", mat)
        ds = adio.sparse_dataset(f["m"], should_cache_indptr=cache)
        harness.code(f"f = h5py.File('ds.h5', 'w')" if kind == "h5" else "f = zarr.open_group('ds.zarr', mode='w')",
                     "write_elem(f, 'm', mat)", f"ds = sparse_dataset(f['m'], should_cache_indptr={cache})")
        harness.check(ds.shape == mat.shape and ds.format == fmt, "sparse_dataset reports the wrong shape or format", check="sparse_dataset shape",
                      expected=(mat.shape, fmt), got=(ds.shape, ds.format))
        action = p.pick(["index", "index", "to_memory", "append"])
        harness.feature("action", action)
        if action == "to_memory":
            got = ds.to_memory()
            harness.check(adgen.same_array(mat, got) and sp.issparse(got), "sparse_dataset.to_memory differs from the stored matrix",
                          check="to_memory", expected=dense.tolist(), got=adgen._dense(got).tolist())
            return
        if action == "append":
            k = p.int(0, 6)
            shape2 = (k, m) if fmt == "csr" else (n, k)
            d2 = adgen.values(p, shape2, dtype)
            m2 = (sp.csr_matrix if fmt == "csr" else sp.csc_matrix)(d2)
            source = p.pick(["memory", "memory", "dataset", "dataset", "other format", "dense"])
            harness.feature("append", source, kind)
            if source in ("other format", "dense"):
                other = d2 if source == "dense" else (sp.csc_matrix if fmt == "csr" else sp.csr_matrix)(d2)
                harness.code(f"m2 = {'np.array' if source == 'dense' else 'sp.' + ('csc' if fmt == 'csr' else 'csr') + '_matrix'}({adgen._lit(d2)})", "ds.append(m2)")
                with harness.rejects(ValueError, NotImplementedError) as refusal:
                    ds.append(other)
                harness.check(not refusal.ok, "sparse_dataset.append accepts a dense array or a matrix of the other format", check="append refusal",
                              expected="ValueError or NotImplementedError", got="appended")
                harness.check(adgen.same_array(mat, ds.to_memory()), "A refused sparse_dataset.append changes the stored matrix", check="append refusal leaves the data",
                              expected=dense.tolist(), got=adgen._dense(ds.to_memory()).tolist(), why="Data appended to a file on disk is silently corrupted.")
                return
            if source == "dataset":  # the new rows come from another matrix on disk
                adio.write_elem(f, "m2", m2)
                m2 = adio.sparse_dataset(f["m2"])
                harness.code(f"write_elem(f, 'm2', sp.{fmt}_matrix({adgen._lit(d2)}))", "ds.append(sparse_dataset(f['m2']))")
            else:
                harness.code(f"m2 = sp.{fmt}_matrix({adgen._lit(d2)})", "ds.append(m2)")
            with harness.rejects(strict=True) as r:
                ds.append(m2)
            if r.ok:
                want = (np.vstack if fmt == "csr" else np.hstack)([dense, d2])
                got = ds.to_memory()
                harness.check(adgen.same_array(want, got), "sparse_dataset.append does not add the new rows (CSR) or columns (CSC) after the old",
                              check="append", expected=want.tolist(), got=adgen._dense(got).tolist(),
                              why="Data appended to a file on disk is silently corrupted.")
            return
        ri, rsrc, rpos = axis_index(p, n)
        ci, csrc, cpos = axis_index(p, m)
        how = p.pick(["both", "rows", "cols"])
        if how == "rows":
            key, src, want = ri, f"ds[{rsrc}]", dense[rpos]
        elif how == "cols":
            key, src, want = (slice(None), ci), f"ds[:, {csrc}]", dense[:, cpos]
        else:
            key, src, want = (ri, ci), f"ds[{rsrc}, {csrc}]", dense[np.ix_(rpos, cpos)]
        harness.note("index", src)
        harness.code(f"got = {src}")
        with harness.rejects(strict=True) as r:
            got = ds[key]
        if r.ok:
            g = adgen._dense(got)
            if g.ndim < 2:  # SciPy gives a number for two integers too
                g = g.reshape(want.shape) if g.size == want.size else g
            # A slice that runs backwards to the first row or column loses it. A view of a backed object fails on the same line of
            # anndata, so both report one check.
            backwards = any(isinstance(i, slice) and (i.step or 1) < 0 for i in (key if isinstance(key, tuple) else (key,)))
            harness.check(adgen.same_array(want, g), f"Indexing a {fmt.upper()} sparse_dataset differs from indexing the matrix in memory",
                          check="backed view" if backwards else "sparse_dataset indexing", expected=want.tolist(), got=g.tolist(),
                          why="Backed and lazily loaded data sets read wrong values for the selected cells or genes.")
    finally:
        if kind == "h5":
            f.close()


def backed(p):
    adata, lines = adgen.build(p, max_obs=12, max_vars=8, allow_raw=False)
    if adata.X is None:
        return
    harness.code(*lines, imports=adgen.IMPORTS)
    harness.note("object", repr(adata))
    path = os.path.join(TMP, "b.h5ad")
    with harness.rejects(strict=True) as r:
        adata.write_h5ad(path)
    if not r.ok:
        return
    harness.code("adata.write_h5ad('b.h5ad')", "b = ad.read_h5ad('b.h5ad', backed='r')")
    b = ad.read_h5ad(path, backed="r")
    X = adgen._dense(adata.X)
    try:
        action = p.pick(["view", "chunked", "chunk_X", "obs_vector", "write_copy", "to_df"])
        harness.feature("action", action)
        harness.note("action", action)
        n = adata.n_obs
        if action == "view":
            ri, rsrc, rpos = axis_index(p, n)
            ci, csrc, cpos = axis_index(p, adata.n_vars)
            harness.code(f"v = b[{rsrc}, {csrc}]", "print(v.X)")
            with harness.rejects(strict=True) as r:
                v = b[ri, ci]
                got = adgen._dense(v.X)
            if r.ok:
                want = X[np.ix_(rpos, cpos)]
                harness.check(adgen.same_array(want, got.reshape(want.shape) if got.size == want.size else got),
                              "A view of a backed AnnData reads different values from the same view in memory",
                              check="backed view", expected=want.tolist(), got=got.tolist())
        elif action == "chunked":
            size = p.int(1, max(n, 1) + 2)
            harness.code(f"chunks = list(b.chunked_X({size}))")
            parts = list(b.chunked_X(size))
            starts = [s for _, s, _ in parts]
            rows = [adgen._dense(c) for c, _, _ in parts]
            got = np.vstack(rows) if rows else np.zeros((0, adata.n_vars))
            harness.check(starts == list(range(0, n, size)) and adgen.same_array(X, got), "chunked_X does not yield every row once, in order",
                          check="chunked_X", expected=X.tolist(), got=got.tolist())
        elif action == "chunk_X":
            if not n:
                return
            sel = p.pick([p.int(1, n), [p.int(0, n - 1) for _ in range(p.int(1, n))]])
            harness.code(f"c = b.chunk_X(select={sel!r}, replace=True)")
            if isinstance(sel, list):
                got = adgen._dense(b.chunk_X(select=sel))
                want = X[sorted(sel)] if got.shape[0] == len(sel) else X[sel]
                harness.check(adgen.same_array(X[sel], got) or adgen.same_array(want, got), "chunk_X(select=[...]) returns rows that were not selected",
                              check="chunk_X list", expected=X[sel].tolist(), got=got.tolist())
            else:
                got = adgen._dense(b.chunk_X(select=sel, replace=p.bool()))
                harness.check(got.shape == (sel, adata.n_vars), "chunk_X(select=k) does not return k rows", check="chunk_X count",
                              expected=(sel, adata.n_vars), got=got.shape)
                harness.check(all(any(adgen.same_array(row, X[i]) for i in range(n)) for row in got), "chunk_X returns a row that is not in X",
                              check="chunk_X rows")
        elif action == "obs_vector":
            if not adata.n_vars or not adata.var_names.is_unique:
                return
            j = p.int(0, adata.n_vars - 1)
            name = adata.var_names[j]
            if name in adata.obs.columns:
                return
            harness.code(f"vec = b.obs_vector({name!r})")
            vec = b.obs_vector(name)
            harness.check(adgen.same_array(X[:, j], vec), "obs_vector of a backed AnnData is not the gene's column", check="backed obs_vector",
                          expected=X[:, j].tolist(), got=np.asarray(vec).tolist())
        elif action == "to_df":
            harness.code("df = b.to_df()")
            with harness.rejects(strict=True) as r:
                df = b.to_df()
            if r.ok:
                harness.check(adgen.same_array(X, df.to_numpy()), "to_df of a backed AnnData differs from X", check="backed to_df")
        else:
            out = os.path.join(TMP, "copy.h5ad")
            harness.code("b.write_h5ad('copy.h5ad')", "back = ad.read_h5ad('copy.h5ad')")
            with harness.rejects(strict=True) as r:
                b.write_h5ad(out)
            if r.ok:
                diffs = adgen.differences(adata, ad.read_h5ad(out), strict_dtypes=False)
                harness.check(not diffs, "Writing a backed AnnData to a new file changes the data", check="backed write", got="; ".join(diffs)[:1500])
    finally:
        b.file.close()


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick([sparse_ds, backed])
    harness.feature("mode", mode.__name__)
    mode(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: adgen.seeds(2))
