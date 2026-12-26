#!/usr/bin/env python3
"""Fuzz the less common ways anndata reads and writes files.

1. Partial writes: an object is written to h5ad or zarr, changed in memory in several places,
   and only some of the changes are written with ``write_h5ad(..., use=...)`` /
   ``write_zarr(..., use=...)`` (a column, a layer, an ``obsm`` array, an ``uns`` item, a whole
   mapping, a list of them). The file must then hold the old object with exactly those parts
   replaced. A partial write into a file of another object is refused.
   Partial writes also reach an object, a table and a dictionary that sit inside ``uns``.
2. Read options: ``read_h5ad(as_sparse=..., as_sparse_fmt=..., chunk_size=...)`` of dense
   matrices and ``write_h5ad(as_dense=...)`` of sparse ones keep every value.
3. Old files: files laid out by hand as anndata versions before 0.7 wrote them (annotations as
   structured arrays, categories in ``uns``, ``raw.X`` keys, sparse groups marked
   ``h5sparse_format``) and as 0.7.0 wrote them (``dataframe`` version 0.1.0 with a
   ``__categories`` group) read back with the values they were built from.
4. Other readers: ``read_hdf`` and ``read_excel`` give the matrix and the names of the file;
   ``read_text`` reads gzip and bzip2 files like plain ones.
5. ``read_dispatched`` / ``write_dispatched`` with a pass-through callback equal plain reading
   and writing and visit every element once.
6. Damaged files: a valid file with one part removed, retyped, renamed or cut short is either
   refused or gives an object whose parts all fit its shape and names; reading never hangs.
7. ``AnnData.unwriteable`` against the writers, for objects with content of many kinds (sets,
   dates, mixed columns, keys that are not text): what it calls impossible must fail to write,
   and what it allows should be written.
"""

import bz2
import gzip
import os
import shutil
import tempfile
import warnings

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing()
with harness.instrumented_imports("anndata"):
    import anndata as ad
    from anndata import io as adio
    from anndata.acc import A
    from anndata.experimental import read_dispatched, write_dispatched

import zarr  # noqa: E402

import adgen  # noqa: E402

warnings.filterwarnings("ignore")
TMP = tempfile.mkdtemp(prefix="anndata-files-")
WHY = "A file that does not read back as it was written silently changes a researcher's data."


def fresh(name: str) -> str:
    path = os.path.join(TMP, name)
    shutil.rmtree(path, ignore_errors=True) if os.path.isdir(path) else (os.path.exists(path) and os.remove(path))
    return path


def same(want, got, what: str, **kw):
    diffs = adgen.differences(want, got, strict_dtypes=kw.pop("strict_dtypes", False), **kw)
    harness.check(not diffs, f"{what} changes the data", check=what, expected="the values that were written",
                  got="; ".join(diffs)[:1500], why=WHY)


# ------------------------------------------------------------------ partial writes


def partial(p, adata):
    if any("/" in str(k) for k in adata.uns) or adata.raw is not None:
        return
    fmt = harness.setting("format", p.pick(["h5ad", "zarr"]), "h5ad")
    path = fresh(f"partial.{fmt}")
    write = (lambda **kw: adata.write_h5ad(path, **kw)) if fmt == "h5ad" else (lambda **kw: adata.write_zarr(path, **kw))
    read = ad.read_h5ad if fmt == "h5ad" else ad.read_zarr
    harness.code(f"adata.write_{fmt}('partial.{fmt}')")
    with harness.rejects(strict=True) as r:
        write()
    if not r.ok:
        return
    on_disk = read(path)  # what the file holds now
    n, m = adata.shape
    changes = {}  # name -> (accessor, source, function that copies the part from adata to another object)

    def change(name, acc, src, apply, line, copy):
        apply(adata)
        harness.code(line)
        for old in [k for k in changes if k == name or _covers(name, k) or _covers(k, name)]:
            del changes[old]  # the newer change replaces it, or makes its part disappear
        changes[name] = (acc, src, copy)

    for _ in range(p.int(1, 5)):
        kind = p.pick(["obs_col", "var_col", "layer", "obsm", "varm", "obsp", "uns_item", "X", "obs", "uns", "layers", "obsm_map", "frame_col"])
        if kind in ("obs_col", "var_col"):
            dim = kind[:3]
            size = n if dim == "obs" else m
            col = p.pick(list(getattr(adata, dim).columns) + ["new"])
            value = [p.int(-9, 9) for _ in range(size)]
            change(f"{dim}[{col}]", getattr(A, dim)[col], f"A.{dim}[{col!r}]",
                   lambda o, dim=dim, col=col, value=value: getattr(o, dim).__setitem__(col, list(value)), f"adata.{dim}[{col!r}] = {value!r}",
                   lambda o, dim=dim, col=col: getattr(o, dim).__setitem__(col, getattr(adata, dim)[col].values))
        elif kind in ("layer", "obsm", "varm", "obsp"):
            slot = "layers" if kind == "layer" else kind
            shape = {"layers": (n, m), "obsm": (n, 2), "varm": (m, 3), "obsp": (n, n)}[slot]
            key = p.pick([k for k in getattr(adata, slot).keys() if k is not None] + ["new"])
            value, s = adgen.matrix(p, shape, kinds=["dense", "csr", "csc"], dtypes=["float64", "int64", "float32"])
            change(f"{slot}[{key}]", getattr(A, slot)[key], f"A.{slot}[{key!r}]",
                   lambda o, slot=slot, key=key, value=value: getattr(o, slot).__setitem__(key, value.copy()), f"adata.{slot}[{key!r}] = {s}",
                   lambda o, slot=slot, key=key: getattr(o, slot).__setitem__(key, getattr(adata, slot)[key]))
        elif kind == "uns_item":
            key = p.pick(["k", "new", "a"])
            value = p.pick([p.int(-5, 5), "text", 2.5])
            change(f"uns[{key}]", A.uns[key], f"A.uns[{key!r}]", lambda o, key=key, value=value: o.uns.__setitem__(key, value),
                   f"adata.uns[{key!r}] = {value!r}", lambda o, key=key: o.uns.__setitem__(key, adata.uns[key]))
        elif kind == "X":
            value, s = adgen.matrix(p, (n, m), kinds=["dense", "csr", "csc"], dtypes=["float64", "int64", "float32"])
            change("X", A.X, "A.X", lambda o, value=value: setattr(o, "X", value.copy()), f"adata.X = {s}", lambda o: setattr(o, "X", adata.X))
        elif kind == "obs":
            df, s = adgen.frame(p, list(adata.obs_names))
            change("obs", A.obs, "A.obs", lambda o, df=df: setattr(o, "obs", df.copy()), f"adata.obs = {s}", lambda o: setattr(o, "obs", adata.obs.copy()))
        elif kind == "uns":
            value = p.int(0, 9)
            change("uns", A.uns, "A.uns", lambda o, value=value: setattr(o, "uns", {"only": value}), f"adata.uns = {{'only': {value}}}",
                   lambda o: setattr(o, "uns", adata.copy().uns))
        elif kind in ("layers", "obsm_map"):
            slot = "layers" if kind == "layers" else "obsm"
            value, s = adgen.matrix(p, (n, m) if slot == "layers" else (n, 1), kinds=["dense", "csr"], dtypes=["float64"])
            change(slot, getattr(A, slot), f"A.{slot}",
                   lambda o, slot=slot, value=value: [getattr(o, slot).__setitem__("extra", value.copy())], f"adata.{slot}['extra'] = {s}",
                   lambda o, slot=slot: setattr(o, slot, {k: v for k, v in getattr(adata, slot).items() if k is not None}))
        else:
            frames = [("obsm", k) for k, v in adata.obsm.items() if isinstance(v, pd.DataFrame)]
            if not frames:
                continue
            where, key = p.pick(frames)
            col = p.pick(list(getattr(adata, where)[key].columns) + ["new"])
            value = [p.int(-9, 9) for _ in range(len(getattr(adata, where)[key]))]
            change(f"{where}[{key}].{col}", getattr(A, where)[key].DF[col], f"A.{where}[{key!r}].DF[{col!r}]",
                   lambda o, where=where, key=key, col=col, value=value: getattr(o, where)[key].__setitem__(col, list(value)),
                   f"adata.{where}[{key!r}][{col!r}] = {value!r}",
                   lambda o, where=where, key=key, col=col: getattr(o, where)[key].__setitem__(col, getattr(adata, where)[key][col].values))
    names = list(changes)
    if not names:
        return
    used = [nm for nm in names if p.bool()] or names[:1]
    foreign = p.int(0, 6) == 0 and n > 0
    if foreign:  # the object no longer matches the file's cells
        new_names = [f"other{i}" for i in range(n)]
        adata.obs_names = new_names
        harness.code(f"adata.obs_names = {new_names!r}")
    use = [changes[nm][0] for nm in used]
    use_arg = use[0] if len(use) == 1 and p.bool() else use
    src = "[" + ", ".join(changes[nm][1] for nm in used) + "]" if isinstance(use_arg, list) else changes[used[0]][1]
    harness.note("changed in memory", names)
    harness.note("written with use=", src)
    harness.code(f"adata.write_{fmt}('partial.{fmt}', use={src})", f"back = ad.read_{fmt}('partial.{fmt}')")
    with harness.rejects(strict=True) as r:
        write(use=use_arg)
    back = read(path)
    if foreign:
        harness.check(not r.ok, "A partial write into the file of an object with other cell names is accepted", check="partial write refuses other names",
                      expected="an error", got="the file was changed",
                      why="Values would be stored for the wrong cells.")
    if not r.ok:
        same(on_disk, back, "A refused partial write")
        return
    want = on_disk
    for nm in used:  # in the order of use=, which decides the order of new columns
        changes[nm][2](want)
    same(want, back, "A partial write (use=...)")


def _covers(used: str, name: str) -> bool:
    """Writing part ``used`` also writes part ``name`` (a mapping covers its keys, a frame its columns)."""
    return used == name or name.startswith(used + "[") or name.startswith(used + ".")


# ------------------------------------------------------------------ read and write options


def options(p, adata):
    if adata.X is None:
        return
    path = fresh("options.h5ad")
    X = adgen._dense(adata.X)
    which = p.pick(["as_sparse", "as_dense"])
    harness.feature("options", which)
    if which == "as_sparse":
        dense = ad.AnnData(X=X.copy(), obs=adata.obs.copy(), var=adata.var.copy())
        with_raw = p.bool()
        if with_raw:
            dense.raw = dense.copy()
        with harness.rejects(strict=True) as r:
            dense.write_h5ad(path)
        if not r.ok:
            return
        names = [x for x in (("X",), ("raw/X",), ("X", "raw/X"), ("raw.X",))[p.int(0, 3)] if with_raw or x == "X"]
        fmt = harness.setting("as_sparse_fmt", p.pick([sp.csr_matrix, sp.csc_matrix]), sp.csr_matrix)
        chunk = harness.setting("chunk_size", p.pick([6000, 1, 2, 3]), 6000)
        harness.code("dense = ad.AnnData(X=np.asarray(adata.X.toarray() if sp.issparse(adata.X) else adata.X), obs=adata.obs, var=adata.var)",
                     *(["dense.raw = dense.copy()"] if with_raw else []), "dense.write_h5ad('options.h5ad')",
                     f"back = ad.read_h5ad('options.h5ad', as_sparse={names!r}, as_sparse_fmt=sp.{fmt.__name__}, chunk_size={chunk})")
        with harness.rejects(strict=True) as r:
            back = ad.read_h5ad(path, as_sparse=names, as_sparse_fmt=fmt, chunk_size=chunk)
        if not r.ok:
            return
        same(dense, back, "read_h5ad(as_sparse=...)")
        if "X" in names:
            harness.check(isinstance(back.X, fmt), "read_h5ad(as_sparse=['X']) does not return X in the requested sparse format",
                          check="as_sparse format", expected=fmt.__name__, got=type(back.X).__name__, priority=harness.LOW)
    else:
        sparse = adata.copy()
        try:
            sparse.X = p.pick([sp.csr_matrix, sp.csc_matrix])(X)
        except (ValueError, TypeError):  # SciPy has no sparse form of this dtype
            return
        if p.bool():
            sparse.raw = sparse.copy()
        choices = ["X", ("X",), ["X"]] + ([("X", "raw/X"), ("raw/X",), ("raw.X",)] if sparse.raw is not None else [])
        as_dense = p.pick(choices)
        harness.code(f"sparse.write_h5ad('options.h5ad', as_dense={as_dense!r})", "back = ad.read_h5ad('options.h5ad')")
        with harness.rejects(strict=True) as r:
            sparse.write_h5ad(path, as_dense=as_dense)
        if not r.ok:
            return
        back = ad.read_h5ad(path)
        same(sparse, back, "write_h5ad(as_dense=...)")
        if "X" in as_dense and X.size:
            harness.check(isinstance(back.X, np.ndarray), "write_h5ad(as_dense='X') stores X as a sparse matrix", check="as_dense format",
                          expected="ndarray", got=type(back.X).__name__, priority=harness.LOW)


# ------------------------------------------------------------------ files in old layouts


def _fixed(strings):
    return np.array([s.encode() for s in strings], dtype=f"S{max([len(s.encode()) for s in strings] + [1])}")


def legacy(p, adata):
    """Build a file as an old anndata wrote it, from simple values, and read it."""
    n, m = p.int(1, 5), p.int(1, 4)
    X = adgen.values(p, (n, m), p.pick(["float32", "float64", "int64"]))
    obs_names, var_names = [f"cell{i}" for i in range(n)], [f"g{j}" for j in range(m)]
    cats = ["a", "b", "c"][: p.int(1, 3)]
    codes = [p.int(0, len(cats) - 1) for _ in range(n)]
    nums = [p.int(-9, 9) for _ in range(n)]
    floats = [float(p.int(-9, 9)) / 2 for _ in range(m)]
    texts = [p.pick(["x", "y", "zz"]) for _ in range(n)]
    layout = harness.setting("layout", p.pick(["structured", "dataframe-0.1.0"]), "structured")
    sparse = p.bool()
    with_raw = p.bool()
    with_layer = p.bool()
    backed = p.int(0, 3) == 0
    path = fresh("old.h5ad")
    harness.note("old layout", {"layout": layout, "sparse X": sparse, "raw": with_raw, "layer": with_layer, "backed": backed})
    rawX = X * 2
    with h5py.File(path, "w") as f:
        if sparse:
            g = f.create_group("X")
            mtx = sp.csr_matrix(X)
            g.attrs["h5sparse_format"] = "csr"
            g.attrs["h5sparse_shape"] = (n, m)
            g["data"], g["indices"], g["indptr"] = mtx.data, mtx.indices, mtx.indptr
        else:
            f["X"] = X
        if layout == "structured":
            obs = np.zeros(n, dtype=[("index", _fixed(obs_names).dtype), ("count", "<i8"), ("grp", "<i4"), ("note", _fixed(texts).dtype)])
            obs["index"], obs["count"], obs["grp"], obs["note"] = _fixed(obs_names), nums, codes, _fixed(texts)
            f["obs"] = obs
            var = np.zeros(m, dtype=[("index", _fixed(var_names).dtype), ("weight", "<f8")])
            var["index"], var["weight"] = _fixed(var_names), floats
            f["var"] = var
            f.create_group("uns")["grp_categories"] = _fixed(cats)
        else:
            for dim, names in (("obs", obs_names), ("var", var_names)):
                g = f.create_group(dim)
                g.attrs["encoding-type"], g.attrs["encoding-version"], g.attrs["_index"] = "dataframe", "0.1.0", "_index"
                g["_index"] = np.array(names, dtype=h5py.string_dtype())
                cols = ["count", "grp", "note"] if dim == "obs" else ["weight"]
                g.attrs["column-order"] = np.array(cols, dtype=h5py.string_dtype())
                if dim == "obs":
                    g["count"] = np.array(nums)
                    g["grp"] = np.array(codes, dtype="i1")
                    g["note"] = np.array(texts, dtype=h5py.string_dtype())
                    c = g.create_group("__categories")
                    c["grp"] = np.array(cats, dtype=h5py.string_dtype())
                    c["grp"].attrs["ordered"] = False
                    g["grp"].attrs["categories"] = c["grp"].ref
                else:
                    g["weight"] = np.array(floats)
            f.create_group("uns")
        f["uns"]["k"] = 5
        f["uns"]["arr"] = np.arange(3.0)
        f["uns"]["txt"] = "hello"
        f["uns"].create_group("nest")["z"] = np.array([1, 2])
        f.create_group("obsm")["X_pca"] = X[:, :1].astype("float64")
        if with_layer:
            f.create_group("layers")["counts"] = X * 3
        if with_raw:
            f["raw.X"] = rawX
            if layout == "structured":
                f["raw.var"] = var
            else:
                f.copy(f["var"], "raw.var")
    harness.attach("how the old file was built", f"X = {X.tolist()!r}\nobs_names = {obs_names!r}\nvar_names = {var_names!r}\ncount = {nums!r}\n"
                   f"grp = {[cats[c] for c in codes]!r} (stored as codes {codes!r} with categories {cats!r})\nnote = {texts!r}\nweight = {floats!r}\n")
    harness.code(f"back = ad.read_h5ad('old.h5ad'{', backed=chr(114)' if backed else ''})  # a file in the {layout} layout, see the attached description",
                 imports=adgen.IMPORTS)
    back = ad.read_h5ad(path, backed="r") if backed else ad.read_h5ad(path)
    try:
        diffs = []
        if list(back.obs_names) != obs_names or list(back.var_names) != var_names:
            diffs.append(f"names {list(back.obs_names)!r} x {list(back.var_names)!r}")
        if not adgen.same_array(X, back.X):
            diffs.append(f"X {adgen._show(back.X)!r}, written {X.tolist()!r}")
        got = {c: back.obs[c].tolist() if c in back.obs else None for c in ("count", "grp", "note")}
        want = {"count": nums, "grp": [cats[c] for c in codes], "note": texts}
        diffs += [f"obs[{c!r}] {got[c]!r}, written {want[c]!r}" for c in want if got[c] != want[c]]
        if "weight" not in back.var or back.var["weight"].tolist() != floats:
            diffs.append(f"var['weight'] {back.var.get('weight')!r}")
        if "X_pca" not in back.obsm or not adgen.same_array(X[:, :1], back.obsm["X_pca"]):
            diffs.append("obsm['X_pca'] differs")
        if with_layer and ("counts" not in back.layers or not adgen.same_array(X * 3, back.layers["counts"])):
            diffs.append("layers['counts'] differs")
        if with_raw and (back.raw is None or not adgen.same_array(rawX, back.raw.X) or list(back.raw.var_names) != var_names):
            diffs.append(f"raw {None if back.raw is None else adgen._show(back.raw.X)!r}, written {rawX.tolist()!r}")
        if not with_raw and back.raw is not None:
            diffs.append("raw appeared")
        uns = dict(back.uns)
        if uns.get("k") != 5 or uns.get("txt") != "hello" or not np.array_equal(uns.get("arr"), np.arange(3.0)) or \
                not np.array_equal(dict(uns.get("nest", {})).get("z"), [1, 2]):
            diffs.append(f"uns {uns!r}")
        harness.check(not diffs, f"A file in the old {layout} layout does not read back with the values it was built from", check=f"old layout {layout}",
                      expected="the values stored in the file", got="; ".join(diffs)[:1500],
                      why="Published data sets were written by old anndata versions; they would load with other values.")
    finally:
        if backed:
            back.file.close()


# ------------------------------------------------------------------ other readers


def other_readers(p, adata):
    n, m = p.int(1, 5), p.int(1, 4)
    X = adgen.values(p, (n, m), p.pick(["float32", "float64", "int64"]))
    rows, cols = [f"r{i}" for i in range(n)], [f"c{j}" for j in range(m)]
    which = p.pick(["hdf", "excel", "text_gz", "text_bz2"])
    harness.feature("reader", which)
    harness.note("matrix", X.tolist())
    if which == "hdf":
        path = fresh("matrix.h5")
        key = p.pick(["data", "matrix", "X"])
        names = p.bool()
        with h5py.File(path, "w") as f:
            f[key] = X
            if names:
                f["row_names"], f["col_names"] = _fixed(rows), _fixed(cols)
            if p.bool():
                f["unrelated"] = np.arange(3)
        harness.code(f"# matrix.h5 holds {X.tolist()!r} under {key!r}" + (f", row_names {rows!r} and col_names {cols!r}" if names else ""),
                     f"back = ad.io.read_hdf('matrix.h5', {key!r})")
        back = adio.read_hdf(path, key)
        harness.check(adgen.same_array(X, back.X), "read_hdf does not return the stored matrix", check="read_hdf X", expected=X.tolist(), got=adgen._show(back.X), why=WHY)
        if names:
            got = [list(back.obs_names), list(back.var_names)]
            harness.check(got == [rows, cols], "read_hdf does not give the stored row and column names as text", check="read_hdf names",
                          expected=[rows, cols], got=got, priority=harness.LOW)
        with harness.rejects(ValueError) as r:
            adio.read_hdf(path, "")
        harness.check(not r.ok, "read_hdf with an empty key returns an object", check="read_hdf empty key", priority=harness.LOW)
    elif which == "excel":
        path = fresh("matrix.xlsx")
        sheet = p.pick(["Sheet1", "counts"])
        pd.DataFrame(X, index=rows, columns=cols).to_excel(path, sheet_name=sheet)
        dtype = harness.setting("dtype", p.pick(["float32", "float64"]), "float32")
        harness.code(f"pd.DataFrame({adgen._lit(X)}, index={rows!r}, columns={cols!r}).to_excel('matrix.xlsx', sheet_name={sheet!r})",
                     f"back = ad.io.read_excel('matrix.xlsx', {sheet!r}, dtype={dtype!r})")
        back = adio.read_excel(path, sheet, dtype=dtype)
        want = X.astype(dtype)
        harness.check(np.allclose(want, np.asarray(back.X), rtol=1e-6, equal_nan=True) and list(back.obs_names) == rows and list(back.var_names) == cols,
                      "read_excel does not return the sheet's numbers and names", check="read_excel",
                      expected=f"{want.tolist()} {rows} {cols}", got=f"{adgen._show(back.X)} {list(back.obs_names)} {list(back.var_names)}", why=WHY)
    else:
        ext, opener = (".gz", gzip.open) if which == "text_gz" else (".bz2", bz2.open)
        delim = p.pick([",", "\t", " "])
        header = p.bool()
        path = fresh("matrix.txt" + ext)
        lines = ([delim.join(["", *cols])] if header else []) + [delim.join([rows[i], *[repr(float(v)) for v in X[i]]]) for i in range(n)]
        with opener(path, "wt") as fh:
            fh.write("\n".join(lines) + "\n")
        harness.attach("matrix.txt", "\n".join(lines) + "\n")
        harness.code(f"back = ad.io.read_text('matrix.txt{ext}', delimiter={delim if delim != ' ' else None!r})  # the attached file, compressed")
        with harness.rejects(strict=True) as r:
            back = adio.read_text(path, delimiter=delim if delim != " " else None)
        if not r.ok:
            return
        harness.check(adgen.same_array(X.astype("float32"), back.X) and list(back.obs_names) == rows and (not header or list(back.var_names) == cols),
                      "read_text of a compressed file does not return the numbers and names of the text", check="read_text compressed",
                      expected=f"{X.tolist()} {rows} {cols if header else ''}", got=f"{adgen._show(back.X)} {list(back.obs_names)} {list(back.var_names)}", why=WHY)


# ------------------------------------------------------------------ dispatched IO


def dispatched(p, adata):
    if any("/" in str(k) for k in adata.uns) or (adata.raw is not None and 0 in adata.shape):
        return  # an empty raw is a known edge case of plain reading
    fmt = p.pick(["h5ad", "zarr"])
    path = fresh(f"dispatched.{fmt}")
    seen_w, seen_r = [], []

    def write_cb(func, store, key, elem, *, dataset_kwargs, iospec):
        seen_w.append(key)
        func(store, key, elem, dataset_kwargs=dataset_kwargs)

    def read_cb(func, elem_name, elem, *, iospec):
        seen_r.append(elem_name)
        return func(elem)

    harness.code(f"# write_dispatched to {fmt} and read_dispatched back, with callbacks that only pass on")
    with harness.rejects(strict=True) as r:
        if fmt == "h5ad":
            with h5py.File(path, "w") as f:
                write_dispatched(f, "/", adata, write_cb)
        else:
            write_dispatched(zarr.open_group(path, mode="w"), "/", adata, write_cb)
    if not r.ok:
        return
    plain = ad.read_h5ad(path) if fmt == "h5ad" else ad.read_zarr(path)
    same(adata, plain, f"write_dispatched to {fmt}", strict_dtypes=True)
    if fmt == "h5ad":
        with h5py.File(path, "r") as f:
            back = read_dispatched(f, read_cb)
    else:
        back = read_dispatched(zarr.open_group(path, mode="r"), read_cb)
    harness.check(isinstance(back, ad.AnnData), "read_dispatched of an AnnData file does not return an AnnData", check="read_dispatched type", got=type(back).__name__)
    same(adata, back, f"read_dispatched from {fmt}", strict_dtypes=True)
    harness.check(len(seen_r) == len(set(seen_r)), "read_dispatched calls the callback twice for one element", check="read_dispatched once",
                  got=sorted(x for x in seen_r if seen_r.count(x) > 1), priority=harness.LOW)
    for slot in ("layers", "obsm", "varm", "obsp", "varp"):
        for k in getattr(adata, slot).keys():
            if k is not None:
                harness.check(any(str(x).rstrip("/").endswith(f"{slot}/{k}") for x in seen_r), "read_dispatched skips an element",
                              check="read_dispatched visits all", got=f"{slot}/{k} was not passed to the callback", priority=harness.LOW)


# ------------------------------------------------------------------ damaged files


def _walk_h5(f):
    out = []
    f.visititems(lambda name, obj: out.append(name))
    return sorted(out)


def _replacing(name: str, value: str) -> list[str]:
    """The code that puts other values in the place of a dataset, with the same attributes."""
    return [f"attrs = dict(f[{name!r}].attrs)", f"del f[{name!r}]", f"f[{name!r}] = {value}", f"f[{name!r}].attrs.update(attrs)"]


def damaged(p, adata):
    if any("/" in str(k) for k in adata.uns):
        return
    fmt = p.pick(["h5ad", "zarr"])
    path = fresh(f"damaged.{fmt}")
    with harness.rejects(strict=True) as r:
        adata.write_h5ad(path) if fmt == "h5ad" else adata.write_zarr(path)
    if not r.ok:
        return
    done, lines = [], []  # what was damaged, and the code that does it
    f = h5py.File(path, "r+") if fmt == "h5ad" else zarr.open_group(path, mode="r+", use_consolidated=False)
    try:
        if fmt == "h5ad":
            names = _walk_h5(f)
        else:
            names = sorted(k for k, _ in f.members(max_depth=None))
        for _ in range(p.int(1, 2)):
            if not names:
                break
            name = p.pick(names + [""])
            if name and name not in f:
                continue
            node = f[name] if name else f
            how = p.pick(["delete", "type", "version", "drop_attr", "shape", "rename", "replace", "codes"])
            attrs = node.attrs
            where = f"f[{name or '/'!r}].attrs"
            if how == "delete" and name:
                del f[name]
                lines.append(f"del f[{name!r}]")
                names = [x for x in names if x != name and not x.startswith(name + "/")]
            elif how == "type" and "encoding-type" in attrs:
                attrs["encoding-type"] = p.pick(["array", "csr_matrix", "csc_matrix", "dataframe", "dict", "categorical", "string", "string-array",
                                                 "nullable-integer", "numeric-scalar", "anndata", "raw", "awkward-array", "nonsense"])
                lines.append(f"{where}['encoding-type'] = {str(attrs['encoding-type'])!r}")
            elif how == "version" and "encoding-version" in attrs:
                attrs["encoding-version"] = p.pick(["0.1.0", "0.2.0", "0.3.0", "9.9.9", ""])
                lines.append(f"{where}['encoding-version'] = {str(attrs['encoding-version'])!r}")
            elif how == "drop_attr" and len(list(attrs)):
                key = p.pick(sorted(attrs))
                del attrs[key]
                how = f"drop_attr {key}"
                lines.append(f"del {where}[{key!r}]")
            elif how == "shape" and "shape" in attrs:
                attrs["shape"] = [int(x) + p.pick([-1, 1, 7]) for x in attrs["shape"]]
                lines.append(f"{where}['shape'] = {[int(x) for x in attrs['shape']]}")
            elif how == "rename" and name and fmt == "h5ad":
                new = name + "_moved"
                f.move(name, new)
                lines.append(f"f.move({name!r}, {new!r})")
                names = [x for x in names if x != name and not x.startswith(name + "/")]
            elif how == "replace" and name and fmt == "h5ad" and isinstance(node, h5py.Dataset):
                a = dict(attrs)
                del f[name]
                f[name] = np.ones(p.int(0, 4), dtype=p.pick(["int64", "float32", "bool"]))
                for k, v in a.items():
                    f[name].attrs[k] = v
                lines += _replacing(name, f"np.ones({len(f[name])}, dtype={str(f[name].dtype)!r})")
            elif how == "codes" and name.endswith("codes") and fmt == "h5ad":
                a = dict(attrs)
                vals = node[()]
                del f[name]
                f[name] = (vals.astype("int64") + p.pick([1, 50, -5])).astype(vals.dtype)
                for k, v in a.items():
                    f[name].attrs[k] = v
                lines += _replacing(name, f"np.array({f[name][()].tolist()}, dtype={str(vals.dtype)!r})")
            else:
                continue
            done.append(f"{how}: {name or '/'}")
    finally:
        if fmt == "h5ad":
            f.close()
    if not done:
        return
    harness.note("damage", done)
    reader = p.pick(["plain", "plain", "backed", "lazy"])
    opened = "h5py.File('damaged.h5ad', 'r+')" if fmt == "h5ad" else "zarr.open_group('damaged.zarr', mode='r+', use_consolidated=False)"
    source = ("h5py.File('damaged.h5ad')" if fmt == "h5ad" else "'damaged.zarr'") if reader == "lazy" else f"'damaged.{fmt}'"
    harness.code(f"adata.write_{fmt}('damaged.{fmt}')", f"f = {opened}", *lines, *(["f.close()"] if fmt == "h5ad" else []),
                 f"back = ad.experimental.read_lazy({source}).to_memory()" if reader == "lazy" else
                 f"back = ad.read_{fmt}({source}{", backed='r'" if reader == 'backed' and fmt == 'h5ad' else ''})", imports=["import h5py"])
    harness.feature("damaged", fmt, reader)
    handle = None
    with harness.rejects() as r:
        if reader == "backed" and fmt == "h5ad":
            back = ad.read_h5ad(path, backed="r")
        elif reader == "lazy":
            handle = h5py.File(path, "r") if fmt == "h5ad" else None
            back = ad.experimental.read_lazy(handle if fmt == "h5ad" else path).to_memory()
        else:
            back = ad.read_h5ad(path) if fmt == "h5ad" else ad.read_zarr(path)
    try:
        if not r.ok:
            return
        bad = []
        with harness.rejects():  # a backed or lazy object can meet the damage only now
            bad = adgen.misaligned(back) if isinstance(back.obs, pd.DataFrame) else []
            repr(back)
        harness.check(not bad or any(d.startswith(("delete", "rename", "replace")) for d in done), "A damaged file is read into an object whose parts do not fit its shape and names", check="damaged file gives aligned object",
                      expected="an error, or an object whose parts all match", got=", ".join(bad),
                      why="A truncated download would load without error and then give wrong results.", priority=harness.MID)
    finally:
        if r.ok and getattr(back, "isbacked", False):
            back.file.close()
        if handle is not None:
            handle.close()


def nested(p, adata):
    """Partial writes into an object, a table and a dictionary that sit inside ``uns``."""
    del adata  # this mode builds its own small object
    n, k = p.int(1, 4), p.int(1, 3)
    state = {"outer": [p.int(-9, 9) for _ in range(n)], "inner": [p.int(-9, 9) for _ in range(k)], "table": [p.int(-9, 9) for _ in range(2)], "deep": p.int(-9, 9),
             "layer": None, "x": float(p.int(0, 5))}

    def build(st):
        inner = ad.AnnData(np.full((k, 2), st["x"]), obs=pd.DataFrame({"h": st["inner"]}, index=[f"i{j}" for j in range(k)]))
        if st["layer"] is not None:
            inner.layers["new"] = np.full((k, 2), float(st["layer"]))
        outer = ad.AnnData(np.ones((n, 2)), obs=pd.DataFrame({"g": st["outer"]}, index=[f"c{j}" for j in range(n)]))
        outer.uns["inner"] = inner
        outer.uns["table"] = pd.DataFrame({"t": st["table"]})
        outer.uns["deep"] = {"level": {"k": st["deep"]}}
        return outer

    def facts(obj):
        inner = obj.uns["inner"]
        return dict(outer=[int(v) for v in obj.obs["g"]], inner=[int(v) for v in inner.obs["h"]], table=[int(v) for v in obj.uns["table"]["t"]], deep=int(obj.uns["deep"]["level"]["k"]),
                    layer=None if "new" not in inner.layers else float(np.asarray(inner.layers["new"])[0, 0]), x=float(np.asarray(inner.X)[0, 0]))

    fmt = harness.setting("format", p.pick(["h5ad", "zarr"]), "h5ad")
    path = fresh(f"nested.{fmt}")
    read = ad.read_h5ad if fmt == "h5ad" else ad.read_zarr
    harness.code("# outer.uns holds 'inner' (an AnnData), 'table' (a DataFrame) and 'deep' (a dictionary in a dictionary)", f"outer.write_{fmt}('nested.{fmt}')")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        getattr(build(state), f"write_{fmt}")(path)
        on_disk = dict(state)
        for _ in range(p.int(1, 4)):
            new = dict(state)
            new.update(outer=[p.int(-9, 9) for _ in range(n)], inner=[p.int(-9, 9) for _ in range(k)], table=[p.int(-9, 9) for _ in range(2)], deep=p.int(-9, 9), layer=p.int(1, 9),
                       x=float(p.int(6, 9)))
            obj = build(new)
            part = p.pick(["inner column", "inner layer", "inner X", "whole inner", "deep item", "table column", "whole table", "outer column", "missing object", "not an object",
                           "missing dictionary", "bare", "matrix column", "other names"])
            harness.feature("nested write", part)
            use = {"inner column": A.uns["inner"].AD.obs["h"], "inner layer": A.uns["inner"].AD.layers["new"], "inner X": A.uns["inner"].AD.X, "whole inner": A.uns["inner"].AD,
                   "deep item": A.uns["deep"]["level"]["k"], "table column": A.uns["table"].DF["t"], "whole table": A.uns["table"].DF, "outer column": A.obs["g"],
                   "missing object": A.uns["nothing"].AD.obs["h"], "not an object": A.uns["deep"].AD.obs["h"], "missing dictionary": A.uns["nothing"]["k"], "bare": A, "matrix column": A.X[:, "0"],
                   "other names": A.uns["inner"].AD.obs["h"]}[part]
            if part == "other names":
                obj.uns["inner"].obs_names = [f"z{j}" for j in range(k)]
            harness.note("write", part)
            harness.code(f"outer.write_{fmt}('nested.{fmt}', use={use!r})  # {part}")
            with harness.rejects(ValueError, TypeError, KeyError) as r:
                getattr(obj, f"write_{fmt}")(path, use=use)
            refused = part in ("missing object", "not an object", "missing dictionary", "bare", "matrix column", "other names")
            harness.check(r.ok != refused, "A partial write into a nested part is refused although it is valid, or accepted although it cannot be stored",
                          check=f"nested partial write: {part}", expected="refused" if refused else "written", got="written" if r.ok else repr(r.error)[:200], why=WHY)
            if r.ok and not refused:
                moved = {"inner column": ["inner"], "inner layer": ["layer"], "inner X": ["x"], "whole inner": ["inner", "layer", "x"], "deep item": ["deep"], "table column": ["table"],
                         "whole table": ["table"], "outer column": ["outer"]}[part]
                for key in moved:
                    on_disk[key] = new[key]
            back = facts(read(path))
            harness.check(back == on_disk, "A partial write into a nested part changes other parts of the file, or does not store its own part", check="nested partial write keeps the rest",
                          expected=on_disk, got=back, why=WHY)
            if back != on_disk:
                return


# ------------------------------------------------------------------ can it be written?

EXTRAS = {  # name -> (source text, function that puts the content into the object)
    "a set in uns": ("adata.uns['k'] = {1, 2}", lambda a: a.uns.__setitem__("k", {1, 2})),
    "a tuple in uns": ("adata.uns['k'] = (1, 2)", lambda a: a.uns.__setitem__("k", (1, 2))),
    "a list in uns": ("adata.uns['k'] = [1, 'b']", lambda a: a.uns.__setitem__("k", [1, "b"])),
    "a list of dictionaries in uns": ("adata.uns['k'] = [{'a': 1}]", lambda a: a.uns.__setitem__("k", [{"a": 1}])),
    "bytes in uns": ("adata.uns['k'] = b'x'", lambda a: a.uns.__setitem__("k", b"x")),
    "a complex number in uns": ("adata.uns['k'] = 1j", lambda a: a.uns.__setitem__("k", 1j)),
    "a complex array in uns": ("adata.uns['k'] = np.array([1j])", lambda a: a.uns.__setitem__("k", np.array([1j]))),
    "a date array in uns": ("adata.uns['k'] = np.array(['2020-01-01'], dtype='datetime64[D]')", lambda a: a.uns.__setitem__("k", np.array(["2020-01-01"], dtype="datetime64[D]"))),
    "a mixed object array in uns": ("adata.uns['k'] = np.array([1, 'a'], dtype=object)", lambda a: a.uns.__setitem__("k", np.array([1, "a"], dtype=object))),
    "a string array in uns": ("adata.uns['k'] = np.array(['b', 'a'], dtype=object)", lambda a: a.uns.__setitem__("k", np.array(["b", "a"], dtype=object))),
    "a Series in uns": ("adata.uns['k'] = pd.Series([1, 2])", lambda a: a.uns.__setitem__("k", pd.Series([1, 2]))),
    "a table in uns": ("adata.uns['k'] = pd.DataFrame({'a': [1]})", lambda a: a.uns.__setitem__("k", pd.DataFrame({"a": [1]}))),
    "a COO matrix in uns": ("adata.uns['k'] = sp.coo_matrix(np.eye(2))", lambda a: a.uns.__setitem__("k", sp.coo_matrix(np.eye(2)))),
    "a CSR matrix in uns": ("adata.uns['k'] = sp.csr_matrix(np.eye(2))", lambda a: a.uns.__setitem__("k", sp.csr_matrix(np.eye(2)))),
    "a record array in uns": ("adata.uns['k'] = np.zeros(2, dtype=[('a', 'i4'), ('b', 'f4')])", lambda a: a.uns.__setitem__("k", np.zeros(2, dtype=[("a", "i4"), ("b", "f4")]))),
    "a masked array in uns": ("adata.uns['k'] = np.ma.masked_array([1, 2], [0, 1])", lambda a: a.uns.__setitem__("k", np.ma.masked_array([1, 2], [0, 1]))),
    "a nested set in uns": ("adata.uns['k'] = {'x': {'y': {3}}}", lambda a: a.uns.__setitem__("k", {"x": {"y": {3}}})),
    "an object inside uns": ("adata.uns['k'] = ad.AnnData(np.ones((2, 2)))", lambda a: a.uns.__setitem__("k", ad.AnnData(np.ones((2, 2))))),
    "a number as uns key": ("adata.uns[5] = 1", lambda a: a.uns.__setitem__(5, 1)),
    "a slash in an uns key": ("adata.uns['a/b'] = 1", lambda a: a.uns.__setitem__("a/b", 1)),
    "a mixed column": ("adata.obs['c'] = [1, 'a', 2.0][:adata.n_obs] + [1] * (adata.n_obs - 3)", lambda a: a.obs.__setitem__("c", ([1, "a", 2.0] + [1] * a.n_obs)[: a.n_obs])),
    "a date column": ("adata.obs['c'] = pd.to_datetime(['2020-01-01'] * adata.n_obs)", lambda a: a.obs.__setitem__("c", pd.to_datetime(["2020-01-01"] * a.n_obs))),
    "a column of time spans": ("adata.obs['c'] = pd.to_timedelta(range(adata.n_obs), unit='s')", lambda a: a.obs.__setitem__("c", pd.to_timedelta(range(a.n_obs), unit="s"))),
    "a column of whole numbers with gaps": ("adata.obs['c'] = pd.array([None] * adata.n_obs, dtype='Int64')", lambda a: a.obs.__setitem__("c", pd.array([None] * a.n_obs, dtype="Int64"))),
    "a column of real numbers with gaps": ("adata.obs['c'] = pd.array([None] * adata.n_obs, dtype='Float64')", lambda a: a.obs.__setitem__("c", pd.array([None] * a.n_obs, dtype="Float64"))),
    "a column of lists": ("adata.obs['c'] = [[1]] * adata.n_obs", lambda a: a.obs.__setitem__("c", [[1]] * a.n_obs)),
    "a categorical column of tuples": ("adata.obs['c'] = pd.Categorical([(1, 2)] * adata.n_obs)", lambda a: a.obs.__setitem__("c", pd.Categorical([(1, 2)] * a.n_obs))),
    "a categorical column of dates": ("adata.obs['c'] = pd.Categorical(pd.to_datetime(['2020-01-01'] * adata.n_obs))", lambda a: a.obs.__setitem__("c", pd.Categorical(pd.to_datetime(["2020-01-01"] * a.n_obs)))),
    "a number as column name": ("adata.obs[5] = 1", lambda a: a.obs.__setitem__(5, 1)),
    "a mixed table in obsm": ("adata.obsm['k'] = pd.DataFrame({'a': [object()] * adata.n_obs}, index=adata.obs_names)",
                              lambda a: a.obsm.__setitem__("k", pd.DataFrame({"a": [object()] * a.n_obs}, index=a.obs_names))),
    "an object layer": ("adata.layers['k'] = np.full(adata.shape, 'a', dtype=object)", lambda a: a.layers.__setitem__("k", np.full(a.shape, "a", dtype=object))),
}


def writeable(p, adata):
    """``unwriteable`` against the writers: what it calls impossible must fail, and what it allows should be written."""
    names = [p.pick(sorted(EXTRAS)) for _ in range(p.int(0, 2))]
    store = p.pick(["h5", "zarr", None])
    compat = harness.setting("compat", p.pick(["0.13", "0.14"]), "0.13")
    harness.feature("extras", len(names), store)
    for name in names:
        harness.feature("extra", name)
        EXTRAS[name][1](adata)
    harness.note("added", names)
    harness.code(*[EXTRAS[name][0] for name in names], f"print(adata.unwriteable(store_type={store!r}, compat={compat!r}))",
                 f"adata.write_h5ad('x.h5ad', compat={compat!r})", f"adata.write_zarr('x.zarr', compat={compat!r})")
    with harness.rejects(strict=True) as r:
        answer = adata.unwriteable(store_type=store, compat=compat)
        again = adata.unwriteable(store_type=store, compat=compat)
    if not r.ok:
        return
    harness.check(isinstance(answer, bool) and answer == again, "unwriteable gives another answer the second time, or no plain True or False", check="unwriteable: stable answer",
                  expected=answer, got=again, why=WHY)
    errors = {}
    for kind, write in (("h5", lambda: adata.write_h5ad(fresh("can.h5ad"), compat=compat)), ("zarr", lambda: adata.write_zarr(fresh("can.zarr"), compat=compat))):
        if store not in (None, kind):
            continue
        try:
            write()
        except Exception as e:  # noqa: BLE001 - every failure of a writer counts as "cannot be written"
            errors[kind] = f"{type(e).__name__}: {str(e)[:200]}"
    why = "A pipeline asks this before a long computation ends, so that it does not lose the result on a failed write."
    if answer:
        harness.check(bool(errors), "unwriteable says that an object cannot be written, but the writers write it", check="unwriteable: no false alarm",
                      expected="a failed write", got="written without error", why=why)
    else:
        harness.check(not errors, "unwriteable says that an object can be written, but a writer refuses it", check="unwriteable: no missed failure",
                      expected="a written file", got=errors, why=why, priority=harness.LOW)


MODES = [partial, partial, options, legacy, other_readers, dispatched, damaged, damaged, nested, writeable]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode.__name__)
    if mode in (legacy, other_readers, nested):
        return mode(p, None)
    adata, lines = adgen.build(p, max_obs=5, max_vars=5, allow_raw=mode in (damaged, dispatched))
    harness.code(*lines, imports=adgen.IMPORTS + ["from anndata.acc import A"])
    harness.note("object", repr(adata))
    mode(p, adata)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: adgen.seeds(len(MODES)), time_limit=20)
