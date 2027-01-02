#!/usr/bin/env python3
"""Fuzz the AnnData object itself: how it is built, changed and inspected.

Each input builds a random AnnData and applies one operation, with the expected outcome computed
by NumPy and pandas from a copy taken before the operation:

1. Constructors: from a DataFrame, from a dict, from another AnnData, from a shape or from
   annotations alone, with ``raw``, ``obsm``, ``varm``, ``obsp``, ``varp``, ``layers`` and
   ``uns`` given: the object holds what was passed in.
2. Assignments: ``X`` (matrix, ``None``, wrong shape), ``obs`` / ``var`` frames, ``obs_names``
   / ``var_names``, ``uns``, ``raw``, whole ``obsm`` / ``layers`` mappings and single keys, and
   their deletion: only the assigned part changes, wrong shapes are refused, and every part
   stays aligned with the cell and gene names.
3. Views: assigning to any part of a view (``X``, a layer, ``obs``, ``obsm``, ``uns``, a single
   element) turns it into a copy and never changes the object it came from; arithmetic on a
   view's X equals NumPy's.
4. ``raw``: indexing, ``to_adata``, ``obs_vector`` and ``var_vector`` of ``adata.raw``, also
   after the object was subset, hold the stored values.
5. Categories: ``strings_to_categoricals`` and ``rename_categories`` keep every value;
   a subset keeps only the colors in ``uns`` of the categories it still has.
6. ``unwriteable()`` agrees with whether ``write_h5ad`` / ``write_zarr`` accept the object.
7. ``chunk_X`` and ``chunked_X`` return the selected rows; the ``*_keys`` methods, ``in``,
   ``len`` and ``__sizeof__`` agree with the contents.
8. One of 23 operations (copies, views, ``raw``, vectors, chunks, the transpose) on an object with
   NumPy arrays and on its twin with JAX arrays: the operation runs on both and gives the same values.
9. About fifty calls that anndata documents as refused (constructors, assignments, indexes, concat,
   reading and writing, accessors): each one raises the documented error type and message.
10. Changes through accessors, through the tables of a view, of all layers and of X by one value reach the
   right part and no other; ``concat`` of a dictionary equals ``concat`` with ``keys``.
11. Awkward arrays of every layout keep their rows in subsets, copies, ``concat`` and files.
12. Long runs of rows of a sparse matrix in a file, and ``as_dense``, give the stored values.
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
    from anndata.acc import A

import adgen  # noqa: E402

warnings.filterwarnings("ignore")
TMP = tempfile.mkdtemp(prefix="anndata-object-")
WHY = "Analysis code changes AnnData objects in place all the time; a wrong result here silently corrupts the data set."


def unchanged(before, after, what: str, **kw):
    diffs = adgen.differences(before, after, strict_dtypes=kw.pop("strict_dtypes", False), **kw)
    harness.check(not diffs, f"{what} changes data it should not touch", check=f"{what} keeps the rest",
                  expected="everything else unchanged", got="; ".join(diffs)[:1500], why=WHY)


def aligned(adata, what: str):
    """Every part of the object has the object's shape and names."""
    bad = adgen.misaligned(adata)
    harness.check(not bad, f"{what} leaves parts of the object that do not match its shape and names", check=f"{what} keeps alignment",
                  expected=f"every part aligned with {adata.n_obs} cells and {adata.n_vars} genes", got=", ".join(bad), why=WHY)


def constructors(p, adata):
    kind = p.pick(["frame", "dict", "copy", "shape", "annotations", "slots", "bad"])
    harness.feature("ctor", kind)
    n, m = adata.shape
    if kind == "frame":
        vals = adgen.values(p, (n, m), p.pick(["float64", "int64", "float32"]))
        named = p.bool()
        idx = list(adata.obs_names) if named else None
        cols = list(adata.var_names) if named else None
        df = pd.DataFrame(vals, index=idx, columns=cols)
        give_obs = p.bool()
        harness.code(f"df = pd.DataFrame({adgen._lit(vals)}, index={idx!r}, columns={cols!r})",
                     f"out = ad.AnnData(df{', obs=adata.obs' if give_obs else ''})")
        with harness.rejects(strict=True) as r:
            out = ad.AnnData(df, obs=adata.obs.copy()) if give_obs else ad.AnnData(df)
        if not r.ok:
            return
        harness.check(adgen.same_array(vals, out.X), "AnnData(DataFrame) does not hold the DataFrame's values", check="ctor frame X", why=WHY)
        want_obs = list(adata.obs_names) if named or give_obs else [str(i) for i in range(n)]
        want_var = list(adata.var_names) if named else [str(i) for i in range(m)]
        harness.check(list(out.obs_names) == want_obs and list(out.var_names) == want_var, "AnnData(DataFrame) has the wrong names",
                      check="ctor frame names", expected=f"{want_obs} x {want_var}", got=f"{list(out.obs_names)} x {list(out.var_names)}", why=WHY)
    elif kind == "dict":
        parts = {"X": adata.X, "obs": adata.obs.copy(), "var": adata.var.copy(), "uns": dict(adata.uns)}
        for slot in ("layers", "obsm", "varm", "obsp", "varp"):
            if p.bool():
                parts[slot] = {k: v for k, v in getattr(adata, slot).items() if k is not None}
        harness.code(f"parts = dict(X=adata.X, obs=adata.obs, var=adata.var, uns=dict(adata.uns), "
                     + ", ".join(f"{s}=dict(adata.{s})" for s in parts if s not in ("X", "obs", "var", "uns")) + ")",
                     "out = ad.AnnData(**parts)")
        with harness.rejects(strict=True) as r:
            out = ad.AnnData(**parts)
        if not r.ok:
            return
        want = adata.copy()
        for slot in ("layers", "obsm", "varm", "obsp", "varp"):
            if slot not in parts:
                for k in [k for k in getattr(want, slot).keys() if k is not None]:
                    del getattr(want, slot)[k]
        unchanged(want, out, "AnnData(X=..., obs=..., ...)", check_raw=False)
    elif kind == "copy":
        harness.code("out = ad.AnnData(adata)")
        out = ad.AnnData(adata)
        unchanged(adata, out, "AnnData(adata)")
        harness.check(not out.is_view, "AnnData(adata) is a view", check="ctor copy is actual")
    elif kind == "shape":
        harness.code(f"out = ad.AnnData(shape={(n, m)!r})")
        out = ad.AnnData(shape=(n, m))
        harness.check(out.shape == (n, m) and out.X is None and len(out.obs_names) == n and len(out.var_names) == m,
                      "AnnData(shape=...) does not have that shape", check="ctor shape", expected=(n, m), got=out.shape)
    elif kind == "annotations":
        which = p.pick(["obs", "var", "both"])
        kw = {k: getattr(adata, k).copy() for k in (("obs", "var") if which == "both" else (which,))}
        harness.code(f"out = ad.AnnData({', '.join(f'{k}=adata.{k}' for k in kw)})")
        out = ad.AnnData(**kw)
        want = (n if "obs" in kw else 0, m if "var" in kw else 0)
        harness.check(out.shape == want, "AnnData built from annotations alone has the wrong shape", check="ctor annotations",
                      expected=want, got=out.shape, why=WHY)
        for k in kw:
            diffs = adgen.frame_differences(getattr(adata, k), getattr(out, k), k, strict_dtypes=False)
            harness.check(not diffs, "AnnData built from annotations changes them", check="ctor annotations values", got="; ".join(diffs)[:1000])
    elif kind == "slots":
        rawX, rs = adgen.matrix(p, (n, m), kinds=["dense", "csr"])
        harness.code(f"out = ad.AnnData(X=adata.X, obs=adata.obs, var=adata.var, raw=dict(X={rs}, var=adata.var))")
        if adata.X is None:
            return
        with harness.rejects(strict=True) as r:
            out = ad.AnnData(X=adata.X, obs=adata.obs.copy(), var=adata.var.copy(), raw=dict(X=rawX, var=adata.var.copy()))
        if r.ok:
            harness.check(out.raw is not None and adgen.same_array(rawX, out.raw.X) and list(out.raw.var_names) == list(adata.var_names),
                          "AnnData(raw=dict(...)) does not hold the raw matrix", check="ctor raw", why=WHY)
    else:
        wrong = p.pick(["X_shape", "obsm_shape", "layer_shape", "obs_len", "shape_and_X"])
        harness.note("wrong argument", wrong)
        with harness.rejects() as r:
            if wrong == "X_shape":
                ad.AnnData(X=np.zeros((n + 1, m)), obs=adata.obs.copy(), var=adata.var.copy())
            elif wrong == "obsm_shape":
                ad.AnnData(X=np.zeros((n, m)), obsm={"a": np.zeros((n + 1, 2))})
            elif wrong == "layer_shape":
                ad.AnnData(X=np.zeros((n, m)), layers={"a": np.zeros((n, m + 1))})
            elif wrong == "obs_len":
                ad.AnnData(X=np.zeros((n + 2, m)), obs=adata.obs.copy())
            else:
                ad.AnnData(X=np.zeros((n, m)), shape=(n, m))
        harness.check(not r.ok, f"AnnData accepts parts whose shapes do not fit ({wrong})", check=f"ctor refuses {wrong}",
                      expected="an error", got="an object", why=WHY)


def assignments(p, adata):
    """One assignment or deletion on the object or on a view of it."""
    n, m = adata.shape
    on_view = p.int(0, 2) == 0 and n > 0 and m > 0
    parent_before = adata.copy()
    if on_view:
        keep = sorted({p.int(0, n - 1) for _ in range(p.int(1, n))})
        target = adata[keep]
        harness.code(f"target = adata[{keep!r}]")
    else:
        target = adata
        harness.code("target = adata")
    before = target.copy()
    tn, tm = target.shape
    op = p.pick(["X", "X_none", "X_wrong", "del_X", "obs", "del_obs", "var", "names", "names_wrong", "uns", "del_uns", "uns_wrong",
                 "raw", "del_raw", "mapping", "del_mapping", "key", "key_wrong", "del_key", "element", "frame_column", "uns_key"])
    harness.feature("assign", op, "view" if on_view else "object")
    harness.note("operation", f"{op} on {'a view' if on_view else 'the object'}")
    want = before.copy()
    refused = False
    with harness.rejects(strict=not op.endswith("_wrong")) as r:
        if op == "X":
            new, s = adgen.matrix(p, (tn, tm), kinds=["dense", "csr", "csc"])
            harness.code(f"target.X = {s}")
            target.X = new
            want.X = new
        elif op == "X_none":
            harness.code("target.X = None")
            target.X = None
            want.X = None
        elif op == "X_wrong":
            if not tm:
                return  # an empty matrix of any height can be reshaped to the object's shape
            harness.code(f"target.X = np.zeros({(tn + 1, tm)!r})")
            refused = True
            target.X = np.zeros((tn + 1, tm))
        elif op == "del_X":
            harness.code("del target.X")
            del target.X
            want.X = None
        elif op in ("obs", "var"):
            size = tn if op == "obs" else tm
            names = list(getattr(target, f"{op}_names"))
            keep_index = p.bool()
            df, s = adgen.frame(p, names if keep_index else [f"new{i}" for i in range(size)])
            harness.code(f"target.{op} = {s}")
            setattr(target, op, df)
            setattr(want, op, df.copy())
        elif op == "del_obs":
            harness.code("del target.obs")
            del target.obs
            want.obs = pd.DataFrame(index=before.obs_names)
        elif op == "names":
            dim = p.pick(["obs", "var"])
            size = tn if dim == "obs" else tm
            new = [f"n{i}" for i in range(size)] if p.bool() else pd.Index([f"n{i}" for i in range(size)], name=p.pick([None, "cells"]))
            harness.code(f"target.{dim}_names = {list(new)!r}")
            setattr(target, f"{dim}_names", new)
            setattr(want, f"{dim}_names", list(new))
        elif op == "names_wrong":
            dim = p.pick(["obs", "var"])
            size = tn if dim == "obs" else tm
            harness.code(f"target.{dim}_names = {[f'n{i}' for i in range(size + 1)]!r}")
            refused = True
            setattr(target, f"{dim}_names", [f"n{i}" for i in range(size + 1)])
        elif op == "uns":
            v, s = adgen.uns_value(p, depth=2)
            harness.code(f"target.uns = {{'k': {s}}}")
            target.uns = {"k": v}
            want.uns = {"k": v}
        elif op == "del_uns":
            harness.code("del target.uns")
            del target.uns
            want.uns = {}
        elif op == "uns_wrong":
            harness.code("target.uns = [1, 2]")
            refused = True
            target.uns = [1, 2]
        elif op == "raw":
            if target.X is None:
                return
            harness.code("target.raw = target.copy()")
            target.raw = target.copy()
            harness.check(target.raw is not None and adgen.same_array(before.X, target.raw.X), "adata.raw = adata does not store X as raw.X",
                          check="set raw", why=WHY)
            want.raw = before.copy()
        elif op == "del_raw":
            how = p.pick(["del", "none"])
            harness.code("del target.raw" if how == "del" else "target.raw = None")
            if how == "del":
                del target.raw
            else:
                target.raw = None
            harness.check(target.raw is None, "Removing raw leaves raw set", check="del raw")
            if want.raw is not None:
                del want.raw
        elif op in ("mapping", "del_mapping"):
            slot = p.pick(["layers", "obsm", "varm", "obsp", "varp"])
            shape = {"layers": (tn, tm), "obsm": (tn, 2), "varm": (tm, 2), "obsp": (tn, tn), "varp": (tm, tm)}[slot]
            if op == "mapping":
                new, s = adgen.matrix(p, shape, kinds=["dense", "csr"])
                harness.code(f"target.{slot} = {{'only': {s}}}")
                setattr(target, slot, {"only": new})
                setattr(want, slot, {"only": new})
            else:
                harness.code(f"del target.{slot}")
                delattr(target, slot)
                setattr(want, slot, {})
        elif op in ("key", "key_wrong"):
            slot = p.pick(["layers", "obsm", "varm", "obsp", "varp"])
            shape = {"layers": (tn, tm), "obsm": (tn, 2), "varm": (tm, 2), "obsp": (tn, tn), "varp": (tm, tm)}[slot]
            key = p.pick(["counts", "new", "a"])
            if op == "key_wrong":
                shape = (shape[0] + 1, shape[1])
                refused = True
            new, s = adgen.matrix(p, shape, kinds=["dense", "csr"])
            harness.code(f"target.{slot}[{key!r}] = {s}")
            getattr(target, slot)[key] = new
            getattr(want, slot)[key] = new
        elif op == "del_key":
            choices = [(slot, k) for slot in ("layers", "obsm", "varm", "obsp", "varp", "uns") for k in getattr(target, slot).keys() if k is not None]
            if not choices:
                return
            slot, key = p.pick(choices)
            how = p.pick(["del", "pop"])
            harness.code(f"del target.{slot}[{key!r}]" if how == "del" else f"target.{slot}.pop({key!r})")
            if how == "del":
                del getattr(target, slot)[key]
            else:
                getattr(target, slot).pop(key)
            del getattr(want, slot)[key]
        elif op == "element":
            choices = [("X", None)] if target.X is not None else []
            choices += [(slot, k) for slot in ("layers", "obsm", "obsp") for k, v in getattr(target, slot).items()
                        if k is not None and not isinstance(v, pd.DataFrame)]
            choices = [(s, k) for s, k in choices if all((before.X if s == "X" else getattr(before, s)[k]).shape)]
            if not choices:
                return
            slot, key = p.pick(choices)
            old = before.X if slot == "X" else getattr(before, slot)[key]
            value = p.int(0, 9)
            dense = adgen._dense(old).copy()
            dense[0, 0] = value
            harness.code(f"target.{'X' if slot == 'X' else f'{slot}[{key!r}]'}[0, 0] = {value}")
            if slot == "X":
                target.X[0, 0] = value
                want.X = dense
            else:
                getattr(target, slot)[key][0, 0] = value
                getattr(want, slot)[key] = dense
        elif op == "frame_column":
            dim = p.pick(["obs", "var"])
            size = tn if dim == "obs" else tm
            col = p.pick(list(getattr(target, dim).columns) + ["new"])
            value = [p.int(-3, 3) for _ in range(size)]
            harness.code(f"target.{dim}[{col!r}] = {value!r}")
            getattr(target, dim)[col] = value
            getattr(want, dim)[col] = value
        else:
            value = p.int(-5, 5)
            harness.code(f"target.uns['k'] = {value}")
            target.uns["k"] = value
            want.uns["k"] = value
    if refused:
        harness.check(not r.ok, f"An assignment with the wrong shape or type is accepted ({op})", check=f"{op} is refused",
                      expected="an error", got="no error", why=WHY)
    if not r.ok:
        unchanged(before, target, f"A refused assignment ({op})")
        if on_view:
            unchanged(parent_before, adata, f"A refused assignment to a view ({op})")
        return
    unchanged(want, target, f"The assignment {op}")
    aligned(target, f"The assignment {op}")
    if on_view:
        harness.check(not target.is_view, f"A view stays a view after an assignment ({op})", check="assignment makes a copy",
                      expected="an independent object", got="a view")
        unchanged(parent_before, adata, f"An assignment to a view ({op})", strict_dtypes=True)


def raw_access(p, adata):
    n, m = adata.shape
    if adata.X is None or not n or not m:
        return
    rawX, rs = adgen.matrix(p, (n, m), kinds=["dense", "csr", "csc"], dtypes=["float32", "float64", "int64"])
    harness.code(f"adata.raw = ad.AnnData(X={rs}, obs=pd.DataFrame(index=adata.obs_names), var=adata.var.copy())")
    adata.raw = ad.AnnData(X=rawX, obs=pd.DataFrame(index=adata.obs_names), var=adata.var.copy())
    full = adgen._dense(rawX)
    raw_names = list(adata.var_names)
    rows = np.arange(n)
    obj = adata
    if p.bool():
        keep_vars = [j for j in range(m) if p.bool()] or [0]
        keep_obs = sorted({p.int(0, n - 1) for _ in range(p.int(1, n))})
        as_copy = p.bool()
        harness.code(f"obj = adata[{keep_obs!r}, {keep_vars!r}]" + (".copy()" if as_copy else ""))
        obj = adata[keep_obs, keep_vars]
        if as_copy:
            obj = obj.copy()
        rows = np.array(keep_obs)
    else:
        harness.code("obj = adata")
    raw = obj.raw
    exp = full[rows]
    str(raw)
    harness.check(raw.shape == exp.shape and list(raw.var_names) == raw_names and list(raw.obs_names) == list(obj.obs_names),
                  "raw has the wrong shape or names after the object was subset", check="raw shape", expected=f"{exp.shape}", got=f"{raw.shape}", why=WHY)
    harness.check(adgen.same_array(exp, raw.X), "raw.X does not hold the stored values for the object's cells", check="raw X",
                  expected=exp.tolist(), got=adgen._show(raw.X), why="Differential expression usually reads raw.X; it would use other cells' counts.")
    action = p.pick(["index", "to_adata", "vectors", "names"])
    harness.feature("raw", action)
    if action == "index":
        o = sorted({p.int(0, len(rows) - 1) for _ in range(p.int(1, len(rows)))}) if p.bool() else slice(None)
        v = [raw_names[j] for j in dict.fromkeys(p.int(0, m - 1) for _ in range(p.int(1, m)))] if p.bool() else slice(None, None, p.pick([1, 2]))
        harness.code(f"sub = obj.raw[{o!r}, {v!r}]")
        with harness.rejects(strict=True) as r:
            sub = raw[o, v]
        if r.ok:
            cols = [raw_names.index(g) for g in v] if isinstance(v, list) else np.arange(m)[v]
            want = exp[o][:, cols]
            harness.check(adgen.same_array(want, sub.X) and list(sub.var_names) == [raw_names[j] for j in cols],
                          "raw[cells, genes] does not hold the rows and columns NumPy picks", check="raw index",
                          expected=want.tolist(), got=adgen._show(sub.X), why=WHY)
    elif action == "to_adata":
        harness.code("back = obj.raw.to_adata()")
        back = raw.to_adata()
        harness.check(adgen.same_array(exp, back.X) and list(back.var_names) == raw_names and list(back.obs_names) == list(obj.obs_names),
                      "raw.to_adata() does not hold raw.X with its names", check="raw to_adata", why=WHY)
        diffs = adgen.frame_differences(obj.obs, back.obs, "obs", strict_dtypes=False)
        harness.check(not diffs, "raw.to_adata() changes obs", check="raw to_adata obs", got="; ".join(diffs)[:1000])
    elif action == "vectors":
        j = p.int(0, m - 1)
        harness.code(f"vec = obj.raw.obs_vector({raw_names[j]!r})")
        vec = raw.obs_vector(raw_names[j])
        harness.check(adgen.same_array(exp[:, j], vec), "raw.obs_vector of a gene is not its column of raw.X", check="raw obs_vector",
                      expected=exp[:, j].tolist(), got=np.asarray(vec).tolist(), why=WHY)
        i = p.int(0, len(rows) - 1)
        name = obj.obs_names[i]
        if name not in raw.var.columns:
            harness.code(f"vec = obj.raw.var_vector({name!r})")
            vec = raw.var_vector(name)
            harness.check(adgen.same_array(exp[i, :], vec), "raw.var_vector of a cell is not its row of raw.X", check="raw var_vector",
                          expected=exp[i, :].tolist(), got=np.asarray(vec).tolist(), why=WHY)
    else:
        new = [f"n{i}" for i in range(obj.n_obs)]
        harness.code(f"obj.obs_names = {new!r}")
        obj.obs_names = new
        harness.check(list(obj.raw.obs_names) == new and adgen.same_array(exp, obj.raw.X), "Renaming the cells changes raw or leaves raw's names behind",
                      check="raw follows names", expected=new, got=list(obj.raw.obs_names))


def categories(p, adata):
    n = adata.n_obs
    action = p.pick(["strings", "rename", "colors"])
    harness.feature("categories", action)
    if action == "strings":
        vals = [p.pick(["x", "y", "z", "10", "2"]) for _ in range(n)]
        adata.obs["label"] = np.array(vals, dtype=object)
        on_view = p.int(0, 4) == 0 and n > 0
        obj = adata[: max(n - 1, 1)] if on_view else adata
        harness.code(f"adata.obs['label'] = np.array({vals!r}, dtype=object)", f"obj = {'adata[:%d]' % max(n - 1, 1) if on_view else 'adata'}",
                     "obj.strings_to_categoricals()")
        before = obj.obs["label"].tolist()
        with harness.rejects(strict=True) as r:
            obj.strings_to_categoricals()
        if not r.ok:
            return
        harness.check(obj.obs["label"].tolist() == before, "strings_to_categoricals changes values", check="strings_to_categoricals values",
                      expected=before, got=obj.obs["label"].tolist(), why=WHY)
        repeated = len(set(before)) < len(before)
        is_cat = isinstance(obj.obs["label"].dtype, pd.CategoricalDtype)
        harness.check(is_cat == repeated, "strings_to_categoricals converts the wrong columns", check="strings_to_categoricals kind",
                      expected="categorical" if repeated else "strings (every value is unique)", got=str(obj.obs["label"].dtype))
    elif action == "rename":
        cats = ["a", "b", "c"][: p.int(1, 3)]
        dim = p.pick(["obs", "var"])
        size = adata.n_obs if dim == "obs" else adata.n_vars
        vals = [p.pick(cats) for _ in range(size)]
        getattr(adata, dim)["grp"] = pd.Categorical(vals, categories=cats)
        new = [c.upper() + p.pick(["", "1"]) for c in cats]
        rec = np.zeros(2, dtype=[(c, "f8") for c in cats])
        adata.uns["rank"] = {"params": {"groupby": "grp"}, "scores": rec.copy(), "other": np.zeros(2)}
        harness.code(f"adata.{dim}['grp'] = pd.Categorical({vals!r}, categories={cats!r})",
                     f"adata.uns['rank'] = {{'params': {{'groupby': 'grp'}}, 'scores': np.zeros(2, dtype={[(c, 'f8') for c in cats]!r})}}",
                     f"adata.rename_categories('grp', {new!r})")
        with harness.rejects(strict=True) as r:
            adata.rename_categories("grp", new)
        if not r.ok:
            return
        want = [new[cats.index(v)] for v in vals]
        got = getattr(adata, dim)["grp"].tolist()
        harness.check(got == want, "rename_categories does not rename the values", check="rename_categories values", expected=want, got=got, why=WHY)
        names = list(adata.uns["rank"]["scores"].dtype.names)
        harness.check(names == new, "rename_categories does not rename the fields of result tables in uns", check="rename_categories uns",
                      expected=new, got=names, why="Marker-gene tables would still carry the old group names.")
    else:
        if not n:
            return
        cats = ["a", "b", "c", "d"][: p.int(1, 4)]
        vals = [p.pick(cats) for _ in range(n)]
        colors = [f"#{i}{i}{i}{i}{i}{i}" for i in range(len(cats))]
        style = p.pick(["array", "list", "short", "scalar"])
        stored = np.array(colors) if style == "array" else list(colors) if style == "list" else colors[:-1] if style == "short" else colors[0]
        adata.obs["grp"] = pd.Categorical(vals, categories=cats)
        adata.uns["grp_colors"] = stored
        keep = sorted({p.int(0, n - 1) for _ in range(p.int(1, n))})
        as_copy = p.bool()
        harness.code(f"adata.obs['grp'] = pd.Categorical({vals!r}, categories={cats!r})", f"adata.uns['grp_colors'] = {stored!r}",
                     f"sub = adata[{keep!r}]" + (".copy()" if as_copy else ""))
        sub = adata[keep].copy() if as_copy else adata[keep]
        left = [c for c in cats if c in {vals[i] for i in keep}]
        harness.check(list(sub.obs["grp"].cat.categories) == left, "A subset keeps categories that none of its cells has", check="subset categories",
                      expected=left, got=list(sub.obs["grp"].cat.categories))
        if style in ("array", "list") or (style == "short" and len(colors) - 1 == len(cats)):
            want = [colors[cats.index(c)] for c in left]
            got = list(np.asarray(sub.uns["grp_colors"]).tolist()) if "grp_colors" in sub.uns else None
            harness.check(got == want, "A subset does not keep the colors of its remaining categories", check="subset colors",
                          expected=want, got=got, why="Plots of the subset would draw groups in other groups' colors.")
        parent = adata.uns["grp_colors"]
        harness.check(np.asarray(parent).tolist() == np.asarray(stored).tolist(), "Taking a subset changes the colors stored in the parent",
                      check="subset keeps parent colors", expected=stored, got=parent, why=WHY)


# name -> (source text for the script, value)
ODD = [("a set", "{1, 2}", lambda: {1, 2}), ("an object", "object()", lambda: object()), ("bytes", "b'ab'", lambda: b"ab"), ("None", "None", lambda: None),
       ("a complex number", "1 + 2j", lambda: 1 + 2j), ("a nested list", "[[1, 2], [3]]", lambda: [[1, 2], [3]]), ("a tuple", "(1, 'a')", lambda: (1, "a")),
       ("a mixed list", "[1, 'a']", lambda: [1, "a"]), ("a date", "pd.Timestamp('2024-01-01')", lambda: pd.Timestamp("2024-01-01")),
       ("a Series", "pd.Series([1, 2])", lambda: pd.Series([1, 2])), ("an integer key", "{1: 2}", lambda: {1: 2}),
       ("a 3-D array", "np.zeros((2, 2, 2))", lambda: np.zeros((2, 2, 2))),
       ("a masked array", "np.ma.masked_array([1, 2], [0, 1])", lambda: np.ma.masked_array([1, 2], [0, 1])),
       ("an AnnData", "ad.AnnData(shape=(1, 1))", lambda: ad.AnnData(shape=(1, 1))), ("a reference", "A.obs['x']", lambda: A.obs["x"])]


def writeable(p, adata):
    """unwriteable() says whether the write functions accept the object."""
    if p.bool():
        what, text, make = p.pick(ODD)
        where = p.pick(["uns", "uns_nested", "obs", "obsm"])
        harness.note("odd value", f"{what} in {where}")
        value = make()
        if where == "uns":
            adata.uns["odd"] = value
        elif where == "uns_nested":
            adata.uns["odd"] = {"inner": value}
        elif where == "obs":
            try:
                adata.obs["odd"] = [value] * adata.n_obs
            except Exception:  # noqa: BLE001 - pandas refuses the value
                return
        else:
            with harness.rejects() as r:
                adata.obsm["odd"] = value
            if not r.ok:
                return
        harness.code({"uns": f"adata.uns['odd'] = {text}", "uns_nested": f"adata.uns['odd'] = {{'inner': {text}}}",
                      "obs": f"adata.obs['odd'] = [{text}] * adata.n_obs", "obsm": f"adata.obsm['odd'] = {text}"}[where])
    fmt = p.pick(["h5ad", "zarr"])
    compat = p.pick([None, ad.WriteCompat.V0_14, ad.WriteFeatures.ACCESSOR, ad.WriteFeatures.INDEXED_KEYS])
    kw = {} if compat is None else {"compat": compat}
    store = harness.setting("store_type", p.pick([{"h5ad": "h5", "zarr": "zarr"}[fmt], None]), None)
    compat_text = "" if compat is None else f"ad.{type(compat).__name__}.{compat.name}"
    harness.code(f"print(adata.unwriteable(store_type={store!r}{', compat=' + compat_text if compat_text else ''}))",
                 f"adata.write_{fmt}('out.{fmt}'{', compat=' + compat_text if compat_text else ''})")
    verdict = adata.unwriteable(store_type=store, **kw)
    path = os.path.join(TMP, f"out.{fmt}")
    shutil.rmtree(path, ignore_errors=True) if os.path.isdir(path) else (os.path.exists(path) and os.remove(path))
    with harness.rejects() as r:
        adata.write_h5ad(path, **kw) if fmt == "h5ad" else adata.write_zarr(path, **kw)
    harness.note("unwriteable()", verdict)
    harness.note("write", "accepted" if r.ok else f"refused: {type(r.error).__name__}: {str(r.error)[:200]}")
    if store is None and verdict and r.ok:
        return  # not writeable to every store, but to this one
    harness.check(bool(verdict) != r.ok, f"unwriteable() says {bool(verdict)} but write_{fmt} {'accepts' if r.ok else 'refuses'} the object",
                  check=f"unwriteable agrees with write ({'accepted' if r.ok else 'refused'})", expected=f"unwriteable() == {not r.ok}", got=verdict,
                  why="Code that checks before a long computation whether its result can be saved gets the wrong answer.")


def inspect(p, adata):
    n, m = adata.shape
    harness.check(adata.obs_keys() == list(adata.obs.columns) and adata.var_keys() == list(adata.var.columns)
                  and adata.obsm_keys() == list(adata.obsm.keys()) and adata.varm_keys() == list(adata.varm.keys())
                  and adata.uns_keys() == sorted(adata.uns.keys()), "A *_keys() method does not list the keys", check="keys")
    harness.check(len(adata) == n and adata.n_obs == n and adata.n_vars == m, "len(adata) is not the number of cells", check="len")
    size = adata.__sizeof__()
    data_bytes = 0 if adata.X is None else (adata.X.data.nbytes if sp.issparse(adata.X) else adata.X.nbytes)
    harness.check(size >= data_bytes, "__sizeof__ is smaller than the bytes of X", check="sizeof", expected=f">= {data_bytes}", got=size)
    repr(adata)
    for col in adata.obs.columns:
        harness.check(A.obs[col] in adata, "A reference to an existing obs column is not `in` the object", check="contains")
    harness.check(A.obs["not there"] not in adata and A.layers["not there"] not in adata, "A reference to a missing array is `in` the object", check="not contains")
    if adata.X is None or not n:
        with harness.rejects(strict=True):
            list(adata.chunked_X(1))
        return
    X = adgen._dense(adata.X)
    size = p.int(1, n + 1)
    harness.code(f"chunks = list(adata.chunked_X({size}))")
    chunks = list(adata.chunked_X(size))
    got = np.vstack([adgen._dense(c) for c, _, _ in chunks]) if chunks else np.zeros((0, m))
    spans = [(s, e) for _, s, e in chunks]
    want_spans = [(s, min(s + size, n)) for s in range(0, n, size)]
    harness.check(adgen.same_array(X, got) and spans == want_spans, "chunked_X does not yield every row once, in order", check="chunked_X",
                  expected=want_spans, got=spans, why=WHY)
    select = [p.int(0, n - 1) for _ in range(p.int(1, n + 1))]
    harness.code(f"chunk = adata.chunk_X({select!r})")
    with harness.rejects(strict=True) as r:
        chunk = adata.chunk_X(select)
    if r.ok:
        harness.check(adgen.same_array(X[select], chunk), "chunk_X does not return the selected rows", check="chunk_X",
                      expected=X[select].tolist(), got=adgen._show(chunk), why=WHY)
    k = p.int(0, n + 2)
    replace = p.bool()
    with harness.rejects(strict=True) as r:
        chunk = adata.chunk_X(k, replace=replace)
    if r.ok:
        rows = {tuple(np.nan_to_num(row, nan=-7.5).tolist()) for row in X.astype(np.float64)}
        got_rows = [tuple(np.nan_to_num(row, nan=-7.5).tolist()) for row in adgen._dense(chunk).astype(np.float64)]
        harness.check(len(got_rows) == min(k, n) and all(g in rows for g in got_rows), "chunk_X(k) does not return k rows of X", check="chunk_X random",
                      expected=f"{min(k, n)} rows of X", got=f"{len(got_rows)} rows")
    if n and m and adata.is_view is False:
        keep = sorted({p.int(0, n - 1) for _ in range(p.int(1, n))})
        view = adata[keep]
        if adgen._dense(view.X).dtype.kind in "fiu" and not sp.issparse(view.X):
            harness.code(f"view = adata[{keep!r}]", "total = (view.X + 1).sum()")
            got = np.asarray(view.X + 1, dtype=np.float64)
            want = (X[keep] + 1).astype(np.float64)
            harness.check(np.array_equal(got, want, equal_nan=True), "Arithmetic on a view's X differs from NumPy", check="view arithmetic",
                          expected=want.tolist(), got=got.tolist(), why=WHY)
            harness.check(view.is_view, "Reading a view's X turns the view into a copy", check="read keeps view")


def generated(p, adata):
    """Objects from anndata's own generator (``anndata.tests.helpers.gen_adata``, which other
    packages use in their tests) and its comparison function ``assert_equal``."""
    from anndata.tests import helpers

    seed, n, m = p.int(0, 255), p.int(0, 6), p.int(0, 5)
    X_type = p.pick([sp.csr_matrix, sp.csc_matrix, np.asarray, sp.csr_array, sp.csc_array])
    fmt = p.pick(["csr", "csc"])
    harness.code("from anndata.tests.helpers import assert_equal, gen_adata",
                 f"made = gen_adata(({n}, {m}), X_type={'np.asarray' if X_type is np.asarray else 'sp.' + X_type.__name__}, "
                 f"sparse_fmt={fmt!r}, random_state=np.random.default_rng({seed}))")
    with harness.rejects(strict=True) as r:
        made = helpers.gen_adata((n, m), X_type=X_type, sparse_fmt=fmt, random_state=np.random.default_rng(seed))
    if not r.ok:
        return
    aligned(made, "gen_adata")
    harness.check(made.shape == (n, m), "gen_adata returns another shape than asked", check="gen_adata shape", expected=(n, m), got=made.shape)
    action = p.pick(["copy", "subset", "h5ad", "zarr", "changed"])
    harness.feature("generated", action)
    exact = p.bool()
    harness.code("from anndata.tests.helpers import assert_equal")
    if action == "changed":
        # assert_equal must see a single changed value in the fuzzed object.
        other = adata.copy()
        n0, m0 = adata.shape
        spots = [k for k in ("X", "obs", "layers") if (k == "X" and adata.X is not None and n0 and m0 and not sp.issparse(adata.X)
                 and adata.X.dtype.kind in "iuf") or (k == "obs" and n0) or (k == "layers" and n0 and m0)]
        if not spots:
            return
        spot = p.pick(spots)
        if spot == "X":
            X = np.array(other.X)
            X[p.int(0, n0 - 1), p.int(0, m0 - 1)] += 1
            other.X = X
        elif spot == "obs":
            other.obs["fuzz_added"] = np.arange(n0)
        else:
            other.layers["fuzz_added"] = np.ones((n0, m0))
        harness.code(f"other = adata.copy()  # then one change in {spot}", f"assert_equal(adata, other, exact={exact})")
        with harness.rejects(strict=True) as r:
            try:
                helpers.assert_equal(adata, other, exact=exact)
            except AssertionError:
                return
        if not r.ok:
            return
        harness.check(False, "assert_equal accepts two objects that differ", check="assert_equal sees a change", expected="AssertionError",
                      got=f"no error after a change in {spot}",
                      why="Packages that build on anndata use this function in their tests; a blind spot hides their bugs.")
        return
    if action == "copy":
        other = made.copy()
        harness.code("other = made.copy()")
    elif action == "subset":
        other = made[:, :].copy()
        harness.code("other = made[:, :].copy()")
    else:
        path = os.path.join(TMP, f"generated.{action}")
        harness.code(f"made.write_{action}('generated.{action}')", f"other = ad.read_{action}('generated.{action}')")
        with harness.rejects(strict=True) as r:
            if action == "h5ad":
                made.write_h5ad(path)
                other = ad.read_h5ad(path)
            else:
                shutil.rmtree(path, ignore_errors=True)
                made.write_zarr(path)
                other = ad.read_zarr(path)
        if not r.ok:
            return
    harness.code(f"assert_equal(made, other, exact={exact})")
    try:
        helpers.assert_equal(made, other, exact=exact)
    except AssertionError as e:
        harness.check(False, f"An object from gen_adata differs from itself after {action}", check=f"gen_adata {action} equal",
                      expected="assert_equal passes", got=str(e)[:800], why="A copy or a file that differs from its source loses data.")


def helper_tools(p, adata):
    """The other tools of ``anndata.tests.helpers`` that packages use in their own tests: index makers,
    Dask converters and the store that counts reads."""
    from anndata.tests import helpers

    why = "Other packages build their tests on these helpers. A helper that returns the wrong rows or counts makes those tests pass on wrong code."
    part = p.pick(["subsets", "dask", "store"])
    harness.feature("helper tools", part)
    seed = p.int(0, 255)
    if part == "subsets":
        if adata.n_obs < 3 or not adata.obs_names.is_unique:
            return
        maker = p.pick(helpers._SUBSET_FUNCS)
        harness.note("subset maker", maker.__name__)
        harness.code(f"np.random.seed({seed})", f"index = helpers.{maker.__name__}(adata.obs_names)", "print(adata[index].shape)", imports=["from anndata.tests import helpers"])
        np.random.seed(seed)
        single = maker.__name__.startswith("single")
        index = maker(adata.obs_names, min_size=1 if single else 2)
        with harness.rejects(strict=True) as r:
            view = adata[index]
        if not r.ok:
            return
        rows = view.n_obs
        low = 1 if single else 2
        harness.check(low <= rows <= adata.n_obs and (rows == 1 or not single), "An index maker of anndata's test helpers selects fewer rows than its minimum, or more than exist",
                      check=f"helper tools: index maker size ({maker.__name__})", expected=f"{low} to {adata.n_obs} rows", got=rows, why=why)
        harness.check(set(view.obs_names) <= set(adata.obs_names) and view.obs_names.is_unique, "An index maker selects a row twice, or a row that does not exist",
                      check="helper tools: index maker rows", expected="rows of the object, each once", got=list(view.obs_names)[:8], why=why)
    elif part == "dask":
        rng = np.random.default_rng(seed)
        dense = rng.integers(0, 3, (p.int(1, 6), p.int(1, 5))).astype(np.float32)
        source = p.pick([np.asarray, sp.csr_matrix, sp.csc_matrix, sp.csr_array])(dense)
        convert = p.pick(["as_dense_dask_array", "as_sparse_dask_array", "as_sparse_dask_matrix"])
        twice = p.bool()
        harness.note("dask helper", dict(convert=convert, source=type(source).__name__, twice=twice))
        harness.code(f"got = helpers.{convert}(source)  # source: {type(source).__name__} of shape {dense.shape}", imports=["from anndata.tests import helpers"])
        with harness.rejects(strict=True) as r:
            lazy = getattr(helpers, convert)(source)
            if twice:  # a Dask array as the input takes another branch
                lazy = helpers.as_dense_dask_array(lazy) if p.bool() else helpers.as_sparse_dask_array(lazy)
            got = lazy.compute()
        if not r.ok:
            return
        harness.check(lazy.shape == dense.shape and adgen.same_array(dense, adgen._dense(got)), "A Dask converter of anndata's test helpers changes the values or the shape",
                      check=f"helper tools: {convert} keeps the values", expected=dense.tolist(), got=adgen._dense(got).tolist(), why=why)
        harness.check(all(size <= (extent + 1) // 2 for sizes, extent in zip(lazy.chunks, dense.shape) for size in sizes) or twice,
                      "A Dask converter does not split each axis into chunks of half its length", check="helper tools: chunks are half an axis", expected="half of each axis",
                      got=lazy.chunks, why=why)
    else:
        import zarr
        from zarr.storage import MemoryStore

        if adata.isbacked or adata.n_obs == 0 or adata.n_vars == 0:
            return
        store = MemoryStore()
        with harness.rejects(strict=True) as r:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                adata.write_zarr(store)
        if not r.ok:
            return
        tracked = helpers.AccessTrackingStore(store)
        keys = ["obs", "var", "X", "layers"]
        tracked.initialize_key_trackers(keys)
        read = p.pick(["obs", "var", "X"])
        if read == "X" and adata.X is None:
            read = "obs"
        harness.code("store = MemoryStore(); adata.write_zarr(store)", "tracked = helpers.AccessTrackingStore(store)", f"tracked.initialize_key_trackers({keys!r})",
                     f"ad.io.read_elem(zarr.open_group(tracked, mode='r')[{read!r}])", f"print({{k: tracked.get_access_count(k) for k in {keys!r}}})",
                     imports=["import zarr", "from zarr.storage import MemoryStore", "from anndata.tests import helpers"])
        with harness.rejects(strict=True) as r:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ad.io.read_elem(zarr.open_group(tracked, mode="r")[read])
        if not r.ok:
            return
        counts = {key: tracked.get_access_count(key) for key in keys}
        others = [key for key in ("obs", "var", "X") if key != read]
        harness.check(counts[read] > 0 and len(tracked.get_subkeys_accessed(read)) > 0 and len(tracked.get_accessed_keys(read)) == counts[read],
                      "The counting store reports no read for the element that was read", check="helper tools: the read element is counted", expected="at least one read", got=counts, why=why)
        # "var" is part of the path of X only through names such as "varm": compare exact prefixes
        strays = {key: [k for k in tracked.get_accessed_keys(key) if k.split("/")[0] == key] for key in others}
        harness.check(not any(strays.values()), "Reading one element also reads another element of the store", check="helper tools: other elements are not read", expected="no read",
                      got={k: v[:3] for k, v in strays.items() if v}, why="A partial read that touches other elements downloads data that the user did not ask for.")
        tracked.reset_key_trackers()
        harness.check(all(tracked.get_access_count(key) == 0 for key in keys), "reset_key_trackers keeps old counts", check="helper tools: reset clears the counts", expected=0,
                      got={key: tracked.get_access_count(key) for key in keys}, why=why)
        with harness.rejects(KeyError, strict=True) as r:
            tracked.get_access_count("never tracked")
        harness.check(not r.ok, "The counting store returns a count for a key that it does not track", check="helper tools: an unknown key is refused", expected="KeyError", got="a count",
                      why=why)


def _axis_pick(p, names):
    """One index for an axis with these names: source text, index, and the positions it selects."""
    size = len(names)
    pos = np.arange(size)
    kind = p.pick(["all", "slice", "reverse", "positions", "mask", "names", "one"]) if size else p.pick(["all", "slice", "mask"])
    if kind == "all":
        return ":", slice(None), pos
    if kind == "slice":
        sl = slice(p.int(0, size), p.pick([None, p.int(0, size)]), p.pick([None, 1, 2]))
        return f"slice({sl.start}, {sl.stop}, {sl.step})", sl, pos[sl]
    if kind == "reverse":
        sl = slice(None, None, -p.int(1, 2))
        return f"slice(None, None, {sl.step})", sl, pos[sl]
    if kind == "mask":
        mask = np.array([p.bool() for _ in range(size)], dtype=bool)
        return f"np.array({mask.tolist()!r}, dtype=bool)", mask, pos[mask]
    if kind == "one":
        i = p.int(0, size - 1)
        return repr(i), i, pos[i:i + 1]
    chosen = list(dict.fromkeys(p.int(0, size - 1) for _ in range(p.int(1, size + 1))))
    if kind == "names":
        return repr([names[i] for i in chosen]), [names[i] for i in chosen], pos[chosen]
    return repr(chosen), chosen, pos[chosen]


def view_parents(p, adata):
    """A view of a view still points at the first object, and `parent_indices` says which of its cells and genes the view holds."""
    harness.check(adata.parent is None and adata.parent_indices is None, "An object that is not a view reports a parent", check="parent of an actual object",
                  got=(adata.parent, adata.parent_indices))
    if len(set(adata.obs_names)) < adata.n_obs or len(set(adata.var_names)) < adata.n_vars:
        return
    view, rows, cols = adata, np.arange(adata.n_obs), np.arange(adata.n_vars)
    for step in range(p.int(1, 3)):
        osrc, oidx, opos = _axis_pick(p, list(view.obs_names))
        vsrc, vidx, vpos = _axis_pick(p, list(view.var_names))
        harness.code(f"view = {'adata' if step == 0 else 'view'}[{osrc}, {vsrc}]")
        with harness.rejects(strict=True) as r:
            view = view[oidx, vidx]
        if not r.ok:
            return
        rows, cols = rows[opos], cols[vpos]
    harness.code("oidx, vidx = view.parent_indices", "again = view.parent[oidx, vidx]")
    harness.check(view.parent is adata, "The parent of a view of a view is not the first object", check="parent of a view", got=repr(view.parent))
    oidx, vidx = view.parent_indices
    names = (list(adata.obs_names[rows]), list(adata.var_names[cols]))
    harness.check((list(view.obs_names), list(view.var_names)) == names, "A view of a view holds other cells or genes than the two selections give", check="view of a view: names",
                  expected=names, got=(list(view.obs_names), list(view.var_names)), why=WHY)
    again = adata[oidx, vidx]
    harness.check((list(again.obs_names), list(again.var_names)) == names, "parent_indices does not select the cells and genes of the view from its parent",
                  check="parent_indices", expected=names, got=(list(again.obs_names), list(again.var_names)), why=WHY)
    if adata.X is not None:
        want = adgen._dense(adata.X)[np.ix_(rows, cols)]
        harness.check(adgen.same_array(want, adgen._dense(view.X)) and adgen.same_array(want, adgen._dense(again.X)),
                      "X of a view of a view differs from the same rows and columns of the first object", check="view of a view: X",
                      expected=want.tolist(), got=adgen._show(view.X), why=WHY)
    for idx in (oidx, vidx):
        if isinstance(idx, np.ndarray) and idx.size:
            with harness.rejects(ValueError) as refusal:
                idx[0] = idx[0]
            harness.check(not refusal.ok, "An index array from parent_indices can be written, which would move the view", check="parent_indices is read-only")
    target = view.copy()
    harness.check(target.parent is None and not target.is_view and (list(target.obs_names), list(target.var_names)) == names,
                  "A copy of a view is still a view or holds other cells", check="copy of a view", got=repr(target))


def _snapshot(x):
    """A result as plain NumPy values: arrays of an object by place, or one array."""
    if isinstance(x, ad.AnnData):
        out = {"obs_names": np.asarray(x.obs_names, dtype=str), "var_names": np.asarray(x.var_names, dtype=str)}
        if x.X is not None:
            out["X"] = np.asarray(adgen._dense(x.X) if sp.issparse(x.X) else x.X)
        for slot in ("layers", "obsm", "varm", "obsp", "varp"):
            for key in getattr(x, slot).keys():
                if key is not None:
                    out[f"{slot}[{key!r}]"] = np.asarray(getattr(x, slot)[key])
        return out
    if isinstance(x, pd.DataFrame):
        return {"value": x.to_numpy()}
    if isinstance(x, list | tuple):
        return {f"part {i}": np.asarray(v) for i, v in enumerate(x)}
    return {"value": np.asarray(x)}


def other_library(p, adata):
    """One operation on an object with NumPy arrays and on its twin with JAX arrays (the array library of anndata's own array API tests)."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    n, m = adata.n_obs, adata.n_vars
    if adata.X is None or n == 0 or m == 0:
        return
    dense = np.asarray(adgen._dense(adata.X), dtype=np.float64)
    dense = np.where(np.isfinite(dense), dense, 0.0)
    obs_names, var_names = [str(i) for i in adata.obs_names], [str(i) for i in adata.var_names]
    if len(set(obs_names)) < n or len(set(var_names)) < m:
        return

    def twin(convert):
        a = ad.AnnData(convert(dense), obs=pd.DataFrame(index=pd.Index(obs_names, dtype=object)), var=pd.DataFrame(index=pd.Index(var_names, dtype=object)))
        a.layers["twice"] = convert(dense * 2)
        a.obsm["first"] = convert(dense[:, :1])
        a.varm["top"] = convert(dense[:1].T)
        a.obsp["pairs"] = convert(dense @ dense.T)
        a.varp["pairs"] = convert(dense.T @ dense)
        return a

    rows = [p.int(0, n - 1) for _ in range(p.int(1, 4))]
    cols = [p.int(0, m - 1) for _ in range(p.int(1, 4))]
    inner = [p.int(0, len(rows) - 1) for _ in range(p.int(1, 3))]
    mask = np.array([p.bool() for _ in range(n)], dtype=bool)
    layer = p.pick([None, "twice"])
    size = p.int(1, n)

    def with_raw(a):
        a.raw = a
        return a.raw

    def set_in_view(a):
        view = a[rows]
        view.X = np.zeros((len(rows), m))
        return [a.X, view.X]

    def subset_in_place(a):
        a._inplace_subset_obs(mask)
        return a

    ops = {
        "copy": ("adata.copy()", lambda a: a.copy()),
        "transpose": ("adata.T", lambda a: a.T),
        "to_df": (f"adata.to_df(layer={layer!r})", lambda a: a.to_df(layer=layer)),
        "obs_vector": (f"adata.obs_vector({var_names[cols[0]]!r}, layer={layer!r})", lambda a: a.obs_vector(var_names[cols[0]], layer=layer)),
        "var_vector": (f"adata.var_vector({obs_names[rows[0]]!r}, layer={layer!r})", lambda a: a.var_vector(obs_names[rows[0]], layer=layer)),
        "view": (f"adata[{rows!r}, {cols!r}]", lambda a: a[rows, cols]),
        "view of rows": (f"adata[{rows!r}]", lambda a: a[rows]),
        "view of columns": (f"adata[:, {cols!r}]", lambda a: a[:, cols]),
        "view by mask": (f"adata[np.array({mask.tolist()!r})]", lambda a: a[mask]),
        "view copy": (f"adata[{rows!r}, {cols!r}].copy()", lambda a: a[rows, cols].copy()),
        "view of a view": (f"adata[{rows!r}][{inner!r}]", lambda a: a[rows][inner]),
        "view by names": (f"adata[{[obs_names[i] for i in rows]!r}, {[var_names[j] for j in cols]!r}]", lambda a: a[[obs_names[i] for i in rows], [var_names[j] for j in cols]]),
        "X assigned in a view": (f"view = adata[{rows!r}]; view.X = np.zeros(view.shape)", set_in_view),
        "subset in place": (f"adata._inplace_subset_obs(np.array({mask.tolist()!r}))", subset_in_place),
        "chunk_X": (f"adata.chunk_X({rows!r})", lambda a: a.chunk_X(rows)),
        "chunked_X": (f"[chunk for chunk, start, end in adata.chunked_X({size})]", lambda a: [chunk for chunk, _, _ in a.chunked_X(size)]),
        "raw": ("adata.raw = adata; adata.raw.X", lambda a: with_raw(a).X),
        "raw to_adata": ("adata.raw = adata; adata.raw.to_adata()", lambda a: with_raw(a).to_adata()),
        "raw obs_vector": (f"adata.raw = adata; adata.raw.obs_vector({var_names[cols[0]]!r})", lambda a: with_raw(a).obs_vector(var_names[cols[0]])),
        "raw var_vector": (f"adata.raw = adata; adata.raw.var_vector({obs_names[rows[0]]!r})", lambda a: with_raw(a).var_vector(obs_names[rows[0]])),
        "raw subset": (f"adata.raw = adata; adata.raw[{rows!r}, {cols!r}].X", lambda a: with_raw(a)[rows, cols].X),
        "raw rows": (f"adata.raw = adata; adata.raw[{rows!r}].X", lambda a: with_raw(a)[rows].X),
        "to_memory": ("adata.to_memory()", lambda a: a.to_memory()),
    }
    name = p.pick(list(ops))
    text, op = ops[name]
    harness.feature("other library", name)
    harness.code("import jax", "jax.config.update('jax_enable_x64', True)", 
                 f"X = jax.numpy.asarray({dense.tolist()!r})".replace("nan", "np.nan"),
                 f"adata = ad.AnnData(X, obs=pd.DataFrame(index={obs_names!r}), var=pd.DataFrame(index={var_names!r}))",
                 "adata.layers['twice'] = X * 2", "adata.obsm['first'] = X[:, :1]", "adata.varm['top'] = X[:1].T",
                 "adata.obsp['pairs'] = X @ X.T", "adata.varp['pairs'] = X.T @ X", *[x.strip() for x in f"{'' if '; ' in text else 'result = '}{text}".split("; ")])
    why = "anndata accepts arrays of other array libraries. The same operation must give the same values there, or a GPU pipeline differs from its CPU twin."
    try:
        want = _snapshot(op(twin(lambda v: v.copy())))
    except Exception:  # noqa: BLE001 - an operation that NumPy arrays also fail is not this mode's subject
        return
    try:
        got = _snapshot(op(twin(jnp.asarray)))
    except Exception as e:  # noqa: BLE001 - any error is the finding: the NumPy twin passed the same operation
        harness.check(False, f"{name} works on NumPy arrays and fails on JAX arrays: {type(e).__name__}", check=f"other library: {name} runs", expected="the result of the NumPy twin",
                      got=f"{type(e).__name__}: {str(e)[:300]}", why=why)
        return
    diffs = [k for k in sorted(set(want) | set(got)) if k not in want or k not in got or want[k].shape != got[k].shape
             or not (np.array_equal(want[k], got[k]) if want[k].dtype.kind in "US" else np.allclose(want[k].astype(float), got[k].astype(float), equal_nan=True))]
    harness.check(not diffs, f"{name} gives other values on JAX arrays than on NumPy arrays", check=f"other library: {name} agrees", expected={k: want[k].tolist() for k in diffs[:3] if k in want},
                  got={k: got[k].tolist() for k in diffs[:3] if k in got}, why=why)


def _refusal_cases():
    """Calls that anndata documents as refused: name -> (error types, a phrase of the message, source text, call)."""
    V, T, N, K, I, R = ValueError, TypeError, NotImplementedError, KeyError, IndexError, RuntimeError
    c = {}
    def add(name, types, phrase, text, call): c[name] = (types, phrase, text, call)
    X = lambda a: np.zeros(a.shape, dtype=np.float32)
    add("obs with a MultiIndex", V, "MultiIndex", "ad.AnnData(X, obs=pd.DataFrame(index=pd.MultiIndex.from_tuples(...)))",
        lambda a, k: ad.AnnData(X(a), obs=pd.DataFrame(index=pd.MultiIndex.from_tuples([(i, "x") for i in range(a.n_obs)]))))
    add("obs as a number", V, "Cannot convert", "ad.AnnData(X, obs=5)", lambda a, k: ad.AnnData(X(a), obs=5))
    add("X as a dict with more arguments", V, "dict", "ad.AnnData({'X': X}, obs=obs)", lambda a, k: ad.AnnData({"X": X(a)}, obs=a.obs.copy()))
    add("obs of another length", V, "", "ad.AnnData(X, obs=obs.iloc[:-1])", lambda a, k: ad.AnnData(X(a), obs=a.obs.iloc[:-1].copy()))
    add("comparison of two objects", N, "Equality", "adata == adata", lambda a, k: a == a)
    add("X of another shape", V, "shape", "adata.X = np.zeros((n_obs + 1, n_vars))", lambda a, k: setattr(a, "X", np.zeros((a.n_obs + 1, a.n_vars))))
    add("obs_names of another length", V, "Length of passed value", "adata.obs_names = ['a']", lambda a, k: setattr(a, "obs_names", ["a"]))
    add("obs_names with a number as index name", V, "index.name", "adata.obs_names = pd.Index([...], name=5)",
        lambda a, k: setattr(a, "obs_names", pd.Index([f"n{i}" for i in range(a.n_obs)], name=5)))
    add("item assignment by a plain key", T, "accessors", "adata['x'] = 5", lambda a, k: a.__setitem__("x", 5))
    add("rename_categories of an unknown column", V, "neither in", "adata.rename_categories('absent', ['a'])", lambda a, k: a.rename_categories("absent", ["a"]))
    add("to_df without X", V, "X is None", "ad.AnnData(obs=obs, var=var).to_df()", lambda a, k: ad.AnnData(obs=a.obs.copy(), var=a.var.copy()).to_df())
    add("write without a file name", V, "filename", "adata.write()", lambda a, k: a.write())
    add("write_zarr with chunks=True", V, "chunks", "adata.write_zarr(path, chunks=True)", lambda a, k: a.write_zarr(os.path.join(k["dir"], "z.zarr"), chunks=True))
    add("chunk_X with a fraction", V, "select", "adata.chunk_X(select=1.5)", lambda a, k: a.chunk_X(select=1.5))
    add("chunked_X without X", V, "X", "list(ad.AnnData(obs=obs, var=var).chunked_X(2))", lambda a, k: list(ad.AnnData(obs=a.obs.copy(), var=a.var.copy()).chunked_X(2)))
    add("index with a fraction", I, "", "adata[np.array([0.5])]", lambda a, k: a[np.array([0.5])])
    add("mask of another length", I, "Boolean index", "adata[np.array([True])]", lambda a, k: a[np.array([True])])
    add("index with an unknown name", K, "not valid obs", "adata[['absent']]", lambda a, k: a[["absent"]])
    add("index with a set", I, "Unknown indexer", "adata[{0, 1}]", lambda a, k: a[{0, 1}])
    add("obs_vector of an unknown key", K, "Could not find key", "adata.obs_vector('absent')", lambda a, k: a.obs_vector("absent"))
    add("obs_vector of a key that is a gene and a column", V, "both", "adata.obs['g0'] = 1.0; adata.obs_vector('g0')", lambda a, k: (a.obs.__setitem__("g0", 1.0), a.obs_vector("g0")))
    add("concat with an unknown join", V, "join", "ad.concat([adata, adata], join='nope')", lambda a, k: ad.concat([a, a], join="nope"))
    add("concat along an unknown axis", V, "axis", "ad.concat([adata, adata], axis=5)", lambda a, k: ad.concat([a, a], axis=5))
    add("concat with keys given twice", T, "keys", "ad.concat({'a': adata, 'b': adata}, keys=['x', 'y'])", lambda a, k: ad.concat({"a": a, "b": a}, keys=["x", "y"]))
    add("concat of sparse arrays with a text fill value", T, "fill", "ad.concat([sparse, other_genes], join='outer', fill_value='x')",
        lambda a, k: ad.concat([k["sparse"](), k["other_genes"]()], join="outer", fill_value="x"))
    add("obsm array of another length", V, "", "adata.obsm['x'] = np.zeros((n_obs + 1, 2))", lambda a, k: a.obsm.__setitem__("x", np.zeros((a.n_obs + 1, 2))))
    add("layer of another shape", V, "", "adata.layers['x'] = np.zeros((n_obs, n_vars + 1))", lambda a, k: a.layers.__setitem__("x", np.zeros((a.n_obs, a.n_vars + 1))))
    add("layer as a table", V, "", "adata.layers['x'] = pd.DataFrame(X, columns=['a', 'a', ...])", lambda a, k: a.layers.__setitem__("x", pd.DataFrame({"a": ["x"] * a.n_obs, "b": [1.0] * a.n_obs})))
    add("write_h5ad with a dense layer request", N, "as_dense", "adata.write_h5ad(path, as_dense=['layers/twice'])",
        lambda a, k: a.write_h5ad(os.path.join(k["dir"], "a.h5ad"), as_dense=["layers/twice"]))
    add("write_h5ad with dense raw and no raw", V, "raw/X", "adata.write_h5ad(path, as_dense=['raw/X'])", lambda a, k: a.write_h5ad(os.path.join(k["dir"], "a.h5ad"), as_dense=["raw/X"]))
    add("read_h5ad with a sparse layer request", N, "X", "ad.read_h5ad(path, as_sparse=['layers/twice'])", lambda a, k: ad.read_h5ad(k["file"](), as_sparse=["layers/twice"]))
    add("read_h5ad with an unknown sparse format", (N, V), "", "ad.read_h5ad(path, as_sparse=['X'], as_sparse_fmt=sp.coo_matrix)",
        lambda a, k: ad.read_h5ad(k["file"](), as_sparse=["X"], as_sparse_fmt=sp.coo_matrix))
    add("read_text with rows of different length", V, "first line", "ad.io.read_text(path)", lambda a, k: ad.io.read_text(k["ragged"]()))
    add("write of a column named _index", V, "reserved", "adata.obs['_index'] = 1; adata.write_h5ad(path)",
        lambda a, k: (a.obs.__setitem__("_index", 1), a.write_h5ad(os.path.join(k["dir"], "a.h5ad"))))
    add("write of repeated column names", V, "repeated column", "adata.obs = pd.concat([obs, obs], axis=1); adata.write_h5ad(path)",
        lambda a, k: (setattr(a, "obs", pd.concat([a.obs[["depth"]], a.obs[["depth"]]], axis=1)), a.write_h5ad(os.path.join(k["dir"], "a.h5ad"))))
    add("write of an index name that is a column with other values", V, "index.name", "adata.obs.index.name = 'depth'; adata.write_h5ad(path)",
        lambda a, k: (setattr(a.obs.index, "name", "depth"), a.write_h5ad(os.path.join(k["dir"], "a.h5ad"))))
    add("append of another sparse format on disk", (N, V), "format", "sparse_dataset(group).append(csc)", lambda a, k: k["on_disk"]().append(sp.csc_matrix(np.ones((1, a.n_vars), dtype=np.float32))))
    add("accessor with a plain key into X", T, "", "A.X['c0']", lambda a, k: A.X["c0"])
    add("accessor with a number as layer", T, "layer", "A.layers[5]", lambda a, k: A.layers[5])
    add("accessor with a number as obsm key", T, "obsm", "A.obsm[5]", lambda a, k: A.obsm[5])
    add("accessor with a number as obsp key", T, "obsp", "A.obsp[5]", lambda a, k: A.obsp[5])
    add("accessor with a number as uns key", T, "uns", "A.uns[5]", lambda a, k: A.uns[5])
    add("accessor with a number as column", T, "column", "A.obs[5]", lambda a, k: A.obs[5])
    add("accessor column out of range", I, "out of range", "adata[A.obsm['emb'][:, 9]]", lambda a, k: a[A.obsm["emb"][:, 9]])
    add("unknown reference text", V, "", "A.resolve('nope')", lambda a, k: A.resolve("nope"))
    add("read_elem_lazy with one chunk size", V, "chunks", "ad.experimental.read_elem_lazy(group, chunks=(2,))", lambda a, k: k["lazy"]((2,)))
    add("read_elem_lazy chunked along the minor axis", V, "major axis", "ad.experimental.read_elem_lazy(group, chunks=(2, 2))", lambda a, k: k["lazy"]((2, 2)))
    add("backed copy without a file name", V, "filename", "ad.read_h5ad(path, backed='r').copy()", lambda a, k: k["backed"]().copy())
    add("transpose of a backed object", V, "transpose", "ad.read_h5ad(path, backed='r').T", lambda a, k: k["backed"]().T)
    return c


def documented_refusals(p):
    """Calls that anndata documents as refused, on a small object of its own: each one raises an error."""
    import h5py

    cases = _refusal_cases()
    name = p.pick(sorted(cases))
    types, phrase, text, call = cases[name]
    harness.feature("refusal", name)
    rng = np.random.default_rng(p.int(0, 255))
    n, m = p.int(4, 8), p.int(3, 5)
    X = rng.random((n, m)).astype(np.float32)
    obs = pd.DataFrame({"group": pd.Categorical([("a", "b")[i % 2] for i in range(n)]), "depth": rng.random(n), "name": [f"s{i}" for i in range(n)]}, index=[f"c{i}" for i in range(n)])
    own = ad.AnnData(X, obs=obs, var=pd.DataFrame({"len": np.arange(m)}, index=[f"g{j}" for j in range(m)]))
    own.layers["twice"] = X * 2
    own.obsm["emb"] = rng.random((n, 2))
    own.uns["note"] = "x"
    work = tempfile.mkdtemp(dir=TMP)
    opened = []

    def file():
        path = os.path.join(work, "f.h5ad")
        own.copy().write_h5ad(path)
        return path

    def ragged():
        path = os.path.join(work, "r.txt")
        with open(path, "w") as handle:
            handle.write("1 2 3\n4 5 6\n7 8\n")
        return path

    def sparse():
        b = own.copy()
        b.X = sp.csr_matrix(b.X)
        del b.layers["twice"]
        return b

    def other_genes():
        b = sparse()
        b.var_names = [f"h{j}" for j in range(m)]
        b.obs_names = [f"d{i}" for i in range(n)]
        return b

    def stored_matrix():
        f = h5py.File(os.path.join(work, "s.h5ad"), "w")
        opened.append(f)
        ad.io.write_elem(f, "X", sp.csr_matrix(X))
        return f["X"]

    def backed():
        b = ad.read_h5ad(file(), backed="r")
        opened.append(b.file)
        return b

    helpers = dict(dir=work, file=file, ragged=ragged, sparse=sparse, other_genes=other_genes, on_disk=lambda: ad.io.sparse_dataset(stored_matrix()),
                   lazy=lambda chunks: ad.experimental.read_elem_lazy(stored_matrix(), chunks=chunks), backed=backed)
    harness.code(f"# a small object of {n} cells and {m} genes with the columns group (categories), depth (numbers) and name (text), the layer 'twice' and the obsm array 'emb';",
                 "# path, sparse, group and the other names stand for that object after the named step", text)
    accepted = True
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            call(own, helpers)
    except Exception as e:  # noqa: BLE001 - every refusal is right; another error than the documented one is only a hint for the fuzzer
        accepted = False
        harness.feature("refusal error", "documented" if isinstance(e, types) and phrase in str(e) else "other")
    finally:
        for handle in opened:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    handle.close()
                except Exception:  # noqa: BLE001
                    pass
        shutil.rmtree(work, ignore_errors=True)
    harness.check(not accepted, f"anndata accepts a call that it documents as refused: {name}", check=f"refusal: {name}", expected=f"an error that names {phrase!r}", got="accepted",
                  why="A documented refusal protects the user from a wrong data set. A call that passes hides the mistake.")


def edits(p, adata):
    """Changes through accessors, through the tables of a view, of all layers, and of ``X`` by one value"""
    n, m = adata.shape
    gen = np.random.default_rng(p.int(0, 65535))
    kind = p.pick(["view drop", "view index", "layers", "scalar", "accessor", "graph", "raw series", "mapping"])
    harness.feature("edit", kind)
    a = ad.AnnData(np.arange(float(n * m)).reshape(n, m), obs=pd.DataFrame({"one": np.arange(n), "two": [f"t{i % 2}" for i in range(n)]}, index=[f"c{i}" for i in range(n)]),
                   var=pd.DataFrame({"len": np.arange(m)}, index=[f"g{i}" for i in range(m)]))
    a.layers["counts"], a.layers["more"] = a.X + 1, sp.csr_matrix(a.X + 2)
    before = a.copy()
    setup = ["import numpy as np, pandas as pd, anndata as ad", "from anndata.acc import A",
             f"a = ad.AnnData(np.arange({float(n * m)}).reshape({n}, {m}), obs=pd.DataFrame({{'one': np.arange({n}), 'two': [f't{{i % 2}}' for i in range({n})]}}, index=[f'c{{i}}' for i in range({n})]), var=pd.DataFrame(index=[f'g{{i}}' for i in range({m})]))"]
    keep = sorted(gen.choice(n, p.int(1, n), replace=False).tolist())
    if kind == "view drop":
        inplace, view = p.bool(), a[keep]
        harness.code(*setup, f"view = a[{keep}]", f"left = view.obs.drop(columns='one', inplace={inplace})", "print(left if left is not None else view.obs)")
        left = view.obs.drop(columns="one", inplace=inplace)
        left = view.obs if inplace else left
        harness.check(list(left.columns) == ["two"] and list(left.index) == [f"c{i}" for i in keep], "Dropping a column of the table of a view gives another table", check=f"edits: {kind}", expected=["two"], got=list(left.columns), why=WHY)
        harness.check(inplace or view.is_view and "one" in view.obs, "drop changes the view although inplace is False", check="edits: drop without inplace", why=WHY)
        unchanged(before, a, "dropping a column of a view")
    elif kind == "view index":
        view, new = a[keep], [f"n{i}" for i in keep]
        harness.code(*setup, f"view = a[{keep}]", f"view.obs.index = {new}", "print(view.obs_names, a.obs_names)")
        view.obs.index = new
        harness.check(list(view.obs_names) == new and list(view.obs["one"]) == keep, "New names in the table of a view do not reach the view", check=f"edits: {kind}", expected=new, got=list(view.obs_names), why=WHY)
        aligned(view, "new names in the table of a view")
        unchanged(before, a, "renaming the cells of a view")
    elif kind == "layers":
        way = p.pick(["clear", "keep", "drop", "delete"])
        {"clear": lambda: a.layers.clear(), "keep": lambda: a.layers.clear(keep_x=True), "drop": lambda: a.layers.clear(keep_x=False), "delete": lambda: a.__delattr__("layers")}[way]()
        left = [k for k in a.layers if k is not None]
        harness.check(not left and (a.X is None) == (way == "drop"), "Clearing the layers keeps one, or X is not treated as the caller asks", check=f"edits: layers, {way}", expected="X is kept" if way != "drop" else "X is gone", got={"layers": left, "X": a.X is not None}, why=WHY)
        harness.check(way == "drop" or np.array_equal(a.X, before.X), "Clearing the layers changes X", check="edits: layers keep X", why=WHY)
    elif kind == "scalar":
        value, target = p.pick([0.0, 1.5, 7]), a if p.bool() else a[keep]
        rows = len(target)
        target.X = value
        harness.check(target.X.shape == (rows, m) and (np.asarray(target.X) == value).all(), "X does not hold the value that was set for all cells", check="edits: X from one value", expected=[rows, m, value], got=np.asarray(target.X).tolist(), why=WHY)
        if target is not a:
            unchanged(before, a, "setting X of a view to one value")
    elif kind == "accessor":
        fresh_names, scores = [f"k{i}" for i in range(n)], gen.random(n).round(3)
        table = pd.DataFrame({"score": scores}, index=a.obs_names)
        way = p.pick(["column", "index", "table"])
        harness.code(*setup, {"column": f"a[A.obs['score']] = np.array({scores.tolist()})", "index": f"a[A.obs.index] = {fresh_names}", "table": f"a[A.obs] = pd.DataFrame({{'score': {scores.tolist()}}}, index=a.obs_names)"}[way], "print(a.obs)")
        if way == "column":
            a[A.obs["score"]] = scores
            harness.check(a.obs["score"].tolist() == scores.tolist() and a.obs["one"].tolist() == list(range(n)), "An accessor sets another column", check="edits: accessor column", expected=scores.tolist(), got=a.obs.to_dict(), why=WHY)
            harness.check(np.asarray(a[A.obs["score"]]).tolist() == scores.tolist(), "An accessor gives another column than it set", check="edits: accessor reads", why=WHY)
        elif way == "index":
            a[A.obs.index] = fresh_names
            harness.check(list(a.obs_names) == fresh_names, "An accessor does not set the names", check="edits: accessor names", expected=fresh_names, got=list(a.obs_names), why=WHY)
        else:
            a[A.obs] = table
            harness.check(a.obs.equals(table), "An accessor does not set the table", check="edits: accessor table", expected=table.to_dict(), got=a.obs.to_dict(), why=WHY)
        aligned(a, "setting a part by its accessor")
    elif kind == "graph":
        g = np.where(gen.random((n, n)) < 0.5, gen.random((n, n)).round(2), 0)
        a.obsp["g"] = p.pick([np.array, sp.csr_matrix, sp.csc_matrix, sp.csr_array])(g)
        i = p.int(0, n - 1)
        for name, ref, want in (("row", A.obsp["g"][f"c{i}", :], g[i]), ("column", A.obsp["g"][:, f"c{i}"], g[:, i])):
            got = a[ref]
            got = np.asarray(got.toarray() if sp.issparse(got) else got).reshape(-1)
            harness.check(np.array_equal(got, want), f"The accessor of a graph gives another {name}", check=f"edits: graph {name}", expected=want.tolist(), got=got.tolist(), why=WHY)
    elif kind == "raw series":
        a.raw = a.copy()
        mask = pd.Series(gen.random(n) < 0.6, index=a.obs_names)
        genes = pd.Series(gen.random(m) < 0.6, index=a.var_names)
        for name, index, want in (("cells", mask, before.X[mask.to_numpy()]), ("both", (mask, genes), before.X[mask.to_numpy()][:, genes.to_numpy()]), ("genes", (slice(None), genes), before.X[:, genes.to_numpy()])):
            got = a.raw[index].X
            harness.check(np.array_equal(np.asarray(got).reshape(want.shape), want), "raw indexed with a pandas mask gives other cells or genes", check=f"edits: raw mask of {name}", expected=want.tolist(), got=np.asarray(got).tolist(), why=WHY)
    else:
        parts = {f"b{i}": a[sorted(gen.choice(n, p.int(1, n), replace=False).tolist())].copy() for i in range(p.int(1, 3))}
        joined = ad.concat(parts, label="batch", index_unique="-")
        direct = ad.concat(list(parts.values()), keys=list(parts), label="batch", index_unique="-")
        want = [f"{c}-{k}" for k, v in parts.items() for c in v.obs_names]
        harness.check(list(joined.obs_names) == want and joined.obs["batch"].tolist() == [c.rsplit("-", 1)[1] for c in want], "concat of a dictionary labels the cells wrong", check="edits: concat of a dictionary", expected=want, got=list(joined.obs_names), why=WHY)
        unchanged(direct, joined, "giving concat a dictionary")


def ragged(p, adata):
    """Awkward arrays of every layout as annotations: kept by subsets, copies, concat and files"""
    import awkward as ak

    n = adata.n_obs
    gen = np.random.default_rng(p.int(0, 65535))
    kind = p.pick(["lists", "regular", "records", "text", "mixed", "nested"])
    make = {
        "lists": lambda k: ak.Array([gen.integers(0, 9, gen.integers(0, 4)).tolist() for _ in range(k)]),
        "regular": lambda k: ak.to_regular(ak.Array(gen.integers(0, 9, (k, 3)).tolist())),
        "records": lambda k: ak.Array([{"a": int(gen.integers(9)), "b": gen.integers(0, 9, 2).tolist()} for _ in range(k)]),
        "text": lambda k: ak.Array([["x" * int(s) for s in gen.integers(1, 4, gen.integers(1, 3))] for _ in range(k)]),
        "mixed": lambda k: ak.Array([[1, 2] if i % 2 else ["a", "b"] for i in range(k)]),
        "nested": lambda k: ak.Array([[[1.5] * int(i) for i in gen.integers(0, 3, 2)] for _ in range(k)]),
    }[kind]
    value = make(n)
    harness.note("awkward array", {kind: value.to_list()})
    a = ad.AnnData(np.ones((n, 2)), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]), obsm={"r": value})
    want = value.to_list()
    keep = sorted(gen.choice(n, p.int(1, n), replace=False).tolist())
    harness.check(a[keep].obsm["r"].to_list() == [want[i] for i in keep], "A subset holds other rows of an awkward array", check=f"ragged: subset, {kind}", expected=[want[i] for i in keep], got=a[keep].obsm["r"].to_list(), why=WHY)
    harness.check(a[keep].copy().obsm["r"].to_list() == [want[i] for i in keep], "A copy of a subset holds other rows of an awkward array", check=f"ragged: copy, {kind}", why=WHY)
    other = ad.AnnData(np.ones((3, 2)), obs=pd.DataFrame(index=["x", "y", "z"]), obsm={"r": make(3)})
    both = ad.concat([a, other], join=p.pick(["inner", "outer"]))
    harness.check("r" in both.obsm and both.obsm["r"].to_list() == want + other.obsm["r"].to_list(), "concat changes the rows of an awkward array", check=f"ragged: concat, {kind}", expected=want, got=both.obsm["r"].to_list() if "r" in both.obsm else None, why=WHY)
    path = os.path.join(TMP, "ragged.h5ad")
    a.write_h5ad(path)
    harness.check(ad.read_h5ad(path).obsm["r"].to_list() == want, "An awkward array is different after write and read", check=f"ragged: file, {kind}", expected=want, got=ad.read_h5ad(path).obsm["r"].to_list(), why=WHY)


def runs(p, adata):
    """Long runs of selected rows of a sparse matrix in a file, and sparse matrices written as full ones"""
    gen = np.random.default_rng(p.int(0, 65535))
    n, m = p.int(20, 60), p.int(1, 4)
    dense = np.where(gen.random((n, m)) < 0.4, gen.integers(1, 9, (n, m)), 0).astype(np.float32)
    mask, at = np.zeros(n, bool), p.int(0, 4)
    while at < n:
        size = p.int(8, 20)
        mask[at : at + size] = True
        at += size + p.int(1, 6)
    fmt, kind = p.pick(["h5ad", "zarr"]), p.pick(["csr", "csc"])
    harness.note("selected rows", np.flatnonzero(mask).tolist())
    harness.note("call", {"format": fmt, "storage": kind, "shape": [n, m]})
    path = os.path.join(TMP, "runs." + fmt)
    shutil.rmtree(path, ignore_errors=True)
    by_row = kind == "csr"
    a = ad.AnnData((sp.csr_matrix if by_row else sp.csc_matrix)(dense if by_row else dense.T))
    a.layers["full"] = a.X.copy()
    (a.write_h5ad if fmt == "h5ad" else a.write_zarr)(path)
    import h5py
    import zarr

    f = h5py.File(path, "r") if fmt == "h5ad" else zarr.open_group(path, mode="r")
    stored = ad.io.sparse_dataset(f["X"])
    got = stored[mask] if by_row else stored[:, mask]
    want = dense[mask] if by_row else dense[mask].T
    harness.check(np.array_equal(got.toarray(), want), "Long runs of rows of a sparse matrix in a file give other values", check=f"runs: {fmt}, {kind}", expected=want.tolist(), got=got.toarray().tolist(), why=WHY)
    if fmt == "h5ad":
        f.close()
        full = os.path.join(TMP, "full.h5ad")
        a.raw = a.copy()
        a.write_h5ad(full, as_dense=["X", "raw/X"])
        with h5py.File(full, "r") as g:
            ok = isinstance(g["X"], h5py.Dataset) and isinstance(g["raw/X"], h5py.Dataset) and np.array_equal(g["X"][()], a.X.toarray()) and np.array_equal(g["raw/X"][()], a.X.toarray())
        harness.check(ok, "as_dense writes another matrix", check=f"runs: as_dense, {kind}", why=WHY)


MODES = [constructors, assignments, assignments, raw_access, categories, writeable, inspect, generated, helper_tools, view_parents, other_library, edits, ragged, runs]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode.__name__)
    adata, lines = adgen.build(p, max_obs=6, max_vars=5, allow_raw=mode is not raw_access and p.bool())
    harness.code(*lines, imports=adgen.IMPORTS + ["from anndata.acc import A"])
    harness.note("object", repr(adata))
    mode(p, adata)
    if p.remaining() and p.int(0, 3) == 3:  # after all other draws, so that saved inputs decode as before
        documented_refusals(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: adgen.seeds(len(MODES)))
