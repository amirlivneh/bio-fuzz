#!/usr/bin/env python3
"""Fuzz ``anndata.experimental.AnnCollection``: several AnnData objects read as one, without
copying them, against NumPy stacking of the same objects.

Each input builds one to three AnnData objects that share some or all genes (dense or sparse X
of several dtypes, in memory or backed by an h5ad file; shared and private ``obs`` columns,
``obsm`` arrays and layers) and joins them with fuzzed ``join_obs``, ``join_obsm``,
``join_vars``, ``label``, ``keys``, ``index_unique``, ``convert``, ``harmonize_dtypes`` and
``indices_strict``. Checks:

1. Shape and names: every cell of every object in order (with the key suffix when
   ``index_unique`` is set); the shared genes.
2. A subset ``collection[cells, genes]`` (slices, integers, sorted, unsorted and repeated
   positions, boolean masks, names) holds the rows and columns NumPy picks from the stacked
   data: X, layers, ``obsm`` and ``obs`` columns, also for a subset of a subset.
3. ``to_adata()`` of the collection and of a subset gives an AnnData with the same values.
4. ``iterate_axis`` yields every row or column once, in order, in batches of the right size.
5. ``lazy_attr`` reads the same values; ``convert`` functions are applied to what they name.
6. ``label`` holds each object's key for its cells.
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
    from anndata.experimental import AnnCollection

import adgen  # noqa: E402

warnings.filterwarnings("ignore")
TMP = tempfile.mkdtemp(prefix="anndata-collection-")
GENES = ["g0", "g1", "g2", "g3", "g4", "g5"]
WHY = "Training loops read their batches through AnnCollection, so a model would be trained on the wrong cells or values."


def build_one(p, i: int, genes, kind: str, shared_cols, same_dtype: bool):
    """One AnnData with the given genes, and its source code."""
    n = max(p.int(0, 5) if p.int(0, 7) == 0 else p.int(1, 5), 2)  # never an empty or one-cell object
    m = len(genes)
    dtype = "float32" if same_dtype else p.pick(["float32", "float64", "int64", "int32"])
    X = adgen.values(p, (n, m), dtype)
    xs = adgen._lit(X)
    if kind != "dense":
        X = getattr(sp, kind)(X)
        xs = f"sp.{kind}({xs})"
    names = [f"c{i}_{r}" for r in range(n)] if p.int(0, 4) else [f"c{r}" for r in range(n)]  # sometimes shared between objects
    cols, src = {}, []
    for name, col_kind in shared_cols + ([(f"own{i}", "float")] if p.bool() else []):
        if col_kind == "float":
            v = adgen.values(p, (n,), "float64")
            cols[name], s = v, adgen._lit(v)
        elif col_kind == "int":
            v = adgen.values(p, (n,), "int64")
            cols[name], s = v, adgen._lit(v)
        elif col_kind == "category":
            v = [p.pick(["a", "b", "c"][: 2 + i % 2]) for _ in range(n)]
            cols[name], s = pd.Categorical(v), f"pd.Categorical({v!r})"
        else:
            v = [p.pick(["x", "y", ""]) for _ in range(n)]
            cols[name], s = np.array(v, dtype=object), f"np.array({v!r}, dtype=object)"
        src.append(f"{name!r}: {s}")
    obs = pd.DataFrame(cols, index=pd.Index(names, dtype=object))
    lines = [f"a{i} = ad.AnnData(X={xs}, obs=pd.DataFrame({{{', '.join(src)}}}, index={names!r}), var=pd.DataFrame(index={list(genes)!r}))"]
    a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(list(genes), dtype=object)))
    return a, lines


def add_slots(p, adatas, lines):
    """Layers and obsm arrays: some in every object, some in only a few."""
    for key, width in (("X_pca", 2), ("emb", 3)):
        everywhere = p.bool()
        if not everywhere and not p.bool():
            continue
        kind = p.pick(["dense", "dense", "csr_matrix", "frame"])
        for i, a in enumerate(adatas):
            if not everywhere and i == len(adatas) - 1 and len(adatas) > 1:
                continue
            w = width if p.int(0, 5) else width + 1  # rarely another width: the key must then be left out
            v = adgen.values(p, (a.n_obs, w), "float64")
            s = adgen._lit(v)
            if kind == "csr_matrix":
                v, s = sp.csr_matrix(v), f"sp.csr_matrix({s})"
            elif kind == "frame":
                v = pd.DataFrame(v, index=a.obs_names, columns=[f"d{j}" for j in range(w)])
                s = f"pd.DataFrame({s}, index=a{i}.obs_names, columns={[f'd{j}' for j in range(w)]!r})"
            a.obsm[key] = v
            lines.append(f"a{i}.obsm[{key!r}] = {s}")
    for key in ("counts", "norm"):
        everywhere = p.bool()
        if not everywhere and not p.bool():
            continue
        sparse = p.bool()
        for i, a in enumerate(adatas):
            if not everywhere and i == 0 and len(adatas) > 1:
                continue
            v = adgen.values(p, a.shape, p.pick(["float32", "int64"]))
            s = adgen._lit(v)
            if sparse:
                v, s = sp.csr_matrix(v), f"sp.csr_matrix({s})"
            a.layers[key] = v
            lines.append(f"a{i}.layers[{key!r}] = {s}")


def draw_index(p, n: int, names, allow_int: bool = True, allow_step: bool = True):
    """An index along an axis of length ``n``, its source code and the positions NumPy picks."""
    kind = p.pick(["all", "slice", "int", "positions", "unsorted", "repeated", "mask", "names", "step"])
    if kind == "step" and not allow_step:
        kind = "positions"
    harness.feature("index", kind)
    pos = np.arange(n)
    if kind == "all" or n == 0:
        return slice(None), "slice(None)", pos
    if kind == "slice":
        a, b = sorted((p.int(0, n), p.int(0, n)))
        return slice(a, b), f"slice({a}, {b})", pos[a:b]
    if kind == "step":
        s = slice(p.pick([None, p.int(-n, n)]), p.pick([None, p.int(-n, n)]), p.pick([2, 3, -1, -2]))
        return s, repr(s), pos[s]
    if kind == "int" and allow_int:
        i = p.int(0, n - 1)
        return i, repr(i), pos[[i]]
    if kind == "mask":
        mask = [p.bool() for _ in range(n)]
        return np.array(mask), f"np.array({mask!r})", pos[np.array(mask)]
    idx = [p.int(0, n - 1) for _ in range(p.int(1, n + 2))]
    if kind in ("positions", "int"):
        idx = sorted(set(idx))
    elif kind in ("unsorted", "names"):
        idx = list(dict.fromkeys(idx))
    if kind == "names" and len(set(names)) == len(names):
        sel = [names[i] for i in idx]
        return sel, repr(sel), pos[idx]
    return idx, repr(idx), pos[idx]


def expected(adatas, var_names, kw, keys):
    """The stacked data, from NumPy and pandas only."""
    want = {"obs_names": [], "layers": {}, "obsm": {}, "obs": {}}
    sep = kw.get("index_unique")
    for a, k in zip(adatas, keys):
        want["obs_names"] += [f"{n}{sep}{k}" if sep is not None else n for n in a.obs_names]
    cols = [[list(a.var_names).index(g) for g in var_names] for a in adatas]
    want["X"] = np.vstack([adgen._dense(a.X)[:, c].astype(np.float64) for a, c in zip(adatas, cols)])
    for key in set.intersection(*[{k for k in a.layers.keys() if k is not None} for a in adatas]):
        want["layers"][key] = np.vstack([adgen._dense(a.layers[key])[:, c].astype(np.float64) for a, c in zip(adatas, cols)])
    for key in set.intersection(*[set(a.obsm.keys()) for a in adatas]):
        parts = [a.obsm[key] for a in adatas]
        if len({x.shape[1] for x in parts}) == 1:
            want["obsm"][key] = np.vstack([adgen._dense(x.to_numpy() if isinstance(x, pd.DataFrame) else x).astype(np.float64) for x in parts])
    shared = set.intersection(*[set(a.obs.columns) for a in adatas])
    every = set.union(*[set(a.obs.columns) for a in adatas])
    for c in every:
        vals = []
        for a in adatas:
            vals += adgen._norm_col(a.obs[c]) if c in a.obs.columns else ["<NA>"] * a.n_obs
        want["obs"][c] = vals
    want["shared_obs"], want["all_obs"] = shared, every
    want["label"] = [k for a, k in zip(adatas, keys) for _ in range(a.n_obs)]
    return want


def _rows(x):
    return np.asarray(adgen._dense(x), dtype=np.float64)


def check_view(view, want, opos, vpos, what, kw, scale=1.0, strict=True, var="view"):
    """A subset holds the rows ``opos`` and columns ``vpos`` of the stacked data."""
    diffs = []
    names = [want["obs_names"][i] for i in opos]
    if strict and list(view.obs_names) != names:
        diffs.append(f"obs_names {list(view.obs_names)!r}, expected {names!r}")
    if view.shape != (len(opos), len(vpos)):
        diffs.append(f"shape {view.shape}, expected {(len(opos), len(vpos))}")
    harness.check(not diffs, f"{what} has the wrong cells", check=f"{what} names", expected=names, got="; ".join(diffs)[:1500], why=WHY)
    if not len(opos):
        return  # anndata refuses to read from an empty subset

    def same(got, exp, where):
        got, exp = _rows(got), np.asarray(exp, dtype=np.float64)
        if got.shape != exp.shape:
            diffs.append(f"{where}: shape {got.shape}, expected {exp.shape}")
        elif not strict:
            if sorted(map(tuple, np.nan_to_num(got, nan=-777.0).tolist())) != sorted(map(tuple, np.nan_to_num(exp, nan=-777.0).tolist())):
                diffs.append(f"{where}: rows {got.tolist()}, expected (in any order) {exp.tolist()}")
        elif not np.array_equal(got, exp, equal_nan=True):
            diffs.append(f"{where}: {got.tolist()}, expected {exp.tolist()}")

    # SciPy and h5py refuse some index pairs (an array with a stepped slice, a negative step); that is not anndata's error.
    with harness.rejects(strict=True):
        same(view.X, want["X"][np.ix_(opos, vpos)] * scale, "X")
    if view.layers is not None:
        for key in view.layers.keys():
            if key in want["layers"]:
                with harness.rejects(strict=True):
                    same(view.layers[key], want["layers"][key][np.ix_(opos, vpos)], f"layers[{key!r}]")
    if view.obsm is not None:
        for key in view.obsm.keys():
            if key in want["obsm"]:
                harness.code(f"print({var}.obsm[{key!r}])")
                with harness.rejects(strict=True):
                    got = view.obsm[key]
                    same(got.to_numpy() if isinstance(got, pd.DataFrame) else got, want["obsm"][key][opos], f"obsm[{key!r}]")
    if view.obs is not None and strict:
        for key in view.obs.keys():
            if key in want["obs"]:
                got = [str(x) for x in adgen._norm_col(pd.Series(np.asarray(view.obs[key], dtype=object)))]
                exp = [str(want["obs"][key][i]) for i in opos]
                if got != exp:
                    diffs.append(f"obs[{key!r}]: {got!r}, expected {exp!r}")
            elif key == kw.get("label"):
                got, exp = [str(x) for x in view.obs[key]], [str(want["label"][i]) for i in opos]
                if got != exp:
                    diffs.append(f"label column {got!r}, expected {exp!r}")
    harness.check(not diffs, f"{what} does not hold the rows and columns of the stacked objects", check=f"{what} values",
                  expected="the same values as NumPy stacking and indexing", got="; ".join(diffs[:6])[:1500], why=WHY)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    count = p.int(1, 3)
    kind = p.pick(["dense", "csr_matrix", "csc_matrix", "csr_array"])
    same_genes = p.bool()
    same_dtype = p.bool()
    shared_cols = [(name, k) for name, k in (("batch", "category"), ("n_counts", "float"), ("size", "int"), ("note", "str")) if p.bool()]
    adatas, lines = [], []
    for i in range(count):
        genes = GENES[: max(p.int(1, 6), 2)] if same_genes and i == 0 else (list(adatas[0].var_names) if same_genes else
                                                                    [g for g in (GENES if p.bool() else GENES[::-1]) if p.int(0, 3)] or GENES[:2])
        a, src = build_one(p, i, genes, kind, shared_cols, same_dtype)
        adatas.append(a)
        lines += src
    add_slots(p, adatas, lines)
    backed = p.int(0, 3) == 0
    if backed:
        shutil.rmtree(TMP, ignore_errors=True)
        os.makedirs(TMP)
        loaded = []
        for i, a in enumerate(adatas):
            path = os.path.join(TMP, f"a{i}.h5ad")
            a.write_h5ad(path)
            loaded.append(ad.read_h5ad(path, backed="r"))
            lines += [f"a{i}.write_h5ad('a{i}.h5ad')", f"a{i} = ad.read_h5ad('a{i}.h5ad', backed='r')"]
        memory, adatas = adatas, loaded
    else:
        memory = adatas
    harness.code(*lines, imports=adgen.IMPORTS + ["from anndata.experimental import AnnCollection"])
    for i, a in enumerate(memory):
        harness.note(f"object {i}", repr(a))
    kw = {}
    kw["join_obs"] = harness.setting("join_obs", p.pick(["inner", "outer", None]), "inner")
    kw["join_obsm"] = harness.setting("join_obsm", p.pick([None, "inner"]), None)
    kw["join_vars"] = harness.setting("join_vars", "inner" if not same_genes or p.bool() else None, None)
    if p.bool():
        kw["label"] = p.pick(["dataset", "source"])
    keys = [str(i) for i in range(count)]
    as_dict = p.int(0, 4) == 0
    if p.bool() or as_dict:
        keys = [p.pick(["a", "b", "x"]) + str(i) for i in range(count)]
        if not as_dict:
            kw["keys"] = keys
    if p.bool() and count > 1:  # one object needs no unique names
        kw["index_unique"] = p.pick(["-", "_"])
    kw["harmonize_dtypes"] = harness.setting("harmonize_dtypes", p.bool(), True)
    kw["indices_strict"] = harness.setting("indices_strict", p.int(0, 3) != 0, True)
    convert, scale = None, 1.0
    conv = p.pick([None, None, "X", "all", "obsm"])
    if conv == "X":
        convert, scale = {"X": lambda x: adgen._dense(x) * 2.0}, 2.0
        kw["convert"] = convert
    elif conv == "obsm":
        kw["convert"] = {"obsm": lambda x: np.asarray(adgen._dense(x.to_numpy() if isinstance(x, pd.DataFrame) else x), dtype="float64"),
                         "obs": {"batch": lambda c: np.asarray(c).astype(str)}}
    elif conv == "all":
        kw["convert"] = lambda x: x
    shown = {k: (v if k != "convert" else conv) for k, v in kw.items()}
    harness.note("AnnCollection", shown)
    arg = "{" + ", ".join(f"{k!r}: a{i}" for i, k in enumerate(keys)) + "}" if as_dict else "[" + ", ".join(f"a{i}" for i in range(count)) + "]"
    harness.code(f"dc = AnnCollection({arg}, " + ", ".join(f"{k}={v!r}" for k, v in shown.items() if k != "convert") + ")")
    with harness.rejects(strict=True) as r:
        dc = AnnCollection(dict(zip(keys, adatas)) if as_dict else adatas, **kw)
    if not r.ok:
        return
    var_names = list(adatas[0].var_names) if same_genes else [g for g in adatas[0].var_names if all(g in a.var_names for a in adatas)]
    harness.check(sorted(dc.var_names) == sorted(var_names), "AnnCollection does not have the genes that every object has", check="genes",
                  expected=sorted(var_names), got=list(dc.var_names), why=WHY)
    var_names = list(dc.var_names)
    want = expected(memory, var_names, kw, keys)
    n, m = len(want["obs_names"]), len(var_names)
    harness.check(dc.shape == (n, m) and len(dc) == n and list(dc.obs_names) == want["obs_names"], "AnnCollection has the wrong shape or cell names",
                  check="shape and names", expected=f"{(n, m)} {want['obs_names']!r}", got=f"{dc.shape} {list(dc.obs_names)!r}", why=WHY)
    repr(dc)
    harness.check(dc.has_backed == backed, "has_backed is wrong", check="has_backed", expected=backed, got=dc.has_backed, priority=harness.LOW)
    if kw.get("label"):
        got = [str(x) for x in dc.obs[kw["label"]]]
        harness.check(got == want["label"], "The label column does not hold each object's key", check="label", expected=want["label"], got=got)
    if kw["join_obs"] is not None:
        cols = want["shared_obs"] if kw["join_obs"] == "inner" else want["all_obs"]
        got_cols = set(dc.obs.columns) - {kw.get("label")}
        harness.check(got_cols == set(cols) - {kw.get("label")}, f"join_obs={kw['join_obs']!r} keeps the wrong obs columns", check="join_obs columns",
                      expected=sorted(cols), got=sorted(got_cols))
    if n == 0 or len(set(want["obs_names"])) != n:
        return  # names that repeat cannot select cells
    action = p.pick(["subset", "subset", "subset_twice", "to_adata", "iterate", "lazy_attr"])
    harness.feature("action", action)
    harness.note("then", action)
    strict = kw["indices_strict"]
    o, osrc, opos = draw_index(p, n, want["obs_names"])
    # SciPy 1.18 returns wrong values for csr[rows_array, start:stop:step], which AnnCollection would pass on:
    # genes are picked with a stepped slice only when every matrix is dense.
    dense = kind == "dense" and not any(sp.issparse(x) for a in memory for k, x in a.layers.items() if k is not None)
    v, vsrc, vpos = draw_index(p, m, var_names, allow_int=False, allow_step=dense)
    if not strict and len(opos) > 1 and np.any(np.diff(opos) < 0):
        strict_here = False  # the documented exception: rows may come back in another order
    else:
        strict_here = True
    if action in ("subset", "subset_twice", "to_adata"):
        harness.code(f"view = dc[{osrc}, {vsrc}]")
        with harness.rejects(strict=True) as r:
            view = dc[o, v]
        if not r.ok:
            return
        repr(view)
        check_view(view, want, opos, vpos, "collection[cells, genes]", kw, scale, strict_here)
        if action == "subset_twice" and len(opos) and strict_here:
            o2, o2src, o2pos = draw_index(p, len(opos), [want["obs_names"][i] for i in opos])
            v2, v2src, v2pos = draw_index(p, len(vpos), [var_names[j] for j in vpos], allow_int=False, allow_step=dense)
            harness.code(f"view2 = view[{o2src}, {v2src}]")
            with harness.rejects(strict=True) as r:
                view2 = view[o2, v2]
            if r.ok:
                again = strict or not (len(o2pos) > 1 and np.any(np.diff(opos[o2pos]) < 0))
                check_view(view2, want, opos[o2pos], vpos[v2pos], "a subset of a subset", kw, scale, again, "view2")
        elif action == "to_adata" and len(opos) and strict_here:
            if p.bool():
                harness.code("full = dc.to_adata()")
                full = dc.to_adata()
                harness.check(full.shape == (n, m) and list(full.obs_names) == want["obs_names"] and list(full.var_names) == var_names,
                              "AnnCollection.to_adata() has the wrong shape or names", check="to_adata names", got=repr(full))
                for key in full.obs.columns:
                    if key in want["obs"]:
                        got = [str(x) for x in adgen._norm_col(full.obs[key])]
                        harness.check(got == [str(x) for x in want["obs"][key]], "AnnCollection.to_adata() changes an obs column",
                                      check="to_adata obs", expected=want["obs"][key], got=got, why=WHY)
                for key in full.obsm.keys():
                    if key in want["obsm"]:
                        g = full.obsm[key]
                        harness.check(np.array_equal(_rows(g.to_numpy() if isinstance(g, pd.DataFrame) else g), want["obsm"][key], equal_nan=True),
                                      "AnnCollection.to_adata() changes obsm", check="to_adata obsm", why=WHY)
                return
            ignore_X, ignore_layers = p.bool(), p.bool()
            harness.code(f"out = view.to_adata(ignore_X={ignore_X}, ignore_layers={ignore_layers})")
            with harness.rejects(strict=True) as r:
                out = view.to_adata(ignore_X=ignore_X, ignore_layers=ignore_layers)
            # Every subset can become an AnnData, so a refusal is a finding, too.
            harness.check(r.ok, "to_adata() of a subset raises an error", check="view to_adata raises",
                          expected="an AnnData object", got=f"{type(r.error).__name__}: {r.error}", why=WHY)
            diffs = []
            if list(out.obs_names) != [want["obs_names"][i] for i in opos] or list(out.var_names) != [var_names[j] for j in vpos]:
                diffs.append(f"names {list(out.obs_names)!r} x {list(out.var_names)!r}")
            if not ignore_X and not np.array_equal(_rows(out.X), want["X"][np.ix_(opos, vpos)], equal_nan=True):
                diffs.append(f"X {_rows(out.X).tolist()}, expected {want['X'][np.ix_(opos, vpos)].tolist()}")
            if ignore_X and out.X is not None:
                diffs.append("X is set although ignore_X=True")
            for key in out.layers.keys():
                if key in want["layers"] and not np.array_equal(_rows(out.layers[key]), want["layers"][key][np.ix_(opos, vpos)], equal_nan=True):
                    diffs.append(f"layers[{key!r}] differs")
            if ignore_layers and [k for k in out.layers.keys() if k is not None]:
                diffs.append("layers are set although ignore_layers=True")
            harness.check(not diffs, "to_adata() of a subset does not hold the subset's values", check="view to_adata",
                          expected="the values of the subset", got="; ".join(diffs)[:1500], why=WHY)
    elif action == "iterate":
        axis = p.pick([0, 1])
        size = p.int(1, max(dc.shape[axis], 1) + 1)
        drop_last = p.bool()
        source = dc if p.bool() or not len(opos) or not strict_here else dc[o]
        base = np.arange(n) if source is dc else opos
        length = (len(base), m)[axis]
        harness.code(f"batches = list({'dc' if source is dc else f'dc[{osrc}]'}.iterate_axis({size}, axis={axis}, drop_last={drop_last}))")
        with harness.rejects(strict=True) as r:
            batches = list(source.iterate_axis(size, axis=axis, drop_last=drop_last))
        if not r.ok:
            return
        seen = [i for _, idx in batches for i in idx]
        full_batches = length // size * size
        exp = list(range(length if not drop_last else full_batches))
        harness.check(seen == exp, "iterate_axis does not yield every position once, in order", check="iterate_axis positions",
                      expected=exp, got=seen, why=WHY)
        harness.check(all(len(idx) == size for _, idx in batches[:-1]) and (not drop_last or all(len(idx) == size for _, idx in batches)),
                      "iterate_axis yields a batch of the wrong size", check="iterate_axis batch size", expected=size, got=[len(i) for _, i in batches])
        for batch, idx in batches[:3]:
            rows = base[idx] if axis == 0 else base
            colsel = np.arange(m) if axis == 0 else np.array(idx)
            check_view(batch, want, rows, colsel, "a batch of iterate_axis", kw, scale, strict or len(rows) < 2 or not np.any(np.diff(rows) < 0))
    else:
        which = p.pick(["X", "obs", "obsm", "layers"])
        harness.feature("lazy", which)
        if which == "X":
            lazy = dc.lazy_attr("X")
            harness.code("lazy = dc.lazy_attr('X')", f"got = lazy[{osrc}, {vsrc}]")
            harness.check(lazy.shape == (n, m), "lazy_attr('X').shape is wrong", check="lazy shape", expected=(n, m), got=lazy.shape)
            if len(opos) and strict_here:
                with harness.rejects(strict=True) as r:
                    got = lazy[o, v]
                if r.ok:
                    exp = want["X"][np.ix_(opos, vpos)] * scale
                    harness.check(np.array_equal(_rows(got), exp, equal_nan=True), "lazy_attr('X')[cells, genes] does not hold the stacked values",
                                  check="lazy X", expected=exp.tolist(), got=_rows(got).tolist(), why=WHY)
        elif which == "layers":
            keys_ = sorted(want["layers"])
            if not keys_ or not len(opos) or not strict_here:
                return
            key = p.pick(keys_)
            harness.code(f"got = dc.lazy_attr('layers', {key!r})[{osrc}, {vsrc}]")
            with harness.rejects(strict=True) as r:
                got = dc.lazy_attr("layers", key)[o, v]
            if r.ok:
                exp = want["layers"][key][np.ix_(opos, vpos)]
                harness.check(np.array_equal(_rows(got), exp, equal_nan=True), "lazy_attr('layers', key) does not hold the stacked values",
                              check="lazy layers", expected=exp.tolist(), got=_rows(got).tolist(), why=WHY)
        elif which == "obsm":
            keys_ = sorted(k for k, x in want["obsm"].items() if not isinstance(memory[0].obsm[k], pd.DataFrame))
            if not keys_ or not len(opos) or not strict_here:
                return
            key = p.pick(keys_)
            lazy = dc.lazy_attr("obsm", key)
            width = want["obsm"][key].shape[1]
            harness.code(f"lazy = dc.lazy_attr('obsm', {key!r})", f"got = lazy[{osrc}]")
            harness.check(tuple(lazy.shape) == (n, width) and lazy.ndim == 2, "lazy_attr('obsm', key).shape is wrong", check="lazy obsm shape",
                          expected=(n, width), got=lazy.shape)
            lazy.dtype
            col = p.pick([None, 0, slice(0, 1)])
            with harness.rejects(strict=True) as r:
                got = lazy[o] if col is None else lazy[o, col]
            if r.ok:
                exp = want["obsm"][key][opos] if col is None else want["obsm"][key][opos][:, col]
                g = _rows(got)
                if isinstance(col, int):  # a sparse column stays 2-D
                    g, exp = g.ravel(), exp.ravel()
                harness.check(g.shape == exp.shape and np.array_equal(g, exp, equal_nan=True), "lazy_attr('obsm', key) does not hold the stacked rows",
                              check="lazy obsm", expected=exp.tolist(), got=g.tolist(), why=WHY)
        else:
            keys_ = sorted((want["shared_obs"] if kw["join_obs"] != "outer" else want["all_obs"]) & set(dc.attrs_keys.get("obs", [])))
            if not keys_ or not len(opos) or not strict_here:
                return
            key = p.pick(keys_)
            lazy = dc.lazy_attr("obs", key)
            harness.code(f"got = dc.lazy_attr('obs', {key!r})[{osrc}]")
            harness.check(tuple(lazy.shape) == (n,), "lazy_attr('obs', key).shape is wrong", check="lazy obs shape", expected=(n,), got=lazy.shape)
            with harness.rejects(strict=True) as r:
                got = lazy[o]
            if r.ok:
                g = [str(x) for x in adgen._norm_col(pd.Series(np.asarray(got, dtype=object)))]
                exp = [str(want["obs"][key][i]) for i in opos]
                harness.check(g == exp, "lazy_attr('obs', key) does not hold the stacked column", check="lazy obs", expected=exp, got=g, why=WHY)
    if backed:
        for a in adatas:
            a.file.close()


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
