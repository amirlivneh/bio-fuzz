#!/usr/bin/env python3
"""Fuzz how scanpy reads data out of an AnnData and where its functions write their results.

Each input draws expression data with a layer, a ``raw`` copy, gene symbols, annotation columns
and arrays in ``obsm`` and ``varm`` (dense, sparse and data frames), the settings preset, and one of:

1. ``sc.get.obs_df`` (``keys`` from genes, gene symbols and ``obs`` columns; ``obsm_keys``;
   ``layer`` / ``use``; ``use_raw``): every column vs indexing the object directly; the rows are
   the cells in order; a name that is both a column and a gene, or a repeated gene symbol, is
   refused and never answered with one of the two.
2. ``sc.get.var_df`` (``keys`` from cells and ``var`` columns; ``varm_keys``; ``layer``) the same way.
3. ``sc.get.pca``: the returned object holds the PCA coordinates, loadings and variances.
4. ``use`` and ``out`` routing of ``log1p``, ``sqrt``, ``normalize_total``, ``scale``, ``pca`` and
   ``neighbors``: reading a layer and writing another gives the result of the plain call on a copy
   whose ``X`` is that layer, ``out=True`` returns it, and ``X``, the source layer and every other
   slot stay as they were. The legacy ``layer=`` spelling must agree.
5. ``sc.get.aggregate`` grouped by two columns, along ``var``, and over an ``obsm`` array, vs
   pandas ``groupby``.
6. ``sc.get.rank_genes_groups_df`` (``group`` list, ``pval_cutoff``, ``log2fc_min`` / ``log2fc_max``,
   ``gene_symbols``): exactly the rows of ``uns`` that pass the cutoffs.
7. The ``mask`` argument of ``pca`` (genes) and ``scale`` (cells) as text, as an accessor, as a
   boolean array and in the legacy spelling: all forms agree, the genes outside the mask get
   zero loadings, the cells outside the mask keep their values, and the documented refusals of
   ``mask`` and ``use`` hold.
"""

import sys
import types
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

import scgen  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
scgen.warm_up()


def close(a, b, rtol=1e-5, atol=1e-6):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def v1():
    return scgen.preset() == "scanpy-v1"


def enrich(p, adata):
    """Add a layer, raw, gene symbols, a numeric column and obsm/varm entries; return the code lines."""
    n, m = adata.shape
    X = scgen.dense(adata.X).astype(np.float64)
    lines = []
    adata.layers["counts"] = sp.csr_matrix(X * 2 + 1) if p.bool() else X * 2 + 1
    lines.append(f"adata.layers['counts'] = {'sp.csr_matrix' if sp.issparse(adata.layers['counts']) else 'np.asarray'}((adata.X.toarray() if sp.issparse(adata.X) else adata.X) * 2 + 1)")
    sym_style = p.pick(["unique", "repeated", "like_ids"])
    syms = [f"S{j}" for j in range(m)]
    if sym_style == "repeated" and m > 1:
        syms[-1] = syms[0]
    elif sym_style == "like_ids" and m > 1:
        syms = [f"g{(j + 1) % m}" for j in range(m)]  # every symbol is another gene's name
    adata.var["sym"] = syms
    adata.var["length"] = np.arange(m, dtype=float) * 1.5
    adata.obs["depth"] = X.sum(1)
    lines += [f"adata.var['sym'] = {syms!r}", "adata.var['length'] = np.arange(adata.n_vars) * 1.5",
              "adata.obs['depth'] = np.asarray(adata.X.sum(1)).ravel()"]
    if p.bool():
        clash = adata.var_names[p.int(0, m - 1)]
        adata.obs[clash] = np.arange(n, dtype=float)  # a column named like a gene
        lines.append(f"adata.obs[{clash!r}] = np.arange(adata.n_obs, dtype=float)")
    rng = np.random.default_rng(p.int(0, 999))
    emb = np.round(rng.normal(size=(n, 3)), 3)
    adata.obsm["emb"] = emb
    adata.obsm["sparse"] = sp.csr_matrix(np.round(rng.random((n, 2)) * (rng.random((n, 2)) < 0.5), 3))
    adata.obsm["frame"] = pd.DataFrame(emb[:, :2] * 2, index=adata.obs_names, columns=["u", "v"])
    adata.varm["load"] = np.round(rng.normal(size=(m, 2)), 3)
    lines += [f"adata.obsm['emb'] = np.array({emb.tolist()!r})",
              f"adata.obsm['sparse'] = sp.csr_matrix(np.array({adata.obsm['sparse'].toarray().tolist()!r}))",
              "adata.obsm['frame'] = pd.DataFrame(adata.obsm['emb'][:, :2] * 2, index=adata.obs_names, columns=['u', 'v'])",
              f"adata.varm['load'] = np.array({adata.varm['load'].tolist()!r})"]
    if p.bool():
        adata.raw = adata.copy()
        adata.X = adata.X * 3
        lines += ["adata.raw = adata.copy()", "adata.X = adata.X * 3"]
    return lines


def column(adata, key, source, alias):
    """The values ``obs_df`` must return for ``key``, or None when the key is ambiguous or unknown."""
    in_obs = key in adata.obs.columns
    names = pd.Index(alias) if alias is not None else source.var_names
    hits = np.where(names == key)[0]
    if in_obs and len(hits):
        return None
    if in_obs:
        return adata.obs[key].to_numpy()
    if len(hits) != 1:
        return None
    return hits[0]


def obs_df(p, adata):
    n, m = adata.shape
    use_raw = p.bool() and adata.raw is not None
    layer = None if use_raw or p.bool() else "counts"
    symbols = p.bool()
    pool = list(adata.var_names) + list(adata.var["sym"]) + ["group", "depth", "nowhere"]
    keys = [p.pick(pool) for _ in range(p.int(0, 5))]
    okeys = [(name, col) for name, col in [("emb", p.int(0, 2)), ("sparse", p.int(0, 1)), ("frame", p.pick(["u", "v"]))] if p.bool()]
    kw = {"keys": keys, "obsm_keys": okeys}
    if layer:
        if p.bool() or not v1():
            kw["use"] = "layers.counts"
        else:
            kw["layer"] = "counts"
    if use_raw:
        kw["use_raw"] = True
    if symbols:
        kw["gene_symbols"] = "sym"
    harness.note("obs_df", kw)
    harness.code(f"df = sc.get.obs_df(adata, **{kw!r})")
    source = adata.raw if use_raw else adata
    M = scgen.dense(source.X if layer is None else adata.layers[layer]).astype(np.float64)
    alias = list((adata.raw.var if use_raw else adata.var)["sym"]) if symbols else None
    want, ambiguous = {}, []
    for k in keys:
        c = column(adata, k, source, alias)
        if c is None:
            ambiguous.append(k)
        else:
            want[k] = M[:, c] if isinstance(c, (int, np.integer)) else c
    with harness.rejects(strict=True) as r:
        df = sc.get.obs_df(adata, **kw)
    if not r.ok:
        return
    harness.check(not ambiguous, "obs_df answers for a key that names nothing or more than one thing", check="obs_df refuses unclear keys",
                  expected="an error", got=f"columns {list(df.columns)} for keys {ambiguous}",
                  why="A name that is a column and a gene, or a symbol shared by two genes, has two answers; picking one silently plots the wrong values.")
    harness.check(list(df.index) == list(adata.obs_names) and len(df.columns) == len(keys) + len(okeys), "obs_df returns the wrong rows or columns",
                  check="obs_df shape", expected=(n, keys, okeys), got=(list(df.index)[:5], list(df.columns)))
    diffs = []
    for j, k in enumerate(keys):
        got = df.iloc[:, j].to_numpy()
        exp = want[k]
        same = close(got, exp) if np.issubdtype(np.asarray(exp).dtype, np.number) else list(map(str, got)) == list(map(str, exp))
        if not same:
            diffs.append(f"column {k!r}: {list(got)[:8]}, the object holds {list(exp)[:8]}")
    for j, (name, col) in enumerate(okeys):
        got = df.iloc[:, len(keys) + j].to_numpy(float)
        arr = adata.obsm[name]
        exp = arr[col].to_numpy(float) if isinstance(arr, pd.DataFrame) else scgen.dense(arr)[:, col]
        if not close(got, exp):
            diffs.append(f"obsm {name!r} column {col!r}: {list(got)[:8]}, the object holds {list(exp)[:8]}")
    harness.check(not diffs, "obs_df returns other values than the object holds", check="obs_df values", got="; ".join(diffs)[:1500],
                  why="Every plot of gene expression reads its values through this function.")


def var_df(p, adata):
    n, m = adata.shape
    layer = "counts" if p.bool() else None
    pool = list(adata.obs_names[:6]) + ["sym", "length", "nowhere"]
    keys = [p.pick(pool) for _ in range(p.int(0, 5))]
    vkeys = [("load", p.int(0, 1))] if p.bool() else []
    kw = {"keys": keys, "varm_keys": vkeys}
    if layer:
        if not v1() or p.bool():
            kw["use"] = "layers.counts"
        else:
            kw["layer"] = "counts"
    harness.note("var_df", kw)
    harness.code(f"df = sc.get.var_df(adata, **{kw!r})")
    M = scgen.dense(adata.X if layer is None else adata.layers[layer]).astype(np.float64)
    with harness.rejects(strict=True) as r:
        df = sc.get.var_df(adata, **kw)
    if not r.ok:
        return
    unknown = [k for k in keys if k == "nowhere"]
    harness.check(not unknown, "var_df answers for a key that names nothing", check="var_df refuses unknown keys", expected="an error",
                  got=f"columns {list(df.columns)} for keys {unknown}")
    harness.check(list(df.index) == list(adata.var_names) and len(df.columns) == len(keys) + len(vkeys), "var_df returns the wrong rows or columns",
                  check="var_df shape", expected=(m, keys, vkeys), got=(list(df.index)[:5], list(df.columns)))
    diffs = []
    for j, k in enumerate(keys):
        got = df.iloc[:, j].to_numpy()
        if k in adata.var.columns:
            exp = adata.var[k].to_numpy()
            same = list(map(str, got)) == list(map(str, exp)) if k == "sym" else close(got, exp)
        else:
            exp = M[list(adata.obs_names).index(k)]
            same = close(got, exp)
        if not same:
            diffs.append(f"column {k!r}: {list(got)[:8]}, the object holds {list(exp)[:8]}")
    for j, (name, col) in enumerate(vkeys):
        if not close(df.iloc[:, len(keys) + j].to_numpy(float), adata.varm[name][:, col]):
            diffs.append(f"varm {name!r} column {col}")
    harness.check(not diffs, "var_df returns other values than the object holds", check="var_df values", got="; ".join(diffs)[:1500])


def get_pca(p, adata):
    n, m = adata.shape
    if min(n, m) < 3:
        return
    k = p.int(1, min(n, m) - 1)
    harness.code(f"sc.pp.pca(adata, n_comps={k}, rng=0)", "view = sc.get.pca(adata)")
    with harness.rejects(strict=True) as r:
        sc.pp.pca(adata, n_comps=k, rng=0)
        view = sc.get.pca(adata)
    if not r.ok:
        return
    scores = adata.obsm["X_pca" if v1() else "pca"]
    harness.check(view.shape == scores.shape and close(scgen.dense(view.X), scores) and list(view.obs_names) == list(adata.obs_names),
                  "sc.get.pca does not return the PCA coordinates of the cells", check="get.pca coordinates", expected=scores, got=scgen.dense(view.X))
    var = np.asarray(adata.uns["pca"]["variance"], dtype=float)
    cols = [c for c in view.var.columns if c == "variance"]
    if cols:
        harness.check(close(view.var["variance"].to_numpy(float), var), "sc.get.pca lists other variances than uns['pca']", check="get.pca variance",
                      expected=var, got=view.var["variance"].to_numpy(float))


def snapshot(adata):
    """Every array of the object, as dense copies, to tell what a call changed."""
    out = {"X": scgen.dense(adata.X).copy()}
    for name, group in (("layers", adata.layers), ("obsm", adata.obsm), ("varm", adata.varm), ("obsp", adata.obsp)):
        for k, v in group.items():
            if k is not None:
                out[f"{name}.{k}"] = (v.to_numpy() if isinstance(v, pd.DataFrame) else scgen.dense(v)).copy()
    return out


def routing(p, adata):
    n, m = adata.shape
    fn = p.pick(["log1p", "sqrt", "normalize_total", "scale", "pca", "neighbors"])
    harness.feature("routing", fn)
    extra = {}
    if fn == "log1p" and p.bool():
        extra["base"] = p.pick([2, 10])
    if fn == "normalize_total" and p.bool():
        extra["target_sum"] = p.pick([1.0, 1e4, 50.0])
    if fn == "scale":
        extra["zero_center"] = p.bool()
        if p.bool():
            extra["max_value"] = p.pick([1.0, 10.0])
    if fn == "pca":
        if min(n, m) < 3:
            return
        extra = {"n_comps": p.int(1, min(n, m) - 1), "rng": 0, "svd_solver": "full" if p.bool() else "arpack"}
    if fn == "neighbors":
        extra = {"n_neighbors": p.int(2, max(2, min(n - 1, 8))), "rng": 0}
    f = getattr(sc.pp, fn)
    source = "obsm.emb" if fn == "neighbors" else "layers.counts"
    dest = {"pca": "obsm.mine", "neighbors": "obsp.mine"}.get(fn, "layers.mine")
    mode = p.pick(["named", "returned", "legacy"]) if fn not in ("pca", "neighbors") else p.pick(["named", "returned"])
    if mode == "legacy" and (not v1() or fn == "sqrt"):  # sqrt never had a layer argument
        mode = "named"
    harness.note("routing", {"function": fn, "use": source, "out": {"named": dest, "returned": True, "legacy": "layer='counts'"}[mode], **extra})

    # The plain call, on a copy whose main matrix is what `use` points at.
    plain = adata.copy()
    if fn == "neighbors":
        plain_kw = {"use_rep": "emb"} if v1() else {"use": "obsm.emb"}
    else:
        plain.X = adata.layers["counts"].copy()
        plain_kw = {}
    with harness.rejects(strict=True) as r0:
        f(plain, **plain_kw, **extra)
    if not r0.ok:
        return
    if fn == "pca":
        want = plain.obsm["X_pca" if v1() else "pca"]
    elif fn == "neighbors":
        want = plain.obsp["connectivities"]
    else:
        want = plain.X
    want = scgen.dense(want).astype(np.float64)

    before = snapshot(adata)
    target = adata.copy()
    call = {"named": f"sc.pp.{fn}(adata, use={source!r}, out={dest!r}, **{extra!r})", "returned": f"res = sc.pp.{fn}(adata, use={source!r}, out=True, **{extra!r})",
            "legacy": f"sc.pp.{fn}(adata, layer='counts', **{extra!r})"}[mode]
    harness.code(call)
    with harness.rejects(strict=True) as r:
        if mode == "named":
            res = f(target, use=source, out=dest, **extra)
        elif mode == "returned":
            res = f(target, use=source, out=True, **extra)
        else:
            res = f(target, layer="counts", **extra)
    if not r.ok:
        return
    after = snapshot(target)
    if mode == "returned":
        got = res
        for name in ("X", "X_pca", "connectivities"):  # result objects name their main array differently
            if hasattr(got, name):
                got = getattr(got, name)
                break
        if isinstance(got, tuple):
            got = got[0]
        changed = [k for k in before if not close(before[k], after.get(k, np.zeros(0)), rtol=0, atol=0)] + [k for k in after if k not in before]
        harness.check(not changed, f"sc.pp.{fn}(out=True) also changes the object", check=f"{fn} out=True leaves the object", got=changed,
                      why="out=True promises to return the result instead of writing it.")
    elif mode == "named":
        kind, key = dest.split(".")
        store = getattr(target, kind)
        harness.check(key in store, f"sc.pp.{fn}(out={dest!r}) does not write to that place", check=f"{fn} out writes", got=sorted(after))
        got = store[key]
        changed = [k for k in before if not close(before[k], after.get(k, np.zeros(0)), rtol=0, atol=0)]
        harness.check(not changed, f"sc.pp.{fn}(use=..., out={dest!r}) changes another array of the object", check=f"{fn} out leaves the rest", got=changed,
                      why="A function told to write to one place must not overwrite the data it read or X.")
    else:
        got = target.layers["counts"]
        changed = [k for k in before if k != "layers.counts" and not close(before[k], after.get(k, np.zeros(0)), rtol=0, atol=0)]
        harness.check(not changed, f"sc.pp.{fn}(layer='counts') changes another array of the object", check=f"{fn} layer leaves the rest", got=changed)
    got = scgen.dense(got).astype(np.float64)
    tol = dict(rtol=1e-3, atol=1e-4) if fn in ("pca", "neighbors") else dict(rtol=1e-5, atol=1e-6)
    if fn == "pca" and got.shape == want.shape:  # the sign of a component is free
        unique = scgen.distinct(adata.layers["counts"], want.shape[1])
        got, want = np.abs(got)[:, unique], np.abs(want)[:, unique]
    harness.check(close(got, want, **tol), f"sc.pp.{fn} gives another result when the input is named with use= than when it is X",
                  check=f"{fn} use equals the plain call", expected=want, got=got,
                  why="Reading from a layer must run the same calculation as reading from X.")


def aggregate(p, adata):
    n, m = adata.shape
    func = p.pick(["sum", "mean", "count_nonzero"])
    mode = p.pick(["two_columns", "var", "obsm"])
    adata.obs["half"] = pd.Categorical(["x" if i % 2 else "y" for i in range(n)])
    adata.var["kind"] = pd.Categorical([f"k{j % 3}" for j in range(m)])
    harness.code("adata.obs['half'] = pd.Categorical(['x' if i % 2 else 'y' for i in range(adata.n_obs)])",
                 "adata.var['kind'] = pd.Categorical([f'k{j % 3}' for j in range(adata.n_vars)])")
    X = scgen.dense(adata.X).astype(np.float64)
    g = (lambda c: c) if v1() else (lambda c: f"obs.{c}")
    if mode == "two_columns":
        harness.code(f"out = sc.get.aggregate(adata, by={[g('group'), g('half')]!r}, func={func!r})")
        with harness.rejects(strict=True) as r:
            out = sc.get.aggregate(adata, by=[g("group"), g("half")], func=func)
        if not r.ok:
            return
        df = pd.DataFrame(X)
        keys = [adata.obs["group"].astype(str).to_numpy(), adata.obs["half"].astype(str).to_numpy()]
        grouped = (df != 0).groupby(keys).sum() if func == "count_nonzero" else getattr(df.groupby(keys), func)()
        got = pd.DataFrame(scgen.dense(out.layers[func]), index=pd.MultiIndex.from_arrays([out.obs["group"].astype(str), out.obs["half"].astype(str)]))
        diffs = [f"group {idx}: {got.loc[idx].to_numpy().ravel()[:8].tolist()}, pandas gives {row.to_numpy()[:8].tolist()}"
                 for idx, row in grouped.iterrows() if idx not in got.index or not close(got.loc[idx].to_numpy().ravel(), row.to_numpy(), rtol=1e-4)]
        harness.check(not diffs and len(got) == len(grouped), "sc.get.aggregate by two columns differs from pandas groupby", check="aggregate by two columns",
                      got="; ".join(diffs)[:1500] or f"{len(got)} groups, pandas has {len(grouped)}")
    elif mode == "var":
        by = "kind" if v1() else "var.kind"
        harness.code(f"out = sc.get.aggregate(adata, by={by!r}, func={func!r}, axis='var')")
        with harness.rejects(strict=True) as r:
            out = sc.get.aggregate(adata, by=by, func=func, axis="var")
        if not r.ok:
            return
        df = pd.DataFrame(X.T)
        keys = adata.var["kind"].astype(str).to_numpy()
        grouped = (df != 0).groupby(keys).sum() if func == "count_nonzero" else getattr(df.groupby(keys), func)()
        got = scgen.dense(out.layers[func]).astype(float)
        names = [str(x) for x in (out.var["kind"] if "kind" in out.var else out.var_names)]
        want = grouped.loc[names].to_numpy().T if got.shape == (n, len(names)) else grouped.loc[names].to_numpy()
        harness.check(close(got, want, rtol=1e-4), "sc.get.aggregate along var differs from pandas groupby", check="aggregate along var", expected=want, got=got)
    else:
        kw = {"obsm": "emb"} if v1() or p.bool() else {"use": "obsm.emb"}
        harness.code(f"out = sc.get.aggregate(adata, by={g('group')!r}, func={func!r}, **{kw!r})")
        with harness.rejects(strict=True) as r:
            out = sc.get.aggregate(adata, by=g("group"), func=func, **kw)
        if not r.ok:
            return
        df = pd.DataFrame(np.asarray(adata.obsm["emb"], dtype=float))
        keys = adata.obs["group"].astype(str).to_numpy()
        grouped = (df != 0).groupby(keys).sum() if func == "count_nonzero" else getattr(df.groupby(keys), func)()
        got = scgen.dense(out.layers[func]).astype(float)
        names = [str(x) for x in out.obs_names]
        harness.check(got.shape == (len(names), 3) and close(got, grouped.loc[names].to_numpy(), rtol=1e-4), "sc.get.aggregate of an obsm array differs from pandas groupby",
                      check="aggregate obsm", expected=grouped.loc[names].to_numpy() if set(names) <= set(grouped.index) else grouped, got=got)


def rank_df(p, adata):
    if adata.obs["group"].nunique() < 2:
        return
    adata.X = np.log1p(scgen.dense(adata.X))
    with harness.rejects():
        sc.tl.rank_genes_groups(adata, "group" if v1() else "obs.group", method="t-test")
    if "rank_genes_groups" not in adata.uns:
        return
    harness.code("adata.X = np.log1p(adata.X.toarray() if sp.issparse(adata.X) else adata.X)", f"sc.tl.rank_genes_groups(adata, {'group' if v1() else 'obs.group'!r}, method='t-test')")
    res = adata.uns["rank_genes_groups"]
    cats = list(res["names"].dtype.names)
    group = p.pick([None, cats[0], cats[:2], cats])
    kw = {"group": group}
    if p.bool():
        kw["pval_cutoff"] = p.pick([0.05, 0.5, 1.0, 0.0])
    if p.bool():
        kw["log2fc_min"] = p.pick([0.0, -1.0, 1.0])
    if p.bool():
        kw["log2fc_max"] = p.pick([0.0, 1.0, 5.0])
    if p.bool() and adata.var["sym"].is_unique:
        kw["gene_symbols"] = "sym"
    harness.note("rank_genes_groups_df", kw)
    harness.code(f"df = sc.get.rank_genes_groups_df(adata, **{kw!r})")
    with harness.rejects(strict=True) as r:
        df = sc.get.rank_genes_groups_df(adata, **kw)
    if not r.ok:
        return
    wanted = cats if group is None else [group] if isinstance(group, str) else list(group)
    rows = []
    for c in wanted:
        for i in range(len(res["names"][c])):
            adj, lfc = float(res["pvals_adj"][c][i]), float(res["logfoldchanges"][c][i])
            if "pval_cutoff" in kw and not adj < kw["pval_cutoff"]:
                continue
            if "log2fc_min" in kw and not lfc > kw["log2fc_min"]:
                continue
            if "log2fc_max" in kw and not lfc < kw["log2fc_max"]:
                continue
            rows.append((c, str(res["names"][c][i]), float(res["scores"][c][i])))
    got_groups = list(df["group"].astype(str)) if "group" in df.columns else [wanted[0]] * len(df)
    got = list(zip(got_groups, df["names"].astype(str), df["scores"].astype(float)))
    same = len(got) == len(rows) and all(a[0] == b[0] and a[1] == b[1] and (a[2] == b[2] or abs(a[2] - b[2]) <= 1e-5 * (1 + abs(b[2])) or (a[2] != a[2] and b[2] != b[2]))
                                         for a, b in zip(got, rows))
    harness.check(same, "rank_genes_groups_df does not list the genes of uns that pass its cutoffs", check="rank_genes_groups_df rows",
                  expected=rows[:20], got=got[:20], why="Marker gene tables in papers are made with this function.")
    if "gene_symbols" in kw and len(df):
        lookup = dict(zip(adata.var_names, adata.var["sym"]))
        harness.check(list(df["sym"].astype(str)) == [lookup[g] for g in df["names"]], "rank_genes_groups_df pairs a gene with another gene's symbol",
                      check="rank_genes_groups_df symbols", expected=[lookup[g] for g in df["names"]][:20], got=list(df["sym"])[:20])


GENE_TABLE = pd.DataFrame({
    "ensembl_gene_id": [f"ENSG{i:04d}" for i in range(8)],
    "external_gene_name": ["MT-CO1", "MT-ND1", "ACTB", "GAPDH", "TP53", "MT-CYB", "ACTB", "XIST"],
    "chromosome_name": ["MT", "MT", "7", "12", "17", "MT", "HSCHR7_ALT", "X"],
    "start_position": [10, 50, 100, 200, 300, 400, 500, 600],
    "end_position": [40, 90, 180, 290, 390, 480, 590, 690],
})


class _Online:
    """Stand-ins for the pybiomart and gprofiler packages: they answer from a local table and record each call."""

    def __init__(self):
        self.calls = []
        online = self

        class Dataset:
            def __init__(self, name):
                self.name = name

            def query(self, attributes=None, filters=None, use_attr_names=False):
                online.calls.append(("query", self.name, list(attributes), filters, use_attr_names))
                rows = GENE_TABLE
                for key, value in (filters or {}).items():
                    rows = rows[rows[key].isin(value if isinstance(value, list) else [value])]
                return rows[list(attributes)].reset_index(drop=True)

        class Datasets(dict):
            def __missing__(self, name):
                return Dataset(name)

        class Server:
            def __init__(self, host, use_cache=True):
                online.calls.append(("server", host, use_cache))
                self.marts = {"ENSEMBL_MART_ENSEMBL": types.SimpleNamespace(datasets=Datasets())}

        class GProfiler:
            def __init__(self, user_agent=None, return_dataframe=False):
                online.calls.append(("gprofiler", user_agent, return_dataframe))

            def profile(self, query, organism="hsapiens", **kwargs):
                online.calls.append(("profile", query, organism, kwargs))
                return pd.DataFrame({"query": ["all"], "size": [len(query)]})

        self.modules = {"pybiomart": types.SimpleNamespace(Server=Server), "gprofiler": types.SimpleNamespace(GProfiler=GProfiler)}

    def __enter__(self):
        self.saved = {name: sys.modules.get(name) for name in self.modules}
        sys.modules.update(self.modules)
        return self

    def __exit__(self, *exc):
        for name, module in self.saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def online_queries(p, adata):
    """``sc.queries`` against local stand-ins for BioMart and g:Profiler: no request leaves the machine."""
    why = "These queries name the genes that later steps filter or test. A query that asks the service for another organism, attribute or gene list returns the wrong genes without an error."
    org = p.pick(["hsapiens", "mmusculus", "drerio"])
    host = p.pick(["www.ensembl.org", "grch37.ensembl.org"])
    cache = p.bool()
    kind = p.pick(["annotations", "mitochondrial", "coordinates", "simple", "enrich list", "enrich mapping", "enrich adata", "enrich refused"])
    harness.feature("online query", kind)
    harness.note("online query", dict(kind=kind, org=org, host=host, use_cache=cache))
    with _Online() as online, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "annotations":
            attrs = [a for a in GENE_TABLE.columns if p.bool()] or ["ensembl_gene_id"]
            harness.code(f"df = sc.queries.biomart_annotations({org!r}, {attrs!r}, host={host!r}, use_cache={cache})")
            df = sc.queries.biomart_annotations(org, attrs, host=host, use_cache=cache)
            want = GENE_TABLE[attrs]
            harness.check(list(df.columns) == attrs and df.equals(want), "biomart_annotations returns other columns or rows than the service sent", check="queries: annotations table",
                          expected=attrs, got=list(df.columns), why=why)
        elif kind == "mitochondrial":
            attr = p.pick(["external_gene_name", "ensembl_gene_id"])
            chromosome = p.pick(["MT", "X", "M"])
            harness.code(f"df = sc.queries.mitochondrial_genes({org!r}, attrname={attr!r}, host={host!r}, use_cache={cache}, chromosome={chromosome!r})")
            df = sc.queries.mitochondrial_genes(org, attrname=attr, host=host, use_cache=cache, chromosome=chromosome)
            want = list(GENE_TABLE.loc[GENE_TABLE["chromosome_name"] == chromosome, attr])
            harness.check(list(df.columns) == [attr] and list(df[attr]) == want, "mitochondrial_genes does not return the genes of the chromosome asked for", check="queries: mitochondrial genes",
                          expected=want, got=df.to_dict("list"), why=why)
        elif kind == "coordinates":
            gene = p.pick(["ACTB", "TP53", "NONE"])
            exclude = p.pick([(), ("HSCHR7_ALT",), ("7", "17")])
            harness.code(f"df = sc.queries.gene_coordinates({org!r}, {gene!r}, chr_exclude={exclude!r}, host={host!r}, use_cache={cache})")
            df = sc.queries.gene_coordinates(org, gene, chr_exclude=exclude, host=host, use_cache=cache)
            rows = GENE_TABLE[(GENE_TABLE["external_gene_name"] == gene) & ~GENE_TABLE["chromosome_name"].isin(exclude)]
            harness.check(list(df["start_position"]) == list(rows["start_position"]) and list(df["chromosome_name"]) == list(rows["chromosome_name"]),
                          "gene_coordinates returns the position of another gene, or of an excluded chromosome", check="queries: gene coordinates", expected=rows.to_dict("list"),
                          got=df.to_dict("list"), why=why)
        elif kind == "simple":
            attrs = p.pick(["ensembl_gene_id", ("ensembl_gene_id", "chromosome_name"), 7])
            harness.code(f"df = sc.queries._queries.simple_query({org!r}, {attrs!r}, host={host!r}, use_cache={cache})")
            with harness.rejects(TypeError, strict=True) as r:
                df = sc.queries._queries.simple_query(org, attrs, host=host, use_cache=cache)
            harness.check(r.ok == (attrs != 7), "simple_query accepts attributes that are neither a name nor a list of names, or refuses a valid one", check="queries: attribute type",
                          expected=attrs != 7, got=r.ok, why=why)
            if r.ok:
                listed = [attrs] if isinstance(attrs, str) else list(attrs)
                harness.check(list(df.columns) == listed, "simple_query returns other columns than the attributes asked for", check="queries: simple query columns", expected=listed,
                              got=list(df.columns), why=why)
        elif kind.startswith("enrich"):
            genes = [str(g) for g in adata.var_names[: p.int(1, adata.n_vars)]]
            extra = {"all_results": True} if p.bool() else {}
            if kind == "enrich refused":
                harness.code(f"sc.queries.enrich({genes!r}, org={org!r}, gprofiler_kwargs={{'organism': 'hsapiens'}})")
                with harness.rejects(ValueError, strict=True) as r:
                    sc.queries.enrich(genes, org=org, gprofiler_kwargs={"organism": "hsapiens"})
                harness.check(not r.ok and not any(call[0] == "profile" for call in online.calls), "enrich accepts an organism inside gprofiler_kwargs, which would override org",
                              check="queries: organism only through org", expected="ValueError", got=online.calls, why=why)
                return
            if kind == "enrich adata":
                if adata.obs["group"].nunique() < 2:
                    return
                adata.X = np.log1p(scgen.dense(adata.X))
                with harness.rejects():
                    sc.tl.rank_genes_groups(adata, "group" if v1() else "obs.group", method="t-test")
                if "rank_genes_groups" not in adata.uns:
                    return
                group = str(adata.uns["rank_genes_groups"]["names"].dtype.names[0])
                cutoff = p.pick([1.1, 0.5, 0.05])
                symbols = "sym" if p.bool() and adata.var["sym"].is_unique else None
                harness.code(f"sc.tl.rank_genes_groups(adata, 'group', method='t-test')", f"sc.queries.enrich(adata, {group!r}, org={org!r}, pval_cutoff={cutoff}, gene_symbols={symbols!r})")
                with harness.rejects(strict=True) as r:
                    sc.queries.enrich(adata, group, org=org, pval_cutoff=cutoff, gene_symbols=symbols, gprofiler_kwargs=extra)
                if not r.ok:
                    return
                table = sc.get.rank_genes_groups_df(adata, group=group, pval_cutoff=cutoff)
                container = list(table["names"].dropna())
                if symbols:
                    container = list(adata.var["sym"][container])
            elif kind == "enrich mapping":
                container = {"first": genes, "second": genes[:1]}
                harness.code(f"sc.queries.enrich({container!r}, org={org!r}, gprofiler_kwargs={extra!r})")
                sc.queries.enrich(container, org=org, gprofiler_kwargs=extra)
            else:
                container = genes
                harness.code(f"sc.queries.enrich({container!r}, org={org!r}, gprofiler_kwargs={extra!r})")
                sc.queries.enrich(container, org=org, gprofiler_kwargs=extra)
            sent = [call for call in online.calls if call[0] == "profile"]
            harness.check(len(sent) == 1 and sent[0][1] == container and sent[0][2] == org and sent[0][3] == extra,
                          "enrich sends another gene list, organism or option to g:Profiler than it was given", check=f"queries: {kind} request", expected=(container, org, extra),
                          got=sent, why=why)
            harness.check(("gprofiler", "scanpy", True) in online.calls, "enrich does not ask g:Profiler for a table", check="queries: enrich asks for a table", expected=("scanpy", True),
                          got=online.calls[:1], why=why)
            return
        servers = [call for call in online.calls if call[0] == "server"]
        queries = [call for call in online.calls if call[0] == "query"]
        if queries:
            harness.check(servers == [("server", host, cache)] and all(call[1] == f"{org}_gene_ensembl" and call[4] is True for call in queries),
                          "A BioMart query goes to another host, cache setting or organism than it was given", check="queries: host, cache and organism", expected=(host, cache, org),
                          got=(servers, [call[1] for call in queries]), why=why)


def selections(p, adata):
    from anndata.acc import A

    n, m = adata.shape
    if n < 5 or m < 4:
        return
    fn = p.pick(["pca", "scale", "refusals"])
    dim, size = ("obs", n) if fn == "scale" else ("var", m)
    flags = np.array([p.bool() for _ in range(size)])
    flags[: 3] = True  # enough cells or genes inside the mask
    frame = adata.obs if dim == "obs" else adata.var
    frame["flag"] = flags
    frame["number"] = np.arange(size)
    adata.X = scgen.dense(adata.X).astype(np.float64)
    harness.code(f"adata.{dim}['flag'] = {flags.tolist()!r}", "adata.X = np.asarray(adata.X.todense() if sp.issparse(adata.X) else adata.X, dtype=float)")
    legacy = f"mask_{dim}"
    forms = {"text": {"mask": f"{dim}.flag"}, "accessor": {"mask": getattr(A, dim)["flag"]}, "array": {"mask": flags.copy()}, "legacy": {legacy: "flag"}, "legacy array": {legacy: flags.copy()}}
    if fn == "refusals":
        target = p.pick([sc.pp.pca, sc.pp.scale])
        dim = "var" if target is sc.pp.pca else "obs"
        other = "obs" if dim == "var" else "var"
        frame, size = (adata.var, m) if dim == "var" else (adata.obs, n)
        frame["flag"], frame["number"] = np.array([True] * 3 + [False] * (size - 3)), np.arange(size)
        getattr(adata, other)["elsewhere"] = True
        bad = {
            "mask and its legacy spelling together": ({"mask": f"{dim}.flag", f"mask_{dim}": "flag"}, TypeError),
            "a mask of another length": ({"mask": np.ones(size + 1, dtype=bool)}, ValueError),
            "a mask column that does not exist": ({"mask": f"{dim}.missing"}, ValueError),
            "a legacy mask column that does not exist": ({f"mask_{dim}": "missing"}, ValueError),
            "a mask column of numbers": ({"mask": f"{dim}.number"}, ValueError),
            "a mask column of the other axis": ({"mask": f"{other}.elsewhere"}, ValueError),
            "use together with layer": ({"use": "layers.counts", "layer": "counts"}, TypeError),
            "use that names an annotation column": ({"use": getattr(A, dim)["flag"]}, TypeError),
            "use that is not an accessor path": ({"use": "counts"}, ValueError),
        }
        name = p.pick(sorted(bad))
        kw, error = bad[name]
        harness.note("refusal", f"sc.pp.{target.__name__} with {name}")
        harness.code(f"sc.pp.{target.__name__}(adata, **{kw!r})")
        before = snapshot(adata)
        with harness.rejects(error) as r:
            target(adata, **kw)
        harness.check(not r.ok, f"sc.pp.{target.__name__} accepts {name}", check="mask and use refusals", expected=error.__name__, got="accepted", priority=harness.LOW)
        after = snapshot(adata)
        changed = [k for k in before if not close(before[k], after.get(k, np.zeros(0)), rtol=0, atol=0)]
        harness.check(not changed, f"sc.pp.{target.__name__} changes the object before it refuses {name}", check="refused call leaves the object", got=changed)
        return
    form = p.pick(sorted(forms))
    if "legacy" in form and not v1():
        form = "text"
    harness.feature("mask form", fn, form)
    extra = {"n_comps": p.int(1, 2), "rng": 0, "svd_solver": "full"} if fn == "pca" else {"zero_center": p.bool()}
    f = getattr(sc.pp, fn)
    harness.code(f"sc.pp.{fn}(adata, **{dict(forms[form], **extra)!r})")
    ref, got = adata.copy(), adata.copy()
    with harness.rejects(strict=True) as r0:
        f(ref, mask=flags.copy(), **extra)
    with harness.rejects(strict=True) as r:
        f(got, **forms[form], **extra)
    if not (r0.ok and r.ok):
        harness.check(r0.ok == r.ok, f"sc.pp.{fn} accepts the mask as {form} but not as a boolean array, or the reverse", check="mask forms: accepted alike",
                      expected=f"array: {'ok' if r0.ok else r0.error!r}", got=f"{form}: {'ok' if r.ok else r.error!r}")
        return
    why = "A mask restricts a calculation to chosen genes or cells; every way to name the same mask must select the same ones."
    if fn == "pca":
        key = "X_pca" if v1() else "pca"
        loadings_key = "PCs" if v1() else "pca"
        unique = scgen.distinct(scgen.dense(adata.X)[:, flags], ref.obsm[key].shape[1])

        def same(a, b):
            return a.shape == b.shape and close(np.abs(a)[:, unique], np.abs(b)[:, unique], rtol=1e-4, atol=1e-6)

        harness.check(same(got.obsm[key], ref.obsm[key]), f"sc.pp.pca gives other coordinates for the mask as {form} than as a boolean array",
                      check="mask forms: same result", expected=ref.obsm[key], got=got.obsm[key], why=why)
        loadings = np.asarray(got.varm[loadings_key])
        harness.check(not np.any(loadings[~flags]) and loadings.shape[0] == m, "sc.pp.pca gives a gene outside the mask a loading that is not zero", check="pca mask: loadings outside the mask",
                      expected="zero rows for the genes outside the mask", got=loadings[~flags], why=why)
        alone = adata[:, flags].copy()
        with harness.rejects(strict=True) as r1:
            sc.pp.pca(alone, **extra)
        if r1.ok:
            harness.check(same(got.obsm[key], alone.obsm[key]), "sc.pp.pca with a mask differs from sc.pp.pca of the masked genes alone",
                          check="pca mask: equals the subset", expected=alone.obsm[key], got=got.obsm[key], why=why)
        return
    X0 = np.asarray(adata.X)
    harness.check(close(got.X, ref.X), f"sc.pp.scale gives another result for the mask as {form} than as a boolean array", check="mask forms: same result", expected=ref.X, got=got.X, why=why)
    harness.check(close(np.asarray(got.X)[~flags], X0[~flags], rtol=0, atol=0), "sc.pp.scale changes cells outside the mask", check="scale mask: cells outside the mask",
                  expected=X0[~flags], got=np.asarray(got.X)[~flags], why=why)
    alone = adata[flags].copy()
    with harness.rejects(strict=True) as r1:
        sc.pp.scale(alone, **extra)
    if r1.ok:
        harness.check(close(np.asarray(got.X)[flags], alone.X), "sc.pp.scale with a mask differs from sc.pp.scale of the masked cells alone", check="scale mask: equals the subset",
                      expected=alone.X, got=np.asarray(got.X)[flags], why=why)


FUNCTIONS = [obs_df, var_df, get_pca, routing, aggregate, rank_df, online_queries, selections]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    preset = harness.setting("preset", p.pick(["scanpy-v1", "scanpy-v2-preview"]), "scanpy-v1")
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    adata, lines = scgen.adata(p, groups=True, min_n=4, max_n=30, min_m=2, max_m=12)
    lines += enrich(p, adata)
    harness.code(*lines, f"sc.settings.preset = {preset!r}", imports=scgen.IMPORTS)
    harness.note("data", f"{adata.n_obs} cells x {adata.n_vars} genes, {type(adata.X).__name__}, raw: {adata.raw is not None}, obs columns {list(adata.obs.columns)}")
    old = scgen.preset()
    scgen.use_preset(preset)
    try:
        fn(p, adata)
    finally:
        scgen.use_preset(old)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: scgen.seeds(2, len(FUNCTIONS)))
