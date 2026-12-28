#!/usr/bin/env python3
"""Fuzz scanpy's clustering, aggregation, gene scoring and spatial statistics.

Each input draws expression data with a grouping, the settings preset, and one of:

1. ``sc.get.aggregate`` (sum, mean, count_nonzero, var, median; ``dof``, ``layer``, ``mask``,
   ``axis``, dense or sparse) vs ``pandas.DataFrame.groupby``.
2. ``sc.tl.leiden`` (``flavor``, ``resolution``, ``n_iterations``, ``restrict_to``, weights):
   every cell gets a label, clusters are connected in the graph, the same seed gives the same
   clusters, and ``restrict_to`` leaves the other cells' clusters alone.
   ``sc.tl.louvain`` with the igraph method: every cell gets a label, the same seed gives the same
   clusters, and ``restrict_to`` keeps the other groups.
3. ``sc.tl.paga``: group connectivities are symmetric, in [0, 1], groups x groups; the tree has no
   more edges than groups minus one.
4. ``sc.tl.dendrogram``: each category appears once in the order; correlations are symmetric
   with a unit diagonal.
5. ``sc.tl.score_genes``: adding the same number to every value leaves the scores unchanged.
6. ``sc.metrics.morans_i`` and ``gearys_c`` vs their formulas on the neighbor graph;
   ``sc.metrics.confusion_matrix`` vs ``pandas.crosstab``.
7. ``sc.tl.marker_gene_overlap`` (overlap count, overlap coefficient, Jaccard; normalization; markers
   by number or by adjusted p-value) vs set arithmetic, and its documented refusals.
8. The ``out`` argument of seven tools: ``out=True`` returns the result and leaves the object
   alone, an accessor names the one place of the result, and a place of the wrong kind is refused.
9. Functions with several results (``scale``, ``normalize_total``, ``pca``, ``calculate_qc_metrics``,
   ``neighbors``, ``dpt``, ``score_genes_cell_cycle``): ``out`` as a mapping from result name to
   place writes exactly the named results with the values of ``out=True``; one accessor names the
   first result; the documented refusals. ``paga`` and ``dendrogram`` at a named place in ``uns``.
10. About eighty calls that Scanpy documents as refused, across preprocessing, tools, neighbors, reading
    and writing: each one raises the documented error type with the documented message.
"""

import os
import shutil
import tempfile
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

import scgen  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
scgen.warm_up()


def close(a, b, rtol=1e-4, atol=1e-6):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def v1():
    return scgen.preset() == "scanpy-v1"


def aggregate(p, adata):
    funcs = [f for f in ["sum", "mean", "count_nonzero", "var", "median"] if p.bool()] or ["sum"]
    dof = harness.setting("dof", p.pick([1, 0, 2]), 1)
    use_mask = p.bool()
    mask = np.array([p.bool() for _ in range(adata.n_obs)]) if use_mask else None
    kw = {"func": funcs, "dof": dof}
    if mask is not None:
        kw["mask"] = mask
    harness.note("aggregate", {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in kw.items()})
    harness.code(f"out = sc.get.aggregate(adata, by={'group'!r}, **{ {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in kw.items()}!r})")
    with harness.rejects(strict=True) as r:
        out = sc.get.aggregate(adata, by="group" if v1() else "obs.group", **kw)
    if not r.ok:
        return
    X = scgen.dense(adata.X).astype(np.float64)
    df = pd.DataFrame(X, columns=adata.var_names)
    labels = adata.obs["group"]
    keep = mask if mask is not None else np.ones(adata.n_obs, bool)
    g = df[keep].groupby(labels[keep].to_numpy(), observed=True)
    ref = {"sum": g.sum(), "mean": g.mean(), "count_nonzero": (df[keep] != 0).groupby(labels[keep].to_numpy(), observed=True).sum(),
           "var": g.var(ddof=dof), "median": g.median()}
    diffs = []
    names = [str(x) for x in out.obs_names]
    for f in funcs:
        got = pd.DataFrame(scgen.dense(out.layers[f]), index=names, columns=out.var_names)
        want = ref[f]
        want.index = [str(x) for x in want.index]
        for grp in want.index:
            if grp not in got.index:
                diffs.append(f"{f}: group {grp!r} missing from the result")
                continue
            if not close(want.loc[grp].to_numpy(), got.loc[grp].to_numpy(), rtol=1e-4, atol=1e-6):
                diffs.append(f"{f} of group {grp!r}: {np.round(got.loc[grp].to_numpy(), 5).tolist()}, pandas gives {np.round(want.loc[grp].to_numpy(), 5).tolist()}")
                break
    harness.check(not diffs, "sc.get.aggregate differs from pandas groupby", check="aggregate vs pandas", expected="pandas groupby",
                  got="; ".join(diffs)[:1500], why="Pseudobulk sums and means feed differential expression between conditions.")


def graph(adata, k):
    sc.pp.neighbors(adata, n_neighbors=k, use_rep="X", rng=0)
    harness.code(f"sc.pp.neighbors(adata, n_neighbors={k}, use_rep='X', rng=0)")


def leiden(p, adata):
    graph(adata, min(p.int(2, 10), adata.n_obs))
    kw = {"resolution": harness.setting("resolution", p.pick([1.0, 0.1, 0.5, 2.0, 5.0, 0.0]), 1.0)}
    flavor = harness.setting("flavor", p.pick(["leidenalg", "igraph", "networkit"]), "leidenalg")
    kw["flavor"] = flavor
    kw["n_iterations"] = harness.setting("n_iterations", p.pick([-1, 2, 1]), -1)
    if flavor == "igraph":
        kw["directed"] = False
    if flavor == "networkit":
        kw["n_jobs"] = 1  # NetworKit repeats a result bit for bit only on one thread (documented)
        if p.bool():
            kw["directed"] = False
        refused = p.pick([None, None, None, {"directed": True}, {"partition_type": object}])
        if refused:
            harness.code(f"sc.tl.leiden(adata, flavor='networkit', copy=True, **{refused!r})")
            with harness.rejects(ValueError) as r0:
                sc.tl.leiden(adata, flavor="networkit", copy=True, **refused)
            harness.check(not r0.ok, f"leiden with the networkit flavor accepts {next(iter(refused))}, which it documents as refused",
                          check="leiden networkit refusal", expected="ValueError", got="clusters", priority=harness.LOW)
    kw["use_weights"] = harness.setting("use_weights", p.bool(), True)
    restrict = p.bool() and len(adata.obs["group"].cat.categories) > 1
    if restrict:
        sub = [adata.obs["group"].cat.categories[0]]
        kw["restrict_to"] = ("group" if v1() else "obs.group", sub)
    seed = p.int(0, 5)
    harness.note("leiden", kw)
    harness.code(f"out = sc.tl.leiden(adata, rng={seed}, copy=True, **{kw!r})")
    with harness.rejects(strict=True) as r:
        out = sc.tl.leiden(adata, rng=seed, copy=True, **kw)
    if not r.ok:
        return
    col = "leiden_R" if restrict else "leiden"  # restrict_to stores its result under leiden_R (documented)
    lab = out.obs[col]
    harness.check(lab.notna().all(), "leiden leaves cells without a cluster", check="leiden labels every cell", got=lab.tolist())
    A = out.obsp["connectivities"]
    if not restrict and kw["n_iterations"] == -1 and flavor == "leidenalg":
        bad = []
        for c in lab.unique():
            idx = np.where(lab.to_numpy() == c)[0]
            ncomp, _ = connected_components(A[idx][:, idx], directed=False)
            if ncomp > 1:
                bad.append(f"cluster {c!r} ({len(idx)} cells) falls apart into {ncomp} pieces")
        harness.check(not bad, "leiden returns a cluster that is not connected in the neighbor graph", check="leiden clusters connected",
                      expected="connected clusters (the Leiden algorithm guarantees it)", got="; ".join(bad),
                      why="A disconnected cluster lumps unrelated cells into one cell type.")
    if flavor == "networkit" and not restrict:
        names = sorted(map(int, lab.cat.categories))
        harness.check(names == list(range(len(names))) and lab.nunique() == len(names),
                      "leiden with the networkit flavor names its clusters with gaps, or keeps a cluster without cells", check="leiden networkit names",
                      expected=list(range(lab.nunique())), got=names, priority=harness.LOW)
    out2 = sc.tl.leiden(adata, rng=seed, copy=True, **kw)
    harness.check(list(out2.obs[col]) == list(lab), "leiden gives different clusters for the same seed", check="leiden reproducible",
                  expected=list(lab), got=list(out2.obs[col]))
    if restrict:
        other = ~adata.obs["group"].isin(kw["restrict_to"][1]).to_numpy()
        before = adata.obs["group"].astype(str).to_numpy()[other]
        after = lab.astype(str).to_numpy()[other]
        harness.check(list(before) == list(after), "leiden(restrict_to=...) changes the labels of cells outside the restricted groups",
                      check="leiden restrict_to", expected=list(before), got=list(after))
    if p.bool():
        louvain(p, adata, seed)


def louvain(p, adata, seed):
    """The older clustering function, with the method that igraph ships."""
    kw = {"flavor": "igraph", "directed": p.bool(), "use_weights": p.bool()}
    restrict = p.bool() and len(adata.obs["group"].cat.categories) > 1
    if restrict:
        kw["restrict_to"] = ("group", [adata.obs["group"].cat.categories[0]])
    if p.bool():
        kw["key_added"] = "older"
    harness.feature("louvain", "restricted" if restrict else "all cells")
    harness.note("louvain", kw)
    harness.code(f"out = sc.tl.louvain(adata, random_state={seed}, copy=True, **{kw!r})")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with harness.rejects(strict=True) as r:
            out = sc.tl.louvain(adata, random_state=seed, copy=True, **kw)
        if not r.ok:
            return
        again = sc.tl.louvain(adata, random_state=seed, copy=True, **kw)
    col = kw.get("key_added", "louvain") + ("_R" if restrict and "key_added" not in kw else "")
    harness.check(col in out.obs, "louvain does not store its labels under the documented name", check="louvain stores its labels", expected=col, got=sorted(out.obs.columns))
    if col not in out.obs:
        return
    lab = out.obs[col]
    harness.check(lab.notna().all() and len(lab) == adata.n_obs, "louvain leaves cells without a cluster", check="louvain labels every cell", got=lab.tolist())
    harness.check(list(again.obs[col]) == list(lab), "louvain gives different clusters for the same seed", check="louvain reproducible", expected=list(lab), got=list(again.obs[col]),
                  why="A clustering that changes between runs with one seed cannot be reproduced in a paper.")
    harness.check(out.uns[col]["params"]["random_state"] == seed, "louvain stores another seed than the caller gave", check="louvain stores its parameters", expected=seed,
                  got=out.uns[col]["params"])
    if restrict:
        other = ~adata.obs["group"].isin(kw["restrict_to"][1]).to_numpy()
        before = adata.obs["group"].astype(str).to_numpy()[other]
        after = lab.astype(str).to_numpy()[other]
        harness.check(list(before) == list(after), "louvain(restrict_to=...) changes the labels of cells outside the restricted groups", check="louvain restrict_to",
                      expected=list(before), got=list(after), why="Reclustering one cell type must not rename the other cell types.")


def paga(p, adata):
    neighbors = min(p.int(2, 10), adata.n_obs)
    graph(adata, neighbors)
    model = harness.setting("model", p.pick(["v1.2", "v1.0"]), "v1.2")
    harness.code(f"sc.tl.paga(adata, groups={'group' if v1() else 'obs.group'!r}, model={model!r})")
    with harness.rejects(strict=True) as r:
        sc.tl.paga(adata, groups="group" if v1() else "obs.group", model=model)
    if not r.ok:
        return
    C = scgen.dense(adata.uns["paga"]["connectivities"]).astype(float)
    T = scgen.dense(adata.uns["paga"]["connectivities_tree"]).astype(float)
    k = len(adata.obs["group"].cat.categories)
    diffs = []
    if C.shape != (k, k):
        diffs.append(f"connectivities shape {C.shape}, {k} groups")
    if not close(C, C.T, atol=1e-6):
        diffs.append("connectivities are not symmetric")
    # v1.0 divides the number of edges between two groups by k * sqrt(n_i * n_j) and has no upper limit of 1: groups whose cells have
    # nearly all neighbors in the other group exceed it. Compare with this formula instead.
    top = 1.0
    if model == "v1.0" and C.shape == (k, k):
        member = (adata.obs["group"].cat.codes.to_numpy()[:, None] == np.arange(k)).astype(float)
        edges = member.T @ (scgen.dense(adata.obsp["connectivities"]) != 0) @ member
        sizes = member.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            top = np.where(np.eye(k, dtype=bool), 0, edges / (neighbors * np.sqrt(np.outer(sizes, sizes))))
    if C.size and adata.obs["group"].value_counts().min() >= 5 and (np.nanmin(C) < -1e-9 or np.any(C > top + 1e-6) or not np.all(np.isfinite(C))):
        diffs.append(f"connectivities {'outside [0, 1]' if model == 'v1.2' else 'above the formula of v1.0'}: {np.round(C, 4).tolist()}")
    if (T != 0).sum() > max(k - 1, 0):
        diffs.append(f"the tree has {(T != 0).sum()} edges for {k} groups")
    harness.check(not diffs, "sc.tl.paga: " + (diffs[0] if diffs else ""), check="paga graph", got="; ".join(diffs),
                  why="PAGA graphs are read as lineage relationships between cell types.")


def dendrogram(p, adata):
    if len(adata.obs["group"].cat.categories) < 2:
        return
    cor = harness.setting("cor_method", p.pick(["pearson", "kendall", "spearman"]), "pearson")
    link = harness.setting("linkage_method", p.pick(["complete", "average", "single", "ward", "weighted", "centroid", "median"]), "complete")
    harness.code(f"d = sc.tl.dendrogram(adata, {'group' if v1() else 'obs.group'!r}, use_rep='X', cor_method={cor!r}, linkage_method={link!r}, inplace=False)")
    with harness.rejects(strict=True) as r:
        d = sc.tl.dendrogram(adata, "group" if v1() else "obs.group", use_rep="X", cor_method=cor, linkage_method=link, inplace=False)
    if not r.ok:
        return
    cats = list(adata.obs["group"].cat.categories)
    order = list(d["categories_ordered"])
    M = np.asarray(d["correlation_matrix"], dtype=float)
    diffs = []
    if sorted(order) != sorted(cats):
        diffs.append(f"categories_ordered {order}, categories {cats}")
    if not close(M, M.T, atol=1e-9) or not close(np.diag(M)[np.isfinite(np.diag(M))], np.ones(np.isfinite(np.diag(M)).sum()), atol=1e-6):
        diffs.append(f"correlation matrix is not symmetric with a unit diagonal: {np.round(M, 4).tolist()}")
    harness.check(not diffs, "sc.tl.dendrogram: " + (diffs[0] if diffs else ""), check="dendrogram", got="; ".join(diffs))


def score_genes(p, adata):
    X = scgen.dense(adata.X).astype(np.float64)
    adata.X = X
    genes = [g for g in adata.var_names if p.bool()] or [adata.var_names[0]]
    shift = p.pick([1.0, 5.0, 0.5])
    kw = {"ctrl_size": p.int(1, 50), "n_bins": max(p.int(1, 30), 2)}
    seed = p.int(0, 5)
    harness.note("score_genes", {"gene_list": genes, "shift": shift, **kw})
    harness.code("adata.X = adata.X.toarray() if sp.issparse(adata.X) else adata.X", f"a = sc.tl.score_genes(adata, {genes!r}, rng={seed}, copy=True, **{kw!r})", "b = adata.copy()", f"b.X = b.X + {shift}",
                 f"b = sc.tl.score_genes(b, {genes!r}, rng={seed}, copy=True, **{kw!r})")
    with harness.rejects(strict=True) as r:
        a = sc.tl.score_genes(adata, genes, rng=seed, copy=True, **kw)
    if not r.ok:
        return
    means = np.sort(X.mean(0))
    if np.any(np.diff(means) < 1e-6 * (1 + means[-1])):
        return  # the control genes come from bins of the mean, and rounding decides how equal means are ordered
    b = adata.copy()
    b.X = X + shift
    with harness.rejects(strict=True) as r2:
        b = sc.tl.score_genes(b, genes, rng=seed, copy=True, **kw)
    if r2.ok:
        s1, s2 = a.obs["score"].to_numpy(float), b.obs["score"].to_numpy(float)
        harness.check(close(s1, s2, rtol=1e-6, atol=1e-6), "score_genes changes when the same number is added to every value",
                      check="score_genes shift invariant", expected=np.round(s1, 5).tolist(), got=np.round(s2, 5).tolist(),
                      why="A gene score is a difference of means; a shared offset cancels out, so the score must not move.")


def metrics(p, adata):
    which = p.pick(["morans_i", "gearys_c", "confusion_matrix"])
    if which == "confusion_matrix":
        a = [p.pick(["x", "y", "z"]) for _ in range(adata.n_obs)]
        b = [p.pick(["u", "v"]) for _ in range(adata.n_obs)]
        norm = p.bool()
        harness.code(f"cm = sc.metrics.confusion_matrix({a!r}, {b!r}, normalize={norm})")
        cm = sc.metrics.confusion_matrix(a, b, normalize=norm)
        want = pd.crosstab(pd.Series(a, name="orig"), pd.Series(b, name="new"))
        if norm:
            want = want.div(want.sum(1), axis=0)
        got = cm.reindex(index=want.index, columns=want.columns)
        harness.check(close(want.to_numpy(), got.to_numpy()), "sc.metrics.confusion_matrix differs from pandas.crosstab", check="confusion_matrix",
                      expected=want.round(4).to_dict(), got=cm.round(4).to_dict())
        return
    graph(adata, min(p.int(2, 10), adata.n_obs))
    W = adata.obsp["connectivities"].astype(np.float64)
    X = scgen.dense(adata.X).astype(np.float64).T  # genes x cells
    harness.code(f"v = sc.metrics.{which}(adata.obsp['connectivities'], adata.X.T.toarray() if sp.issparse(adata.X) else adata.X.T)")
    with harness.rejects(strict=True) as r:
        got = np.atleast_1d(getattr(sc.metrics, which)(adata.obsp["connectivities"], X))
    if not r.ok:
        return
    Wd = scgen.dense(W)
    n, S0 = Wd.shape[0], Wd.sum()
    want = []
    for x in X:
        z = x - x.mean()
        den = (z ** 2).sum()
        with np.errstate(all="ignore"):
            if which == "morans_i":
                want.append(n / S0 * (z @ Wd @ z) / den)
            else:
                diff = (x[:, None] - x[None, :]) ** 2
                want.append((n - 1) * (Wd * diff).sum() / (2 * S0 * den))
    want = np.array(want)
    flat = np.ptp(X, axis=1) <= 1e-9 * np.abs(X).max(initial=0)  # 0 / 0 for a gene that has one value in every cell
    want[flat] = got[flat] = 0
    harness.check(close(want, got, rtol=1e-4, atol=1e-6), f"sc.metrics.{which} differs from its formula", check=f"{which} formula",
                  expected=np.round(want, 6).tolist(), got=np.round(got, 6).tolist(),
                  why="Spatial autocorrelation scores rank genes by how structured their expression is.")


def overlap(p, adata):
    with harness.rejects(strict=True) as r0:
        sc.tl.rank_genes_groups(adata, "group" if v1() else "obs.group", method="t-test", n_genes=adata.n_vars)
    if not r0.ok:
        return
    method = harness.setting("method", p.pick(["overlap_count", "overlap_coef", "jaccard"]), "overlap_count")
    norm = p.pick([None, "reference", "data"]) if method == "overlap_count" else None
    top = p.pick([None, 1, 3, 10])
    genes = list(adata.var_names)
    ref = {f"r{i}": {g for g in genes if p.bool()} for i in range(p.int(1, 3))}
    ref = {k: v for k, v in ref.items() if v}
    if not ref:
        return
    threshold = p.pick([None, None, 0.05, 0.5, 1.0, -1.0, 2.0])
    top = 0 if top == 10 and p.bool() else top  # a number below 1 counts as 1
    refused = p.pick([None] * 9 + ["enrich", "unknown method", "unknown normalize", "normalize with a coefficient", "no ranking", "not sets"])
    if p.bool():
        ref = {k: sorted(v) for k, v in ref.items()}  # lists are accepted like sets
    if refused:
        harness.feature("overlap refusal", refused)
        kw = {"enrich": dict(method="enrich"), "unknown method": dict(method="dice"), "unknown normalize": dict(normalize="both"),
              "normalize with a coefficient": dict(method="jaccard", normalize="data"), "no ranking": dict(key="missing"), "not sets": {}}[refused]
        bad_ref = {"r0": 5} if refused == "not sets" else ref
        harness.code(f"sc.tl.marker_gene_overlap(adata, {bad_ref!r}, **{kw!r})")
        with harness.rejects(ValueError, NotImplementedError) as r:
            sc.tl.marker_gene_overlap(adata, bad_ref, **kw)
        harness.check(not r.ok, f"marker_gene_overlap accepts a call that its documentation rules out ({refused})", check="marker_gene_overlap refusals",
                      expected="ValueError or NotImplementedError", got="a table")
        return
    harness.code(f"sc.tl.rank_genes_groups(adata, 'group', method='t-test', n_genes={adata.n_vars})",
                 f"df = sc.tl.marker_gene_overlap(adata, {ref!r}, method={method!r}, normalize={norm!r}, top_n_markers={top!r}, adj_pval_threshold={threshold!r})")
    with harness.rejects(strict=True) as r:
        df = sc.tl.marker_gene_overlap(adata, ref, method=method, normalize=norm, top_n_markers=top, adj_pval_threshold=threshold)
    if not r.ok:
        return
    ref = {k: set(v) for k, v in ref.items()}
    res = adata.uns["rank_genes_groups"]["names"]
    adjusted = adata.uns["rank_genes_groups"]["pvals_adj"]
    diffs = []
    for grp in res.dtype.names:
        if top is not None:
            count = max(top, 1)
        elif threshold is not None:
            count = int((adjusted[grp] < min(max(threshold, 0), 1)).sum())
        else:
            count = 100
        data_set = set(list(res[grp])[:count])
        if top is None and threshold is not None and any((adjusted[grp] < min(max(threshold, 0), 1))[count:]):
            return  # significant genes at the end of the ranking: see the target gene_sets
        for rk, rs in ref.items():
            inter = len(data_set & rs)
            if method == "overlap_count":
                size = len(rs) if norm == "reference" else len(data_set) if norm == "data" else 1
                want = inter / size if size else 0
            elif method == "overlap_coef":
                want = inter / min(len(data_set), len(rs)) if min(len(data_set), len(rs)) else 0
            else:
                want = inter / len(data_set | rs) if data_set | rs else 0
            got = float(df.loc[rk, grp])
            if abs(got - want) > 1e-6:
                diffs.append(f"{rk} vs group {grp}: {got}, set arithmetic gives {want}")
    harness.check(not diffs, f"marker_gene_overlap ({method}) differs from set arithmetic", check=f"marker_gene_overlap {method}",
                  got="; ".join(diffs)[:1500])


def outputs(p, adata):
    """Where a tool puts its result: returned (``out=True``), at a place that the caller names, or refused."""
    from anndata.acc import A

    n = adata.n_obs
    graph(adata, min(p.int(2, 8), n))
    seed = p.int(0, 3)
    genes = list(adata.var_names[: max(1, min(2, adata.n_vars))])
    tool = p.pick(["leiden", "score_genes", "umap", "diffmap", "draw_graph", "tsne", "embedding_density"])
    harness.feature("output of", tool)
    calls = {
        "leiden": (lambda **k: sc.tl.leiden(adata, rng=seed, flavor="igraph", n_iterations=2, directed=False, **k), "obs", True),
        "score_genes": (lambda **k: sc.tl.score_genes(adata, genes, ctrl_size=1, n_bins=2, rng=seed, **k), "obs", False),
        "umap": (lambda **k: sc.tl.umap(adata, rng=seed, maxiter=2, **k), "obsm", True),
        "diffmap": (lambda **k: sc.tl.diffmap(adata, n_comps=min(4, n - 1), rng=seed, **k), "obsm", False),
        "draw_graph": (lambda **k: sc.tl.draw_graph(adata, random_state=seed, layout="fr", **k), "obsm", False),
        "tsne": (lambda **k: sc.tl.tsne(adata, rng=seed, use_rep="X", perplexity=2, **k), "obsm", True),
        "embedding_density": (lambda **k: sc.tl.embedding_density(adata, basis="umap", **k), "obs", True),
    }
    call, kind, legacy_key = calls[tool]
    why = "The out argument says where a result goes. A result at another place, or a changed object after out=True, breaks pipelines that rely on it."
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if tool == "embedding_density":
            with harness.rejects(strict=True) as r:
                sc.tl.umap(adata, rng=0, maxiter=2)
            if not r.ok:
                return

        def places():
            return set(adata.obs.columns), set(adata.obsm), set(adata.uns)

        before = places()
        args = {"leiden": f"rng={seed}, flavor='igraph', n_iterations=2, directed=False", "score_genes": f"{genes!r}, ctrl_size=1, n_bins=2, rng={seed}",
                "umap": f"rng={seed}, maxiter=2", "diffmap": f"n_comps={min(4, n - 1)}, rng={seed}", "draw_graph": f"random_state={seed}, layout='fr'",
                "tsne": f"rng={seed}, use_rep='X', perplexity=2", "embedding_density": "basis='umap'"}[tool]
        harness.code(*(["sc.tl.umap(adata, rng=0, maxiter=2)"] if tool == "embedding_density" else []), f"value = sc.tl.{tool}(adata, {args}, out=True)",
                     f"sc.tl.{tool}(adata, {args}, out=A.{kind}['mine'])", imports=["from anndata.acc import A"])
        with harness.rejects(strict=True) as r:
            value = call(out=True)
        if not r.ok:
            return
        harness.check(value is not None, f"sc.tl.{tool}(out=True) returns nothing", check=f"out=True returns the result ({tool})", why=why)
        harness.check(places() == before, f"sc.tl.{tool}(out=True) also writes into the object", check=f"out=True leaves the object alone ({tool})", expected=sorted(before[0] | before[1]),
                      got=sorted((places()[0] | places()[1] | places()[2]) - (before[0] | before[1] | before[2])), why=why)
        target = getattr(A, kind)["mine"]
        with harness.rejects(strict=True) as r:
            nothing = call(out=target)
        if not r.ok:
            return
        store = adata.obs if kind == "obs" else adata.obsm
        harness.check(nothing is None and "mine" in store, f"sc.tl.{tool}(out=A.{kind}['mine']) does not write its result there", check=f"out names the place ({tool})", expected="mine",
                      got=sorted(set(store.keys()) - (before[0] if kind == "obs" else before[1])), why=why)
        extra = (places()[0] - before[0] - {"mine"}) | (places()[1] - before[1] - {"mine"})
        harness.check(not extra, f"sc.tl.{tool}(out=...) also writes its result at another place", check=f"out writes one result ({tool})", expected=[], got=sorted(extra), why=why)
        repeats = True
        if tool == "tsne" and len(np.unique(adata.X.toarray() if sp.issparse(adata.X) else adata.X, axis=0)) < n:
            repeats = False  # many equal cells can make scikit-learn's t-SNE differ from run to run, and two equal runs do not rule that out
        elif tool == "tsne" and value is not None:
            with harness.rejects(strict=True) as r:
                repeats = np.allclose(np.asarray(call(out=True), dtype=float), np.asarray(value, dtype=float), equal_nan=True, atol=1e-5)
            if not r.ok:
                return
        if "mine" in store and value is not None and tool != "umap" and repeats:  # UMAP is not reproducible for one seed (a known finding)
            got, want = np.asarray(store["mine"]), np.asarray(value)
            same = got.shape == want.shape and (np.allclose(got.astype(float), want.astype(float), equal_nan=True, atol=1e-5) if got.dtype.kind in "fiu" else list(got) == list(want))
            harness.check(same, f"sc.tl.{tool} stores another result with out=A.{kind}[...] than it returns with out=True", check=f"out=True equals the stored result ({tool})",
                          expected=np.asarray(value).tolist()[:6], got=np.asarray(store["mine"]).tolist()[:6], why=why)
        wrong = getattr(A, "obsm" if kind == "obs" else "layers")["wrong"]
        try:
            call(out=wrong)
        except (TypeError, ValueError):
            pass
        else:
            harness.check(False, f"sc.tl.{tool} accepts an out place of the wrong kind", check=f"out of the wrong kind is refused ({tool})", expected="TypeError", got=repr(wrong), why=why)
        if legacy_key:
            try:
                call(out=target, key_added="older")
            except TypeError:
                pass
            else:
                harness.check(False, f"sc.tl.{tool} accepts out together with key_added", check=f"out and key_added together are refused ({tool})", expected="TypeError", got="a result", why=why)


def _places(adata):
    return {"obs": set(adata.obs.columns), "var": set(adata.var.columns), "obsm": set(adata.obsm), "varm": set(adata.varm), "obsp": set(adata.obsp),
            "layer": {k for k in adata.layers if k is not None}}


def _same_value(got, want):
    if isinstance(want, pd.DataFrame):
        return isinstance(got, pd.DataFrame) and list(got.columns) == list(want.columns) and close(got.to_numpy(dtype=float), want.to_numpy(dtype=float))
    got, want = np.asarray(scgen.dense(got)), np.asarray(scgen.dense(want))
    if got.shape != want.shape:
        return False
    if want.dtype.kind in "fiub":
        return close(got.astype(float), want.astype(float), atol=1e-5)
    return [str(x) for x in got.ravel()] == [str(x) for x in want.ravel()]


def _uns_place(p, adata, tool, call):
    """One result in ``uns``: a place that the caller names, also inside another entry."""
    from anndata.acc import A

    why = "The out argument says where a result goes. A result at another place breaks pipelines that rely on it."
    form = p.pick(["key", "text", "nested", "wrong kind", "with key_added"])
    harness.feature("uns place", f"{tool} {form}")
    with harness.rejects(strict=True) as r:
        value = call(adata, out=True)
    if not r.ok:
        return
    harness.check(isinstance(value, dict) and tool not in adata.uns, f"sc.tl.{tool}(out=True) does not return its result, or also stores it", check=f"out=True returns the result ({tool})",
                  got=f"{type(value).__name__}, uns {sorted(adata.uns)}", why=why)
    adata.uns["box"] = {}
    out = {"key": A.uns["mine"], "text": "uns.mine", "nested": A.uns["box"]["mine"], "wrong kind": A.obsm["mine"], "with key_added": A.uns["mine"]}[form]
    harness.code(f"sc.tl.{tool}(adata, ..., out={out!r})")
    if form in ("wrong kind", "with key_added"):
        if form == "with key_added" and tool != "dendrogram":
            return
        try:
            call(adata, out=out, **({"key_added": "older"} if form == "with key_added" else {}))
        except TypeError:
            return
        harness.check(False, f"sc.tl.{tool} accepts out={out!r}" + (" together with key_added" if form == "with key_added" else ""), check=f"uns out refusals ({tool})", expected="TypeError",
                      got="a result", why=why)
        return
    with harness.rejects(strict=True) as r:
        nothing = call(adata, out=out)
    if not r.ok:
        return
    stored = adata.uns["box"].get("mine") if form == "nested" else adata.uns.get("mine")
    harness.check(nothing is None and isinstance(stored, dict), f"sc.tl.{tool}(out={out!r}) does not write its result there", check=f"uns out names the place ({tool})",
                  expected="a dictionary at that place", got=f"uns {sorted(adata.uns)}, box {sorted(adata.uns['box'])}", why=why)
    harness.check(tool not in adata.uns, f"sc.tl.{tool}(out={out!r}) also writes uns[{tool!r}]", check=f"uns out writes one result ({tool})", expected=[], got=sorted(adata.uns), why=why)
    harness.check(set(stored) <= set(value) and len(stored) >= len(value) - 1, f"sc.tl.{tool} stores other entries with out={out!r} than it returns with out=True", check=f"uns out equals the returned result ({tool})",
                  expected=sorted(value), got=sorted(stored), why=why)


def several_outputs(p, adata):
    """Functions with several results: ``out`` as a mapping from result name to place, one accessor, and the refusals."""
    from anndata.acc import A

    n, m = adata.n_obs, adata.n_vars
    genes = [str(g) for g in adata.var_names]
    tool = p.pick(["scale", "normalize_total", "pca", "calculate_qc_metrics", "neighbors", "dpt", "score_genes_cell_cycle", "paga", "dendrogram"])
    harness.feature("several outputs of", tool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if tool in ("paga", "dendrogram", "dpt"):
            graph(adata, min(p.int(2, 8), n))
        if tool == "paga":
            return _uns_place(p, adata, tool, lambda a, **k: sc.tl.paga(a, groups="group" if v1() else "obs.group", **k))
        if tool == "dendrogram":
            adata.X = scgen.dense(adata.X)  # a sparse X is a known finding of the dendrogram function above
            return _uns_place(p, adata, tool, lambda a, **k: sc.tl.dendrogram(a, "group" if v1() else "obs.group", use_rep="X", **k))
        if tool == "dpt":
            with harness.rejects(strict=True) as r:
                sc.tl.diffmap(adata, n_comps=min(4, n - 1), rng=0)
            if not r.ok:
                return
            adata.uns["iroot"] = 0
        if tool == "score_genes_cell_cycle" and m < 4:
            return
        # name -> (call, result names, kinds of place per result, whether one accessor may name the first result, whether an uns entry goes with the first result)
        specs = {
            "scale": (lambda a, **k: sc.pp.scale(a, zero_center=True, **k), ("scaled", "mean", "std"), (("layer", "obsm"), ("var",), ("var",)), True, False),
            "normalize_total": (lambda a, **k: sc.pp.normalize_total(a, **k), ("normalized", "norm_factor"), (("layer", "obsm"), ("obs",)), True, False),
            "pca": (lambda a, **k: sc.pp.pca(a, n_comps=max(1, min(3, n - 1, m - 1)), rng=0, **k), ("embedding", "loadings"), (("obsm",), ("varm",)), True, True),
            "calculate_qc_metrics": (lambda a, **k: sc.pp.calculate_qc_metrics(a, percent_top=None, **k), ("obs", "var"), (("obsm",), ("varm",)), True, False),
            "neighbors": (lambda a, **k: sc.pp.neighbors(a, n_neighbors=min(3, n), use_rep="X", rng=0, **k), ("connectivities", "distances"), (("obsp",), ("obsp",)), True, True),
            "dpt": (lambda a, **k: sc.tl.dpt(a, n_dcs=min(3, n - 1), **k), ("pseudotime", "groups", "order", "order_indices"), (("obs",),) * 4, False, True),
            "score_genes_cell_cycle": (lambda a, **k: sc.tl.score_genes_cell_cycle(a, s_genes=genes[:2], g2m_genes=genes[2:4], n_bins=2, **k), ("s_score", "g2m_score", "phase"),
                                       (("obs",),) * 3, False, False),
        }
        call, names, kinds, primary, uns = specs[tool]
        where = "pp" if tool in ("scale", "normalize_total", "pca", "calculate_qc_metrics", "neighbors") else "tl"
        why = "The out argument says where each result goes. A result at another place, a missing result, or a changed object after out=True breaks pipelines that rely on it."
        start = adata.copy()
        before = _places(adata)
        with harness.rejects(strict=True) as r:
            value = call(adata, out=True)
        if not r.ok:
            return
        harness.code(f"value = sc.{where}.{tool}(adata, ..., out=True)")
        harness.check(tuple(getattr(value, "_fields", ())) == names, f"sc.{where}.{tool}(out=True) does not return its named results", check=f"out=True returns the results ({tool})",
                      expected=names, got=getattr(value, "_fields", type(value).__name__), why=why)
        harness.check(_places(adata) == before and _same_value(adata.X, start.X), f"sc.{where}.{tool}(out=True) also writes into the object",
                      check=f"out=True leaves the object alone ({tool})", got={k: sorted(v - before[k]) for k, v in _places(adata).items() if v != before[k]}, why=why)
        form = p.pick(["mapping", "mapping", "accessor", "unknown name", "same place", "wrong kind", "not an accessor", "a number"])
        harness.feature("out form", f"{tool} {form}")

        def same_result(got, want):
            if tool == "pca" and np.shape(got) == np.shape(want):  # rounding rotates components with the same variance
                fixed = scgen.distinct(start.X, np.shape(want)[1])
                got, want = np.asarray(got)[:, fixed], np.asarray(want)[:, fixed]
                if len(got):  # rounding also picks the sign when the largest values, one above and one below 0, are equally far from 0
                    got = got * np.where((got * want).sum(0) < 0, -1, 1)
            return _same_value(got, want)

        def place(i, kind=None, key=None):
            kind = kind or kinds[i][0]
            key = key or f"m_{names[i]}"
            return (A.layers[key] if kind == "layer" else getattr(A, kind)[key]), kind, key

        if form in ("unknown name", "same place", "wrong kind", "not an accessor", "a number"):
            first = place(0)[0]
            if form == "same place" and (len(names) < 2 or kinds[0][0] != kinds[1][0]):
                return
            other = {"obsm": "obsp", "obsp": "obsm", "obs": "varm", "var": "obsm", "layer": "obsp", "varm": "obsp"}[kinds[0][0]]
            out = {"unknown name": {names[0]: first, "another": first}, "same place": {names[0]: first, names[1]: first}, "wrong kind": {names[0]: getattr(A, other)["wrong"]},
                   "not an accessor": {names[0]: 3}, "a number": 3}[form]
            harness.code(f"sc.{where}.{tool}(adata, ..., out={out!r})")
            try:
                call(adata, out=out)
            except (TypeError, ValueError):
                harness.check(_places(adata) == before, f"sc.{where}.{tool} refuses out={out!r} after it wrote a result", check=f"a refused out writes nothing ({tool})",
                              got={k: sorted(v - before[k]) for k, v in _places(adata).items() if v != before[k]}, why=why)
                return
            harness.check(False, f"sc.{where}.{tool} accepts out={out!r}", check=f"out refusals ({tool}, {form})", expected="TypeError or ValueError", got="a result", why=why)
            return
        if form == "accessor":
            acc, kind, key = place(0, kind=p.pick(list(kinds[0])), key="mine")
            harness.code(f"sc.{where}.{tool}(adata, ..., out={acc!r})")
            if not primary:
                try:
                    call(adata, out=acc)
                except TypeError:
                    return
                harness.check(False, f"sc.{where}.{tool} accepts one accessor though it has no first result to name", check=f"one accessor is refused ({tool})", expected="TypeError",
                              got="a result", why=why)
                return
            with harness.rejects(strict=True) as r:
                call(adata, out=acc)
            if not r.ok:
                return
            after = _places(adata)
            harness.check("mine" in after[kind], f"sc.{where}.{tool}(out={acc!r}) does not write its first result there", check=f"one accessor names the first result ({tool})",
                          expected="mine", got=sorted(after[kind] - before[kind]), why=why)
            store = adata.layers if kind == "layer" else getattr(adata, kind)
            harness.check(same_result(store["mine"], value[0]), f"sc.{where}.{tool}(out={acc!r}) stores another first result than out=True returns",
                          check=f"one accessor: same first result ({tool})", why=why)
            added = set().union(*(after[k] - before[k] for k in after))
            harness.check(all(str(k) == "mine" or str(k).startswith("mine_") for k in added), f"sc.{where}.{tool}(out={acc!r}) writes a result under a name that does not follow the accessor",
                          check=f"one accessor: the other results follow its name ({tool})", expected="mine or mine_<result>", got=sorted(added), why=why)
            if tool not in ("scale", "normalize_total") or kind != "layer":
                harness.check(_same_value(adata.X, start.X), f"sc.{where}.{tool}(out={acc!r}) also changes X", check=f"one accessor leaves X alone ({tool})", why=why)
            return
        chosen = [i for i in range(len(names)) if p.bool()] or [p.int(0, len(names) - 1)]
        picked = {i: place(i, kind=p.pick(list(kinds[i]))) for i in chosen}
        out = {names[i]: acc for i, (acc, _, _) in picked.items()}
        harness.code(f"sc.{where}.{tool}(adata, ..., out={out!r})")
        if uns and 0 not in chosen:
            try:
                call(adata, out=out)
            except TypeError:
                return
            harness.check(False, f"sc.{where}.{tool} accepts a mapping without its first result, after which its uns entry is named", check=f"a mapping needs the first result ({tool})",
                          expected="TypeError", got="a result", why=why)
            return
        with harness.rejects(strict=True) as r:
            nothing = call(adata, out=out)
        if not r.ok:
            return
        after = _places(adata)
        want = {k: set(v) for k, v in before.items()}
        for i, (_, kind, key) in picked.items():
            if value[i] is not None:
                want[kind].add(key)
        harness.check(nothing is None and after == want, f"sc.{where}.{tool}(out=mapping) does not write exactly the results that the mapping names", check=f"a mapping writes the named results ({tool})",
                      expected={k: sorted(want[k] - before[k]) for k in want if want[k] != before[k]}, got={k: sorted(after[k] - before[k]) for k in after if after[k] != before[k]}, why=why)
        for i, (_, kind, key) in picked.items():
            store = adata.layers if kind == "layer" else getattr(adata, kind)
            if value[i] is None or key not in store:
                continue
            harness.check(same_result(store[key], value[i]), f"sc.{where}.{tool}(out=mapping) stores another {names[i]} than out=True returns",
                          check=f"a mapping: same {names[i]} ({tool})", why=why)
        harness.check(_same_value(adata.X, start.X), f"sc.{where}.{tool}(out=mapping) also changes X", check=f"a mapping leaves X alone ({tool})", why=why)


def _refusal_cases():
    """Calls that Scanpy documents as refused: name -> (error types, a phrase of the message, source text, call)."""
    V, T, N, K = ValueError, TypeError, NotImplementedError, KeyError
    ref = (lambda name: name) if v1() else (lambda name: f"obs.{name}")
    g = ref("group")
    c = {}

    def add(name, types, phrase, text, call):
        c[name] = (types, phrase, text, call)

    add("filter_cells with two limits", V, "exactly one", "sc.pp.filter_cells(adata, min_counts=1, min_genes=1)", lambda a, k: sc.pp.filter_cells(a, min_counts=1, min_genes=1))
    add("filter_genes with two limits", V, "exactly one", "sc.pp.filter_genes(adata, min_counts=1, min_cells=1)", lambda a, k: sc.pp.filter_genes(a, min_counts=1, min_cells=1))
    add("filter_cells without a limit", V, "exactly one", "sc.pp.filter_cells(adata)", lambda a, k: sc.pp.filter_cells(a))
    add("log1p chunked on a layer", N, "chunked", "sc.pp.log1p(adata, chunked=True, layer='twice')", lambda a, k: sc.pp.log1p(a, chunked=True, layer="twice"))
    add("sqrt chunked with out", N, "chunked", "sc.pp.sqrt(adata, chunked=True, out=True)", lambda a, k: sc.pp.sqrt(a, chunked=True, out=True))
    add("regress_out with two categorical covariates", V, "only a single one", "sc.pp.regress_out(adata, ['group', 'group2'])", lambda a, k: sc.pp.regress_out(a, [g, ref("group2")]))
    add("sample without a size", T, "must be set", "sc.pp.sample(adata, rng=0)", lambda a, k: sc.pp.sample(a, rng=0))
    add("sample with a negative fraction", V, "nonnegative", "sc.pp.sample(adata, fraction=-0.5, rng=0)", lambda a, k: sc.pp.sample(a, fraction=-0.5, rng=0))
    add("sample with a fraction above one", V, "within [0, 1]", "sc.pp.sample(adata, fraction=1.5, rng=0)", lambda a, k: sc.pp.sample(a, fraction=1.5, rng=0))
    add("sample with fraction and n", T, "not allowed", "sc.pp.sample(adata, fraction=0.5, n=2, rng=0)", lambda a, k: sc.pp.sample(a, fraction=0.5, n=2, rng=0))
    add("downsample_counts without a target", V, "exactly one", "sc.pp.downsample_counts(counts)", lambda a, k: sc.pp.downsample_counts(k["counts"]()))
    add("downsample_counts with two targets", V, "exactly one", "sc.pp.downsample_counts(counts, counts_per_cell=2, total_counts=5)",
        lambda a, k: sc.pp.downsample_counts(k["counts"](), counts_per_cell=2, total_counts=5))
    add("downsample_counts with a list of another length", V, "counts_per_cell", "sc.pp.downsample_counts(counts, counts_per_cell=[1] * (counts.n_obs + 1))",
        lambda a, k: sc.pp.downsample_counts(k["counts"](), counts_per_cell=[1] * (a.n_obs + 1)))
    add("normalize_total with max_fraction above one", V, "max_fraction", "sc.pp.normalize_total(adata, exclude_highly_expressed=True, max_fraction=1.5)",
        lambda a, k: sc.pp.normalize_total(a, exclude_highly_expressed=True, max_fraction=1.5))
    add("highly_variable_genes with an unknown flavor", V, "flavor", "sc.pp.highly_variable_genes(adata, flavor='nope')", lambda a, k: sc.pp.highly_variable_genes(a, flavor="nope"))
    add("pearson hvg without n_top_genes", V, "n_top_genes", "sc.experimental.pp.highly_variable_genes(counts, flavor='pearson_residuals')",
        lambda a, k: sc.experimental.pp.highly_variable_genes(k["counts"](), flavor="pearson_residuals"))
    add("pearson hvg with theta zero", V, "theta", "sc.experimental.pp.highly_variable_genes(counts, n_top_genes=2, theta=0)",
        lambda a, k: sc.experimental.pp.highly_variable_genes(k["counts"](), n_top_genes=2, theta=0))
    add("pearson hvg with a negative clip", V, "clip", "sc.experimental.pp.highly_variable_genes(counts, n_top_genes=2, clip=-1)",
        lambda a, k: sc.experimental.pp.highly_variable_genes(k["counts"](), n_top_genes=2, clip=-1))
    add("experimental hvg with another flavor", V, "pearson_residuals", "sc.experimental.pp.highly_variable_genes(counts, n_top_genes=2, flavor='seurat')",
        lambda a, k: sc.experimental.pp.highly_variable_genes(k["counts"](), n_top_genes=2, flavor="seurat"))
    add("pearson residuals with theta zero", V, "theta", "sc.experimental.pp.normalize_pearson_residuals(counts, theta=0)",
        lambda a, k: sc.experimental.pp.normalize_pearson_residuals(k["counts"](), theta=0))
    add("pearson residuals with a negative clip", V, "clip", "sc.experimental.pp.normalize_pearson_residuals(counts, clip=-1)",
        lambda a, k: sc.experimental.pp.normalize_pearson_residuals(k["counts"](), clip=-1))
    add("pca chunked on a layer", N, "chunked", "sc.pp.pca(adata, n_comps=1, chunked=True, chunk_size=2, layer='twice')",
        lambda a, k: sc.pp.pca(a, n_comps=1, chunked=True, chunk_size=2, layer="twice"))
    add("combat with the batch as covariate", V, "overlap", "sc.pp.combat(adata, key='group', covariates=['group'])", lambda a, k: sc.pp.combat(a, key="group", covariates=[g]))
    add("combat with a repeated covariate", V, "unique", "sc.pp.combat(adata, key='group', covariates=['depth', 'depth'])",
        lambda a, k: sc.pp.combat(a, key="group", covariates=[ref("depth"), ref("depth")]))
    add("combat with an unknown covariate", (V, K), "absent", "sc.pp.combat(adata, key='group', covariates=['absent'])", lambda a, k: sc.pp.combat(a, key="group", covariates=[ref("absent")]))
    add("scrublet with an unknown batch", (V, K), "absent", "sc.pp.scrublet(counts, batch_key='absent', rng=0)", lambda a, k: sc.pp.scrublet(k["counts"](), batch_key="absent", rng=0))
    add("dendrogram with an unknown column", (V, K), "absent", "sc.tl.dendrogram(adata, 'absent')", lambda a, k: sc.tl.dendrogram(a, ref("absent")))
    add("dendrogram with a number column", V, "categorical", "sc.tl.dendrogram(adata, 'depth')", lambda a, k: sc.tl.dendrogram(a, ref("depth")))
    add("diffmap without neighbors", V, "neighbors", "sc.tl.diffmap(adata)", lambda a, k: sc.tl.diffmap(a))
    add("dpt without neighbors", V, "neighbors", "sc.tl.dpt(adata)", lambda a, k: sc.tl.dpt(a))
    add("paga without neighbors", V, "neighbors", "sc.tl.paga(adata, groups='group')", lambda a, k: sc.tl.paga(a, groups=g))
    add("paga with an unknown group column", (K, V), "absent", "sc.tl.paga(graph, groups='absent')", lambda a, k: sc.tl.paga(k["graph"](), groups=ref("absent")))
    add("paga with an unknown model", V, "model", "sc.tl.paga(graph, groups='group', model='v9')", lambda a, k: sc.tl.paga(k["graph"](), groups=g, model="v9"))
    add("paga with RNA velocity and no velocity graph", V, "velocity_graph", "sc.tl.paga(graph, groups='group', use_rna_velocity=True)",
        lambda a, k: sc.tl.paga(k["graph"](), groups=g, use_rna_velocity=True))
    add("umap without neighbors", V, "neighbor", "sc.tl.umap(adata)", lambda a, k: sc.tl.umap(a))
    add("umap with an unknown method", V, "method", "sc.tl.umap(graph, method='nope')", lambda a, k: sc.tl.umap(k["graph"](), method="nope"))
    add("draw_graph with an unknown layout", V, "layout", "sc.tl.draw_graph(graph, layout='nope')", lambda a, k: sc.tl.draw_graph(k["graph"](), layout="nope"))
    add("embedding_density without the embedding", V, "embedd", "sc.tl.embedding_density(adata, basis='umap')", lambda a, k: sc.tl.embedding_density(a, basis="umap"))
    add("embedding_density with an unknown group column", (V, K), "absent", "sc.tl.embedding_density(with_pca, basis='pca', groupby='absent')",
        lambda a, k: sc.tl.embedding_density(k["emb"](), basis="pca", groupby=ref("absent")))
    add("embedding_density with a number column", V, "categorical", "sc.tl.embedding_density(with_pca, basis='pca', groupby='depth')",
        lambda a, k: sc.tl.embedding_density(k["emb"](), basis="pca", groupby=ref("depth")))
    add("embedding_density with three components", V, "2 components", "sc.tl.embedding_density(with_pca, basis='pca', components='1,2,3')",
        lambda a, k: sc.tl.embedding_density(k["emb"](), basis="pca", components="1,2,3"))
    add("leiden with an unknown flavor", V, "flavor", "sc.tl.leiden(graph, flavor='nope')", lambda a, k: sc.tl.leiden(k["graph"](), flavor="nope"))
    add("leiden igraph with a partition type", V, "partition_type", "sc.tl.leiden(graph, flavor='igraph', partition_type=object)",
        lambda a, k: sc.tl.leiden(k["graph"](), flavor="igraph", partition_type=object))
    add("leiden networkit on a directed graph", V, "directed", "sc.tl.leiden(graph, flavor='networkit', directed=True)", lambda a, k: sc.tl.leiden(k["graph"](), flavor="networkit", directed=True))
    add("leiden restricted to an unknown group", V, "valid category", "sc.tl.leiden(graph, flavor='igraph', restrict_to=('group', ['absent']))",
        lambda a, k: sc.tl.leiden(k["graph"](), flavor="igraph", restrict_to=(g, ["absent"])))
    add("louvain with an unknown flavor", V, "flavor", "sc.tl.louvain(graph, flavor='nope')", lambda a, k: sc.tl.louvain(k["graph"](), flavor="nope"))
    add("louvain igraph with a partition type", V, "partition_type", "sc.tl.louvain(graph, flavor='igraph', partition_type=object)",
        lambda a, k: sc.tl.louvain(k["graph"](), flavor="igraph", partition_type=object))
    add("rank_genes_groups with an unknown method", V, "ethod", "sc.tl.rank_genes_groups(adata, 'group', method='nope')", lambda a, k: sc.tl.rank_genes_groups(a, g, method="nope"))
    add("rank_genes_groups with an unknown correction", V, "orrection", "sc.tl.rank_genes_groups(adata, 'group', corr_method='nope')",
        lambda a, k: sc.tl.rank_genes_groups(a, g, corr_method="nope"))
    add("rank_genes_groups with use_raw and no raw", V, "raw", "sc.tl.rank_genes_groups(adata, 'group', use_raw=True)", lambda a, k: sc.tl.rank_genes_groups(a, g, use_raw=True))
    add("rank_genes_groups with an unknown reference", V, "reference", "sc.tl.rank_genes_groups(adata, 'group', reference='absent')",
        lambda a, k: sc.tl.rank_genes_groups(a, g, reference="absent"))
    add("rank_genes_groups with groups as text", V, "sequence", "sc.tl.rank_genes_groups(adata, 'group', groups='a')", lambda a, k: sc.tl.rank_genes_groups(a, g, groups="a"))
    add("marker_gene_overlap with method enrich", N, "enrich", "sc.tl.marker_gene_overlap(ranked, {'x': ['g0']}, method='enrich')",
        lambda a, k: sc.tl.marker_gene_overlap(k["ranked"](), {"x": ["g0"]}, method="enrich"))
    add("marker_gene_overlap with an unknown normalize", V, "ormalize", "sc.tl.marker_gene_overlap(ranked, {'x': ['g0']}, normalize='nope')",
        lambda a, k: sc.tl.marker_gene_overlap(k["ranked"](), {"x": ["g0"]}, normalize="nope"))
    add("score_genes with a gene pool of unknown genes", V, "No valid genes", "sc.tl.score_genes(adata, ['g0'], gene_pool=['absent'])",
        lambda a, k: sc.tl.score_genes(a, ["g0"], gene_pool=["absent"]))
    add("neighbors with an unknown method", V, "method", "sc.pp.neighbors(adata, use_rep='X', method='nope')", lambda a, k: sc.pp.neighbors(a, use_rep="X", method="nope"))
    add("neighbors umap without knn", V, "knn", "sc.pp.neighbors(adata, use_rep='X', method='umap', knn=False)", lambda a, k: sc.pp.neighbors(a, use_rep="X", method="umap", knn=False))
    add("neighbors with an unknown transformer", V, "transformer", "sc.pp.neighbors(adata, use_rep='X', transformer='nope')", lambda a, k: sc.pp.neighbors(a, use_rep="X", transformer="nope"))
    add("bbknn with zero neighbors per batch", V, "neighbors_within_batch", "sc.pp.bbknn(with_pca, neighbors_within_batch=0, batch='obs.group')",
        lambda a, k: sc.pp.bbknn(k["emb"](), neighbors_within_batch=0, batch="obs.group"))
    add("bbknn with an unknown batch", K, "absent", "sc.pp.bbknn(with_pca, batch='obs.absent')", lambda a, k: sc.pp.bbknn(k["emb"](), batch="obs.absent"))
    add("ingest without neighbors in the reference", V, "neighbors", "sc.tl.ingest(adata.copy(), adata)", lambda a, k: sc.tl.ingest(a.copy(), a))
    add("ingest with other genes", V, "ariables", "sc.tl.ingest(adata[:, :1].copy(), graph)", lambda a, k: sc.tl.ingest(a[:, :1].copy(), k["graph"]()))
    add("ingest with a t-SNE embedding", N, "umap and pca", "sc.tl.ingest(adata.copy(), with_pca_graph, embedding_method='tsne')",
        lambda a, k: sc.tl.ingest(a.copy(), k["emb_graph"](), embedding_method="tsne"))
    add("ingest with another labeling method", N, "knn", "sc.tl.ingest(adata.copy(), with_pca_graph, obs='group', embedding_method='pca', labeling_method='forest')",
        lambda a, k: sc.tl.ingest(a.copy(), k["emb_graph"](), obs="group", embedding_method="pca", labeling_method="forest"))
    add("read with an unknown extension", V, "xtension", "sc.read('data.nope')", lambda a, k: sc.read(os.path.join(k["dir"], "data.nope")))
    add("read of a missing file", FileNotFoundError, "", "sc.read('absent.h5ad')", lambda a, k: sc.read(os.path.join(k["dir"], "absent.h5ad")))
    add("write with two different formats", V, "extension", "sc.write('data.h5ad', adata, ext='zarr')", lambda a, k: sc.write(os.path.join(k["dir"], "data.h5ad"), a, ext="zarr"))
    add("write with an unknown format", V, "nknown file format", "sc.write('data', adata, ext='nope')", lambda a, k: sc.write(os.path.join(k["dir"], "data"), a, ext="nope"))
    add("verbosity with an unknown name", V, "verbosity", "sc.settings.verbosity = 'loud'", lambda a, k: setattr(sc.settings, "verbosity", "loud"))
    add("aggregate with an unknown function", V, "nope", "sc.get.aggregate(adata, by='group', func='nope')", lambda a, k: sc.get.aggregate(a, by=g, func="nope"))
    add("rng and random_state together", T, "at most one", "sc.pp.pca(adata, n_comps=1, rng=0, random_state=0)", lambda a, k: sc.pp.pca(a, n_comps=1, rng=0, random_state=0))
    add("calculate_qc_metrics with out and inplace", T, "not both", "sc.pp.calculate_qc_metrics(adata, out=True, inplace=True)",
        lambda a, k: sc.pp.calculate_qc_metrics(a, out=True, inplace=True))
    add("gearys_c with a column and a layer", T, "vals", "sc.metrics.gearys_c(graph, vals='obs.depth', layer='twice')",
        lambda a, k: sc.metrics.gearys_c(k["graph"](), vals="obs.depth", layer="twice"))
    add("harmony with an unknown correction method", V, "correction_method", "sc.pp.harmony_integrate(with_pca, 'obs.group', correction_method='slow')",
        lambda a, k: sc.pp.harmony_integrate(k["emb"](), "obs.group", correction_method="slow"))
    add("harmony with a batch that has missing values", V, "missing values", "sc.pp.harmony_integrate(with_pca, 'obs.holes')", lambda a, k: sc.pp.harmony_integrate(k["emb"](), "obs.holes"))
    add("harmony with too many theta values", V, "theta", "sc.pp.harmony_integrate(with_pca, 'obs.group', theta=[1.0] * 9)",
        lambda a, k: sc.pp.harmony_integrate(k["emb"](), "obs.group", theta=[1.0] * 9))
    add("harmony with theta as text", V, "theta", "sc.pp.harmony_integrate(with_pca, 'obs.group', theta='much')", lambda a, k: sc.pp.harmony_integrate(k["emb"](), "obs.group", theta="much"))
    add("harmony with zero clusters", V, "n_clusters", "sc.pp.harmony_integrate(with_pca, 'obs.group', n_clusters=0)",
        lambda a, k: sc.pp.harmony_integrate(k["emb"](), "obs.group", n_clusters=0))
    add("hashsolo with negative counts", V, "non-negative", "sc.pp.hashsolo(with_hash_columns, ['obs.h1', 'obs.h2'])", lambda a, k: sc.pp.hashsolo(k["hash"](), ["obs.h1", "obs.h2"]))
    add("obs_df with repeated gene names", V, "duplicated", "sc.get.obs_df(with_repeated_gene_names, keys=['g0'])", lambda a, k: sc.get.obs_df(k["dup"](), keys=["g0"]))
    add("weinreb recipe on sparse data", V, "sparse", "sc.pp.recipe_weinreb17(sparse_counts)", lambda a, k: sc.pp.recipe_weinreb17(k["sparse"]()))
    return c


def documented_refusals(p):
    """Calls that Scanpy documents as refused, on a small object of its own: each one raises an error."""
    cases = _refusal_cases()
    name = p.pick(sorted(cases))
    types, phrase, text, call = cases[name]
    harness.feature("refusal", name)
    rng = np.random.default_rng(p.int(0, 255))
    n, m = p.int(8, 14), p.int(4, 6)
    X = np.log1p(rng.poisson(2.0, (n, m)).astype(np.float32))
    obs = pd.DataFrame({"group": pd.Categorical([("a", "b", "c")[i % 3] for i in range(n)]), "group2": pd.Categorical([("x", "y")[i % 2] for i in range(n)]), "depth": rng.random(n),
                        "holes": pd.Categorical([("a", None)[i % 2] for i in range(n)])}, index=[f"c{i}" for i in range(n)])
    own = sc.AnnData(X, obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(m)]))
    own.layers["twice"] = X * 2
    own.uns["log1p"] = {"base": None}
    work = tempfile.mkdtemp(prefix="biofuzz-refusals-")
    ref = (lambda col: col) if v1() else (lambda col: f"obs.{col}")

    def counts():
        b = own.copy()
        b.X = np.rint(np.expm1(X)).astype(np.float32)
        b.uns.pop("log1p", None)
        return b

    def graph():
        b = own.copy()
        sc.pp.neighbors(b, n_neighbors=3, use_rep="X", rng=0)
        return b

    def emb():
        b = own.copy()
        b.obsm["X_pca"] = rng.random((n, 3)).astype(np.float32) + 0.1
        if not v1():
            b.obsm["pca"] = b.obsm["X_pca"]
        return b

    def emb_graph():
        b = own.copy()
        sc.pp.pca(b, n_comps=2, rng=0)
        sc.pp.neighbors(b, n_neighbors=3, rng=0)
        return b

    def ranked():
        b = own.copy()
        sc.tl.rank_genes_groups(b, ref("group"), method="t-test")
        return b

    def hash_columns():
        b = own.copy()
        b.obs["h1"], b.obs["h2"] = -1.0, 2.0
        return b

    def repeated():
        b = own.copy()
        b.var_names = [*b.var_names[:-1], b.var_names[0]]
        return b

    def sparse_counts():
        b = counts()
        b.X = sp.csr_matrix(b.X)
        return b

    helpers = dict(dir=work, counts=counts, graph=graph, emb=emb, emb_graph=emb_graph, ranked=ranked, hash=hash_columns, dup=repeated, sparse=sparse_counts)
    harness.code(f"# a small object of {n} cells and {m} genes with the columns group, group2 (categories), depth (numbers) and holes (categories with missing values);",
                 "# counts, graph, with_pca, ranked and the other names stand for that object after the named step", text)
    verbosity = sc.settings.verbosity
    accepted = True
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            call(own, helpers)
    except Exception as e:  # noqa: BLE001 - every refusal is right; another error than the documented one is only a hint for the fuzzer
        accepted = False
        harness.feature("refusal error", "documented" if isinstance(e, types) and phrase in str(e) else "other")
    finally:
        sc.settings.verbosity = verbosity
        shutil.rmtree(work, ignore_errors=True)
    harness.check(not accepted, f"Scanpy accepts a call that it documents as refused: {name}", check=f"refusal: {name}", expected=f"an error that names {phrase!r}", got="accepted",
                  why="A documented refusal protects the user from a wrong analysis. A call that passes hides the mistake.", priority=harness.LOW)


FUNCTIONS = [aggregate, leiden, paga, dendrogram, score_genes, metrics, overlap, outputs, several_outputs]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    preset = harness.setting("preset", p.pick(["scanpy-v1", "scanpy-v2-preview"]), "scanpy-v1")
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    adata, lines = scgen.adata(p, groups=True, min_n=4, max_n=40, max_m=20)
    if fn is not aggregate:
        adata.X = adata.X.log1p() if sp.issparse(adata.X) else np.log1p(adata.X)
        adata.uns["log1p"] = {"base": None}
        lines += ["adata.X = adata.X.log1p() if sp.issparse(adata.X) else np.log1p(adata.X)", "adata.uns['log1p'] = {'base': None}"]
    harness.code(*lines, f"sc.settings.preset = {preset!r}", imports=scgen.IMPORTS)
    harness.note("data", f"{adata.n_obs} cells x {adata.n_vars} genes, {type(adata.X).__name__}, groups {adata.obs['group'].value_counts().to_dict()}")
    old = scgen.preset()
    scgen.use_preset(preset)
    try:
        fn(p, adata)
        if p.remaining() and p.int(0, 3) == 3:  # after all other draws, so that saved inputs decode as before
            documented_refusals(p)
    finally:
        scgen.use_preset(old)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: scgen.seeds(2, len(FUNCTIONS)))
