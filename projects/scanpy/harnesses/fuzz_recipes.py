#!/usr/bin/env python3
"""Fuzz scanpy's recipes, label transfer, simulation and the smaller analysis tools.

Each input draws count data with a grouping, the settings preset, and one of:

1. The preprocessing recipes ``recipe_zheng17``, ``recipe_seurat``, ``recipe_weinreb17``,
   ``experimental.pp.recipe_pearson_residuals`` and ``normalize_pearson_residuals_pca``: the same
   input gives the same output, the output is finite, ``copy=True`` leaves the input alone, the
   Pearson residual PCA equals normalizing and then running PCA.
2. ``sc.tl.ingest`` (``obs``, ``embedding_method``, ``labeling_method``): the PCA coordinates of the
   new cells are their expression projected on the reference loadings; a cell whose nearest
   reference cells all carry one label gets that label; the reference is left alone.
3. ``sc.tl.embedding_density`` (``groupby``, ``components``): densities in [0, 1], and the densest
   cell of every group scores 1.
4. ``sc.tl.sim`` (``krumsiek11``, ``toggleswitch``; ``tmax``, ``nrRealizations``, ``step``, noise,
   ``branching``): the right number of time points, finite values, the same seed gives the same
   data; the bundled data sets and ``sc.datasets.blobs`` have the documented sizes.
5. ``sc.tl.score_genes_cell_cycle``: the phase follows the two scores (S or G2M by the larger
   one, G1 when both are negative), and the scores equal ``score_genes`` run on each gene list.
6. ``sc.tl.paga_degrees``, ``paga_expression_entropies`` and ``paga_compare_paths``: one value per
   group, in range; a graph compared with itself agrees completely.
7. ``sc.metrics.modularity`` (from an AnnData or a graph, directed or not) vs its formula.
"""

import shutil
import tempfile
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial.distance import cdist

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

import scgen  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
scgen.warm_up(layout=True)


def close(a, b, rtol=1e-4, atol=1e-5):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def v1():
    return scgen.preset() == "scanpy-v1"


def ref(column):
    return column if v1() else f"obs.{column}"


def log1p(adata):
    adata.X = adata.X.log1p() if sp.issparse(adata.X) else np.log1p(adata.X)
    adata.uns["log1p"] = {"base": None}
    harness.code("adata.X = adata.X.log1p() if sp.issparse(adata.X) else np.log1p(adata.X)", "adata.uns['log1p'] = {'base': None}")


def pca_input(adata):
    """The matrix on which a recipe ran its PCA."""
    if "pearson_residuals_normalization" in adata.uns:
        return adata.uns["pearson_residuals_normalization"]["pearson_residuals_df"].to_numpy(float)
    X = scgen.dense(adata.X).astype(np.float64)
    return (X - X.mean(0)) / (X.std(0) + 1e-12)  # recipe_weinreb17


def state(adata):
    """The numbers a recipe leaves behind, to compare two runs."""
    out = {"X": scgen.dense(adata.X).astype(np.float64), "obs_names": list(adata.obs_names), "var_names": list(adata.var_names)}
    for k, v in adata.obsm.items():
        v = np.abs(scgen.dense(v).astype(np.float64))  # the sign of a principal component is free
        X = pca_input(adata)
        out[f"obsm.{k}"] = v[:, scgen.distinct(X, v.shape[1])] if np.isfinite(v).all() and np.isfinite(X).all() else v
    return out


def same_state(a, b):
    if a.keys() != b.keys():
        return f"slots {sorted(a)} and {sorted(b)}"
    for k in a:
        if isinstance(a[k], list):
            if a[k] != b[k]:
                return f"{k} differ"
        elif not close(a[k], b[k], rtol=1e-3, atol=1e-4):
            return f"{k} differs"
    return ""


def recipes(p, adata):
    n, m = adata.shape
    which = p.pick(["zheng17", "seurat", "weinreb17", "pearson", "pearson_pca"])
    harness.feature("recipe", which)
    X = scgen.dense(adata.X).astype(np.float64)
    if which == "seurat":
        # recipe_seurat keeps cells with 200 genes or more, so it needs a wide matrix.
        seed, cells = p.int(0, 10**6), p.int(8, 30)
        adata = sc.AnnData(np.random.default_rng(seed).poisson(2.0, size=(cells, 260)).astype(np.float32))
        harness.code(f"adata = sc.AnnData(np.random.default_rng({seed}).poisson(2.0, size=({cells}, 260)).astype(np.float32))")
        n, m = adata.shape
    kmax = max(1, min(n, m) - 1)
    if which == "zheng17":
        kw = {"n_top_genes": p.int(1, m), "log": p.bool()}
        f = sc.pp.recipe_zheng17
    elif which == "seurat":
        kw = {"log": p.bool()}
        f = sc.pp.recipe_seurat
    elif which == "weinreb17":
        kw = {"log": p.bool(), "n_pcs": p.int(1, kmax), "rng": 0, "mean_threshold": p.pick([0.01, 0.0, 0.5]), "cv_threshold": p.pick([2, 0, 1])}
        f = sc.pp.recipe_weinreb17
    elif which == "pearson":
        kw = {"n_top_genes": p.int(2, m), "n_comps": p.int(1, kmax), "rng": 0, "theta": p.pick([100, 1, np.inf]), "inplace": True}
        if p.bool():
            kw["clip"] = p.pick([None, 1.0, np.inf])
        f = sc.experimental.pp.recipe_pearson_residuals
    else:
        kw = {"n_comps": p.int(1, kmax), "rng": 0, "theta": p.pick([100, 1, np.inf])}
        f = sc.experimental.pp.normalize_pearson_residuals_pca
    name = f"sc.{'experimental.pp' if which.startswith('pearson') else 'pp'}.{f.__name__}"
    harness.note("recipe", {"recipe": f.__name__, **kw})
    harness.code("a = adata.copy()", f"{name}(a, **{kw!r})", "b = adata.copy()", f"{name}(b, **{kw!r})")
    a = adata.copy()
    try:
        with harness.rejects(strict=True) as r:
            f(a, **kw)
    except IndexError as e:
        if "_nth_highest" in harness.classify(e)[1]:  # the cell_ranger gene selection on a few genes: the hvg target reports it
            return
        raise
    if not r.ok:
        return
    first = state(a)
    if np.isfinite(X).all() and X.max() < 1e5 and which != "weinreb17":
        bad = [k for k, v in first.items() if not isinstance(v, list) and not np.isfinite(v).all()]
        harness.check(not bad, f"{f.__name__} leaves NaN or infinite values for finite counts", check=f"{f.__name__} finite", got=bad,
                      why="The recipe's output goes straight into PCA and clustering.")
    b = adata.copy()
    with harness.rejects(strict=True) as r2:
        f(b, **kw)
    if r2.ok:
        diff = same_state(first, state(b))
        harness.check(not diff, f"{f.__name__} gives another result for the same input", check=f"{f.__name__} reproducible", got=diff)
    if which in ("zheng17", "seurat", "weinreb17") and p.bool():
        c = adata.copy()
        harness.code("c = adata.copy()", f"d = {name}(c, copy=True, **{kw!r})")
        with harness.rejects(strict=True) as r3:
            d = f(c, copy=True, **kw)
        if r3.ok:
            harness.check(d is not None and not same_state(first, state(d)), f"{f.__name__}(copy=True) returns another result than the in-place call",
                          check=f"{f.__name__} copy", got=None if d is None else same_state(first, state(d)))
            harness.check(c.shape == adata.shape and close(scgen.dense(c.X), scgen.dense(adata.X), rtol=0, atol=0), f"{f.__name__}(copy=True) changes its input",
                          check=f"{f.__name__} copy leaves input", why="copy=True promises to leave the caller's data alone.")
    if which == "pearson_pca":
        e = adata.copy()
        harness.code("e = adata.copy()", f"sc.experimental.pp.normalize_pearson_residuals(e, theta={kw['theta']!r})", f"sc.pp.pca(e, n_comps={kw['n_comps']}, rng=0)")
        with harness.rejects(strict=True) as r4:
            sc.experimental.pp.normalize_pearson_residuals(e, theta=kw["theta"])
            sc.pp.pca(e, n_comps=kw["n_comps"], rng=0)
        key = "X_pca" if "X_pca" in a.obsm else "pca"
        if r4.ok and key in e.obsm and np.isfinite(scgen.dense(e.X)).all():
            var_a, var_e = np.asarray(a.uns["pca"]["variance"], float), np.asarray(e.uns["pca"]["variance"], float)
            harness.check(close(var_a, var_e, rtol=1e-2, atol=1e-4), "normalize_pearson_residuals_pca differs from normalizing and then running PCA",
                          check="pearson residual pca equals the two steps", expected=var_e, got=var_a)


def ingest(p, adata):
    log1p(adata)
    n, m = adata.shape
    if n < 12 or m < 3:
        return
    n_ref = p.int(8, n - 2)
    k = p.int(2, min(6, n_ref - 1))
    comps = p.int(2, min(n_ref, m) - 1) if min(n_ref, m) > 2 else 0
    if comps < 2:
        return
    reference, query = adata[:n_ref].copy(), adata[n_ref:].copy()
    del query.obs["group"]
    harness.code(f"reference, query = adata[:{n_ref}].copy(), adata[{n_ref}:].copy()", "del query.obs['group']",
                 f"sc.pp.pca(reference, n_comps={comps}, rng=0)", f"sc.pp.neighbors(reference, n_neighbors={k}, use_rep={'X_pca' if v1() else 'pca'!r}, rng=0)")
    pca_key = "X_pca" if v1() else "pca"
    with harness.rejects():
        sc.pp.pca(reference, n_comps=comps, rng=0)
        sc.pp.neighbors(reference, n_neighbors=k, use_rep=pca_key, rng=0)
    if pca_key not in reference.obsm or "neighbors" not in reference.uns:
        return
    methods = p.pick([("pca",), ("umap", "pca"), ("umap",)])
    if "umap" in methods:
        with harness.rejects():
            sc.tl.umap(reference, rng=0)
        harness.code("sc.tl.umap(reference, rng=0)")
        if ("X_umap" if v1() else "umap") not in reference.obsm:
            return
    kw = {"obs": "group", "embedding_method": methods if len(methods) > 1 else methods[0]}
    harness.note("ingest", {**kw, "reference cells": n_ref, "new cells": n - n_ref, "n_neighbors": k})
    harness.code(f"sc.tl.ingest(query, reference, **{kw!r})")
    before = scgen.dense(reference.X).copy(), np.array(reference.obsm[pca_key]), list(reference.obs["group"].astype(str))
    with harness.rejects(strict=True) as r:
        sc.tl.ingest(query, reference, **kw)
    if not r.ok:
        return
    harness.check(close(scgen.dense(reference.X), before[0], rtol=0, atol=0) and close(reference.obsm[pca_key], before[1], rtol=0, atol=0)
                  and list(reference.obs["group"].astype(str)) == before[2], "ingest changes the reference data", check="ingest leaves the reference")
    harness.check("group" in query.obs and query.obs["group"].notna().all(), "ingest leaves new cells without a label", check="ingest labels every cell",
                  got=list(query.obs.get("group", [])))
    R, Q = scgen.dense(reference.X).astype(np.float64), scgen.dense(query.X).astype(np.float64)
    load = np.asarray(reference.varm["PCs" if v1() else "pca"], dtype=np.float64)
    proj = (Q - R.mean(0)) @ load
    got_key = next((c for c in ("X_pca", "pca") if c in query.obsm), None)
    if "pca" in methods and got_key and np.isfinite(proj).all():
        got = np.asarray(query.obsm[got_key], dtype=np.float64)
        harness.check(close(got, proj, rtol=1e-3, atol=1e-3 * (1 + np.abs(proj).max())), "ingest's PCA coordinates are not the new cells projected on the reference loadings",
                      check="ingest pca projection", expected=proj, got=got,
                      why="New cells land in the wrong place of the reference map, and take the labels of the wrong neighbors.")
    # A new cell whose nearest reference cells (in the reference PCA) all carry one label must get it.
    if np.isfinite(proj).all() and np.isfinite(before[1]).all():
        dist = cdist(proj, before[1].astype(np.float64))
        labels = np.array(before[2])
        bad = []
        for i in range(len(Q)):
            order = np.argsort(dist[i], kind="stable")
            if len(order) > k and dist[i][order[k]] - dist[i][order[k - 1]] < 1e-6 * (1 + dist[i][order[k - 1]]):
                continue  # a tie at the edge of the neighborhood
            near = set(labels[order[:k]])
            got = str(query.obs["group"].iloc[i])
            if len(near) == 1 and got not in near:
                bad.append(f"new cell {i}: its {k} nearest reference cells are all {near.pop()!r}, ingest says {got!r}")
        harness.check(not bad, "ingest gives a cell another label than all of its nearest reference cells carry", check="ingest label of unanimous neighbors",
                      got="; ".join(bad[:5]), why="Label transfer assigns cell types; a wrong label is a wrong cell type.")
    # The Ingest object does the same steps one by one and can return a copy or the reference and the new cells together.
    fresh = adata[n_ref:].copy()
    del fresh.obs["group"]
    harness.code("ing = sc.tl.Ingest(reference)", "ing.fit(query)", "ing.neighbors()", f"for method in {methods!r}: ing.map_embedding(method)", "ing.map_labels('group', 'knn')",
                 "mapped = ing.to_adata()", "joint = ing.to_adata_joint()")
    with harness.rejects(strict=True) as r:
        ing = sc.tl.Ingest(reference)
        ing.fit(fresh)
        ing.neighbors()
        for method in methods:
            ing.map_embedding(method)
        ing.map_labels("group", "knn")
        mapped = ing.to_adata()
    if not r.ok:
        return
    harness.check("group" not in fresh.obs and "group" in mapped.obs and list(mapped.obs["group"].astype(str)) == list(query.obs["group"].astype(str)),
                  "The steps of the Ingest object give other labels than sc.tl.ingest, or to_adata() changes the new cells in place", check="ingest object: labels",
                  expected=list(query.obs["group"].astype(str)), got=list(mapped.obs.get("group", pd.Series(dtype=str)).astype(str)))
    try:
        joint = ing.to_adata_joint()
    except AttributeError as e:
        harness.check(False, "Ingest.to_adata_joint fails: it calls AnnData.concatenate, which the installed anndata no longer has", check="ingest object: joint export",
                      expected="one object with the reference and the new cells", got=repr(e), why="The method is the documented way to get both sets of cells in one object.",
                      priority=harness.MID)
        raise
    labels = list(reference.obs["group"].astype(str)) + list(mapped.obs["group"].astype(str))
    harness.check(joint.n_obs == n and list(joint.obs["group"].astype(str)) == labels and list(joint.obs["batch"].astype(str)) == ["0"] * n_ref + ["1"] * (n - n_ref),
                  "Ingest.to_adata_joint does not return the reference cells and then the new cells with their labels", check="ingest object: joint export",
                  expected=labels, got=list(joint.obs.get("group", pd.Series(dtype=str)).astype(str)))


def density(p, adata):
    n = adata.n_obs
    rng = np.random.default_rng(p.int(0, 999))
    style = p.pick(["normal", "duplicates", "line"])
    emb = rng.normal(size=(n, 4))
    if style == "duplicates":
        emb[1::2] = emb[0]
    elif style == "line":
        emb[:, 1] = emb[:, 0]
    basis = p.pick(["umap", "tsne", "diffmap", "pca"])
    key = basis if not v1() else f"X_{basis}"
    adata.obsm[key] = emb
    kw = {}
    if p.bool():
        kw["groupby"] = ref("group")
    if p.bool():
        kw["components"] = p.pick(["1,2", "2,3", "1,3"])
    harness.note("embedding_density", {"basis": basis, "points": style, **kw})
    harness.code(f"adata.obsm[{key!r}] = np.array({np.round(emb, 4).tolist()!r})", f"dens = sc.tl.embedding_density(adata, {basis if v1() else 'obsm.' + basis!r}, out=True, **{kw!r})")
    adata.obsm[key] = np.round(emb, 4)
    with harness.rejects(strict=True) as r:
        dens = np.asarray(sc.tl.embedding_density(adata, basis if v1() else f"obsm.{basis}", out=True, **kw), dtype=float)
    if not r.ok:
        return
    harness.check(dens.shape == (n,), "embedding_density does not return one value per cell", check="embedding_density shape", expected=n, got=dens.shape)
    groups = adata.obs["group"].astype(str).to_numpy() if "groupby" in kw else np.array(["all"] * n)
    bad = []
    for g in np.unique(groups):
        d = dens[groups == g]
        if (groups == g).sum() < 3 or style != "normal":
            continue
        if not np.isfinite(d).all() or d.min() < -1e-9 or d.max() > 1 + 1e-9 or abs(d.max() - 1) > 1e-6:
            bad.append(f"group {g!r}: min {np.nanmin(d) if np.isfinite(d).any() else 'nan'}, max {np.nanmax(d) if np.isfinite(d).any() else 'nan'}, {int((~np.isfinite(d)).sum())} not finite")
    harness.check(not bad, "embedding_density is not scaled to [0, 1] inside each group", check="embedding_density range", got="; ".join(bad),
                  why="The documentation promises densities scaled to 0-1 per group; the plots use that scale.")


_datasets_done = False


def simulate(p, adata):
    global _datasets_done
    if p.int(0, 5) == 5:
        kw = {"n_variables": p.int(1, 12), "n_centers": p.int(1, 6), "n_observations": p.int(1, 60), "cluster_std": p.pick([1.0, 0.0, 5.0]), "rng": p.int(0, 5)}
        harness.code(f"b = sc.datasets.blobs(**{kw!r})")
        with harness.rejects(strict=True) as r:
            b = sc.datasets.blobs(**kw)
        if r.ok:
            harness.check(b.shape == (kw["n_observations"], kw["n_variables"]) and b.obs["blobs"].nunique() <= kw["n_centers"],
                          "sc.datasets.blobs returns the wrong size", check="blobs size", expected=kw, got=(b.shape, b.obs["blobs"].nunique()))
            again = sc.datasets.blobs(**kw)
            harness.check(close(b.X, again.X, rtol=0, atol=0), "sc.datasets.blobs differs for the same seed", check="blobs reproducible")
        if not _datasets_done:
            _datasets_done = True
            sizes = {"krumsiek11": (640, 11), "toggleswitch": (200, 2), "pbmc68k_reduced": (700, 765)}
            for name, shape in sizes.items():
                d = getattr(sc.datasets, name)()
                harness.check(d.shape == shape, f"sc.datasets.{name} has another size than documented", check=f"datasets {name}", expected=shape, got=d.shape)
        return
    model = p.pick(["toggleswitch", "krumsiek11"])
    kw = {"tmax": p.int(2, 60), "nrRealizations": p.int(1, 3)}
    if p.bool():
        kw["step"] = p.int(1, 5)
    if p.bool():
        kw["noiseObs"] = p.pick([0.01, 0.0, 0.5])
    if p.bool():
        kw["noiseDyn"] = p.pick([0.001, 0.0, 0.1])
    if p.bool():
        kw["branching"] = p.bool()
    seed = p.int(0, 5)
    harness.note("sim", {"model": model, **kw})
    harness.code("import tempfile", f"s = sc.tl.sim({model!r}, rng={seed}, writedir=tempfile.mkdtemp(), **{kw!r})")
    out = []
    for _ in range(2):
        tmp = tempfile.mkdtemp()
        try:
            with harness.rejects(strict=True) as r:
                out.append(sc.tl.sim(model, rng=seed, writedir=tmp, **kw))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if not r.ok:
            return
    s = out[0]
    X = np.asarray(s.X, dtype=float)
    genes = 2 if model == "toggleswitch" else 11
    harness.check(s.n_vars == genes and s.n_obs >= 1, "sim returns the wrong number of genes", check="sim shape", expected=genes, got=s.shape)
    harness.check(np.isfinite(X).all(), "sim returns NaN or infinite expression", check="sim finite", got=X)
    harness.check(close(X, out[1].X, rtol=0, atol=0), "sim gives different data for the same seed", check="sim reproducible", expected=X, got=np.asarray(out[1].X))


def cell_cycle(p, adata):
    log1p(adata)
    adata.X = scgen.dense(adata.X).astype(np.float64)
    harness.code("adata.X = adata.X.toarray() if sp.issparse(adata.X) else adata.X")
    genes = list(adata.var_names)
    s_genes = [g for g in genes if p.bool()]
    g2m_genes = [g for g in genes if p.bool()]
    kw = {"n_bins": p.int(2, 25)}  # ctrl_size is fixed by the function: the length of the shorter list
    seed = p.int(0, 5)
    harness.note("score_genes_cell_cycle", {"s_genes": s_genes, "g2m_genes": g2m_genes, **kw})
    harness.code(f"out = sc.tl.score_genes_cell_cycle(adata, s_genes={s_genes!r}, g2m_genes={g2m_genes!r}, rng={seed}, copy=True, **{kw!r})")
    with harness.rejects(strict=True) as r:
        out = sc.tl.score_genes_cell_cycle(adata, s_genes=s_genes, g2m_genes=g2m_genes, rng=seed, copy=True, **kw)
    if not r.ok:
        return
    s, g = out.obs["S_score"].to_numpy(float), out.obs["G2M_score"].to_numpy(float)
    phase = out.obs["phase"].astype(str).to_numpy()
    if np.isfinite(s).all() and np.isfinite(g).all():
        want = np.where((s < 0) & (g < 0), "G1", np.where(g > s, "G2M", "S"))
        harness.check(list(phase) == list(want), "score_genes_cell_cycle assigns a phase that does not follow its two scores", check="cell cycle phase",
                      expected=want, got=phase, why="The phase is used to regress out or to split by cell cycle.")
    with harness.rejects(strict=True) as r2:
        one = sc.tl.score_genes(adata, s_genes, score_name="S_score", rng=seed, copy=True, ctrl_size=min(len(s_genes), len(g2m_genes)), **kw)
    if r2.ok:
        harness.check(close(one.obs["S_score"].to_numpy(float), s), "score_genes_cell_cycle's S score differs from score_genes on the S genes",
                      check="cell cycle S score", expected=one.obs["S_score"].to_numpy(float), got=s)


def paga_tools(p, adata):
    log1p(adata)
    n = adata.n_obs
    k = min(p.int(2, 10), n - 1)
    cats = adata.obs["group"].nunique()
    if cats < 2 or k < 2:
        return
    harness.code(f"sc.pp.neighbors(adata, n_neighbors={k}, use_rep='X', rng=0)", f"sc.tl.paga(adata, groups={ref('group')!r})")
    with harness.rejects():
        sc.pp.neighbors(adata, n_neighbors=k, use_rep="X", rng=0)
        sc.tl.paga(adata, groups=ref("group"))
    if "paga" not in adata.uns:
        return
    which = p.pick(["degrees", "entropies", "compare"])
    harness.feature("paga_tool", which)
    if which == "degrees":
        harness.code("deg = sc.tl.paga_degrees(adata)")
        with harness.rejects(strict=True) as r:
            deg = np.asarray(sc.tl.paga_degrees(adata), dtype=float)
        if r.ok:
            C = scgen.dense(adata.uns["paga"]["connectivities"]).astype(float)
            sym = np.maximum(C, C.T)
            np.fill_diagonal(sym, 0)
            harness.check(len(deg) == cats and np.isfinite(deg).all() and deg.min() >= 0, "paga_degrees does not return one degree per group", check="paga_degrees",
                          expected=cats, got=deg)
            harness.check(close(deg, sym.sum(1), rtol=1e-3, atol=1e-4) or close(deg, (sym > 0).sum(1), rtol=0, atol=0),
                          "paga_degrees is neither the number nor the total weight of each group's edges", check="paga_degrees vs the graph",
                          expected=sym.sum(1), got=deg)
    elif which == "entropies":
        harness.code("ent = sc.tl.paga_expression_entropies(adata)")
        with harness.rejects(strict=True) as r:
            ent = np.asarray(sc.tl.paga_expression_entropies(adata), dtype=float)
        if r.ok:
            harness.check(len(ent) == cats and not (ent[np.isfinite(ent)] < -1e-9).any(), "paga_expression_entropies does not return one entropy per group",
                          check="paga_expression_entropies", expected=cats, got=ent)
    else:
        harness.code("res = sc.tl.paga_compare_paths(adata, adata)")
        with harness.rejects(strict=True) as r:
            res = sc.tl.paga_compare_paths(adata, adata)
        if r.ok:
            vals = [float(res.frac_steps), float(res.frac_paths)]
            harness.check(all(v != v or abs(v - 1.0) < 1e-9 for v in vals), "paga_compare_paths finds disagreement between a graph and itself",
                          check="paga_compare_paths with itself", expected=[1.0, 1.0], got=vals)


def modularity(p, adata):
    log1p(adata)
    n = adata.n_obs
    k = min(p.int(2, 10), n - 1)
    harness.code(f"sc.pp.neighbors(adata, n_neighbors={k}, use_rep='X', rng=0)")
    with harness.rejects():
        sc.pp.neighbors(adata, n_neighbors=k, use_rep="X", rng=0)
    if "connectivities" not in adata.obsp:
        return
    labels = adata.obs["group"].astype(str).to_numpy()
    A = scgen.dense(adata.obsp["connectivities"]).astype(np.float64)
    mode = p.pick(["adata", "undirected", "directed"])
    if mode == "directed":
        A = np.triu(A) + np.tril(A, -1) * 0.5  # no longer symmetric
        harness.code("A = adata.obsp['connectivities'].toarray()", "A = np.triu(A) + np.tril(A, -1) * 0.5",
                     "q = sc.metrics.modularity(sp.csr_matrix(A), adata.obs['group'].to_numpy(), is_directed=True)")
        call = lambda: sc.metrics.modularity(sp.csr_matrix(A), labels, is_directed=True)  # noqa: E731
    elif mode == "undirected":
        dense = p.bool()
        harness.code(f"q = sc.metrics.modularity(adata.obsp['connectivities']{'.toarray()' if dense else ''}, adata.obs['group'].to_numpy(), is_directed=False)")
        call = lambda: sc.metrics.modularity(A if dense else sp.csr_matrix(A), labels, is_directed=False)  # noqa: E731
    else:
        harness.code(f"q = sc.metrics.modularity(adata, {ref('group')!r})")
        call = lambda: sc.metrics.modularity(adata, ref("group"))  # noqa: E731
    with harness.rejects(strict=True) as r:
        q = float(call())
    if not r.ok:
        return
    total = A.sum()
    if total <= 0 or not np.isfinite(A).all():
        return
    same = labels[:, None] == labels[None, :]
    want = float(((A - np.outer(A.sum(1), A.sum(0)) / total) * same).sum() / total)
    harness.check(abs(q - want) <= 1e-6 + 1e-4 * abs(want), "sc.metrics.modularity differs from the modularity formula", check=f"modularity {mode}",
                  expected=want, got=q, why="Modularity is used to choose the clustering resolution.")


FUNCTIONS = [recipes, ingest, density, simulate, cell_cycle, paga_tools, modularity]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    preset = harness.setting("preset", p.pick(["scanpy-v1", "scanpy-v2-preview"]), "scanpy-v1")
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    adata, lines = scgen.adata(p, groups=True, min_n=6, max_n=40, min_m=3, max_m=20)
    harness.code(*lines, f"sc.settings.preset = {preset!r}", imports=scgen.IMPORTS)
    harness.note("data", f"{adata.n_obs} cells x {adata.n_vars} genes, {type(adata.X).__name__}, groups {adata.obs['group'].value_counts().to_dict()}")
    old = scgen.preset()
    scgen.use_preset(preset)
    try:
        fn(p, adata)
    finally:
        scgen.use_preset(old)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: scgen.seeds(2, len(FUNCTIONS), per=2))
