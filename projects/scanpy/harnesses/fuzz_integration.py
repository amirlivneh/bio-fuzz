#!/usr/bin/env python3
"""Fuzz scanpy's batch correction, doublet detection and sample demultiplexing.

Each input draws count data with a batch column, the settings preset, and one of:

1. ``sc.pp.combat`` (``covariates``, dense or sparse, ``out``): multiplying the data by a number
   multiplies the result, adding a number to every value adds it to the result, shuffling the
   cells shuffles the result, ``out=True`` returns what the in-place call stores, the result is
   finite for finite input, and the data stay writable for the next step,
   and one more gene that no cell expresses leaves the other genes' correction alone.
2. ``sc.pp.harmony_integrate`` (``flavor``, ``n_clusters``, ``theta``, ``sigma``, ``stop_rule``,
   ``seeding``, ``dtype``, iterations): one corrected row per cell, finite, the same seed gives
   the same result, the PCA it reads is left alone, and one batch has nothing to correct.
3. ``sc.pp.bbknn`` (``neighbors_within_batch``, ``metric``, ``trim``): every cell's stored
   distances are its nearest cells of each batch, computed by brute force with SciPy;
   connectivities are symmetric and in [0, 1].
4. ``sc.pp.scrublet_simulate_doublets``: every simulated doublet is the sum of its two parents
   (never more with UMI subsampling), the number of doublets follows ``sim_doublet_ratio``.
   ``sc.pp.scrublet`` (``threshold``, ``n_prin_comps``, ``knn_dist_metric``, ``batch``, ...):
   scores in [0, 1], the call follows the threshold, the same seed gives the same scores.
5. ``sc.pp.hashsolo`` (``priors``, ``n_noise_barcodes``): the three probabilities of a cell add
   up to 1, and a cell that carries one clear hashtag is assigned to it.
6. ``sc.pp.normalize_shifted_clr`` (``alpha``) vs ``log1p(4 * alpha * x)`` minus its row mean;
   dense equals sparse.
7. The ``sc.external`` wrappers for scanorama, MAGIC, TriMap, PHATE, PhenoGraph, Wishbone, Palantir,
   Harmony time series, SAM, pypairs and mnnpy, with small stand-ins
   for those packages (none is installed, and no input needs one): each wrapper hands the documented
   data and settings to the package, and stores the result at the documented place, in place or as a copy.
"""

from importlib.machinery import ModuleSpec
import sys
import types
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from packaging.version import Version
from scipy.spatial.distance import cdist

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc
    import scanpy.preprocessing._harmony._kernels  # noqa: F401 - loaded on first use otherwise, which is too late for coverage
    import scanpy.preprocessing._harmony.core  # noqa: F401
    import scanpy.external as sce
    import scanpy.external.pp._magic as magic_wrapper
    import scanpy.external.tl._phenograph as phenograph_wrapper
    import scanpy.external.tl._pypairs as pypairs_wrapper

import scgen  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
scgen.warm_up(pynndescent=True)


def close(a, b, rtol=1e-5, atol=1e-6):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def v1():
    return scgen.preset() == "scanpy-v1"


def ref(column):
    """How a function with a legacy spelling names an ``obs`` column under the preset in use."""
    return column if v1() else f"obs.{column}"


def log1p(adata):
    adata.X = adata.X.log1p() if sp.issparse(adata.X) else np.log1p(adata.X)
    harness.code("adata.X = adata.X.log1p() if sp.issparse(adata.X) else np.log1p(adata.X)")


def combat(p, adata):
    log1p(adata)
    n = adata.n_obs
    covs = []
    if p.bool():
        adata.obs["age"] = np.round(p.floats(n, -3, 3), 3)
        harness.code(f"adata.obs['age'] = {adata.obs['age'].tolist()!r}")
        covs.append("age")
    if p.bool():
        adata.obs["sex"] = pd.Categorical([f"s{p.int(0, 1)}" for _ in range(n)])
        harness.code(f"adata.obs['sex'] = pd.Categorical({list(adata.obs['sex'])!r})")
        covs.append("sex")
    kw = {"covariates": [ref(c) for c in covs]} if covs else {}
    harness.note("combat", kw)
    harness.code(f"out = sc.pp.combat(adata.copy(), {ref('group')!r}, out=True, **{kw!r})")

    def run(a):
        return np.asarray(sc.pp.combat(a, ref("group"), out=True, **kw), dtype=np.float64)

    with harness.rejects(strict=True) as r:
        out = run(adata.copy())
    if not r.ok:
        return
    X = scgen.dense(adata.X).astype(np.float64)
    harness.check(out.shape == X.shape, "combat returns a matrix of another shape", check="combat shape", expected=X.shape, got=out.shape)
    sizes = adata.obs["group"].value_counts()
    sizes = sizes[sizes > 0]
    # The checks need a model that the data can determine: two batches or more, two cells in each,
    # covariates that are not a mix of the batches (ComBat inverts the design matrix), no gene that is
    # constant inside one batch but not in all (its batch variance is 0, a known limit of ComBat), and three
    # genes or more to estimate the priors from.
    design = pd.get_dummies(adata.obs["group"].astype(str)).to_numpy(float)
    if "age" in covs:
        design = np.column_stack([design, adata.obs["age"].to_numpy(float)])
    if "sex" in covs:
        design = np.column_stack([design, pd.get_dummies(adata.obs["sex"].astype(str), drop_first=True).to_numpy(float)])
    sound = len(sizes) >= 2 and sizes.min() >= 4 and n >= design.shape[1] + 2 and np.linalg.cond(design) < 1e3
    labels = adata.obs["group"].astype(str).to_numpy()
    varies = np.array([X[labels == b].var(0) > 0 for b in sizes.index.astype(str)])
    if not sound or not (varies.all(0) | ~varies.any(0)).all() or varies.all(0).sum() < 3:
        return
    if np.isfinite(X).all() and np.abs(X).max() < 1e4:
        harness.check(np.isfinite(out).all(), "combat returns NaN or infinite values for finite data", check="combat finite",
                      got=f"{int((~np.isfinite(out)).sum())} of {out.size} values are not finite; batch sizes {sizes.to_dict()}",
                      why="One NaN makes PCA and every later step fail or return NaN.")
    if not np.isfinite(out).all() or np.abs(X).max() >= 1e4:
        return
    scale = float(np.abs(out).max()) + 1.0
    which = p.pick(["scale", "shift", "shuffle", "inplace", "silent_gene"])
    if which == "scale":
        b = adata.copy()
        b.X = b.X * 2.0
        harness.code("b = adata.copy()", "b.X = b.X * 2.0", f"twice = sc.pp.combat(b, {ref('group')!r}, out=True, **{kw!r})")
        with harness.rejects(strict=True) as r2:
            got = run(b)
        if r2.ok:
            harness.check(close(got, out * 2.0, rtol=1e-4, atol=1e-6 * scale), "combat of doubled data is not the doubled result",
                          check="combat scales with the data", expected=out * 2.0, got=got,
                          why="ComBat standardizes each gene, so the unit of the data cannot change the correction.")
    elif which == "shift":
        if not varies.all():
            return  # genes that no cell expresses change the correction, which "silent_gene" reports
        b = adata.copy()
        b.X = X + 3.0
        harness.code("b = adata.copy()", "b.X = (b.X.toarray() if sp.issparse(b.X) else b.X) + 3.0",
                     f"shifted = sc.pp.combat(b, {ref('group')!r}, out=True, **{kw!r})")
        with harness.rejects(strict=True) as r2:
            got = run(b)
        if r2.ok:
            harness.check(close(got, out + 3.0, rtol=1e-4, atol=1e-6 * scale), "combat of data plus a constant is not the result plus that constant",
                          check="combat shifts with the data", expected=out + 3.0, got=got,
                          why="ComBat removes each gene's mean before it estimates the batch effect, so a shared offset must pass through.")
    elif which == "shuffle":
        if ((X.max(0) == X.min(0)) & (X[0] != 0)).any():
            return  # one value other than 0 in every cell: rounding, and so the order, decides whether the variance is 0
        order = np.random.default_rng(p.int(0, 99)).permutation(n)
        b = adata[order].copy()
        harness.code(f"order = {order.tolist()!r}", f"shuffled = sc.pp.combat(adata[order].copy(), {ref('group')!r}, out=True, **{kw!r})")
        with harness.rejects(strict=True) as r2:
            got = run(b)
        if r2.ok:
            harness.check(close(got, out[order], rtol=1e-4, atol=1e-6 * scale), "combat changes when the cells are in another order",
                          check="combat cell order", expected=out[order], got=got)
    elif which == "silent_gene":
        if not varies.all():
            return
        b = ad.AnnData(X=np.column_stack([X, np.zeros(n)]), obs=adata.obs.copy())
        harness.code("b = ad.AnnData(X=np.column_stack([adata.X.toarray() if sp.issparse(adata.X) else adata.X, np.zeros(adata.n_obs)]), obs=adata.obs.copy())",
                     f"wider = sc.pp.combat(b, {ref('group')!r}, out=True, **{kw!r})[:, :-1]")
        with harness.rejects(strict=True) as r2:
            got = run(b)[:, :-1]
        if r2.ok:
            harness.check(close(got, out, rtol=1e-4, atol=1e-6 * scale), "one more gene that no cell expresses changes combat's correction of every other gene",
                          check="combat ignores a gene expressed nowhere", expected=out, got=got,
                          why="A gene with no counts carries no information about the batches. ComBat in sva leaves such genes out of its estimates.")
    else:
        b = adata.copy()
        harness.code("b = adata.copy()", f"sc.pp.combat(b, {ref('group')!r}, **{kw!r})", "sc.pp.scale(b)")
        with harness.rejects(strict=True) as r2:
            sc.pp.combat(b, ref("group"), **kw)
        if r2.ok:
            harness.check(close(scgen.dense(b.X), out, rtol=1e-6), "combat stores another result than out=True returns", check="combat in place",
                          expected=out, got=scgen.dense(b.X))
            writable = sp.issparse(b.X) or bool(np.asarray(b.X).flags.writeable)
            harness.check(writable, "combat leaves adata.X read-only, so the next in-place step (scale, log1p, regress_out) fails",
                          check="combat leaves X writable", expected="a writable array", got="adata.X.flags.writeable is False",
                          why="Batch correction is followed by scaling in the standard workflow, and that call then raises.")


def harmony(p, adata):
    log1p(adata)
    n, m = adata.shape
    k = p.int(1, max(1, min(n, m) - 1))
    if min(n, m) < 2:
        return
    with harness.rejects():
        sc.pp.pca(adata, n_comps=k, rng=0)
    if "pca" not in adata.uns:
        return
    harness.code(f"sc.pp.pca(adata, n_comps={k}, rng=0)")
    pca_key = "X_pca" if v1() else "pca"
    before = np.array(adata.obsm[pca_key], dtype=np.float64)
    kw = {"flavor": harness.setting("flavor", p.pick(["harmony2", "harmony1"]), "harmony2"), "max_iter_harmony": p.int(1, 3)}
    if p.bool():
        kw["n_clusters"] = p.int(1, 6)
    if p.bool():
        kw["theta"] = p.pick([2.0, 0.0, 1.0, 10.0])
    if p.bool():
        kw["sigma"] = p.pick([0.1, 0.05, 1.0])
    if p.bool():
        kw["stop_rule"] = p.pick(["reference_record", "reference", "paper", "paper_window3"])
    if p.bool():
        kw["seeding"] = p.pick(["afkmc2", "kmeans", "kmeans++", "paper_nearest"])
    if p.bool():
        kw["dtype"] = p.pick(["float64", "float32"])
    if p.bool():
        kw["penalty_combine"] = p.pick(["product", "sum"])
    if p.bool():
        kw["low_memory"] = True
    if p.bool():
        kw["tau"] = p.pick([0, 5])
    if p.bool():
        kw["ridge_lambda"] = p.pick([1.0, 0.0, 10.0])
    one_batch = p.int(0, 7) == 7
    if one_batch:
        adata.obs["group"] = pd.Categorical(["t0"] * n)
        harness.code(f"adata.obs['group'] = pd.Categorical(['t0'] * {n})")
    seed = p.int(0, 5)
    harness.note("harmony_integrate", kw)
    harness.code(f"out = sc.pp.harmony_integrate(adata, 'obs.group', rng={seed}, out=True, **{kw!r})")
    with harness.rejects(strict=True) as r:
        out = np.asarray(sc.pp.harmony_integrate(adata, "obs.group", rng=seed, out=True, **kw))
    if not r.ok:
        return
    harness.check(out.shape == before.shape, "harmony_integrate returns another shape than the PCA it corrects", check="harmony shape",
                  expected=before.shape, got=out.shape)
    harness.check(close(adata.obsm[pca_key], before, rtol=0, atol=0), "harmony_integrate changes the PCA it reads", check="harmony leaves its input")
    if np.isfinite(before).all():
        harness.check(np.isfinite(out).all(), "harmony_integrate returns NaN or infinite coordinates", check="harmony finite",
                      got=f"{int((~np.isfinite(out)).sum())} of {out.size} values are not finite",
                      why="The corrected coordinates feed the neighbor graph; one NaN breaks it.")
    if not np.isfinite(out).all():
        return
    again = np.asarray(sc.pp.harmony_integrate(adata, "obs.group", rng=seed, out=True, **kw))
    harness.check(close(out, again, rtol=1e-6, atol=1e-8), "harmony_integrate gives different results for the same seed", check="harmony reproducible",
                  expected=out, got=again)
    if one_batch:
        harness.check(close(out, before, rtol=1e-3, atol=1e-3 * (np.abs(before).max() + 1)), "harmony_integrate moves cells when there is only one batch",
                      check="harmony single batch", expected=before, got=out,
                      why="With one batch there is no batch effect, so the corrected coordinates must equal the input.")


def bbknn(p, adata):
    log1p(adata)
    n = adata.n_obs
    k = p.int(1, 4)
    metric = harness.setting("metric", p.pick(["euclidean", "manhattan", "cosine", "chebyshev"]), "euclidean")
    kw = {"neighbors_within_batch": k, "metric": metric}
    if k * adata.obs["group"].nunique() < 2:  # every cell would have itself as its only neighbor
        return
    if p.bool():
        kw["trim"] = p.pick([0, 1, 3, 50])
    harness.note("bbknn", kw)
    harness.code(f"res = sc.pp.bbknn(adata, batch='obs.group', use='X', out=True, **{kw!r})")
    with harness.rejects(strict=True) as r:
        res = sc.pp.bbknn(adata, batch="obs.group", use="X", out=True, **kw)
    if not r.ok:
        return
    D, C = sp.csr_matrix(res.distances), sp.csr_matrix(res.connectivities)
    harness.check(D.shape == (n, n) and C.shape == (n, n), "bbknn graph has the wrong shape", check="bbknn shape", expected=(n, n), got=(D.shape, C.shape))
    Cd = C.toarray().astype(float)
    harness.check(close(Cd, Cd.T, atol=1e-6) and np.isfinite(Cd).all() and Cd.min() >= 0 and Cd.max() <= 1 + 1e-6,
                  "bbknn connectivities are not symmetric and in [0, 1]", check="bbknn connectivities", got=np.round(Cd, 4))
    X = scgen.dense(adata.X).astype(np.float64)
    if not np.isfinite(X).all():
        return
    with np.errstate(all="ignore"):
        full = cdist(X, X, metric="cityblock" if metric == "manhattan" else metric)
    if not np.isfinite(full).all():
        return
    labels = adata.obs["group"].astype(str).to_numpy()
    diffs = []
    for i in range(n):
        want = []
        for b in np.unique(labels):
            idx = np.where(labels == b)[0]
            want += sorted(full[i, idx])[:k]
        want = np.sort(np.array(want))
        if (want <= 1e-9).sum() != 1:  # a duplicate of the cell: a stored zero cannot be told from no edge
            continue
        want = want[1:]
        got = np.sort(D[i].data)
        if len(got) != len(want) or not np.allclose(got, want, rtol=1e-4, atol=1e-5):
            diffs.append(f"cell {i}: stored {np.round(got, 4).tolist()}, the nearest {k} of each batch are {np.round(want, 4).tolist()}")
    harness.check(not diffs, "bbknn does not store each cell's nearest neighbors of every batch", check="bbknn distances vs brute force",
                  got="; ".join(diffs[:5]), why="Clustering and UMAP after bbknn rest on this graph; a wrong neighbor links unrelated cells.")


def doublets(p, adata):
    n, m = adata.shape
    X = scgen.dense(adata.X).astype(np.float64)
    seed = p.int(0, 5)
    if p.bool():
        ratio = harness.setting("sim_doublet_ratio", p.pick([2.0, 1.0, 0.5, 3.0]), 2.0)
        sub = harness.setting("synthetic_doublet_umi_subsampling", p.pick([1.0, 0.5, 0.1]), 1.0)
        harness.code(f"sim = sc.pp.scrublet_simulate_doublets(adata, sim_doublet_ratio={ratio}, synthetic_doublet_umi_subsampling={sub}, rng={seed})")
        with harness.rejects(strict=True) as r:
            sim = sc.pp.scrublet_simulate_doublets(adata, sim_doublet_ratio=ratio, synthetic_doublet_umi_subsampling=sub, rng=seed)
        if not r.ok:
            return
        parents = np.asarray(sim.obsm["doublet_parents"])
        S = scgen.dense(sim.X).astype(np.float64)
        harness.check(sim.n_obs == int(ratio * n) and parents.shape == (sim.n_obs, 2), "scrublet_simulate_doublets returns the wrong number of doublets",
                      check="simulated doublet count", expected=int(ratio * n), got=(sim.n_obs, parents.shape))
        harness.check(parents.size == 0 or (parents.min() >= 0 and parents.max() < n), "doublet_parents names a cell that does not exist",
                      check="doublet parents exist", got=parents)
        want = X[parents[:, 0]] + X[parents[:, 1]]
        if sub == 1.0:
            harness.check(close(S, want), "a simulated doublet is not the sum of its two parent cells", check="doublet is the sum of its parents",
                          expected=want, got=S, why="Doublet scores compare real cells with these simulated ones.")
        elif np.isfinite(want).all() and (X == np.round(X)).all():  # subsampling draws whole molecules
            harness.check(bool((S <= want + 1e-6).all() and (S >= -1e-9).all()), "a subsampled doublet holds more counts than its two parents together",
                          check="subsampled doublet within its parents", expected=want, got=S)
        return
    kw = {"n_prin_comps": p.int(1, max(1, min(n, m) - 1)), "sim_doublet_ratio": p.pick([2.0, 1.0, 3.0])}
    if p.bool():
        kw["threshold"] = p.pick([0.25, 0.1, 0.5, 0.0, 1.0])
    if p.bool():
        kw["knn_dist_metric"] = p.pick(["euclidean", "manhattan", "cosine"])
    for name in ("normalize_variance", "log_transform", "mean_center", "get_doublet_neighbor_parents"):
        if p.bool():
            kw[name] = p.bool()
    if p.bool():
        kw["n_neighbors"] = p.int(1, 10)
    if p.bool():
        kw["expected_doublet_rate"] = p.pick([0.05, 0.01, 0.5])
    if p.bool():
        kw["use_approx_neighbors"] = False
    by_batch = p.int(0, 4) == 4
    if by_batch:
        kw["batch_key" if v1() else "batch"] = ref("group")
    # scrublet first drops genes found in fewer than 3 cells and cells with fewer than 3 genes. What is
    # left must be a data set: a few cells and genes in every batch. (The 2.0 preview also selects
    # genes with a loess fit, which crashes the process on a handful of genes, see fuzz_hvg.py.)
    groups = [np.arange(n)] if not by_batch else [np.where(adata.obs["group"].to_numpy() == g)[0] for g in adata.obs["group"].cat.categories]
    for g in groups:
        sub = X[g][:, (X[g] > 0).sum(0) >= 3]
        sub = sub[(sub > 0).sum(1) >= 3]
        if len(sub) < 8 or (sub.var(0) > 0).sum() <= 5:
            return
    harness.note("scrublet", kw)
    harness.code(f"out = sc.pp.scrublet(adata, rng={seed}, verbose=False, copy=True, **{kw!r})")
    with harness.rejects(strict=True) as r:
        out = sc.pp.scrublet(adata, rng=seed, verbose=False, copy=True, **kw)
    if not r.ok:
        return
    score = out.obs["doublet_score"].to_numpy(float)
    seen = np.isfinite(score)  # a cell that scrublet's own filter drops has no score
    harness.check(len(score) == n and seen.any() and score[seen].min() >= 0 and score[seen].max() <= 1, "scrublet doublet scores are not in [0, 1]",
                  check="scrublet scores in range", got=score)
    if "threshold" in kw and not by_batch and "predicted_doublet" in out.obs:
        called = out.obs["predicted_doublet"].to_numpy()[seen].astype(bool)
        score = score[seen]
        harness.check(list(called) == list(score > kw["threshold"]), "scrublet's doublet call does not follow the threshold", check="scrublet call follows threshold",
                      expected=(score > kw["threshold"]), got=called, why="Cells called doublets are removed from the data set.")
    with harness.rejects(strict=True) as r2:
        again = sc.pp.scrublet(adata, rng=seed, verbose=False, copy=True, **kw)
    if r2.ok:
        score = out.obs["doublet_score"].to_numpy(float)
        harness.check(close(again.obs["doublet_score"].to_numpy(float), score), "scrublet gives different scores for the same seed", check="scrublet reproducible",
                      expected=score, got=again.obs["doublet_score"].to_numpy(float))


def hashsolo(p, adata):
    n = adata.n_obs
    k = p.int(3, 5) if p.int(0, 9) else 2
    rng = np.random.default_rng(p.int(0, 10**6))
    signal = p.pick([200, 1000, 50])
    owner = np.array([p.int(0, k - 1) for _ in range(n)])
    counts = rng.poisson(3, size=(n, k)).astype(float)
    counts[np.arange(n), owner] += signal
    style = p.pick(["clean", "doublet", "empty"])
    if style == "doublet":
        counts[0, (owner[0] + 1) % k] += signal
    elif style == "empty":
        counts[0] = rng.poisson(3, size=k)
    for j in range(k):
        adata.obs[f"h{j}"] = counts[:, j]
    kw = {}
    if p.bool():
        kw["priors"] = p.pick([(0.01, 0.8, 0.19), (0.1, 0.8, 0.1), (0.3, 0.4, 0.3)])
    if p.bool():
        kw["n_noise_barcodes"] = p.int(1, k - 1)
    names = [f"obs.h{j}" for j in range(k)]
    harness.note("hashsolo", {"hashes": k, "style": style, **kw})
    harness.code(f"counts = np.array({counts.tolist()!r})", *[f"adata.obs['h{j}'] = counts[:, {j}]" for j in range(k)],
                 f"res = sc.pp.hashsolo(adata, {names!r}, out=True, **{kw!r})")
    with harness.rejects(strict=True) as r:
        res = sc.pp.hashsolo(adata, names, out=True, **kw)
    if not r.ok:
        return
    prob = np.asarray(res.probabilities, dtype=float)
    harness.check(prob.shape == (n, 3) and np.isfinite(prob).all() and close(prob.sum(1), np.ones(n), atol=1e-6) and prob.min() >= 0,
                  "hashsolo's negative, singlet and doublet probabilities do not add up to 1", check="hashsolo probabilities", got=np.round(prob, 6))
    if signal >= 200 and not kw and style == "clean" and n >= 8 and len(set(owner.tolist())) == k:
        cls = [str(c) for c in np.asarray(res.classification)]
        noise = np.sort(counts, axis=1)[:, -2]
        bad = [f"cell {i}: hashtag h{owner[i]} has {counts[i, owner[i]]:.0f} counts of {counts[i].sum():.0f}, called {cls[i]!r}"
               for i in range(n) if noise[i] <= 5 and cls[i] != f"h{owner[i]}"]
        harness.check(not bad, "hashsolo does not assign a cell to its one clear hashtag", check="hashsolo assigns clear singlets", got="; ".join(bad[:5]),
                      why="A wrong assignment puts a cell in the wrong sample.")


def shifted_clr(p, adata):
    alpha = p.pick([None, 0.5, 1.0, 0.05, 10.0])
    harness.note("normalize_shifted_clr", {"alpha": alpha})
    harness.code(f"out = sc.pp.normalize_shifted_clr(adata, alpha={alpha!r}, out=True)")
    X = scgen.dense(adata.X).astype(np.float64)
    with harness.rejects(strict=True) as r:
        out = scgen.dense(sc.pp.normalize_shifted_clr(adata.copy(), alpha=alpha, out=True)).astype(np.float64)
    if not r.ok:
        return
    harness.check(out.shape == X.shape, "normalize_shifted_clr returns another shape", check="shifted clr shape", expected=X.shape, got=out.shape)
    if not np.isfinite(X).all() or X.max() > 1e5:
        return
    harness.check(close(out.sum(1), np.zeros(len(out)), atol=1e-3 * max(1, X.shape[1])), "normalize_shifted_clr rows do not add up to 0",
                  check="shifted clr rows are centered", got=np.round(out.sum(1), 5))
    if alpha is not None:
        with np.errstate(all="ignore"):
            want = np.log1p(4 * alpha * X)
            want = want - want.mean(1, keepdims=True)
        harness.check(close(out, want, rtol=1e-4, atol=1e-4), "normalize_shifted_clr differs from log1p(4 * alpha * x) minus its row mean",
                      check="shifted clr formula", expected=want, got=out, why="This is the documented formula; clustering runs on these values.")
    other = adata.copy()
    other.X = X if sp.issparse(adata.X) else sp.csr_matrix(X)
    with harness.rejects(strict=True) as r2:
        got = scgen.dense(sc.pp.normalize_shifted_clr(other, alpha=alpha, out=True)).astype(np.float64)
    if r2.ok:
        harness.check(close(out, got, rtol=1e-4, atol=1e-4), "normalize_shifted_clr: dense and sparse input disagree", check="shifted clr storage agree",
                      expected=out, got=got)


CALLS = []


def install_stand_ins():
    """Put small stand-ins for the packages behind ``sc.external`` in ``sys.modules``. Each records its settings and returns a known function of its input."""
    dense = lambda x: np.asarray(x.todense() if sp.issparse(x) else x, dtype=float)  # noqa: E731

    def assemble(datasets, **kw):
        CALLS.append(("scanorama", kw))
        return [np.asarray(d, dtype=float) + 100.0 * (i + 1) for i, d in enumerate(datasets)]

    class MAGIC:
        def __init__(self, **kw):
            CALLS.append(("magic", kw))

        def fit_transform(self, adata, genes=None):
            if genes == "pca_only":
                return ad.AnnData(dense(adata.X)[:, :2] * 3.0, obs=adata.obs.copy())
            out = adata.copy()
            out.X = dense(adata.X) * 2.0
            return out if genes in (None, "all_genes") else out[:, list(genes)].copy()

    class TRIMAP:
        def __init__(self, **kw):
            CALLS.append(("trimap", kw))
            self.n = kw["n_dims"]

        def fit_transform(self, x):
            return np.resize(np.asarray(x, dtype=float), (x.shape[0], self.n)) + 1.0

    class PHATE:
        def __init__(self, **kw):
            CALLS.append(("phate", kw))
            self.n = kw["n_components"]

        def fit_transform(self, adata):
            return dense(adata.X).sum(axis=1, keepdims=True).repeat(self.n, axis=1)

    def cluster(data, **kw):
        CALLS.append(("phenograph", kw))
        n = np.asarray(data).shape[0]
        return np.arange(n) % 3, sp.coo_matrix(np.eye(n)), 0.25

    def c_wishbone(data, **kw):
        CALLS.append(("wishbone", dict(kw, data=np.array(data))))
        n = data.shape[0]
        return {"Trajectory": np.arange(n, dtype=float) * 3.0 + 5.0, "Branches": np.arange(n) % 3 + 1.0}

    def run_diffusion_maps(df, **kw):
        CALLS.append(("palantir diffusion", dict(kw, data=df)))
        n = df.shape[0]
        vectors = pd.DataFrame(np.arange(n * kw["n_components"], dtype=float).reshape(n, kw["n_components"]), index=getattr(df, "index", None))
        return {"EigenVectors": vectors, "EigenValues": pd.Series(np.arange(kw["n_components"], dtype=float)), "T": sp.identity(n, format="csr") * 0.5}

    def determine_multiscale_space(dm_res, n_eigs=None):
        CALLS.append(("palantir multiscale", {"n_eigs": n_eigs}))
        return dm_res["EigenVectors"].iloc[:, : n_eigs or 2] + 0.5

    def run_magic_imputation(data, dm_res, n_steps=3):
        CALLS.append(("palantir imputation", {"n_steps": n_steps}))
        return data * 2.0

    def run_palantir(ms_data, **kw):
        CALLS.append(("palantir run", dict(kw, data=ms_data)))
        return ("palantir result", kw["early_cell"])

    def augmented_affinity_matrix(**kw):
        CALLS.append(("harmony", kw))
        n = kw["data_df"].shape[0]
        return sp.identity(n, format="csr") * 2.0, sp.identity(n, format="csr")

    def force_directed_layout(affinity, index):
        return pd.DataFrame(np.arange(2.0 * len(index)).reshape(len(index), 2), index=index)

    class SAM:
        def __init__(self, counts, inplace):
            CALLS.append(("sam", {"inplace": inplace}))
            self.adata = counts if inplace else counts.copy()

        def run(self, **kw):
            CALLS.append(("sam run", kw))
            self.adata.uns.update(nnm="graph", preprocess_args={"a": 1}, run_args=dict(kw), ranked_genes=list(self.adata.var_names))

    def mnn_correct(*datas, **kw):
        CALLS.append(("mnn", dict(kw, count=len(datas), normalization=sys.modules["mnnpy"].settings.normalization)))
        return datas[0], ["pairs"], ["angles"]

    def sandbag(**kw):
        CALLS.append(("sandbag", kw))
        return {"G1": [("a", "b")]}

    def cyclone(**kw):
        CALLS.append(("cyclone", kw))
        return pd.DataFrame({"G1": [0.5]})

    space = types.SimpleNamespace
    modules = {
        "scanorama": {"assemble": assemble}, "magic": {"MAGIC": MAGIC}, "trimap": {"TRIMAP": TRIMAP}, "phate": {"PHATE": PHATE}, "phenograph": {"cluster": cluster},
        "wishbone": {}, "wishbone.core": {"wishbone": c_wishbone},
        "palantir": {}, "palantir.utils": {"run_diffusion_maps": run_diffusion_maps, "determine_multiscale_space": determine_multiscale_space, "run_magic_imputation": run_magic_imputation},
        "palantir.core": {"run_palantir": run_palantir},
        "harmony": {"core": space(augmented_affinity_matrix=augmented_affinity_matrix), "plot": space(force_directed_layout=force_directed_layout)},
        "samalg": {"SAM": SAM}, "mnnpy": {"settings": space(normalization=None), "mnn_correct": mnn_correct},
        "pypairs": {"settings": space()}, "pypairs.pairs": {"sandbag": sandbag, "cyclone": cyclone},
    }
    for name, members in modules.items():
        module = types.ModuleType(name)
        module.__spec__ = ModuleSpec(name, None)
        module.__dict__.update(members)
        sys.modules[name] = module
    # The wrappers ask the package metadata for the installed version; the stand-ins have none.
    magic_wrapper.pkg_version = phenograph_wrapper.pkg_version = pypairs_wrapper.pkg_version = lambda name: Version("99.0")


install_stand_ins()


def wrap_wishbone(p, adata, X0, pca, why):
    n = adata.n_obs
    adata.obsm["X_diffmap"] = pca
    names = list(adata.obs_names)
    start = p.pick([names[p.int(0, n - 1)], names[p.int(0, n - 1)], "no such cell"])
    branch = p.bool()
    components = p.pick([(1, 2, 3), (0, 1), [3]])
    waypoints = p.pick(["few", "too many", "names", "names with a stranger"])
    present = [names[i] for i in sorted({p.int(0, n - 1) for _ in range(3)})]
    num = {"few": p.int(1, n), "too many": n + p.int(1, 5), "names": present, "names with a stranger": present + ["stranger"]}[waypoints]
    harness.note("case", dict(start_cell=start, branch=branch, components=components, num_waypoints=num))
    harness.code(f"sce.tl.wishbone(adata, {start!r}, branch={branch}, components={components!r}, num_waypoints={num!r})  # with a stand-in for wishbone.core.wishbone")
    refused = start == "no such cell" or waypoints == "too many"
    with harness.rejects(RuntimeError) as r:
        sce.tl.wishbone(adata, start, branch=branch, components=components, num_waypoints=num)
    harness.check(r.ok != refused, "sc.external.tl.wishbone accepts a start cell or a waypoint count that it documents as refused, or the reverse", check="wishbone: refusals",
                  expected="RuntimeError" if refused else "accepted", got="accepted" if r.ok else repr(r.error))
    if not r.ok:
        return
    sent = CALLS[0][1]
    harness.check(sent["s"] == names.index(start) and close(sent["data"], pca[:, list(components)]) and sent["branch"] == branch,
                  "sc.external.tl.wishbone passes another start cell or other diffusion components to the package", check="wishbone: start and components",
                  expected=(names.index(start), list(components)), got=(sent["s"], sent["data"].shape), why=why)
    want = np.arange(n) / max(n - 1, 1)
    harness.check(close(adata.obs["trajectory_wishbone"], want) and ("branch_wishbone" in adata.obs) == branch, "sc.external.tl.wishbone does not store the trajectory scaled to 0 to 1, or the branches",
                  check="wishbone: stored results", expected=want, got=adata.obs["trajectory_wishbone"].to_numpy(), why=why)
    if isinstance(num, list):
        harness.check(list(sent["num_waypoints"]) == present, "sc.external.tl.wishbone keeps only the waypoints that are not in the data, although it says that it removes those",
                      check="wishbone: waypoints in the data are kept", expected=present, got=sent["num_waypoints"], priority=harness.MID,
                      why="With one unknown name in the list, the trajectory is computed from that unknown name alone and every waypoint the user chose is dropped.")


def wrap_palantir(p, adata, X0, pca, why):
    n = adata.n_obs
    names = list(adata.obs_names)
    adata.obsm["X_pca"] = pca
    adata.obsp["distances"] = sp.identity(n, format="csr") * 3.0
    adata.obsp["mine"] = sp.identity(n, format="csr") * 7.0
    kw = {"n_components": p.int(1, 4), "knn": p.int(2, 9), "use_adjacency_matrix": p.bool(), "distances_key": p.pick([None, "mine"]), "n_eigs": p.pick([None, 1]),
          "impute_data": p.bool(), "n_steps": p.int(1, 4), "copy": p.bool()}
    harness.note("case", kw)
    harness.code(f"out = sce.tl.palantir(adata, **{kw!r})  # with stand-ins for palantir.utils")
    with harness.rejects(strict=True) as r:
        out = sce.tl.palantir(adata, **kw)
    if not r.ok:
        return
    target = out if kw["copy"] else adata
    harness.check((out is None) != kw["copy"] and ("X_palantir_multiscale" in adata.obsm) != kw["copy"], "sc.external.tl.palantir(copy=...) changes or returns the wrong object", check="palantir: copy", got=type(out).__name__)
    sent = CALLS[0][1]["data"]
    if kw["use_adjacency_matrix"]:
        want = 7.0 if kw["distances_key"] else 3.0
        harness.check(sp.issparse(sent) and sent[0, 0] == want, "sc.external.tl.palantir passes another distance matrix than distances_key names", check="palantir: input", expected=want, got=repr(sent), why=why)
    else:
        harness.check(isinstance(sent, pd.DataFrame) and list(sent.index) == names and close(sent.to_numpy(), pca), "sc.external.tl.palantir does not pass the PCA coordinates by cell name",
                      check="palantir: input", why=why)
    vectors = np.arange(n * kw["n_components"], dtype=float).reshape(n, kw["n_components"])
    harness.check(close(target.obsm["X_palantir_diff_comp"], vectors) and close(target.uns["palantir_EigenValues"], np.arange(kw["n_components"]))
                  and close(target.obsm["X_palantir_multiscale"], vectors[:, : kw["n_eigs"] or 2] + 0.5) and target.obsp["palantir_diff_op"][0, 0] == 0.5,
                  "sc.external.tl.palantir stores the results under other keys than documented", check="palantir: stored results", got=(sorted(target.obsm), sorted(target.uns)), why=why)
    harness.check(("palantir_imp" in target.layers) == kw["impute_data"] and (not kw["impute_data"] or close(scgen.dense(target.layers["palantir_imp"]), X0 * 2.0)),
                  "sc.external.tl.palantir does not store the imputed data as a layer when asked", check="palantir: imputation", got=sorted(map(str, target.layers)), why=why)
    early = names[p.int(0, n - 1)]
    result = sce.tl.palantir_results(target, early, knn=kw["knn"], num_waypoints=5)
    sent = CALLS[-1][1]
    harness.check(result == ("palantir result", early) and list(sent["data"].index) == names and close(sent["data"].to_numpy(), target.obsm["X_palantir_multiscale"]) and sent["knn"] == kw["knn"],
                  "sc.external.tl.palantir_results does not pass the multiscale space by cell name", check="palantir: results call", got=result, why=why)


def wrap_harmony(p, adata, X0, pca, why):
    n = adata.n_obs
    times = [f"t{p.int(0, 3)}" for _ in range(n)]
    categorical = p.int(0, 4) > 0
    adata.obs["time"] = pd.Categorical(times) if categorical else times
    copy = p.bool()
    kw = {"n_neighbors": p.int(2, 9), "n_components": p.pick([None, 3])}
    harness.note("case", dict(times=times, categorical=categorical, copy=copy, **kw))
    harness.code(f"adata.obs['time'] = {'pd.Categorical(' if categorical else '('}{times!r})", f"out = sce.tl.harmony_timeseries(adata, 'time', copy={copy}, **{kw!r})  # with a stand-in for harmony")
    with harness.rejects(ValueError) as r:
        out = sce.tl.harmony_timeseries(adata, "time", copy=copy, **kw)
    harness.check(r.ok == categorical, "sc.external.tl.harmony_timeseries accepts a time column that is not categorical, or refuses a categorical one", check="harmony time series: refusals",
                  expected="accepted" if categorical else "ValueError", got="accepted" if r.ok else repr(r.error))
    if not r.ok:
        return
    target = out if copy else adata
    harness.check((out is None) != copy and ("X_harmony" in adata.obsm) != copy, "sc.external.tl.harmony_timeseries(copy=...) changes or returns the wrong object", check="harmony time series: copy", got=type(out).__name__)
    levels = sorted(set(times))
    pairs = [[a, b] for a, b in zip(levels, levels[1:])]
    got = np.asarray(target.uns["harmony_timepoint_connections"]).tolist()
    harness.check(got == pairs and target.uns["harmony_timepoint_var"] == "time", "sc.external.tl.harmony_timeseries does not connect each time point with the next one", check="harmony time series: connections",
                  expected=pairs, got=got, why=why)
    harness.check(close(target.obsm["X_harmony"], np.arange(2.0 * n).reshape(n, 2)) and target.obsp["harmony_aff"][0, 0] == 1.0 and target.obsp["harmony_aff_aug"][0, 0] == 2.0,
                  "sc.external.tl.harmony_timeseries stores the layout or the two affinity matrices under the wrong keys", check="harmony time series: stored results", got=sorted(target.obsp), why=why)
    sent = CALLS[0][1]
    harness.check(sent["n_neighbors"] == kw["n_neighbors"] and sent["pc_components"] == kw["n_components"] and close(sent["data_df"].to_numpy(), X0), "sc.external.tl.harmony_timeseries passes other data or settings to the package",
                  check="harmony time series: settings", got={k: v for k, v in sent.items() if k in ("n_neighbors", "pc_components")})


def wrap_sam(p, adata, X0, pca, why):
    inplace = p.bool()
    kw = {"max_iter": p.int(1, 9), "k": p.int(2, 9), "weight_pcs": p.bool(), "n_pcs": p.pick([None, 5]), "standardization": p.pick(["Normalizer", "StandardScaler", "None"])}
    harness.note("case", dict(inplace=inplace, **kw))
    harness.code(f"out = sce.tl.sam(adata, inplace={inplace}, **{kw!r})  # with a stand-in for samalg.SAM")
    with harness.rejects(strict=True) as r:
        out = sce.tl.sam(adata, inplace=inplace, **kw)
    if not r.ok:
        return
    holder = out.adata if inplace else out[1]
    harness.check((inplace and holder is adata) or (not inplace and isinstance(out, tuple) and holder is not adata and "sam" not in adata.uns),
                  "sc.external.tl.sam(inplace=...) returns or changes the wrong object", check="sam: inplace", got=type(out).__name__)
    sam_uns = holder.uns.get("sam", {})
    harness.check(sorted(sam_uns) == ["nnm", "preprocess_args", "ranked_genes", "run_args"] and not [k for k in ("nnm", "preprocess_args", "run_args", "ranked_genes") if k in holder.uns],
                  "sc.external.tl.sam does not move its four results under uns['sam']", check="sam: results under one key", got=(sorted(sam_uns), sorted(holder.uns)), why=why)
    sent = CALLS[1][1]
    want = {"max_iter": kw["max_iter"], "k": kw["k"], "weight_PCs": kw["weight_pcs"], "npcs": kw["n_pcs"], "preprocessing": kw["standardization"]}
    harness.check(all(sent[k] == v for k, v in want.items()), "sc.external.tl.sam passes other settings to SAM", check="sam: settings", expected=want, got=sent)


def wrap_mnn(p, adata, X0, pca, why):
    count = p.int(1, 3)
    half = adata.n_obs // 2
    datas = [adata[:half].copy(), adata[half:].copy(), adata.copy()][:count]
    jobs = p.pick([1, 2, 4])
    kw = {"k": p.int(2, 30), "batch_key": p.pick(["batch", "sample"]), "svd_dim": p.pick([None, 3])}
    harness.note("case", dict(objects=count, n_jobs=jobs, **kw))
    harness.code(f"out = sce.pp.mnn_correct(*parts, n_jobs={jobs}, **{kw!r})  # {count} objects, with a stand-in for mnnpy.mnn_correct")
    with harness.rejects(strict=True) as r:
        out = sce.pp.mnn_correct(*datas, n_jobs=jobs, **kw)
    if not r.ok:
        return
    if count < 2:
        harness.check(not CALLS and out[0][0] is datas[0] and out[1:] == ([], []), "sc.external.pp.mnn_correct of one object does not return it unchanged", check="mnn: one object", got=repr(out)[:200])
        return
    sent = CALLS[0][1]
    harness.check(sent["count"] == count and all(sent[k] == v for k, v in kw.items()) and sent["normalization"] == ("single" if jobs < 2 else "parallel"),
                  "sc.external.pp.mnn_correct passes other objects or settings to mnnpy", check="mnn: settings", expected=dict(kw, normalization="single" if jobs < 2 else "parallel"),
                  got={k: v for k, v in sent.items() if k != "var_index"})
    harness.check(out[0] is datas[0] and out[1] == ["pairs"] and out[2] == ["angles"], "sc.external.pp.mnn_correct does not return the three results of mnnpy", check="mnn: returned values", got=repr(out)[:200])


def wrap_pypairs(p, adata, X0, pca, why):
    genes = [str(g) for g in adata.var_names[:2]]
    if p.bool():
        kw = {"annotation": {"G1": [0, 1]}, "fraction": p.pick([0.65, 0.5]), "filter_genes": p.pick([None, genes])}
        harness.code(f"out = sce.tl.sandbag(adata, **{kw!r})  # with a stand-in for pypairs.pairs.sandbag")
        out = sce.tl.sandbag(adata, **kw)
        sent = CALLS[0][1]
        ok = out == {"G1": [("a", "b")]} and sent["data"] is adata and all(sent[k] == v for k, v in kw.items())
    else:
        kw = {"marker_pairs": {"G1": [("a", "b")]}, "iterations": p.int(1, 50), "min_iter": p.int(1, 9), "min_pairs": p.int(1, 9)}
        harness.code(f"out = sce.tl.cyclone(adata, **{kw!r})  # with a stand-in for pypairs.pairs.cyclone")
        out = sce.tl.cyclone(adata, **kw)
        sent = CALLS[0][1]
        ok = isinstance(out, pd.DataFrame) and sent["data"] is adata and all(sent[k] == v for k, v in kw.items())
    harness.check(ok, "A pypairs wrapper passes other data or settings to the package, or returns another result", check="pypairs: call and result", expected=kw, got={k: v for k, v in sent.items() if k != "data"})
    settings = sys.modules["pypairs"].settings
    harness.check(settings.n_jobs == sc.settings.n_jobs and settings.verbosity == sc.settings.verbosity, "A pypairs wrapper does not hand the Scanpy settings to pypairs", check="pypairs: settings")


MORE_WRAPPERS = {"wishbone": wrap_wishbone, "palantir": wrap_palantir, "harmony": wrap_harmony, "sam": wrap_sam, "mnn": wrap_mnn, "pypairs": wrap_pypairs}


def wrappers(p, adata):
    n, m = adata.shape
    rng = np.random.default_rng(p.int(0, 999))
    pca_key = "X_pca" if v1() else "pca"
    pca = np.round(rng.normal(size=(n, 4)), 3)
    which = p.pick(["scanorama", "magic", "trimap", "phate", "phenograph", "wishbone", "palantir", "harmony", "sam", "mnn", "pypairs"])
    harness.feature("wrapper", which)
    why = "A wrapper that stores a result at the wrong cells or under another key gives later steps wrong data without an error."
    X0 = scgen.dense(adata.X).astype(float)
    CALLS.clear()
    if which in MORE_WRAPPERS:
        MORE_WRAPPERS[which](p, adata, X0, pca, why)
        return
    if which == "scanorama":
        basis, adjusted = p.pick([("X_pca", "X_scanorama"), ("emb", "fixed")])
        adata.obsm[basis] = pca
        order = p.pick(["sorted", "as drawn"])
        if order == "sorted":
            adata = adata[np.argsort(adata.obs["group"].astype(str).to_numpy(), kind="stable")].copy()
        labels = adata.obs["group"].astype(str).tolist()
        runs = [labels[0]] + [b for a, b in zip(labels, labels[1:]) if a != b]
        contiguous = len(runs) == len(set(runs))
        kw = {"knn": p.int(2, 30), "alpha": p.pick([0.1, 0.5])}
        harness.note("case", dict(batches=labels, basis=basis, adjusted_basis=adjusted, **kw))
        harness.code(f"sce.pp.scanorama_integrate(adata, 'group', basis={basis!r}, adjusted_basis={adjusted!r}, **{kw!r})  # with a stand-in for scanorama.assemble")
        given, given_X = np.array(adata.obsm[basis]), scgen.dense(adata.X).copy()
        with harness.rejects(ValueError) as r:
            sce.pp.scanorama_integrate(adata, "group", basis=basis, adjusted_basis=adjusted, **kw)
        harness.check(r.ok == contiguous, "scanorama_integrate accepts batches that are not contiguous, or refuses contiguous ones", check="scanorama: contiguous batches",
                      expected="accepted" if contiguous else "ValueError", got="accepted" if r.ok else repr(r.error), why=why)
        if not r.ok:
            return
        name, sent = CALLS[-1]
        want = adata.obsm[basis] + 100.0 * np.array([runs.index(b) + 1 for b in labels])[:, None]
        harness.check(close(adata.obsm[adjusted], want), "scanorama_integrate stores the result of a batch at the cells of another batch", check="scanorama: rows go back to their cells",
                      expected=want, got=adata.obsm[adjusted], why=why)
        harness.check(sent["ds_names"] == runs and sent["knn"] == kw["knn"] and sent["alpha"] == kw["alpha"], "scanorama_integrate passes other batch names or settings to scanorama",
                      check="scanorama: settings", expected=(runs, kw), got=sent)
        harness.check(close(adata.obsm[basis], given) and close(scgen.dense(adata.X), given_X), "scanorama_integrate changes its input", check="scanorama: input kept")
        return
    if which == "magic":
        genes = [str(g) for g in adata.var_names[sorted({p.int(0, m - 1) for _ in range(p.int(1, 3))})]]
        name_list = p.pick([None, "all_genes", "pca_only", genes, "nonsense"])
        copy = p.pick([None, True, False])
        kw = {"knn": p.int(2, 9), "t": p.pick([3, "auto"])}
        harness.note("case", dict(name_list=name_list, copy=copy, **kw))
        harness.code(f"out = sce.pp.magic(adata, name_list={name_list!r}, copy={copy!r}, **{kw!r})  # with a stand-in for magic.MAGIC")
        is_text = name_list is None or isinstance(name_list, str)
        refused = name_list == "nonsense" or (not is_text and copy is False)
        obsm_before = sorted(adata.obsm)
        with harness.rejects(ValueError) as r:
            out = sce.pp.magic(adata, name_list=name_list, copy=copy, **kw)
        harness.check(r.ok != refused, "sc.external.pp.magic accepts a name_list or copy value that it documents as refused, or the reverse", check="magic: refusals",
                      expected="ValueError" if refused else "accepted", got="accepted" if r.ok else repr(r.error))
        if not r.ok:
            harness.check(close(scgen.dense(adata.X), X0), "A refused sc.external.pp.magic call changes X", check="magic: refused call keeps X")
            return
        as_copy = (not is_text) if copy is None else copy
        harness.check((out is None) != as_copy, "sc.external.pp.magic returns an object when it works in place, or nothing when it copies", check="magic: return value",
                      expected="a copy" if as_copy else "None", got=type(out).__name__)
        target = out if as_copy else adata
        if as_copy:
            harness.check(close(scgen.dense(adata.X), X0) and sorted(adata.obsm) == obsm_before, "sc.external.pp.magic(copy=True) changes the object it was given", check="magic: copy keeps the input", why=why)
        if name_list == "pca_only":
            harness.check(close(target.obsm["X_magic"], X0[:, :2] * 3.0) and close(scgen.dense(target.X), X0), "sc.external.pp.magic(name_list='pca_only') does not store the result in obsm['X_magic'] and keep X",
                          check="magic: pca_only", expected=X0[:, :2] * 3.0, got=target.obsm.get("X_magic"), why=why)
        else:
            cols = list(range(m)) if is_text else [list(adata.var_names).index(g) for g in genes]
            harness.check(close(scgen.dense(target.X), X0[:, cols] * 2.0) and list(target.var_names) == [adata.var_names[c] for c in cols],
                          "sc.external.pp.magic does not store the smoothed values of the requested genes in X", check="magic: smoothed X", expected=X0[:, cols] * 2.0, got=scgen.dense(target.X), why=why)
            harness.check(target.raw is not None and close(scgen.dense(target.raw.X), X0), "sc.external.pp.magic does not keep the values from before in raw", check="magic: raw keeps the input",
                          expected=X0, got=None if target.raw is None else scgen.dense(target.raw.X), why=why)
        sent = CALLS[0][1]
        harness.check(sent["knn"] == kw["knn"] and sent["t"] == kw["t"], "sc.external.pp.magic passes other settings to MAGIC", check="magic: settings", expected=kw, got=sent)
        return
    if which == "trimap":
        with_pca = p.bool()
        if with_pca:
            adata.obsm[pca_key] = pca
        dims = p.int(1, 5)
        copy = p.bool()
        harness.note("case", dict(pca=with_pca, n_components=dims, copy=copy, sparse=sp.issparse(adata.X)))
        harness.code(f"out = sce.tl.trimap(adata, n_components={dims}, copy={copy})  # with a stand-in for trimap.TRIMAP")
        refused = not with_pca and sp.issparse(adata.X)
        with harness.rejects(ValueError) as r:
            out = sce.tl.trimap(adata, n_components=dims, copy=copy)
        harness.check(r.ok != refused, "sc.external.tl.trimap accepts a sparse matrix without a PCA, or refuses another input", check="trimap: refusals",
                      expected="ValueError" if refused else "accepted", got="accepted" if r.ok else repr(r.error))
        if not r.ok:
            return
        target = out if copy else adata
        source = pca if with_pca else X0
        harness.check((out is None) != copy and ("X_trimap" in adata.obsm) != copy, "sc.external.tl.trimap(copy=...) changes or returns the wrong object", check="trimap: copy", got=type(out).__name__)
        harness.check(close(target.obsm["X_trimap"], np.resize(source, (n, dims)) + 1.0), "sc.external.tl.trimap does not embed the PCA coordinates when they exist, or X otherwise",
                      check="trimap: input and result", expected=np.resize(source, (n, dims)) + 1.0, got=target.obsm["X_trimap"], why=why)
        return
    if which == "phate":
        dims = p.int(1, 4)
        copy = p.bool()
        kw = {"k": p.int(2, 9), "a": p.pick([15, None])}
        harness.note("case", dict(n_components=dims, copy=copy, **kw))
        harness.code(f"out = sce.tl.phate(adata, n_components={dims}, copy={copy}, **{kw!r})  # with a stand-in for phate.PHATE")
        with harness.rejects(strict=True) as r:
            out = sce.tl.phate(adata, n_components=dims, copy=copy, **kw)
        if not r.ok:
            return
        target = out if copy else adata
        want = X0.sum(axis=1, keepdims=True).repeat(dims, axis=1)
        harness.check((out is None) != copy and ("X_phate" in adata.obsm) != copy, "sc.external.tl.phate(copy=...) changes or returns the wrong object", check="phate: copy", got=type(out).__name__)
        harness.check(close(target.obsm["X_phate"], want), "sc.external.tl.phate does not store the coordinates in obsm['X_phate']", check="phate: result", expected=want, got=target.obsm["X_phate"], why=why)
        sent = CALLS[0][1]
        harness.check(sent["k"] == kw["k"] and sent["a"] == kw["a"] and sent["n_components"] == dims, "sc.external.tl.phate passes other settings to PHATE", check="phate: settings", expected=kw, got=sent)
        return
    source = p.pick(["object", "object", "array", "no pca"])
    algo = p.pick(["louvain", "leiden", None])
    jaccard = p.bool()
    copy = p.bool()
    if source != "no pca":
        adata.obsm["X_pca"] = pca
    harness.note("case", dict(input=source, clustering_algo=algo, jaccard=jaccard, copy=copy))
    data_text = "adata" if source != "array" else "adata.obsm['X_pca']"
    harness.code(f"out = sce.tl.phenograph({data_text}, clustering_algo={algo!r}, jaccard={jaccard}, copy={copy})  # with a stand-in for phenograph.cluster")
    obs_before = list(adata.obs.columns)
    with harness.rejects(KeyError) as r:
        out = sce.tl.phenograph(pca if source == "array" else adata, clustering_algo=algo, jaccard=jaccard, copy=copy)
    harness.check(r.ok == (source != "no pca"), "sc.external.tl.phenograph runs without PCA coordinates, or refuses an object that has them", check="phenograph: needs a PCA",
                  expected="KeyError" if source == "no pca" else "accepted", got="accepted" if r.ok else repr(r.error))
    if not r.ok:
        return
    flavor = "jaccard" if jaccard else "gaussian"
    if copy or source == "array":
        harness.check(isinstance(out, tuple) and len(out) == 3 and list(out[0]) == [i % 3 for i in range(n)] and out[2] == 0.25, "sc.external.tl.phenograph(copy=True) does not return the clusters, the graph and Q",
                      check="phenograph: returned values", got=type(out).__name__, why=why)
        harness.check(list(adata.obs.columns) == obs_before and not [k for k in adata.obsp if str(k).startswith("pheno")], "sc.external.tl.phenograph(copy=True) also writes to the object", check="phenograph: copy keeps the input")
        return
    key = f"pheno_{algo}" if algo else None
    harness.check(out is None and f"pheno_{flavor}_ig" in adata.obsp and adata.uns.get(f"pheno_{flavor}_q") == 0.25, "sc.external.tl.phenograph does not store the graph and Q under the documented keys",
                  check="phenograph: graph and Q keys", expected=[f"pheno_{flavor}_ig", f"pheno_{flavor}_q"], got=(sorted(adata.obsp), sorted(adata.uns)), why=why)
    if key:
        harness.check(key in adata.obs and [int(v) for v in adata.obs[key]] == [i % 3 for i in range(n)], "sc.external.tl.phenograph stores other clusters than the package returned", check="phenograph: clusters",
                      expected=[i % 3 for i in range(n)], got=list(adata.obs.get(key, [])), why=why)
    else:
        harness.check(list(adata.obs.columns) == obs_before, "sc.external.tl.phenograph stores clusters although no clustering was asked for", check="phenograph: no clusters without an algorithm", got=list(adata.obs.columns))
    sent = CALLS[0][1]
    harness.check(sent["clustering_algo"] == algo and sent["jaccard"] == jaccard, "sc.external.tl.phenograph passes other settings to the package", check="phenograph: settings", got=sent)


FUNCTIONS = [combat, harmony, bbknn, doublets, hashsolo, shifted_clr, wrappers]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    preset = harness.setting("preset", p.pick(["scanpy-v1", "scanpy-v2-preview"]), "scanpy-v1")
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    adata, lines = scgen.adata(p, groups=True, min_n=6, max_n=36, min_m=2, max_m=14)
    harness.code(*lines, f"sc.settings.preset = {preset!r}", imports=scgen.IMPORTS)
    harness.note("data", f"{adata.n_obs} cells x {adata.n_vars} genes, {type(adata.X).__name__}, batches {adata.obs['group'].value_counts().to_dict()}")
    old = scgen.preset()
    scgen.use_preset(preset)
    try:
        fn(p, adata)
    finally:
        scgen.use_preset(old)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: scgen.seeds(2, len(FUNCTIONS)))
