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
"""

import warnings

import anndata as ad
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
    sound = len(sizes) >= 2 and sizes.min() >= 2 and n >= design.shape[1] + 2 and np.linalg.cond(design) < 1e3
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


FUNCTIONS = [combat, harmony, bbknn, doublets, hashsolo, shifted_clr]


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
    harness.run(test_one_input, about=__doc__)
