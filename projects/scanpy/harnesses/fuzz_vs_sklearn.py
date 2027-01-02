#!/usr/bin/env python3
"""Fuzz scanpy's PCA, neighbor search, label transfer and marker regression against scikit-learn.

Each input draws log-normalized expression data, the settings preset and one comparison. The
scikit-learn call gets the same settings (metric, number of neighbors, centering, regularization)
and a dense float64 copy of the data, so a difference is not a difference of defaults.

1. ``sc.pp.pca`` (solvers, ``mask_var``, ``chunked``, dense or sparse, ``zero_center``) vs
   ``PCA(svd_solver="full")``, or ``TruncatedSVD`` without centering: coordinates up to the sign of
   each component, variances and variance ratios. Components with (nearly) equal variances have no
   unique direction, so their coordinates are not compared.
2. ``sc.pp.neighbors`` with the exact search vs ``NearestNeighbors``: *which* cells are the
   neighbors and how far they are, for every metric, ``metric_kwds`` and ``n_neighbors``. Cells
   with a tie at the last neighbor are not compared. ``method="jaccard"`` vs the Jaccard distance
   of the neighbor sets.
3. ``sc.tl.ingest`` vs ``PCA.transform`` (projection of new cells) and ``KNeighborsClassifier``
   (labels, on groups that are far apart, where an approximate search must agree too).
4. ``sc.tl.rank_genes_groups(method="logreg")`` vs the coefficients of ``LogisticRegression``:
   each group gets its own coefficients, on its own genes.
"""

import warnings

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

import anndata as ad  # noqa: E402

import scgen  # noqa: E402

scgen.warm_up(ingest=True)

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0


def slot(v1_name, v2_name):
    """Where the preset in use stores a result."""
    return v1_name if scgen.preset() == "scanpy-v1" else v2_name


def close(a, b, rtol=1e-3, atol=1e-4):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def log_data(p, **kw):
    adata, lines = scgen.adata(p, **kw)
    adata.X = adata.X.log1p() if sp.issparse(adata.X) else np.log1p(adata.X)
    harness.code(*lines, "adata.X = adata.X.log1p() if sp.issparse(adata.X) else np.log1p(adata.X)",
                 f"sc.settings.preset = {scgen.preset()!r}", imports=scgen.IMPORTS)
    harness.note("data", f"{adata.n_obs} cells x {adata.n_vars} genes, {type(adata.X).__name__}")
    return adata, scgen.dense(adata.X).astype(np.float64)


def pca(p):
    adata, X = log_data(p, groups=False, min_n=4, max_n=40, min_m=3, max_m=20)
    n, m = X.shape
    kw = {}
    mask = np.ones(m, dtype=bool)
    if p.bool():
        drawn = np.array([p.bool() for _ in range(m)])
        if drawn.sum() >= 2:
            mask = drawn
            kw["mask_var"] = mask
    k = kw["n_comps"] = p.int(1, min(n, int(mask.sum())) - 1)
    chunked = harness.setting("chunked", p.bool(), False)
    centered = True
    if chunked:  # one chunk: an incremental fit on all cells at once is a plain PCA
        kw.update(chunked=True, chunk_size=n + p.int(0, 5))
    else:
        centered = harness.setting("zero_center", p.bool(), True)
        kw["zero_center"] = centered
        kw["svd_solver"] = harness.setting("svd_solver", p.pick(["arpack", "full", "covariance_eigh"] if centered else ["arpack"]), "arpack")
        if kw["svd_solver"] == "full" and sp.issparse(adata.X):
            kw["svd_solver"] = "covariance_eigh"  # scikit-learn has no full solver for sparse data
    kw["dtype"] = "float64"
    shown = ", ".join(f"{a}={'np.array(' + str(v.tolist()) + ')' if isinstance(v, np.ndarray) else repr(v)}" for a, v in kw.items())
    harness.note("pca", shown)
    harness.code(f"sc.pp.pca(adata, rng=0, {shown})")
    with harness.rejects(strict=True) as r:
        sc.pp.pca(adata, rng=0, **kw)
    if not r.ok:
        return
    Xs = X[:, mask]
    total = Xs.var(0, ddof=1).sum()
    if total <= 1e-10:
        return  # constant data has no principal components
    if centered:
        ref = PCA(n_components=min(Xs.shape), svd_solver="full").fit(Xs)
        want, spread = ref.transform(Xs), ref.explained_variance_
        var, ratio = ref.explained_variance_[:k], ref.explained_variance_ratio_[:k]
    else:
        ref = TruncatedSVD(n_components=k, algorithm="arpack", random_state=0).fit(Xs)
        want, spread = ref.transform(Xs), np.linalg.svd(Xs, compute_uv=False) ** 2 / max(n - 1, 1)
        var, ratio = ref.explained_variance_, ref.explained_variance_ratio_
    harness.code("from sklearn.decomposition import PCA, TruncatedSVD",
                 f"D = (adata.X.toarray() if sp.issparse(adata.X) else adata.X).astype(float)[:, np.array({mask.tolist()})]",
                 f"ref = {f'PCA({k}, svd_solver={chr(39)}full{chr(39)})' if centered else f'TruncatedSVD({k}, algorithm={chr(39)}arpack{chr(39)})'}.fit(D)",
                 f"print(adata.uns['pca']['variance'], ref.explained_variance_); print(adata.obsm[{slot('X_pca', 'pca')!r}], ref.transform(D))")
    got = np.asarray(adata.obsm[slot("X_pca", "pca")], dtype=float)
    diffs = []
    top = spread[0]
    padded = np.concatenate([[np.inf], spread, [0.0]])
    gaps = [min(padded[j] - padded[j + 1], padded[j + 1] - padded[j + 2]) for j in range(k)]
    # Without centering, the reported variance is that of the coordinates, so it needs unique directions.
    if (centered or min(gaps) >= 1e-2 * top) and not close(adata.uns["pca"]["variance"], var, atol=1e-4 * top):
        diffs.append(f"variance {np.round(adata.uns['pca']['variance'], 5).tolist()}, scikit-learn {np.round(var, 5).tolist()}")
    if (centered or min(gaps) >= 1e-2 * top) and not close(adata.uns["pca"]["variance_ratio"], ratio, atol=1e-4):
        diffs.append(f"variance_ratio {np.round(adata.uns['pca']['variance_ratio'], 5).tolist()}, scikit-learn {np.round(ratio, 5).tolist()}")
    for j in range(k):
        if gaps[j] < 1e-2 * top:
            continue  # the direction of this component is not (numerically) unique
        sign = np.sign(want[:, j] @ got[:, j]) or 1.0
        if not close(sign * got[:, j], want[:, j], rtol=1e-3, atol=2e-3 * np.sqrt(top)):
            diffs.append(f"component {j + 1}: coordinates {np.round(sign * got[:, j], 4).tolist()}, scikit-learn {np.round(want[:, j], 4).tolist()}")
            break
    harness.check(not diffs, "sc.pp.pca gives a different result than scikit-learn's PCA on the same data",
                  check=f"pca vs sklearn{' (chunked)' if chunked else '' if centered else ' (not centered)'}", expected="scikit-learn's result",
                  got="; ".join(diffs)[:1500], why="PCA coordinates are the input of the neighbor graph, clustering and every embedding.")


def neighbors(p):
    adata, X = log_data(p, groups=False, min_n=4, max_n=40, min_m=2, max_m=20)
    n = len(X)
    metric = harness.setting("metric", p.pick(["euclidean", "manhattan", "cosine", "correlation", "chebyshev", "minkowski", "canberra", "braycurtis"]), "euclidean")
    kw = dict(n_neighbors=harness.setting("n_neighbors", p.int(2, n), 15), metric=metric)
    kwds = {}
    if metric == "minkowski":
        kwds = kw["metric_kwds"] = {"p": p.pick([3, 1, 1.5])}
    kw["method"] = harness.setting("method", p.pick(["umap", "gauss", "jaccard"]), "umap")
    if p.bool():
        kw["transformer"] = "sklearn"
    if metric in ("correlation", "chebyshev", "minkowski", "canberra", "braycurtis") and sp.issparse(adata.X):
        adata.X = adata.X.toarray()  # scikit-learn has no sparse version of these metrics
        harness.code("adata.X = adata.X.toarray()")
    harness.note("neighbors", kw)
    harness.code(f"sc.pp.neighbors(adata, use_rep='X', rng=0, **{kw!r})",
                 "from sklearn.neighbors import NearestNeighbors",
                 "D = (adata.X.toarray() if sp.issparse(adata.X) else adata.X).astype(float)",
                 f"dist, idx = NearestNeighbors(n_neighbors={kw['n_neighbors'] - 1}, algorithm='brute', metric={metric!r}, metric_params={kwds!r}).fit(D).kneighbors()",
                 "print(adata.obsp['distances'].toarray()); print(dist, idx)")
    with harness.rejects(strict=True) as r:
        sc.pp.neighbors(adata, use_rep="X", rng=0, **kw)
    if not r.ok:
        return
    k = kw["n_neighbors"] - 1  # scanpy counts the cell itself
    if metric in ("cosine", "correlation", "canberra", "braycurtis"):
        spread = X.std(1) if metric == "correlation" else np.abs(X).sum(1)
        if spread.min() < 1e-6:
            return  # the distance of an all-zero (or constant) cell is undefined
    ref = NearestNeighbors(n_neighbors=n - 1, algorithm="brute", metric=metric, metric_params=kwds).fit(X)
    dist, idx = ref.kneighbors()  # every other cell, nearest first
    D = adata.obsp["distances"].tocsr()
    scale = max(float(dist.max()), 1e-12)
    known = {}
    for i in range(n):
        if k < n - 1 and dist[i, k] - dist[i, k - 1] <= 1e-3 * scale:
            continue  # a tie decides which cell is the last neighbor
        if dist[i, 0] <= 1e-3 * scale:
            continue  # duplicate cells: the cell itself and its copy are interchangeable
        row = D[i]
        got = dict(zip(row.indices.tolist(), row.data.tolist()))
        want = dict(zip(idx[i, :k].tolist(), dist[i, :k].tolist()))
        known[i] = set(want)
        ok = set(got) == set(want) and all(abs(got[c] - want[c]) <= 2e-3 * scale for c in want)
        harness.check(ok, f"sc.pp.neighbors (metric={metric!r}) finds other neighbors than scikit-learn's NearestNeighbors",
                      check=f"neighbors vs sklearn {metric}", expected={c: round(v, 5) for c, v in sorted(want.items())},
                      got={c: round(v, 5) for c, v in sorted(got.items())},
                      why="The neighbor graph decides the clusters and the embeddings; wrong neighbors merge or split cell types.")
    if kw["method"] == "jaccard" and len(known) == n and k >= 1:
        member = np.zeros((n, n), dtype=bool)
        for i, cells in known.items():
            member[i, sorted(cells)] = True
        sim = np.where(member, 1.0 - pairwise_distances(member, metric="jaccard"), 0.0)
        want_c = (sim + sim.T) / 2
        got_c = scgen.dense(adata.obsp["connectivities"])
        harness.check(close(got_c, want_c, atol=1e-5), "sc.pp.neighbors(method='jaccard') differs from scikit-learn's Jaccard distance of the neighbor sets",
                      check="jaccard connectivities vs sklearn", expected=want_c, got=got_c, why="These weights are the graph that Leiden clusters.")


def ingest(p):
    seed, groups, size, m = p.int(0, 2**31 - 1), p.int(2, 4), p.int(8, 12), p.int(5, 12)
    k, comps, center = p.int(2, 6), p.int(2, 4), harness.setting("zero_center", p.bool(), True)
    masked, sparse = p.bool(), p.bool()
    nn = {"n_neighbors": k}
    if p.bool():  # look neighbors up in PCA space instead of in the genes (the default for so few genes)
        nn["use_rep"] = slot("X_pca", "pca")
    lines = [
        f"rng = np.random.default_rng({seed})",
        f"centers = rng.permutation(np.eye({m}))[:{groups}] * 30 + 1",
        f"labels = np.repeat(np.arange({groups}), {size})",
        f"X = centers[labels] + rng.normal(size=(len(labels), {m}))",
        f"new_labels = rng.integers(0, {groups}, 9)",
        f"X_new = centers[new_labels] + rng.normal(size=(9, {m}))",
        f"mask = np.ones({m}, bool); mask[-1] = {not masked}",
    ]
    ns = {"np": np}
    exec("\n".join(lines), ns)
    X, X_new, labels, mask = ns["X"], ns["X_new"], ns["labels"], ns["mask"]
    build = [
        f"ref = ad.AnnData({'sp.csr_matrix(X)' if sparse else 'X.copy()'}, obs=pd.DataFrame({{'cell_type': pd.Categorical([f't{{i}}' for i in labels])}}, index=[f'r{{i}}' for i in range(len(X))]))",
        f"new = ad.AnnData({'sp.csr_matrix(X_new)' if sparse else 'X_new.copy()'}, obs=pd.DataFrame(index=[f'n{{i}}' for i in range(9)]))",
    ]
    import pandas as pd
    ns.update(ad=ad, sp=sp, pd=pd)
    exec("\n".join(build), ns)
    ref, new = ns["ref"], ns["new"]
    harness.note("ingest", f"{len(X)} reference cells in {groups} groups, 9 new cells, {m} genes, {comps} components, zero_center={center}, mask_var={masked}, neighbors {nn}")
    harness.code(*lines, *build, f"sc.settings.preset = {scgen.preset()!r}",
                 f"sc.pp.pca(ref, n_comps={comps}, zero_center={center}, mask_var=mask, svd_solver='arpack', rng=0)",
                 f"sc.pp.neighbors(ref, rng=0, **{nn!r})", "sc.tl.ingest(new, ref, obs='cell_type', embedding_method='pca')",
                 "print(new.obs['cell_type'].tolist(), new_labels)", imports=scgen.IMPORTS)
    with harness.rejects(strict=True) as r:
        sc.pp.pca(ref, n_comps=comps, zero_center=center, mask_var=mask, svd_solver="arpack", rng=0)
        sc.pp.neighbors(ref, rng=0, **nn)
        sc.tl.ingest(new, ref, obs="cell_type", embedding_method="pca")
    if not r.ok:
        return
    model = PCA(comps, svd_solver="full") if center else TruncatedSVD(comps, algorithm="arpack", random_state=0)
    model.fit(X[:, mask])
    # Components inside one group's noise are not unique; distances to the reference cells are, when
    # all components of the reference and of the projection come from the same fit.
    name = slot("X_pca", "pca")
    load = np.asarray(ref.varm[slot("PCs", "pca")], dtype=float)[mask]
    want = (X_new[:, mask] - (X[:, mask].mean(0) if center else 0)) @ load
    got = np.asarray(new.obsm["X_pca"], dtype=float)  # documented name, under both presets
    harness.check(close(got, want, atol=1e-2), "sc.tl.ingest projects new cells to other PCA coordinates than the reference's PCA gives them",
                  check="ingest pca projection", expected=want, got=got,
                  why="Every transferred label and embedding is looked up at these coordinates.")
    top = min(groups - 1, comps)  # the components that separate the groups
    a, b = pairwise_distances(got[:, :top], np.asarray(ref.obsm[name], dtype=float)[:, :top]), pairwise_distances(model.transform(X_new[:, mask])[:, :top], model.transform(X[:, mask])[:, :top])
    if center and comps >= groups - 1:
        harness.check(close(a, b, rtol=2e-2, atol=0.1), "sc.tl.ingest places new cells at other distances from the reference cells than scikit-learn's PCA.transform",
                      check="ingest pca vs sklearn", expected=b, got=a)
        clf = KNeighborsClassifier(k).fit(model.transform(X[:, mask]), labels)
        want_l = [f"t{i}" for i in clf.predict(model.transform(X_new[:, mask]))]
        got_l = new.obs["cell_type"].astype(str).tolist()
        harness.check(got_l == want_l, "sc.tl.ingest gives new cells another label than scikit-learn's KNeighborsClassifier, for groups that are far apart",
                      check="ingest labels vs sklearn", expected=want_l, got=got_l, why="ingest is used to name the cell types of a new data set.")


def logreg(p):
    adata, X = log_data(p, groups=True, min_n=6, max_n=40, min_m=2, max_m=12)
    labels = adata.obs["group"].astype(str).to_numpy()
    cats = list(adata.obs["group"].cat.categories)
    if len(set(labels)) < 2:
        return
    chosen = [c for c in cats if p.bool()] if p.bool() else cats
    chosen = [c for c in chosen if (labels == c).sum() > 1]
    if len(chosen) < 2:
        return
    kw = {"groups": chosen, "max_iter": 5000, "C": p.pick([1.0, 0.1]), "tol": 1e-8}
    by = slot("group", "obs.group")
    harness.note("rank_genes_groups", dict(method="logreg", **kw))
    harness.code(f"sc.tl.rank_genes_groups(adata, {by!r}, method='logreg', **{kw!r})", "print(adata.uns['rank_genes_groups']['names'], adata.uns['rank_genes_groups']['scores'])",
                 "from sklearn.linear_model import LogisticRegression",
                 f"sel = adata.obs['group'].isin({chosen!r}).to_numpy()",
                 "D = (adata.X.toarray() if sp.issparse(adata.X) else adata.X).astype(float)[sel]",
                 f"clf = LogisticRegression(C={kw['C']}, max_iter=5000, tol=1e-8).fit(D, adata.obs['group'][sel].astype(str)); print(clf.classes_, clf.coef_)")
    with harness.rejects(strict=True) as r:
        sc.tl.rank_genes_groups(adata, by, method="logreg", **kw)
    if not r.ok:
        return
    sel = np.isin(labels, chosen)
    clf = LogisticRegression(C=kw["C"], max_iter=5000, tol=1e-8).fit(X[sel], labels[sel])
    classes = list(clf.classes_)
    res = adata.uns["rank_genes_groups"]
    for g in res["names"].dtype.names:
        # Two groups: one set of coefficients, for the second class (documented by scikit-learn). For the first class the
        # signs are the other way round. The marker_groups target checks that they fit the name of the group.
        want = clf.coef_[0] if len(classes) == 2 else clf.coef_[classes.index(g)]
        got = dict(zip(res["names"][g].tolist(), map(float, res["scores"][g])))
        if len(classes) == 2 and sum(v * got.get(name, 0.0) for name, v in zip(adata.var_names, map(float, want))) < 0:
            want = -want
        w = {name: float(v) for name, v in zip(adata.var_names, want)}
        tol = 2e-2 * max(1.0, float(np.abs(want).max()))
        harness.check(set(got) == set(w) and all(abs(got[x] - w[x]) <= tol for x in w),
                      f"rank_genes_groups(method='logreg') gives group {g} other coefficients than scikit-learn's LogisticRegression",
                      check="logreg vs sklearn", expected={a: round(v, 4) for a, v in w.items()}, got={a: round(v, 4) for a, v in sorted(got.items())},
                      why="The coefficients rank the marker genes that name each cluster.")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    preset = harness.setting("preset", p.pick(["scanpy-v1", "scanpy-v2-preview"]), "scanpy-v1")
    fn = p.pick([pca, neighbors, logreg] * 4 + [ingest])  # ingest builds a search index, about 1 s
    harness.feature("function", fn.__name__)
    old = scgen.preset()
    scgen.use_preset(preset)
    try:
        fn(p)
    finally:
        scgen.use_preset(old)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
