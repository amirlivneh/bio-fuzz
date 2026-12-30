#!/usr/bin/env python3
"""Fuzz scanpy's regression, density, clustering-tree and graph scores against SciPy, statsmodels and NetworkX.

``rank_genes`` already compares the t-test and the Wilcoxon test with SciPy. This target covers the
other functions of scanpy that have a counterpart in a general statistics library, called with the
same settings on a dense float64 copy of the data:

1. ``sc.pp.regress_out`` (one to three covariates, some of them repeated, constant or on very
   different scales; or one categorical covariate) vs the residuals of statsmodels' ``OLS`` with
   an intercept. A gene with one value in every cell is not compared: scanpy returns either 0 or
   the value itself for it, on purpose (``_keep_constant_genes``).
2. ``sc.tl.embedding_density`` (whole embedding or per group, any two components) vs
   ``scipy.stats.gaussian_kde`` scaled to [0, 1].
3. ``sc.tl.dendrogram`` (correlation and linkage methods) vs ``scipy.stats`` correlations of the
   group means and ``scipy.cluster.hierarchy.linkage`` of one minus the correlation.
4. ``sc.metrics.modularity`` (directed and undirected, weighted, dense or sparse) vs
   ``networkx.community.modularity``.
"""

import warnings

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import statsmodels.api as sm
from scipy import stats
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

import scgen  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0


def close(a, b, rtol=1e-3, atol=1e-4):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def ref(name):
    """An ``obs`` column the way the preset in use names it."""
    return name if scgen.preset() == "scanpy-v1" else f"obs.{name}"


def regress_out(p):
    adata, lines = scgen.adata(p, groups=True, min_n=6, max_n=40, max_m=12)
    n = adata.n_obs
    seed = p.int(0, 2**31 - 1)
    kinds = [p.pick(["normal", "large", "small", "offset", "integers", "constant", "repeat"]) for _ in range(p.int(1, 3))]
    categorical = p.bool()
    harness.code(*lines, f"sc.settings.preset = {scgen.preset()!r}", f"rng = np.random.default_rng({seed})", imports=scgen.IMPORTS)
    rng = np.random.default_rng(seed)
    make = {"normal": "rng.normal(size=N)", "large": "rng.normal(size=N) * 1e5", "small": "rng.normal(size=N) * 1e-4", "offset": "rng.normal(size=N) + 1e4",
            "integers": "rng.integers(0, 5, N).astype(float)", "constant": "np.full(N, 2.0)", "repeat": "adata.obs['cov0'].to_numpy() * 2"}
    names = []
    for i, kind in enumerate(kinds):
        expr = make["normal" if kind == "repeat" and i == 0 else kind].replace("N", str(n))
        adata.obs[f"cov{i}"] = eval(expr, {"rng": rng, "np": np, "adata": adata})
        harness.code(f"adata.obs['cov{i}'] = {expr}")
        names.append(f"cov{i}")
    X = scgen.dense(adata.X).astype(np.float64)
    if categorical:
        names = ["group"]
        design = pd.get_dummies(adata.obs["group"]).to_numpy(float)
    else:
        design = sm.add_constant(adata.obs[names].to_numpy(float), has_constant="add")
        # The same column space, on one scale: statsmodels' pseudo-inverse drops directions that are
        # small next to the largest one, which would leave a covariate in the residuals.
        centered = design[:, 1:] - design[:, 1:].mean(0)
        size = np.abs(centered).max(0)
        design = np.column_stack([np.ones(n), centered[:, size > 1e-9] / size[size > 1e-9]])
    keys = [ref(x) for x in names]
    harness.note("regress_out", f"{adata.n_obs} cells x {adata.n_vars} genes, covariates {['group'] if categorical else kinds}")
    harness.code(f"b = sc.pp.regress_out(adata, {keys!r}, copy=True)", "import statsmodels.api as sm",
                 "D = (adata.X.toarray() if sp.issparse(adata.X) else adata.X).astype(float)",
                 f"C = {'pd.get_dummies(adata.obs[' + repr('group') + ']).to_numpy(float)' if categorical else f'sm.add_constant(adata.obs[{names!r}].to_numpy(float))'}",
                 "want = np.column_stack([sm.OLS(y, C).fit().resid for y in D.T])", "print(b.X); print(want)")
    with harness.rejects(strict=True) as r:
        out = sc.pp.regress_out(adata, keys, copy=True)
    if not r.ok:
        return
    got = scgen.dense(out.X).astype(np.float64)
    want = np.column_stack([sm.OLS(y, design).fit().resid for y in X.T])
    constant = (X == X[0]).all(0)
    want[:, constant] = got[:, constant]
    tol = 1e-3 * np.maximum(1.0, np.abs(X).max(0))
    harness.check(bool((np.abs(got - want) <= tol).all()),
                  "sc.pp.regress_out leaves other residuals than statsmodels' OLS with the same covariates",
                  check=f"regress_out vs statsmodels ({'categorical' if categorical else 'ordinal'})", expected=want, got=got,
                  why="What is left after the regression is the data that every later step clusters and plots.")


def embedding_density(p):
    n, dims = p.int(3, 40), p.int(2, 4)
    seed = p.int(0, 2**31 - 1)
    grouped = p.bool()
    comps = [p.int(1, dims), p.int(1, dims)]
    if comps[0] == comps[1]:
        comps = [1, 2]
    k = p.int(1, 3)
    line = (f"rng = np.random.default_rng({seed}); adata = ad.AnnData(np.zeros(({n}, 2)), obs=pd.DataFrame({{'group': pd.Categorical([f't{{i % {k}}}' for i in range({n})])}}, "
            f"index=[f'c{{i}}' for i in range({n})])); adata.obsm['X_umap'] = rng.normal(size=({n}, {dims})) * [1, 10, 0.1, 3][:{dims}]")
    import anndata as ad
    ns = {"np": np, "pd": pd, "ad": ad}
    exec(line, ns)
    adata = ns["adata"]
    kw = {"groupby": ref("group")} if grouped else {}
    kw["components"] = comps
    harness.note("embedding_density", f"{n} cells, {dims} dimensions, components {comps}, {k if grouped else 'no'} groups")
    use = "umap" if scgen.preset() == "scanpy-v1" else "obsm.X_umap"
    harness.code(line, f"sc.settings.preset = {scgen.preset()!r}", f"got = sc.tl.embedding_density(adata, {use!r}, out=True, **{kw!r})",
                 "from scipy.stats import gaussian_kde", "print(got)", imports=scgen.IMPORTS)
    with harness.rejects(strict=True) as r:
        got = sc.tl.embedding_density(adata, use, out=True, **kw)
    if not r.ok:
        return
    got = np.asarray(got, dtype=float)
    E = adata.obsm["X_umap"][:, [c - 1 for c in comps]]
    codes = adata.obs["group"].cat.codes.to_numpy() if grouped else np.zeros(n, int)
    want = np.full(n, np.nan)
    for c in np.unique(codes):
        xy = E[codes == c].T
        if xy.shape[1] < 3:
            continue  # documented: NaN for a group with fewer than 3 cells
        z = stats.gaussian_kde(xy)(xy)
        if np.ptp(z) < 1e-6 * z.max() or np.linalg.cond(np.corrcoef(xy)) > 1e8:
            got = np.where(codes == c, np.nan, got)  # flat density: nothing to scale
            continue
        want[codes == c] = (z - z.min()) / np.ptp(z)
    harness.check(close(got, want, atol=1e-5), "sc.tl.embedding_density differs from SciPy's gaussian_kde scaled to [0, 1]",
                  check="embedding_density vs scipy", expected=want, got=got, why="The density plots compare where each condition's cells sit in the embedding.")


def rounded_ties(X, labels, cats, means):
    """True when two genes have the same mean in a group only because both sums round to the same number.

    A tie holds for every way to add the cells when the values are whole numbers, or when both genes have
    the same value in each cell of the group (for example zero everywhere).
    """
    if (X == np.round(X)).all():
        return False
    for c, mean in zip(cats, means):
        cells, order = X[labels == c], np.argsort(mean, kind="stable")
        for i, j in zip(order, order[1:]):
            if mean[i] == mean[j] and not np.array_equal(cells[:, i], cells[:, j]):
                return True
    return False


def dendrogram(p):
    adata, lines = scgen.adata(p, groups=True, min_n=8, max_n=40, min_m=4, max_m=15)
    adata.X = scgen.dense(adata.X)  # the default representation needs dense data
    harness.code(*lines, "adata.X = adata.X.toarray() if sp.issparse(adata.X) else adata.X", f"sc.settings.preset = {scgen.preset()!r}", imports=scgen.IMPORTS)
    X = adata.X.astype(np.float64)
    cats = list(adata.obs["group"].cat.categories)
    cor = harness.setting("cor_method", p.pick(["pearson", "spearman", "kendall"]), "pearson")
    method = harness.setting("linkage_method", p.pick(["complete", "single", "average", "weighted", "ward"]), "complete")
    if len(cats) < 2:
        return
    kw = dict(use_rep="X", cor_method=cor, linkage_method=method, inplace=False)
    harness.note("dendrogram", kw)
    harness.code(f"d = sc.tl.dendrogram(adata, {ref('group')!r}, **{kw!r})", "print(d['correlation_matrix'], d['linkage'])")
    labels = adata.obs["group"].to_numpy()
    means = np.array([X[labels == c].mean(0) for c in cats])
    if (np.ptp(means, axis=1) < 1e-9 * np.abs(means).max()).any() or not means.any():
        return  # the correlation with a constant profile is undefined
    d = sc.tl.dendrogram(adata, ref("group"), **kw)  # documented settings, defined correlations: no reason to refuse
    ranks = np.sort(means, axis=1)
    if cor != "pearson" and (np.diff(ranks, axis=1)[np.diff(ranks, axis=1) > 0] < 1e-6 * np.abs(means).max()).any():
        return  # rounding decides whether two genes are tied
    if cor != "pearson" and rounded_ties(X, labels, cats, means):
        return  # pandas adds the cells in another way than NumPy, so it can break such a tie
    fn = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}[cor]
    want = np.array([[1.0 if i == j else float(fn(a, b)[0]) for j, b in enumerate(means)] for i, a in enumerate(means)])
    got = np.asarray(d["correlation_matrix"], dtype=float)
    harness.check(close(got, want, atol=1e-4), f"sc.tl.dendrogram reports other {cor} correlations between groups than SciPy",
                  check="dendrogram correlation vs scipy", expected=want, got=got, why="The tree orders the groups in dot plots and heat maps by these correlations.")
    dist = 1 - (want + want.T) / 2
    np.fill_diagonal(dist, 0)
    flat = np.sort(squareform(dist, checks=False))
    if len(flat) > 1 and np.diff(flat).min() < 1e-4:
        return  # two pairs at the same distance: the order of the joins is a free choice
    steps = np.sort(linkage(squareform(dist, checks=False), method=method)[:, 2])
    if len(steps) > 1 and np.diff(steps).min() < 1e-4:
        return  # so is the order of joins at the same height
    tree = linkage(squareform(dist, checks=False), method=method)
    harness.check(close(np.asarray(d["linkage"])[:, 2:], tree[:, 2:], atol=2e-3),
                  "sc.tl.dendrogram builds another tree than SciPy's linkage of 1 - correlation", check="dendrogram linkage vs scipy",
                  expected=tree, got=np.asarray(d["linkage"]))


def modularity(p):
    n = p.int(2, 20)
    seed, density = p.int(0, 2**31 - 1), p.pick([0.3, 0.1, 0.8])
    directed, storage, k = p.bool(), p.pick(["csr", "dense", "csc"]), p.int(1, 5)
    strings = p.bool()
    lines = [f"rng = np.random.default_rng({seed})", f"W = np.where(rng.random(({n}, {n})) < {density}, rng.random(({n}, {n})), 0); np.fill_diagonal(W, 0)"]
    if not directed:
        lines.append("W = (W + W.T) / 2")
    lines.append(f"labels = rng.integers(0, {k}, {n})" + (".astype(str)" if strings else ""))
    ns = {"np": np}
    exec("\n".join(lines), ns)
    W, labels = ns["W"], ns["labels"]
    if W.sum() == 0:
        return
    harness.note("modularity", f"{n} nodes, {'directed' if directed else 'undirected'}, {storage}, {len(set(labels.tolist()))} clusters")
    wrap = {"csr": "sp.csr_matrix(W)", "csc": "sp.csc_matrix(W)", "dense": "W"}[storage]
    harness.code(*lines, f"print(sc.metrics.modularity({wrap}, labels, is_directed={directed}))", "import networkx as nx",
                 f"G = nx.from_numpy_array(W, create_using={'nx.DiGraph' if directed else 'nx.Graph'})",
                 "print(nx.community.modularity(G, [set(np.flatnonzero(labels == c)) for c in np.unique(labels)]))", imports=scgen.IMPORTS)
    with harness.rejects(strict=True) as r:
        got = float(sc.metrics.modularity(eval(wrap, {"sp": sp, "W": W}), labels, is_directed=directed))
    if not r.ok:
        return
    G = nx.from_numpy_array(W, create_using=nx.DiGraph if directed else nx.Graph)
    want = float(nx.community.modularity(G, [set(np.flatnonzero(labels == c).tolist()) for c in np.unique(labels)]))
    harness.check(abs(got - want) <= 1e-6, "sc.metrics.modularity differs from NetworkX's modularity of the same graph and clusters",
                  check=f"modularity vs networkx ({'directed' if directed else 'undirected'})", expected=want, got=got,
                  why="Modularity is the score used to compare clusterings.")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    preset = harness.setting("preset", p.pick(["scanpy-v1", "scanpy-v2-preview"]), "scanpy-v1")
    fn = p.pick([regress_out, embedding_density, dendrogram, modularity])
    harness.feature("function", fn.__name__)
    old = scgen.preset()
    scgen.use_preset(preset)
    try:
        fn(p)
    finally:
        scgen.use_preset(old)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
