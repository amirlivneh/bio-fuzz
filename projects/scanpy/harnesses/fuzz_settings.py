#!/usr/bin/env python3
"""Fuzz settings of Scanpy functions that no other target changes.

Checks:

1. ``morans_i`` and ``gearys_c`` read the graph that ``use_graph`` names, and equal their formula.
2. ``leiden`` and ``draw_graph`` with a given ``adjacency`` equal the result with the same graph in the object.
3. ``calculate_qc_metrics`` with other names for counts and genes has the same numbers.
4. ``highly_variable_genes`` for Pearson residuals does not depend on the chunk size.
5. ``dendrogram(optimal_ordering=...)`` changes the order of the leaves and never the tree.
"""

import warnings

import numpy as np
import pandas as pd
import scgen
import scipy.sparse as sp
from scipy.cluster.hierarchy import cophenet

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

WHY = "The caller chose this setting, so the result must follow it."


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def close(a, b, tol=1e-4) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True)


def graph(gen, n: int) -> np.ndarray:
    upper = np.triu(np.round(gen.random((n, n)), 2) * (gen.random((n, n)) < 0.3), 1)
    upper[np.arange(n - 1), np.arange(1, n)] = 0.5  # one connected graph
    return upper + upper.T


def autocorrelation(p, gen):
    n, m = p.int(5, 15), p.int(1, 4)
    X = np.round(gen.random((n, m)), 2)
    graphs = [graph(gen, n), graph(gen, n)]
    a = sc.AnnData(X)
    a.obsp["connectivities"], a.obsp["mine"] = (sp.csr_matrix(g) for g in graphs)
    a.uns["neighbors"] = {"connectivities_key": "connectivities", "distances_key": "connectivities", "params": {}}
    harness.code(f"adata = sc.AnnData(np.array({X.tolist()}))", f"adata.obsp['mine'] = sp.csr_matrix(np.array({graphs[1].tolist()}))", "print(sc.metrics.morans_i(adata, use_graph='mine'), sc.metrics.gearys_c(adata, use_graph='mine'))", imports=["import numpy as np", "import scanpy as sc", "import scipy.sparse as sp"])
    for key, w in ((None, graphs[0]), ("mine", graphs[1])):
        option = {} if key is None else {"use_graph": key}
        z = X - X.mean(0)
        moran = n / w.sum() * np.einsum("ij,ik,jk->k", w, z, z) / (z**2).sum(0)
        geary = (n - 1) * np.einsum("ij,ijk->k", w, (X[:, None] - X[None]) ** 2) / (2 * w.sum() * (z**2).sum(0))
        for name, function, want in (("morans_i", sc.metrics.morans_i, moran), ("gearys_c", sc.metrics.gearys_c, geary)):
            got = function(a, **option)
            harness.check(close(got, want), f"{name} does not follow its formula for the chosen graph", check=f"{name}: use_graph", expected=want.tolist(), got=np.asarray(got).tolist(), why=WHY)


def adjacency(p, gen):
    n = p.int(8, 25)
    w = sp.csr_matrix(graph(gen, n))
    a = sc.AnnData(np.zeros((n, 2), dtype=np.float32))
    b = a.copy()
    a.obsp["connectivities"] = w
    a.uns["neighbors"] = {"connectivities_key": "connectivities", "distances_key": "connectivities", "params": {}}
    harness.note("graph", w.toarray().tolist())
    if p.bool():
        options = dict(flavor="igraph", n_iterations=2, random_state=p.int(0, 9), directed=False)
        sc.tl.leiden(a, **options)
        sc.tl.leiden(b, adjacency=w, **options)
        want, got = list(a.obs["leiden"]), list(b.obs["leiden"])
        harness.check(want == got, "leiden with a given graph differs from the same graph in the object", check="leiden: adjacency", expected=want, got=got, why=WHY)
    else:
        sc.tl.draw_graph(a, layout="fr", random_state=1, key_added_ext="mine")
        sc.tl.draw_graph(b, layout="fr", random_state=1, adjacency=w)
        harness.check(close(a.obsm["X_draw_graph_mine"], b.obsm["X_draw_graph_fr"]), "draw_graph with a given graph differs from the same graph in the object", check="draw_graph: adjacency", expected=a.obsm["X_draw_graph_mine"].tolist(), got=b.obsm["X_draw_graph_fr"].tolist(), why=WHY)


def names(p, gen):
    a, lines = scgen.adata(p, groups=False, least=(4, 6))
    options = dict(percent_top=[2, 5], log1p=p.bool())
    a.var["mt"] = np.arange(a.n_vars) % 3 == 0
    harness.code(*lines, "adata.var['mt'] = [i % 3 == 0 for i in range(adata.n_vars)]", f"print(sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], expr_type='umis', var_type='exons', **{options}))", imports=scgen.IMPORTS)
    plain = sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], **options)
    named = sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], expr_type="umis", var_type="exons", **options)
    for one, two in zip(plain, named):
        want = [str(c).replace("genes", "exons").replace("counts", "umis") for c in one.columns]
        harness.check(list(two.columns) == want, "The quality columns do not have the chosen names", check="qc: names", expected=want, got=list(two.columns), why=WHY)
        harness.check(close(two, one), "Other names change the quality numbers", check="qc: values", expected=one.to_numpy(float).tolist(), got=two.to_numpy(float).tolist(), why=WHY)


def chunks(p, gen):
    a, lines = scgen.adata(p, groups=False, least=(6, 8))
    size, top = p.int(1, 9), p.int(2, 6)
    X = np.asarray(scgen.dense(a.X))
    keep = X.sum(0) > 0
    if keep.sum() < 6 or not np.array_equal(X, np.round(X)) or (X.sum(1) == 0).any():
        raise harness.Skipped("needs counts")
    a = a[:, keep].copy()
    harness.code(*lines, f"adata = adata[:, {np.flatnonzero(keep).tolist()}].copy()", f"print(sc.experimental.pp.highly_variable_genes(adata, n_top_genes={top}, chunksize={size}, inplace=False))", imports=scgen.IMPORTS)
    want = sc.experimental.pp.highly_variable_genes(a, n_top_genes=top, inplace=False)["residual_variances"]
    got = sc.experimental.pp.highly_variable_genes(a, n_top_genes=top, chunksize=size, inplace=False)["residual_variances"]
    harness.check(close(got, want), "The residual variances depend on the chunk size", check="pearson residuals: chunks", expected=list(want), got=list(got), why=WHY)


def ordering(p, gen):
    k = p.int(3, 7)
    n = k * p.int(1, 3)
    X = np.round(gen.random((n, 6)), 2).astype(np.float32)
    a = sc.AnnData(X)
    a.obs["group"] = pd.Categorical([f"g{i % k}" for i in range(n)])
    method = p.pick(["complete", "average", "single"])
    harness.code(f"adata = sc.AnnData(np.array({X.round(2).tolist()}, dtype=np.float32))", f"adata.obs['group'] = [f'g{{i % {k}}}' for i in range({n})]", f"sc.tl.dendrogram(adata, 'group', use_rep='X', linkage_method={method!r}, optimal_ordering=True)", "print(adata.uns['dendrogram_group'])", imports=["import numpy as np", "import scanpy as sc"])
    trees = []
    for best in (False, True):
        sc.tl.dendrogram(a, "group", use_rep="X", linkage_method=method, optimal_ordering=best, key_added="tree")
        trees.append(a.uns["tree"])
        order = list(trees[-1]["categories_ordered"])
        harness.check(sorted(order) == sorted(a.obs["group"].cat.categories), "The dendrogram loses groups", check="dendrogram: leaves", expected=sorted(a.obs["group"].cat.categories), got=order, why=WHY)
    first, second = (cophenet(np.asarray(t["linkage"])) for t in trees)
    harness.check(close(second, first), "Ordering the leaves changes the tree", check="dendrogram: ordering keeps the tree", expected=first.tolist(), got=second.tolist(), why=WHY)


MODES = [autocorrelation, adjacency, names, chunks, ordering]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p.pick(MODES)(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
