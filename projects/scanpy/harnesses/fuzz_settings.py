#!/usr/bin/env python3
"""Fuzz settings of Scanpy functions that no other target changes.

Checks:

1. ``morans_i`` and ``gearys_c`` read the graph that ``use_graph`` names, and equal their formula.
2. ``leiden`` and ``draw_graph`` with a given ``adjacency`` equal the result with the same graph in the object.
3. ``calculate_qc_metrics`` with other names for counts and genes has the same numbers.
4. ``highly_variable_genes`` for Pearson residuals does not depend on the chunk size.
5. ``dendrogram(optimal_ordering=...)`` changes the order of the leaves and never the tree.
6. ``dendrogram`` with a group that has no cells keeps the tree of the other groups and adds the group at the end.
7. ``calculate_qc_metrics``: gene sets from a mapping, a table or a column give the same numbers.
8. ``hashsolo``: hash counts from a table, an array or a sparse matrix, and by cluster, equal those from columns.
9. A graph without an entry in ``uns`` gives the same clusters, maps and modularity as the same graph with one.
10. ``neighbors(distances=...)`` gives the graph of these distances, whatever their storage.
11. ``obs_df`` and ``var_df`` of a file on disk equal those in memory.
12. ``confusion_matrix`` of arrays, lists, series and column names is one table.
"""

import os
import tempfile
import warnings

import numpy as np
import pandas as pd
import scgen
import scipy.sparse as sp
from scipy.cluster.hierarchy import cophenet
from scipy.spatial.distance import squareform

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

scgen.warm_up(layout=True)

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


def empty_groups(p, gen):
    k, unused = p.int(3, 6), p.int(1, 2)
    n = k * p.int(1, 3)
    X = np.round(gen.random((n, 6)), 2).astype(np.float32)
    groups = [f"g{i}" for i in gen.permutation(k + unused)]
    a = sc.AnnData(X)
    a.obs["group"] = pd.Categorical([groups[i % k] for i in range(n)], categories=sorted(groups))
    b = a.copy()
    b.obs["group"] = b.obs["group"].cat.remove_unused_categories()
    harness.code(f"adata = sc.AnnData(np.array({X.round(2).tolist()}, dtype=np.float32))", f"adata.obs['group'] = pd.Categorical({list(a.obs['group'])}, categories={sorted(groups)})", "sc.tl.dendrogram(adata, 'group', use_rep='X')", "print(adata.uns['dendrogram_group'])", imports=["import numpy as np", "import pandas as pd", "import scanpy as sc"])
    sc.tl.dendrogram(a, "group", use_rep="X")
    sc.tl.dendrogram(b, "group", use_rep="X")
    full, short = a.uns["dendrogram_group"], b.uns["dendrogram_group"]
    order = list(full["categories_ordered"])
    if len(order) == k:
        harness.check(order == list(short["categories_ordered"]), "A group without cells changes the order of the dendrogram", check="dendrogram: group without cells", expected=list(short["categories_ordered"]), got=order, why=WHY)
        return
    harness.check(sorted(order) == sorted(groups) and [g for g in order if g in groups[:k]] == list(short["categories_ordered"]), "A group without cells changes the order of the other groups", check="dendrogram: group without cells", expected=list(short["categories_ordered"]), got=order, why=WHY)
    names_full, names_short = sorted(groups), list(b.obs["group"].cat.categories)
    table = pd.DataFrame(squareform(cophenet(np.asarray(full["linkage"]))), index=names_full, columns=names_full)
    want = squareform(cophenet(np.asarray(short["linkage"])))
    harness.check(close(table.loc[names_short, names_short], want), "A group without cells changes the tree of the other groups", check="dendrogram: group without cells", expected=want.tolist(), got=table.loc[names_short, names_short].to_numpy().tolist(), why=WHY)


def gene_sets(p, gen):
    from anndata.acc import A

    a, lines = scgen.adata(p, groups=False, least=(4, 6))
    sets = pd.DataFrame(gen.random((a.n_vars, 2)) < 0.4, index=a.var_names, columns=["mt", "ribo"])
    for name in sets:
        a.var[name] = sets[name]
    a.varm["sets"], a.varm["plain"] = sets, sets.to_numpy()
    plain = sc.pp.calculate_qc_metrics(a, qc_vars=["mt", "ribo"], percent_top=None, out=True)
    how, given, rename = p.pick([("mapping", {"first": "var.mt", "second": A.var["ribo"]}, {"mt": "first", "ribo": "second"}), ("table", A.varm["sets"], {}), ("array", A.varm["plain"], {"mt": "0", "ribo": "1"}), ("references", [A.var["mt"], A.var["ribo"]], {})])
    harness.code(*lines, f"sets = pd.DataFrame(np.array({sets.to_numpy().tolist()}), index=adata.var_names, columns=['mt', 'ribo'])", "adata.var['mt'], adata.var['ribo'] = sets['mt'], sets['ribo']", "adata.varm['sets'], adata.varm['plain'] = sets, sets.to_numpy()", f"print(sc.pp.calculate_qc_metrics(adata, qc_vars={given!r}, percent_top=None, out=True)[0])", imports=[*scgen.IMPORTS, "import pandas as pd", "from anndata.acc import A"])
    got = sc.pp.calculate_qc_metrics(a, qc_vars=given, percent_top=None, out=True)
    for one, two in zip(plain, got):
        want = []
        for c in one.columns:
            head, _, tail = str(c).rpartition("_")
            want.append(f"{head}_{rename.get(tail, tail)}" if head else c)
        harness.check(list(two.columns) == want and close(two, one), "calculate_qc_metrics gives other numbers when the gene sets come from another place", check=f"qc: gene sets ({how})", expected=dict(zip(want, one.to_numpy(float).T.tolist())), got=two.to_dict("list"), why=WHY)


def hash_counts(p, gen):
    from anndata.acc import A

    n, k = p.int(6, 20), p.int(3, 5)
    counts = gen.poisson(3, (n, k))
    counts[np.arange(n), gen.integers(0, k, n)] += gen.integers(50, 300, n)
    a = sc.AnnData(np.zeros((n, 1), dtype=np.float32))
    names = [f"h{i}" for i in range(k)]
    for i, name in enumerate(names):
        a.obs[name] = counts[:, i]
    a.obs["part"] = pd.Categorical([f"c{i % 2}" for i in range(n)])
    a.obsm["table"] = pd.DataFrame(counts, index=a.obs_names, columns=names)
    a.obsm["array"], a.obsm["sparse"] = counts, sp.csr_matrix(counts)
    how, options = p.pick(["table", "array", "sparse"]), dict(priors=p.pick([(0.01, 0.8, 0.19), (0.1, 0.5, 0.4)]))
    noise = p.pick([None, 1, k - 1])
    if noise:
        options["n_noise_barcodes"] = noise
    harness.code(f"counts = np.array({counts.tolist()})", "adata = sc.AnnData(np.zeros((len(counts), 1), dtype=np.float32))", {"table": f"adata.obsm['table'] = pd.DataFrame(counts, index=adata.obs_names, columns={names})", "array": "adata.obsm['array'] = counts", "sparse": "adata.obsm['sparse'] = sp.csr_matrix(counts)"}[how], f"print(sc.pp.hashsolo(adata, A.obsm[{how!r}], out=True, **{options}))", imports=["import numpy as np", "import pandas as pd", "import scanpy as sc", "import scipy.sparse as sp", "from anndata.acc import A"])
    plain = sc.pp.hashsolo(a, [A.obs[x] for x in names], out=True, **options)
    got = sc.pp.hashsolo(a, A.obsm[how], out=True, **options)
    harness.check(close(got[1], plain[1]), "hashsolo gives other probabilities when the counts come from obsm", check=f"hashsolo: counts ({how})", expected=np.asarray(plain[1]).tolist(), got=np.asarray(got[1]).tolist(), why=WHY)
    labels = {x: (x if how == "table" else str(i)) for i, x in enumerate(names)}
    want = [labels.get(str(v), str(v)) for v in plain[0]]
    harness.check([str(v) for v in got[0]] == want, "hashsolo gives other labels when the counts come from obsm", check=f"hashsolo: labels ({how})", expected=want, got=[str(v) for v in got[0]], why=WHY)
    grouped = sc.pp.hashsolo(a, A.obsm[how], groupby=A.obs["part"], out=True, **options)
    for part in ("c0", "c1"):
        mine = (a.obs["part"] == part).to_numpy()
        alone = sc.pp.hashsolo(a[mine].copy(), A.obsm[how], out=True, **options)
        harness.check(close(np.asarray(grouped[1])[mine], alone[1]), "hashsolo by cluster differs from hashsolo of each cluster", check="hashsolo: by cluster", expected=np.asarray(alone[1]).tolist(), got=np.asarray(grouped[1])[mine].tolist(), why=WHY)


def bare_graph(p, gen):
    from anndata.acc import A

    n = p.int(10, 25)
    w = sp.csr_matrix(graph(gen, n))
    a = sc.AnnData(np.round(gen.random((n, 3)), 2).astype(np.float32))
    a.obs["group"] = pd.Categorical([f"g{i % 3}" for i in range(n)])
    a.obsp["mine"] = w
    a.obsp["mine_distances"] = sp.csr_matrix((1 - w.data, w.indices, w.indptr), shape=w.shape)
    b = a.copy()
    b.uns["neighbors"] = {"connectivities_key": "mine", "distances_key": "mine_distances", "params": {"n_neighbors": 5, "method": "umap"}}
    tool = p.pick(["leiden", "diffmap", "modularity", "paga"])
    harness.note("graph", w.toarray().tolist())
    harness.note("tool", tool)
    calls = {
        "leiden": lambda x: np.asarray(sc.tl.leiden(x, use=A.obsp["mine"], flavor="igraph", n_iterations=2, rng=1, directed=False, out=True)).astype(str),
        "diffmap": lambda x: np.abs(np.asarray(sc.tl.diffmap(x, 4, use=A.obsp["mine"], rng=1, out=True))),
        "modularity": lambda x: sc.metrics.modularity(x, A.obs["group"], use=A.obsp["mine"]),
        "paga": lambda x: sc.tl.paga(x, "group", use=A.obsp["mine"], out=True)["connectivities"].toarray(),
    }
    got, want = calls[tool](a), calls[tool](b)
    same = list(got) == list(want) if tool == "leiden" else close(got, want, 1e-3)
    harness.check(same, f"{tool} gives another result for a graph without an entry in uns", check=f"graph without uns: {tool}", expected=np.asarray(want).tolist(), got=np.asarray(got).tolist(), why=WHY)


def given_distances(p, gen):
    n, k = p.int(8, 20), p.int(3, 5)
    X = np.round(gen.random((n, 4)), 3).astype(np.float64)
    a = sc.AnnData(X)
    d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    keep = np.argsort(d, axis=1, kind="stable")[:, :k]
    near = np.zeros_like(d)
    np.put_along_axis(near, keep, np.take_along_axis(d, keep, 1), 1)
    forms = {"csr": sp.csr_matrix(near), "csc": sp.csc_matrix(near), "array": sp.csr_array(near)}
    method = p.pick(["umap", "gauss"])
    harness.code(f"distances = np.array({near.round(6).tolist()})", f"a = sc.AnnData(np.zeros(({n}, 1)))", f"print(sc.pp.neighbors(a, {k}, distances=sp.csc_matrix(distances), method={method!r}, out=True))", imports=["import numpy as np", "import scanpy as sc", "import scipy.sparse as sp"])
    want = sc.pp.neighbors(a, n_neighbors=k, use_rep="X", method=method, rng=0, out=True)
    for name, given in forms.items():
        before = given.copy()
        got = sc.pp.neighbors(a, n_neighbors=k, distances=given, method=method, out=True)
        harness.check(close(scgen.dense(got[1]), near), "neighbors stores other distances than it was given", check=f"given distances: distances ({name})", expected=near.tolist(), got=scgen.dense(got[1]).tolist(), why=WHY)
        harness.check(close(scgen.dense(got[0]), scgen.dense(want[0]), 1e-3), "neighbors with given distances gives another graph than from the points", check=f"given distances: {method}", expected=scgen.dense(want[0]).tolist(), got=scgen.dense(got[0]).tolist(), why=WHY)
        harness.check(close(given.toarray(), before.toarray()), "neighbors changes the distances of the caller", check="given distances: input kept", expected=None, got=None, why=WHY)


def on_disk(p, gen):
    import anndata as ad

    n, m = p.int(3, 10), p.int(3, 8)
    X = np.round(gen.random((n, m)) * (gen.random((n, m)) < 0.6), 2).astype(np.float32)
    a = ad.AnnData(p.pick([np.asarray, sp.csr_matrix, sp.csc_matrix])(X))
    a.obs["depth"], a.var["length"] = X.sum(1), np.arange(m)
    a.obsm["place"], a.varm["load"] = pd.DataFrame(gen.random((n, 2)), index=a.obs_names, columns=["x", "y"]), sp.csr_matrix(np.round(gen.random((m, 2)), 2))
    genes = [str(i) for i in gen.choice(m, p.int(1, m), replace=False)]
    cells = [str(i) for i in gen.choice(n, p.int(1, n), replace=False)]
    harness.note("names", {"genes": genes, "cells": cells})
    want_obs = pd.DataFrame(X[:, [int(g) for g in genes]], index=a.obs_names, columns=genes)
    want_var = pd.DataFrame(X[[int(c) for c in cells]].T, index=a.var_names, columns=cells)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "a.h5ad")
        a.write_h5ad(path)
        b = ad.read_h5ad(path, backed="r")
        try:
            for where, x in (("in memory", a), ("on disk", b)):
                got = sc.get.obs_df(x, ["depth", *genes], obsm_keys=[("place", "y")])
                harness.check(list(got.columns) == ["depth", *genes, "place-y"] and close(got[genes], want_obs) and close(got["place-y"], a.obsm["place"]["y"]), f"obs_df gives other values for an object {where}", check=f"obs_df: {where}", expected=want_obs.to_dict("list"), got=got.to_dict("list"), why=WHY)
                got = sc.get.var_df(x, [*cells, "length"], varm_keys=[("load", 1)])
                harness.check(list(got.columns) == [*cells, "length", "load-1"] and close(got[cells], want_var) and close(got["load-1"], scgen.dense(a.varm["load"])[:, 1]), f"var_df gives other values for an object {where}", check=f"var_df: {where}", expected=want_var.to_dict("list"), got=got.to_dict("list"), why=WHY)
        finally:
            b.file.close()


def confusion(p, gen):
    n = p.int(2, 20)
    one, two = ([f"{c}" for c in gen.choice(list("abcd"), n)] for _ in range(2))
    frame = pd.DataFrame({"old": one, "new": pd.Categorical(two, categories=list("dcba")) if p.bool() else two})
    share = p.bool()
    want = pd.crosstab(np.array(one), np.array(two), normalize="index" if share else False)
    forms = {"column names": lambda: sc.metrics.confusion_matrix("old", "new", frame, normalize=share), "series": lambda: sc.metrics.confusion_matrix(frame["old"], frame["new"], normalize=share),
             "arrays": lambda: sc.metrics.confusion_matrix(np.array(one), np.array(two), normalize=share), "lists": lambda: sc.metrics.confusion_matrix(one, two, normalize=share)}
    harness.note("labels", {"old": one, "new": two, "normalize": share})
    for name, call in forms.items():
        try:
            got = call()
        except KeyError as e:
            harness.code(f"frame = pd.DataFrame({{'old': {one}, 'new': pd.Categorical({two}, categories=list('dcba'))}})", "print(sc.metrics.confusion_matrix('old', 'new', frame))", imports=["import pandas as pd", "import scanpy as sc"])
            harness.check(False, "confusion_matrix fails if a category has no cells in either labeling", check="confusion_matrix: unused category", expected=want.to_dict(), got=f"KeyError: {e}", why="Labels keep their categories after a filter, so a category without cells is normal.")
            raise
        part = got.reindex(index=want.index, columns=want.columns)
        extra = got.to_numpy(float).sum() - part.to_numpy(float).sum()
        harness.check(close(part, want) and abs(extra) < 1e-9, "confusion_matrix differs from a count of the pairs", check=f"confusion_matrix: {name}", expected=want.to_dict(), got=got.to_dict(), why=WHY)


MODES = [autocorrelation, adjacency, names, chunks, ordering, empty_groups, gene_sets, hash_counts, bare_graph, given_distances, on_disk, confusion]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p.pick(MODES)(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
