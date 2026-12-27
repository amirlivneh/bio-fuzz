#!/usr/bin/env python3
"""Fuzz options of Scanpy functions that the other targets leave at their defaults.

Checks:

1. ``highly_variable_genes(filter_unexpressed_genes=True)`` equals the result without the unexpressed genes.
2. ``max_disp`` and the other cutoffs select exactly the genes between them, in one batch and in several.
3. ``aggregate(keep_sparse=...)`` changes only the storage.
4. ``filter_rank_genes_groups`` keeps exactly the genes that pass its three limits, with and without ``compare_abs``.
5. ``score_genes`` subtracts the mean of all genes of the same expression bins, with and without ``ctrl_as_ref``.
6. ``pca(return_info=True)`` returns components that rebuild the scores.
"""

import inspect
import warnings

import numpy as np
import pandas as pd
import scgen
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

WHY = "Later steps use this result as it is."


def logged(p, **kw):
    a, lines = scgen.adata(p, groups=False, least=(30, 25), **kw)
    k = p.int(2, 3)
    a.obs["group"] = pd.Categorical([f"t{i % k}" for i in range(a.n_obs)])
    harness.code(*lines, f"adata.obs['group'] = pd.Categorical([f't{{i % {k}}}' for i in range(adata.n_obs)])", "sc.pp.log1p(adata)", imports=scgen.IMPORTS)
    sc.pp.log1p(a)
    return a


def close(a, b, tol=1e-5) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True)


def rounded(means, dispersions) -> bool:
    """Whether rounding decides the ``cell_ranger`` scores: a bin edge lies between equal means, or the spread of a bin is 0"""
    m, d = np.sort(np.asarray(means, float)), pd.Series(np.asarray(dispersions, float))
    edges = np.percentile(m, np.arange(10, 105, 5))
    if any((np.abs(m - e) <= 1e-6 * e).sum() > 1 for e in edges):
        return True
    group = np.searchsorted(edges, np.asarray(means, float))
    spread = (d - d.groupby(group).transform("median")).abs().groupby(group).median()
    return bool((spread[d.groupby(group).size() > 1] <= 1e-6 * d.abs().max()).any())


def unexpressed(p):
    a = logged(p, max_n=60, max_m=60)
    flavor = p.pick(["seurat", "cell_ranger"])
    seen = np.asarray(scgen.dense(a.X)).sum(0) > 0
    if seen.all() or seen.sum() < 20:
        return
    harness.code(f"found = sc.pp.highly_variable_genes(adata, flavor={flavor!r}, filter_unexpressed_genes=True, inplace=False)['dispersions_norm'][{np.flatnonzero(seen).tolist()}].tolist()", "print(found)")
    with harness.rejects(ValueError, strict=True):  # many genes with one mean leave no distinct bins
        found = sc.pp.highly_variable_genes(a, flavor=flavor, filter_unexpressed_genes=True, inplace=False)
        want = sc.pp.highly_variable_genes(a[:, seen].copy(), flavor=flavor, inplace=False)
        harness.check(list(found.index) == list(a.var_names), "The table of variable genes is in another order than the genes", check="unexpressed genes: order", expected=list(a.var_names), got=list(found.index), why=WHY, priority=harness.HIGH)
        if flavor == "cell_ranger" and rounded(want["means"], want["dispersions"]):
            return
        harness.check(close(found["dispersions_norm"][seen], want["dispersions_norm"]) and list(found["highly_variable"][seen]) == list(want["highly_variable"]), "Leaving out unexpressed genes differs from a table without them", check="unexpressed genes: values", expected=want["dispersions_norm"].tolist(), got=found["dispersions_norm"][seen].tolist(), why=WHY)


def cutoffs(p):
    a = logged(p, max_n=60, max_m=60)
    options = dict(flavor=p.pick(["seurat", "cell_ranger"]), min_mean=p.pick([0.0125, 0.1, 0.5]), max_mean=p.pick([1.5, 3.0]), min_disp=p.pick([-0.5, 0.0, 0.5]), max_disp=p.pick([0.8, 1.0, 2.0]))
    if p.bool():
        options["batch_key"] = "group"
        if any(scgen.dense(a.X)[(a.obs["group"] == g).to_numpy()].sum() == 0 for g in a.obs["group"].cat.categories):
            return  # a batch in which no cell has a count
    harness.code(f"table = sc.pp.highly_variable_genes(adata, inplace=False, **{options!r})", "found = table['highly_variable'].tolist()", "print(found)")
    with harness.rejects(ValueError, strict=True):
        t = sc.pp.highly_variable_genes(a, inplace=False, **options)
        d = np.nan_to_num(t["dispersions_norm"].to_numpy(float))
        m = t["means"].to_numpy(float)
        want = (m > options["min_mean"]) & (m < options["max_mean"]) & (d > options["min_disp"]) & (d < options["max_disp"])
        got = t["highly_variable"].to_numpy(bool)
        harness.check(np.array_equal(got, want), "The selected genes are not the ones between the cutoffs", check="variable genes: cutoffs", expected=want.tolist(), got=got.tolist(), why=WHY)


def storage(p):
    a = logged(p, storages=("csr", "csc"))
    func, keep = p.pick(["sum", "mean", "var", "count_nonzero"]), p.bool()
    harness.code(f"made = sc.get.aggregate(adata, 'group', {func!r}, keep_sparse={keep}).layers[{func!r}]", "found = (made.toarray() if sp.issparse(made) else made).tolist()", "print(found)")
    made = sc.get.aggregate(a, "group", func, keep_sparse=keep).layers[func]
    X, labels = scgen.dense(a.X).astype(float), a.obs["group"].to_numpy()
    rule = {"sum": lambda x: x.sum(0), "mean": lambda x: x.mean(0), "var": lambda x: x.var(0, ddof=1), "count_nonzero": lambda x: (x != 0).sum(0)}[func]
    want = np.array([rule(X[labels == g]) for g in a.obs["group"].cat.categories])
    harness.check(close(scgen.dense(made), want, 1e-4), f"aggregate gives another {func} than the rows of each group", check="aggregate: storage", expected=want.tolist(), got=scgen.dense(made).tolist(), why=WHY)
    harness.check(keep or not sp.issparse(made), "aggregate returns a sparse matrix although keep_sparse is False", check="aggregate: keep_sparse", expected=False, got=sp.issparse(made), why=WHY)


def limits(p):
    a = logged(p)
    both, least, inside, outside = p.bool(), p.pick([0.5, 1.0, 1.5]), p.pick([0.1, 0.25, 0.5]), p.pick([0.5, 0.8, 1.01])
    options = dict(compare_abs=both, min_fold_change=least, min_in_group_fraction=inside, max_out_group_fraction=outside)
    pts = p.bool()
    harness.code(f"sc.tl.rank_genes_groups(adata, 'group', method='t-test', pts={pts})", f"sc.tl.filter_rank_genes_groups(adata, **{options!r})", "names = pd.DataFrame(adata.uns['rank_genes_groups_filtered']['names'])", "found = {g: sorted(names[g].dropna()) for g in names}", "print(found)")
    sc.tl.rank_genes_groups(a, "group", method="t-test", pts=pts)
    sc.tl.filter_rank_genes_groups(a, **options)
    names = pd.DataFrame(a.uns["rank_genes_groups_filtered"]["names"])
    X, labels = scgen.dense(a.X).astype(float), a.obs["group"].to_numpy()
    for g in names:
        x, rest = X[labels == g], X[labels != g]
        fold = np.log2((np.expm1(x.mean(0)) + 1e-9) / (np.expm1(rest.mean(0)) + 1e-9))
        size = np.abs(fold) if both else fold
        sure = np.abs(size - least) > 1e-3  # rounding decides the genes at the limit
        want = (size > least) & ((x > 0).mean(0) > inside) & ((rest > 0).mean(0) < outside)
        kept = a.var_names.isin(names[g].dropna())
        harness.check(np.array_equal(kept[sure], want[sure]), "filter_rank_genes_groups keeps other genes than its limits allow", check="filter_rank_genes_groups", expected={g: sorted(a.var_names[want])}, got={g: sorted(a.var_names[kept])}, why=WHY, priority=harness.HIGH)


def scores(p):
    a = logged(p, max_m=60)
    genes = sorted({f"g{p.int(0, a.n_vars - 1)}" for _ in range(p.int(2, 6))})
    bins, ref = p.pick([3, 5]), p.bool()
    harness.code(f"sc.tl.score_genes(adata, {genes!r}, ctrl_as_ref={ref}, ctrl_size=1000, n_bins={bins})", "found = adata.obs['score'].tolist()", "print(found)")
    X = pd.DataFrame(scgen.dense(a.X).astype(float), columns=a.var_names)
    if X.mean().round(5).duplicated().any():  # rounding decides the bin of tied genes
        return
    place = X.mean().rank(method="min") // int(np.round(a.n_vars / (bins - 1)))
    control = [g for g in a.var_names if place[g] in set(place[genes]) and g not in genes]
    if not control:
        return
    sc.tl.score_genes(a, genes, ctrl_as_ref=ref, ctrl_size=1000, n_bins=bins)
    want = X[genes].mean(axis=1) - X[control].mean(axis=1)
    harness.check(close(a.obs["score"], want), "score_genes differs from the genes minus the control genes of the same bins", check="score_genes: control genes", expected=want.tolist(), got=a.obs["score"].tolist(), why=WHY)


def parts(p):
    a = logged(p)
    k = p.int(2, 5)
    harness.code(f"scores, components, ratio, variance = sc.pp.pca(adata.X, n_comps={k}, return_info=True)", "found = np.asarray(scores).tolist()", "print(found)")
    made, components, ratio, variance = sc.pp.pca(a.X, n_comps=k, return_info=True)
    X = scgen.dense(a.X).astype(float)
    want = (X - X.mean(0)) @ np.asarray(components, float).T
    harness.check(close(made, want, 1e-3 * max(1, np.abs(want).max())), "The components of pca do not rebuild its scores", check="pca: components", expected=want.tolist(), got=np.asarray(made).tolist(), why=WHY)
    total = X.var(0, ddof=1).sum()
    harness.check(close(np.asarray(variance) / total, ratio, 1e-3), "The variance ratio of pca is not the share of the variance", check="pca: variance ratio", expected=(np.asarray(variance) / total).tolist(), got=np.asarray(ratio).tolist(), why=WHY)


MODES = [unexpressed, cutoffs, storage, limits, scores, parts]


def test_one_input(data: bytes) -> None:
    if "keep_sparse" not in inspect.signature(sc.get.aggregate).parameters:
        raise harness.Skipped("this version has no keep_sparse")
    p = harness.Params(data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p.pick(MODES)(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
