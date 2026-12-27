#!/usr/bin/env python3
"""Fuzz Scanpy with numbers as group names, such as the labels of a k-means clustering.

Each input runs one step twice: with clusters named by letters and with the same clusters named by numbers
(categories 0, 1, 2, 10, 11). The names carry no meaning, so the values must be the same.
"""

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
IMPORTS = ["import numpy as np", "import pandas as pd", "import scanpy as sc"]
WHY = "Clustering libraries number their clusters. A valid table stops the analysis or gives other values."
RANKED = "sc.get.rank_genes_groups_df(adata, None).select_dtypes('number')"
RANK = "sc.tl.rank_genes_groups(adata, 'cluster', method={method!r}"
PLOT = "sc.pl.rank_genes_groups_{plot}(adata, n_genes=2, return_fig=True)"
# name of the check, code for ``value``. {some} are two group names, {first} is another one, {all} are all names in another order.
STEPS = [
    ("rank_genes_groups", RANK + ")", RANKED),
    ("rank_genes_groups reference", RANK + ", reference={first})", RANKED),
    ("rank_genes_groups groups", RANK + ", groups={some})", RANKED),
    ("rank_genes_groups groups", RANK + ", groups={some}, reference={first})", RANKED),
    ("filter_rank_genes_groups", "sc.tl.rank_genes_groups(adata, 'cluster', pts=True)\nsc.tl.filter_rank_genes_groups(adata, min_fold_change=0.5)", "pd.DataFrame(adata.uns['rank_genes_groups_filtered']['names']).isna()"),
    ("plots of ranked genes", "sc.tl.rank_genes_groups(adata, 'cluster')", PLOT + ".{frame}"),
    ("plots", "", "sc.pl.{plot}(adata, ['g0', 'g5'], 'cluster', dendrogram=True, return_fig=True).{frame}"),
    ("plots order", "", "sc.pl.{plot}(adata, ['g0', 'g5'], 'cluster', categories_order={all}, return_fig=True).{frame}"),
    ("dendrogram", "sc.tl.dendrogram(adata, 'cluster')", "adata.uns['dendrogram_cluster']['correlation_matrix']"),
    ("aggregate", "", "sc.get.aggregate(adata, 'cluster', 'mean').to_df('mean')"),
    ("paga", "sc.pp.neighbors(adata, use_rep='X', n_neighbors=6)\nsc.tl.paga(adata, 'cluster')", "adata.uns['paga']['connectivities'].toarray()"),
    ("combat", "", "sc.pp.combat(adata, 'cluster', inplace=False)"),
    ("regress_out", "", "sc.pp.regress_out(adata, 'cluster', copy=True).X"),
    ("highly_variable_genes", "", "sc.pp.highly_variable_genes(adata, batch_key='cluster', n_top_genes=6, inplace=False)[['means', 'dispersions_norm']]"),
    ("embedding_density", "adata.obsm['X_pca'] = adata.X[:, :2]\nsc.tl.embedding_density(adata, 'pca', groupby='cluster')", "adata.obs['pca_density_cluster']"),
]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    name, before, value = p.pick(STEPS)
    seed, count = p.int(0, 999), p.int(3, 5)
    method = p.pick(["t-test", "wilcoxon", "logreg", "t-test_overestim_var"])
    plot, frame = p.pick([("dotplot", "dot_size_df"), ("dotplot", "dot_color_df"), ("matrixplot", "values_df")])
    order = p.pick([[1, 2, 0], [2, 1, 0], [0, 2, 1]])
    if method == "logreg" and "groups={some})" in before:
        raise harness.Skipped  # two groups are a known error (marker_groups target)
    names = [n.item() for n in np.array([0, 1, 2, 10, 11])[:count]]
    lines = [
        f"rng = np.random.default_rng({seed})", f"labels = np.array({names})[np.arange(60) % {count}]", "counts = rng.poisson(3, (60, 12)) + 6.0 * (np.arange(12) % 5 == labels[:, None] % 5)",
        "adata = sc.AnnData(np.log1p(counts).astype('float32'), var=pd.DataFrame(index=[f'g{i}' for i in range(12)]))",
    ]
    values, code = [], []
    harness.feature("groups", name, method if "rank" in name else "", plot if "plot" in name else "", count)
    for kind in ("letters", "numbers"):
        used = [f"c{i}" for i in range(count)] if kind == "letters" else names
        fill = dict(method=method, plot=plot, frame=frame, first=repr(used[order[2]]), some=[used[i] for i in order[:2]], all=used[::-1])
        labels = "pd.Categorical(labels)" if kind == "numbers" else f"pd.Categorical([dict(zip({names}, {used}))[x] for x in labels.tolist()])"
        code = [*lines, f"adata.obs['cluster'] = {labels}", *before.format(**fill).splitlines(), f"value = {value.format(**fill)}"]
        space = {"np": np, "pd": pd, "sc": sc}
        try:
            exec("\n".join(code), space)  # noqa: S102 -- source from the lines above
        except Exception as e:  # noqa: BLE001 -- a step that works for letters has to work for numbers
            if kind == "letters":
                harness.code(*code, imports=IMPORTS)
                raise
            harness.code(*code, imports=IMPORTS)
            harness.check(False, f"{name} fails when the clusters are numbers", check=f"number groups: {name}", expected="the values for clusters named by letters", got=repr(e)[:200], why=WHY, priority=harness.MID)
        finally:
            plt.close("all")
        values.append(np.asarray(space["value"]).astype(float))
    harness.code(*code, "print(value)", imports=IMPORTS)
    a, b = values
    harness.check(a.shape == b.shape and np.allclose(a, b, rtol=1e-3, atol=1e-4, equal_nan=True), f"{name} gives other values when the clusters are numbers", check=f"number groups: {name}", expected=a.ravel()[:6].tolist(), got=b.ravel()[:6].tolist(), why=WHY, priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(STEPS), per=8))
