#!/usr/bin/env python3
"""Fuzz Scanpy functions on the same raw counts in different number types.

Files store counts in the smallest type that holds them, such as ``uint8`` or ``uint16``. The result of a function must
not depend on the type. Each input picks a function, the depth of the counts, a type that holds all counts, and a dense
or sparse matrix. The reference is the same call with ``float64`` counts.
"""

import warnings

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")

with harness.instrumented_imports("scanpy"):
    import scanpy as sc

warnings.filterwarnings("ignore")
IMPORTS = ["import anndata as ad", "import numpy as np", "import pandas as pd", "import scanpy as sc", "from scipy import sparse as sp"]
GROUPS = "np.array([list(row) for row in adata.uns['rank_genes_groups']['scores']], dtype=float)"
CALLS = {
    "highly_variable_genes": ("sc.pp.highly_variable_genes(adata, flavor='seurat_v3', n_top_genes=10)", "adata.var['variances_norm']"),
    "highly_variable_genes by batch": ("sc.pp.highly_variable_genes(adata, flavor='seurat_v3', n_top_genes=10, batch_key='group')", "adata.var['variances_norm']"),
    "highly_variable_genes of residuals": ("sc.experimental.pp.highly_variable_genes(adata, flavor='pearson_residuals', n_top_genes=10)", "adata.var['residual_variances']"),
    "calculate_qc_metrics of cells": ("sc.pp.calculate_qc_metrics(adata, percent_top=(5, 20), inplace=True)", "adata.obs.drop(columns='group')"),
    "calculate_qc_metrics of genes": ("sc.pp.calculate_qc_metrics(adata, percent_top=None, inplace=True)", "adata.var"),
    "normalize_total": ("sc.pp.normalize_total(adata, target_sum=1e4)", "adata.X"),
    "log1p": ("sc.pp.log1p(adata)", "adata.X"),
    "sqrt": ("sc.pp.sqrt(adata)", "adata.X"),
    "scale": ("sc.pp.scale(adata, max_value=3)", "adata.X"),
    "scale without centering": ("sc.pp.scale(adata, zero_center=False)", "adata.X"),
    "normalize_pearson_residuals": ("sc.experimental.pp.normalize_pearson_residuals(adata)", "adata.X"),
    "pca": ("sc.pp.pca(adata, n_comps=4, svd_solver='arpack')", "adata.uns['pca']['variance']"),
    "rank_genes_groups t-test": ("sc.tl.rank_genes_groups(adata, 'group', method='t-test')", GROUPS),
    "rank_genes_groups wilcoxon": ("sc.tl.rank_genes_groups(adata, 'group', method='wilcoxon', tie_correct=True)", GROUPS),
    "score_genes": ("sc.tl.score_genes(adata, ['g1', 'g2', 'g3'], ctrl_size=5, n_bins=5)", "adata.obs['score']"),
    "aggregate": ("groups = sc.get.aggregate(adata, 'group', ['sum', 'mean', 'var'])", "np.vstack([dense(groups.layers[k]) for k in ('sum', 'mean', 'var')])"),
}
TYPES = {"uint8": 255, "int16": 32767, "uint16": 65535, "int32": 2**31 - 1, "uint32": 2**32 - 1, "int64": 2**63 - 1, "float32": 2**24}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    name = p.pick(list(CALLS))
    kind = p.pick(list(TYPES))
    storage = p.pick(["np.asarray", "np.asarray", "sp.csr_matrix", "sp.csc_matrix"])
    depth = p.pick([5, 20, 100, 1000])
    call, value = CALLS[name]
    lines = [
        f"random = np.random.default_rng({p.int(0, 999)})",
        f"counts = random.poisson(random.gamma(1, {depth}, (120, 40)))",
        f"counts = np.minimum(counts, {min(TYPES[kind], 60000)})",
        "obs = pd.DataFrame({'group': pd.Categorical(['a', 'b'] * 60)}, index=[f'cell_{i}' for i in range(120)])",
        "var = pd.DataFrame(index=[f'g{i}' for i in range(40)])",
        "def dense(x):",
        "    return np.asarray(x.toarray() if sp.issparse(x) else x, dtype=float)",
        "def result(kind):",
        f"    adata = ad.AnnData({storage}(counts.astype(kind)), obs=obs.copy(), var=var.copy())",
        f"    {call}",
        f"    return dense({value})",
        f"expected, got = result('float64'), result({kind!r})",
        "print('expected', expected.ravel()[:5].round(3), 'got', got.ravel()[:5].round(3))",
    ]
    harness.feature("call", name, kind, storage)
    harness.code(*lines, imports=IMPORTS)
    space = {}
    with harness.rejects(strict=True) as r:
        exec("\n".join([*IMPORTS, *lines[:-1]]), space)  # noqa: S102 -- source from the lines above
    if not r.ok:
        return
    np, want, got = space["np"], space["expected"], space["got"]
    function = "highly_variable_genes" if name.startswith("highly_variable_genes") else name
    harness.check(np.allclose(got, want, rtol=5e-3, atol=5e-3, equal_nan=True), f"{function} gives another result when the same counts have a smaller number type",
                  check=f"count types: {function}", expected=want.ravel()[:20].round(3).tolist(), got=got.ravel()[:20].round(3).tolist(), priority=harness.HIGH,
                  why="Files often store raw counts as uint8 or uint16 to save space. The variance comes from `mean_var` of fast-array-utils, which squares a dense matrix in its own type, and the squares are too large for it. "
                      "The function then selects other genes, without a warning." if function == "highly_variable_genes" else
                      "Files often store raw counts in a small number type to save space. The counts are the same, so the result must be the same.")


if __name__ == "__main__":
    sc.settings.verbosity = 0
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(CALLS), per=8))
