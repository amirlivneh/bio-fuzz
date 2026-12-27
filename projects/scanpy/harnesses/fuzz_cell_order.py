#!/usr/bin/env python3
"""Fuzz that sorting the cells of an object does not change what Scanpy computes for each cell and gene.

``adata[order]`` of a sparse matrix can leave the row numbers of a column unsorted, which SciPy allows. Each input makes
a table of counts, reorders the cells or the genes, runs one deterministic function on the original and on the
reordered object, and compares the results by cell and gene name.
"""

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
IMPORTS = ["import numpy as np", "import pandas as pd", "import scanpy as sc", "import scipy.sparse as sp"]
FORMS = ["sp.csc_matrix(counts)", "sp.csc_matrix(counts)", "sp.csr_matrix(counts)", "sp.csc_array(counts)", "counts"]
# Each step works in place on `adata`. `value` picks what is compared, with the names of cells or genes as its index.
STEPS = {
    "pearson gene selection": ("sc.experimental.pp.highly_variable_genes(adata, n_top_genes=5)", "adata.var['residual_variances']"),
    "pearson residuals": ("sc.experimental.pp.normalize_pearson_residuals(adata)", "adata.to_df().stack()"),
    "seurat gene selection": ("sc.pp.log1p(adata)\nsc.pp.highly_variable_genes(adata, n_top_genes=5, n_bins=3)", "adata.var['dispersions']"),
    "gene quality": ("sc.pp.calculate_qc_metrics(adata, percent_top=(2, 5), inplace=True)", "adata.var['pct_dropout_by_counts']"),
    "cell quality": ("sc.pp.calculate_qc_metrics(adata, percent_top=(2, 5), inplace=True)", "adata.obs['pct_counts_in_top_2_genes']"),
    "normalize": ("sc.pp.normalize_total(adata, exclude_highly_expressed=True, max_fraction=0.3)", "adata.to_df().stack()"),
    "scale": ("sc.pp.scale(adata, zero_center=False, max_value=2)", "adata.to_df().stack()"),
    "regress out": ("sc.pp.regress_out(adata, 'depth')", "adata.to_df().stack()"),
    "wilcoxon": ("sc.pp.log1p(adata)\nsc.tl.rank_genes_groups(adata, 'group', method='wilcoxon')", "sc.get.rank_genes_groups_df(adata, 'a').set_index('names')['scores']"),
    "t-test": ("sc.pp.log1p(adata)\nsc.tl.rank_genes_groups(adata, 'group', method='t-test')", "sc.get.rank_genes_groups_df(adata, 'a').set_index('names')['scores']"),
    "means of groups": ("means = sc.get.aggregate(adata, 'group', 'mean')", "means.to_df('mean').stack()"),
}
NAMES = ["pearson gene selection", *STEPS]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    name = p.pick(NAMES)
    form, dtype = p.pick(FORMS), p.pick(["float64", "float64", "float32", "int64"])
    if name == "pearson residuals":
        form = form.replace("csc_array", "csc_matrix")  # the matrix_types target covers sparse arrays here
    cells, genes, seed = p.int(12, 30), p.int(8, 14), p.int(0, 999)
    by = p.pick(["cells", "cells", "genes"])
    step, value = STEPS[name]
    lines = [f"rng = np.random.default_rng({seed})", f"counts = rng.negative_binomial(1, 0.4, ({cells}, {genes})) * np.where(np.arange({genes}) < 3, 4, 1)", "counts[0] += 1; counts[:, 0] += 1  # no empty gene or cell", f"counts = counts.astype('{dtype}')",
             f"obs = pd.DataFrame({{'depth': rng.random({cells}), 'group': pd.Categorical(np.where(np.arange({cells}) % 2, 'a', 'b'))}}, index=[f'cell_{{i}}' for i in range({cells})])",
             f"var = pd.DataFrame(index=[f'gene_{{i}}' for i in range({genes})])", f"original = sc.AnnData({form}, obs=obs, var=var)",
             "reordered = original[obs.sort_values('depth').index].copy()" if by == "cells" else f"reordered = original[:, rng.permutation({genes})].copy()"]
    run = ["def compute(adata):", *["    " + s for s in step.split("\n")], f"    return {value}"]
    harness.feature("order", name, form.split("(")[0], by)
    harness.code(*lines, *run, "expected = compute(original)", "found = compute(reordered).loc[expected.index]", "print(expected, found)", imports=IMPORTS)
    space = {"np": np, "pd": pd, "sc": sc, "sp": sp}
    exec("\n".join([*lines, *run]), space)  # noqa: S102 -- source from the lines above
    with harness.rejects(strict=True) as r:
        want = space["compute"](space["original"])
    if not r.ok:
        return
    found = space["compute"](space["reordered"]).loc[want.index]
    a, b = want.to_numpy(float), found.to_numpy(float)
    harness.check(np.allclose(a, b, rtol=1e-3, atol=1e-3, equal_nan=True), f"{name} gives other values when the {by} are in another order", check=f"another order: {name}", expected=a[:20].round(4).tolist(), got=b[:20].round(4).tolist(),
                  why="Sorting the cells is a harmless step. Here it changes the numbers of each gene, so other genes are selected, without an error.", priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(NAMES), per=8))
