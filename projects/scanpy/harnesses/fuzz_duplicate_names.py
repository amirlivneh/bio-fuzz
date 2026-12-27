#!/usr/bin/env python3
"""Fuzz Scanpy on counts in which two genes have the same name.

The files of 10x Genomics hold some gene symbols twice, and ``read_10x_h5`` keeps these names. Each input runs one
function on a table with unique names and on the same table with one repeated name. The numbers must be the same for
each gene. The clear refusal that asks for ``var_names_make_unique()`` is fine too.
"""

import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

warnings.filterwarnings("ignore")
IMPORTS = ["import anndata as ad", "import numpy as np", "import pandas as pd", "import scanpy as sc", "from scipy import sparse"]
RANK = "sc.pp.log1p(adata)\n    sc.tl.rank_genes_groups(adata, 'group', method={method!r}, pts=True)\n    "
# Each function is the body of `run(adata)`, and the check that a difference belongs to.
CALLS = {
    "table of marker genes": (RANK + "return sc.get.rank_genes_groups_df(adata, 'a').select_dtypes('number').to_numpy()", "marker table"),
    "marker scores": (RANK + "return np.array(adata.uns['rank_genes_groups']['scores'].tolist())", "marker scores"),
    "variable genes by Pearson residuals": ("sc.experimental.pp.highly_variable_genes(adata, n_top_genes=6)\n    return adata.var['highly_variable'].to_numpy()", "Pearson residuals"),
    "variable genes": ("sc.pp.log1p(adata)\n    sc.pp.highly_variable_genes(adata, n_top_genes=6)\n    return adata.var['highly_variable'].to_numpy()", "variable genes"),
    "variable genes of each batch": ("sc.pp.log1p(adata)\n    sc.pp.highly_variable_genes(adata, n_top_genes=6, batch_key='group')\n    return adata.var['highly_variable'].to_numpy()", "variable genes"),
    "quality metrics": ("sc.pp.calculate_qc_metrics(adata, percent_top=None, inplace=True)\n    return adata.var['total_counts'].to_numpy()", "quality metrics"),
    "group means": ("return sc.get.aggregate(adata, by='group', func='mean').layers['mean']", "group means"),
    "combat": ("adata.X = adata.X.toarray() if sparse.issparse(adata.X) else adata.X\n    return sc.pp.combat(adata, 'group', inplace=False)", "combat"),
}
NAMES = ["table of marker genes", "variable genes by Pearson residuals", *CALLS]
WHY = {
    "marker table": "The percentages are merged by gene name. Each repeated gene then has several rows, some with the percentages of the other gene, and the table is longer than the list of genes. There is no warning.",
    "Pearson residuals": "The function selects rows by gene name, so a repeated name fails with a pandas error that does not name the cause. The other methods for variable genes work with the same data.",
}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    name = p.pick(NAMES)
    body, check = CALLS[name]
    genes, cells = p.int(12, 30), p.int(24, 60)
    first, second = p.int(0, genes - 2), p.int(1, genes - 1)
    second = max(second, first + 1)
    kind = p.pick(["sparse.csr_matrix", "np.asarray"])
    body = body.replace("{method!r}", repr(p.pick(["wilcoxon", "t-test"])))
    harness.feature("function", name)
    lines = [
        f"rng = np.random.default_rng({p.int(0, 65535)})",
        f"counts = {kind}(rng.poisson(rng.gamma(2, 1.5, {genes}), ({cells}, {genes})).astype('float32'))",
        f"obs = pd.DataFrame({{'group': pd.Categorical((['a', 'b', 'c'] * {cells})[:{cells}])}}, index=[f'cell{{i}}' for i in range({cells})])",
        f"names = [f'gene{{i}}' for i in range({genes})]",
        "",
        "def run(names):",
        "    adata = ad.AnnData(counts.copy(), obs=obs.copy(), var=pd.DataFrame(index=names))",
        f"    {body}",
        "",
        "expected = np.asarray(run(names), dtype=float)",
        f"names[{second}] = names[{first}]  # two genes with one symbol, as in files of 10x Genomics",
        "found = np.asarray(run(names), dtype=float)",
    ]
    harness.code(*lines, "print(expected.shape, found.shape)", imports=IMPORTS)
    space = {"ad": ad, "np": np, "pd": pd, "sc": sc, "sparse": sparse}
    split = lines.index("expected = np.asarray(run(names), dtype=float)") + 1
    exec("\n".join(lines[:split]), space)  # noqa: S102 -- source from the lines above
    problem = ""
    try:
        exec("\n".join(lines[split:]), space)  # noqa: S102
        found, expected = space["found"], space["expected"]
        if found.shape != expected.shape:
            problem = f"shape {found.shape} instead of {expected.shape}"
        elif not np.allclose(found, expected, rtol=1e-4, atol=1e-6, equal_nan=True):
            problem = "other values"
    except ValueError as error:
        if "duplicated items" in str(error):
            return
        problem = f"ValueError: {error}"
    harness.check(not problem, f"{name}: another result if two genes have the same name", check=f"duplicate names: {check}", expected="the values with unique names", got=problem,
                  why=WHY.get(check, "Repeated gene symbols are normal in files of 10x Genomics."), priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(NAMES), per=5))
