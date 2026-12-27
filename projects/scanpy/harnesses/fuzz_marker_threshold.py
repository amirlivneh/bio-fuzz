#!/usr/bin/env python3
"""Fuzz ``sc.tl.marker_gene_overlap`` with ``adj_pval_threshold``, on groups with raised and lowered genes.

The threshold selects the marker genes of a group by their adjusted p-value. ``sc.tl.rank_genes_groups`` stores all genes by default,
in the order of their scores: raised genes first, lowered genes last. A gene that is not significant must not count as a marker gene.
"""

import warnings

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")

with harness.instrumented_imports("scanpy"):
    import anndata as ad  # noqa: F401
    import scanpy as sc  # noqa: F401

warnings.filterwarnings("ignore")
IMPORTS = ["import anndata as ad", "import numpy as np", "import pandas as pd", "import scanpy as sc"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    raised, lowered = p.int(2, 8), p.int(0, 12)
    threshold = p.pick([0.05, 0.01])
    method = p.pick(["wilcoxon", "t-test"])
    unchanged = p.pick([30, 60])
    lines = [
        f"raised, lowered, unchanged = {raised}, {lowered}, {unchanged}",
        "groups = np.repeat(['T cells', 'B cells'], 60)",
        f"counts = np.random.default_rng({p.int(0, 99)}).poisson(5, (120, raised + lowered + unchanged)).astype(float)",
        "counts[:60, :raised] += 8",
        "counts[60:, raised:raised + lowered] += 8",
        "adata = ad.AnnData(np.log1p(counts), obs=pd.DataFrame({'type': pd.Categorical(groups)}, index=[f'cell_{i}' for i in range(120)]))",
        "adata.var_names = [f'gene_{i}' for i in range(adata.n_vars)]",
        f"sc.tl.rank_genes_groups(adata, 'type', method='{method}')",
        "known = {'raised': set(adata.var_names[:raised]), 'lowered': set(adata.var_names[raised:raised + lowered]), 'unchanged': set(adata.var_names[raised + lowered:])}",
        f"table = sc.tl.marker_gene_overlap(adata, known, adj_pval_threshold={threshold})",
        "found = table['T cells'].astype(int).to_dict()",
        "result = sc.get.rank_genes_groups_df(adata, 'T cells')",
        f"significant = set(result['names'][result['pvals_adj'] < {threshold}])",
        "expected = {name: len(genes & significant) for name, genes in known.items()}",
        "print('expected', expected)",
        "print('found   ', found)",
    ]
    harness.code(*lines, imports=IMPORTS)
    space = {}
    exec("\n".join([*IMPORTS, *lines[:-2]]), space)  # noqa: S102 -- source from the lines above
    want, got = space["expected"], space["found"]
    harness.feature("markers", method, lowered == 0, want["unchanged"])
    harness.check(got == want, "marker_gene_overlap with adj_pval_threshold counts genes that are not significant as marker genes", check="marker overlap threshold",
                  expected=want, got=got, priority=harness.HIGH,
                  why="The function counts the significant genes and then takes that number of genes from the top of the ranking. The significant lowered genes are at the "
                      "end of the ranking, so genes without a difference take their place. The table then matches a group with the wrong cell type.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(8, per=6))
