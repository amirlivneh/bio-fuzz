#!/usr/bin/env python3
"""Fuzz Scanpy functions whose result must not depend on the names of the batches.

1. ``regress``: ``sc.pp.regress_out`` with a number and a category together. Batches often have the names "0", "1" and "2". The function must treat
   them as categories: the residuals equal those of a linear model with one column per batch. A clear refusal is also right.
2. ``residuals``: ``sc.experimental.pp.highly_variable_genes`` with batches of different sizes. Other names for the same batches must select the
   same genes.
"""

import warnings

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")

with harness.instrumented_imports("scanpy"):
    import anndata as ad  # noqa: F401
    import scanpy as sc  # noqa: F401

warnings.filterwarnings("ignore")
IMPORTS = ["import anndata as ad", "import numpy as np", "import pandas as pd", "import scanpy as sc"]


def mode_regress(p):
    batches = p.int(2, 6)
    covariates = p.pick(["['depth', 'batch']", "['batch', 'depth']", "['depth', 'age', 'batch']", "['depth', 'age']"])
    storage = p.pick(["counts", "sp.csr_matrix(counts)"])
    lines = [
        f"random = np.random.default_rng({p.int(0, 999)})",
        f"n, batches = {p.pick([60, 200])}, {batches}",
        "batch, depth, age = np.arange(n) % batches, random.normal(size=n), random.normal(size=n)",
        "shift = random.normal(size=(batches, 5)) * 4  # what each batch adds to each gene",
        "counts = random.normal(size=(n, 5)) + shift[batch] + depth[:, None]",
        "obs = pd.DataFrame({'batch': pd.Categorical(batch.astype(str)), 'depth': depth, 'age': age}, index=[f'cell_{i}' for i in range(n)])",
        f"adata = ad.AnnData({storage}, obs=obs)",
        f"covariates = {covariates}",
        "found = np.asarray(sc.pp.regress_out(adata, covariates, out=True))",
        "model = np.column_stack([np.ones(n), pd.get_dummies(obs[covariates]).to_numpy(dtype=float)])",
        "expected = counts - model @ np.linalg.lstsq(model, counts, rcond=None)[0]",
        "print('expected mean of each batch', pd.DataFrame(expected).groupby(batch).mean().round(2).to_numpy().tolist())",
        "print('found mean of each batch   ', pd.DataFrame(found).groupby(batch).mean().round(2).to_numpy().tolist())",
    ]
    imports = [*IMPORTS, "from scipy import sparse as sp"]
    harness.code(*lines, imports=imports)
    space = {}
    harness.feature("covariates", covariates, storage, batches == 2)
    with harness.rejects(ValueError, TypeError, strict=True) as r:
        exec("\n".join([*imports, *(line for line in lines if not line.startswith("print("))]), space)  # noqa: S102 -- source from the lines above
    if not r.ok:
        return
    want, got = space["expected"].round(3), space["found"].round(3)
    harness.check(abs(space["expected"] - space["found"]).max() < 0.02, "regress_out treats categories with the names 0, 1, 2 as numbers if a numeric covariate comes first",
                  check="numbered categories", expected=want[:6].tolist(), got=got[:6].tolist(), priority=harness.HIGH,
                  why="Only the first covariate is checked for a category. The others become numbers, so a batch with the name 2 counts as twice the batch 1. The batch effect "
                      "stays in the data, without a warning. With the category first, the function refuses the call.")


def mode_residuals(p):
    small, large = p.pick([20, 50, 200]), p.pick([200, 600])
    clip = p.pick(["None", "None", "None", "10", "np.inf"])
    lines = [
        "def cells(n, seed):  # the first 20 genes mark a rare cell type",
        "    random = np.random.default_rng(seed)",
        f"    rare = random.random((n, 1)) < {p.pick([0.03, 0.1])}",
        "    return random.poisson(np.where(rare & (np.arange(300) < 20), 20, np.linspace(0.05, 3, 300)))",
        f"counts = np.vstack([cells({small}, {p.int(0, 99)}), cells({large}, {p.int(100, 199)})]).astype(np.float32)",
        "def variable_genes(first, second):",
        f"    obs = pd.DataFrame({{'batch': [first] * {small} + [second] * {large}}}, index=[f'cell_{{i}}' for i in range(len(counts))])",
        f"    result = sc.experimental.pp.highly_variable_genes(ad.AnnData(counts, obs=obs), n_top_genes=40, batch_key='batch', clip={clip}, out=True)",
        "    return result['residual_variances'].to_numpy(), np.flatnonzero(result['highly_variable']).tolist()",
        "expected, genes = variable_genes('b', 'a')",
        "found, other_genes = variable_genes('a', 'b')  # the same two batches with swapped names",
        "print('variable genes only with the one or the other name', sorted(set(genes) ^ set(other_genes)))",
        "print('largest difference of the residual variance', np.abs(expected - found).max())",
    ]
    harness.code(*lines, imports=IMPORTS)
    space = {}
    exec("\n".join([*IMPORTS, *(line for line in lines if not line.startswith("print("))]), space)  # noqa: S102 -- source from the lines above
    want, got = space["expected"], space["found"]
    harness.feature("residuals", small, large, clip)
    harness.check(abs(want - got).max() < 1e-3 * (1 + abs(want).max()), "The variable genes from Pearson residuals depend on the names of the batches", check="clip of the first batch",
                  expected=want[:8].round(3).tolist(), got=got[:8].round(3).tolist(), priority=harness.HIGH,
                  why="Without a clip value, the limit is the square root of the number of cells. With batches, the function takes the number of cells of the batch whose name sorts "
                      "first, and uses it for all batches. If that batch is small, the limit cuts the signal of rare cell types in the large batches.")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(["regress", "residuals"])
    harness.note("mode", mode)
    globals()[f"mode_{mode}"](p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(2, per=16))
