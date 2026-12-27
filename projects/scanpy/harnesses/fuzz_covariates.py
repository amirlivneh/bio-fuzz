#!/usr/bin/env python3
"""Fuzz ``sc.pp.regress_out`` with a number and a category together.

Clusters and batches often have the names "0", "1" and "2". ``regress_out`` must treat them as categories next to a numeric covariate as well:
the residuals equal those of a linear model with one column per category. A clear refusal is also right.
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


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=8))
