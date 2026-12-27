#!/usr/bin/env python3
"""Fuzz the batch weights of ``sc.pp.harmony_integrate`` on two or three batches of different size.

``theta`` sets how strongly Harmony mixes a batch, and ``tau`` lowers it for small batches. The published method and its
R and Python packages use ``theta * (1 - exp(-(cells / (clusters * tau)) ** 2))`` for each batch. ``theta`` can also hold one
value for each batch, so ``tau`` must give the same result as these values without ``tau``. One ``theta`` for all batches
must also give the same result as the same value for each batch.
"""

import warnings

import anndata as ad
import numpy as np

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc
    import scanpy.preprocessing._harmony._kernels  # noqa: F401
    import scanpy.preprocessing._harmony.core  # noqa: F401 - loaded on first use otherwise, which is too late for coverage

warnings.filterwarnings("ignore")
IMPORTS = ["import anndata as ad", "import numpy as np", "import pandas as pd", "import scanpy as sc"]
WHY = (
    "`tau` protects small batches against overcorrection. Scanpy computes `1 - exp(-x) ** 2`, which is `1 - exp(-2 * x)`, instead of `1 - exp(-(x ** 2))` as in harmonypy and the R package. "
    "For a batch of 40 cells with 10 clusters and `tau=20`, 33% of `theta` remains instead of 4%, so small batches are mixed much more than intended."
)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    sizes = [p.int(150, 300), p.int(20, 80)] + ([p.int(40, 150)] if p.bool() else [])
    clusters, theta, seed = p.int(4, 10), p.pick([2.0, 4.0]), p.int(0, 65535)
    tau = harness.setting("tau", p.pick([5, 10, 20, 0]), 0)
    flavor = harness.setting("flavor", p.pick(["harmony2", "harmony1"]), "harmony2")
    options = f"use='obsm.X_pca', out=True, flavor={flavor!r}, n_clusters={clusters}, max_iter_harmony=2, rng=0"
    lines = [
        f"rng = np.random.default_rng({seed})",
        f"sizes = np.array({sizes})  # cells of each batch",
        "batch, cell_type = np.repeat(np.arange(len(sizes)), sizes), rng.integers(0, 3, sizes.sum())",
        "pca = rng.normal(0, 4, (3, 6))[cell_type] + rng.normal(0, 1.5, (len(sizes), 6))[batch] + rng.normal(0, 1, (sizes.sum(), 6))",
        "obs = pd.DataFrame({'batch': pd.Categorical([f'b{i}' for i in batch])}, index=[f'cell{i}' for i in range(len(batch))])",
        "adata = ad.AnnData(np.zeros((len(batch), 1)), obs=obs, obsm={'X_pca': pca})",
        f"found = sc.pp.harmony_integrate(adata, 'obs.batch', theta={theta}, tau={tau}, {options})",
    ]
    if tau:
        lines += [f"theta = {theta} * (1 - np.exp(-((sizes / ({clusters} * {tau})) ** 2)))  # the discount of the Harmony papers and packages"]
    else:
        lines += [f"theta = np.full(len(sizes), {theta})"]
    lines += [f"expected = sc.pp.harmony_integrate(adata, 'obs.batch', theta=theta.tolist(), {options})"]
    harness.code(*lines, "print(np.abs(found - expected).max())", imports=IMPORTS)
    space = {"ad": ad, "np": np, "sc": sc, "pd": __import__("pandas")}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    worst = float(np.abs(space["found"] - space["expected"]).max())
    name = "tau" if tau else "one value for all batches"
    harness.check(worst < 0.01, "harmony_integrate lowers theta for small batches by another formula" if tau else "harmony_integrate treats one theta and the same theta for each batch differently",
                  check=f"harmony theta: {name}", expected="the same coordinates", got=f"coordinates that differ by up to {worst:.3g}", why=WHY if tau else "Both forms mean the same.", priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(8, per=4))
