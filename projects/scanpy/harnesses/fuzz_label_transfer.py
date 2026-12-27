#!/usr/bin/env python3
"""Fuzz ``sc.tl.ingest`` with the choices for the neighbor graph of the reference and a query that has its own PCA.

``ingest`` projects the query on the PCA that was fitted on the reference, and copies the labels of the nearest reference cells. The cells here
come from four clearly different types, so nearly all labels must be right. The PCA of the query itself must not matter: its axes have
another meaning than the axes of the reference.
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
    seed = p.int(0, 99)
    settings = p.pick(["", "use_rep='X_pca'", "n_pcs=10", "n_pcs=0", "use_rep='X_pca', n_neighbors=10"])
    own = p.bool()
    shares = p.pick([[0.1, 0.5, 0.2, 0.2], [0.25, 0.25, 0.25, 0.25], [0.05, 0.05, 0.45, 0.45]])
    lines = [
        f"random = np.random.default_rng({seed})",
        "profiles = random.gamma(2, 3, (4, 80))",
        "",
        "def cells(name, count, shares):",
        "    kind = random.choice(4, count, p=shares)",
        "    obs = pd.DataFrame({'type': pd.Categorical([f'type {k}' for k in kind])}, index=[f'{name}_{i}' for i in range(count)])",
        "    return ad.AnnData(np.log1p(random.poisson(profiles[kind])).astype(np.float32), obs=obs)",
        "",
        "reference = cells('reference', 200, [0.25] * 4)",
        f"query = cells('query', 120, {shares})",
        "truth = query.obs.pop('type').astype(str)",
        "sc.pp.pca(reference, n_comps=20)",
        f"sc.pp.neighbors(reference{', ' if settings else ''}{settings})",
        *(["sc.pp.pca(query, n_comps=20)  # for example for a plot of the query alone"] if own else []),
        "try:",
        "    sc.tl.ingest(query, reference, obs='type', embedding_method='pca')",
        "    found = float((query.obs['type'].astype(str) == truth).mean())",
        "except Exception as error:",
        "    found = f'{type(error).__name__}: {error}'",
        "print('share of right labels:', found)",
    ]
    harness.code(*lines, imports=IMPORTS)
    space = {}
    exec("\n".join([*IMPORTS, *lines[:-1]]), space)  # noqa: S102 -- source from the lines above
    got = space["found"]
    harness.feature("ingest", settings, own, isinstance(got, str))
    harness.check(not isinstance(got, str), "ingest fails if the neighbor graph of the reference was made with n_pcs=0", check="label transfer without PCA",
                  expected="labels", got=got, priority=harness.MID,
                  why="n_pcs=0 is the documented way to find neighbors with the expression values. ingest reads it as a PCA with 0 components.")
    harness.check(got >= 0.9, "ingest gives wrong labels if the query has its own PCA", check="label transfer with own PCA", expected="at least 0.9 of the labels right", got=got,
                  priority=harness.HIGH,
                  why="If the neighbor graph of the reference was made with use_rep='X_pca', ingest takes X_pca of the query instead of a projection on the PCA of the reference. "
                      "The axes of the two PCAs have another meaning, so many cells get the label of another type, without a warning.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(8, per=8), warm_up=b"")  # PyNNDescent compiles for a minute or more
