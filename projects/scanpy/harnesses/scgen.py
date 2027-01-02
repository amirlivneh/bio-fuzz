"""Random single-cell count data for the scanpy targets, with short reproducer code.

``counts(p)`` draws the shape, the distribution, the sparsity, the storage (dense or CSR/CSC, dtype)
and a list of edits that real data sets have (empty cells, genes expressed nowhere or everywhere,
duplicate cells, one huge count, a constant gene), and fills the values from a NumPy generator
seeded by the input. The reproducer is a few lines that rebuild the same matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

IMPORTS = ["import numpy as np", "import pandas as pd", "import scipy.sparse as sp", "import anndata as ad", "import scanpy as sc"]



def preset() -> str:
    """The settings preset in use. Versions before 1.13 have no presets and behave as "scanpy-v1"."""
    import scanpy as sc

    return sc.settings.preset.value if hasattr(sc.settings, "preset") else "scanpy-v1"


def use_preset(name: str) -> None:
    """Set the preset. Without presets, "scanpy-v1" needs nothing and any other one is an error."""
    import scanpy as sc

    if name != preset() or hasattr(sc.settings, "preset"):
        if not hasattr(sc.settings, "preset"):
            raise AttributeError("type object 'settings' has no attribute 'preset'")
        sc.settings.preset = name


def warm_up(*, pynndescent: bool = False, layout: bool = False, ingest: bool = False) -> None:
    """Compile UMAP's (and PyNNDescent's) Numba code before the first input runs.

    These libraries stay compiled while fuzzing (see ``harness.no_jit_when_fuzzing``). On a new
    machine the first neighbor graph takes more than a minute to compile, longer than the time
    limit of one input, so the first input would be reported as a hang. Numba saves what it
    compiled, so only the first process on a machine pays.
    """
    import warnings

    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(np.random.default_rng(0).poisson(2.0, size=(30, 6)).astype(np.float64))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            sc.pp.neighbors(a, n_neighbors=4, use_rep="X")
            if pynndescent:
                sc.pp.neighbors(a, n_neighbors=4, use_rep="X", transformer="pynndescent")
            if layout or ingest:
                sc.tl.umap(a)
            if ingest:  # a UMAP model places new cells with functions of its own
                sc.pp.pca(a, n_comps=3)
                a.obs["group"] = "a"
                for method in ("pca", "umap"):
                    sc.tl.ingest(a.copy(), a, obs="group", embedding_method=method)
        except Exception:  # noqa: BLE001 - only a head start; the targets report what is broken
            pass


BUILDER = '''def make_counts(seed, n, m, dist, density, edits, storage, dtype):
    rng = np.random.default_rng(seed)
    if dist == "poisson":
        X = rng.poisson(rng.gamma(0.5, 2.0, size=m), size=(n, m)).astype(float)
    elif dist == "negbin":
        X = rng.negative_binomial(2, 0.3, size=(n, m)).astype(float)
    elif dist == "binary":
        X = (rng.random((n, m)) < 0.5).astype(float)
    elif dist == "lognormal":
        X = np.round(rng.lognormal(1.0, 1.0, size=(n, m)), 3)
    else:
        X = rng.integers(0, 4, size=(n, m)).astype(float)
    X[rng.random((n, m)) > density] = 0
    for kind, i in edits:
        if kind == "empty_cell" and n:
            X[i % n] = 0
        elif kind == "empty_gene" and m:
            X[:, i % m] = 0
        elif kind == "constant_gene" and m:
            X[:, i % m] = 3
        elif kind == "duplicate_cell" and n > 1:
            X[(i + 1) % n] = X[i % n]
        elif kind == "huge" and n and m:
            X[i % n, (i * 7) % m] = 1e6
        elif kind == "all_genes_cell" and n:
            X[i % n] = X[i % n] + 1
    X = X.astype(dtype)
    if storage == "csr":
        return sp.csr_matrix(X)
    if storage == "csc":
        return sp.csc_matrix(X)
    return X
'''
_ns: dict = {"np": np, "sp": sp}
exec(BUILDER, _ns)
make_counts = _ns["make_counts"]

EDITS = ["empty_cell", "empty_gene", "constant_gene", "duplicate_cell", "huge", "all_genes_cell"]


def counts(p, min_n=2, max_n=40, min_m=2, max_m=30, storages=("dense", "csr", "csc"), dtypes=("float32", "float64"),
           least=(16, 8)):
    """A count matrix and the reproducer line that rebuilds it (``X = make_counts(...)``).

    It has at least ``least`` cells and genes. Statistics of three cells are full of zero variances and
    missing neighbors, which no user meets.
    """
    args = dict(seed=p.int(0, 2**31 - 1), n=max(p.int(min_n, max_n), min(least[0], max_n)), m=max(p.int(min_m, max_m), min(least[1], max_m)),
                dist=p.pick(["poisson", "negbin", "binary", "lognormal", "small"]), density=p.pick([1.0, 0.5, 0.2, 0.05]),
                edits=[(p.pick(EDITS), p.int(0, 1000)) for _ in range(p.int(0, 3))], storage=p.pick(list(storages)),
                dtype=p.pick(list(dtypes)))
    X = make_counts(**args)
    src = "X = make_counts(" + ", ".join(f"{k}={v!r}" for k, v in args.items()) + ")"
    return X, args, src


def adata(p, groups: bool = True, **kw):
    """An AnnData of counts with cell names, gene names and (optionally) a categorical ``group``."""
    import anndata as ad

    X, args, src = counts(p, **kw)
    n, m = X.shape
    lines = BUILDER.splitlines() + ["", src,
                                    "adata = ad.AnnData(X=X, obs=pd.DataFrame(index=[f'c{i}' for i in range(X.shape[0])]), "
                                    "var=pd.DataFrame(index=[f'g{j}' for j in range(X.shape[1])]))"]
    a = ad.AnnData(X=X, obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]), var=pd.DataFrame(index=[f"g{j}" for j in range(m)]))
    if groups:
        k = p.int(1, 4)
        style = p.int(0, 2)
        if style == 0:
            labels = [f"t{i % k}" for i in range(n)]
        elif style == 1:
            labels = [f"t{p.int(0, k - 1)}" for _ in range(n)]
        else:
            labels = [f"t{0 if i < n - 1 else 1}" for i in range(n)]  # a group of one cell
        a.obs["group"] = pd.Categorical(labels)
        lines.append(f"adata.obs['group'] = pd.Categorical({labels!r})")
    return a, lines


def dense(x):
    if sp.issparse(x):
        return x.toarray()
    return np.asarray(x)


def distinct(X, k: int) -> np.ndarray:
    """Which of the first k principal components of X are unique up to their sign.

    When two components have the same variance, every rotation of them is a correct result, and
    rounding decides which one a solver returns. Do not compare the coordinates of such components.
    """
    X = dense(X).astype(np.float64)
    var = np.linalg.svd(X - X.mean(0), compute_uv=False) ** 2
    steps = -np.diff(np.concatenate([[np.inf], var, np.zeros(k + 1)]))
    return np.minimum(steps[:k], steps[1:k + 1]) >= 1e-2 * var[0]


def seeds(*counts: int, per: int = 4) -> list[bytes]:
    """Starting inputs for a harness whose first draws select a mode.

    ``counts`` holds the number of options of the first draw, of the second draw, and so on.
    The result has ``per`` inputs of several sizes for each combination, so a short run reaches
    every mode at once. Values are read from the end of an input: the last byte holds the first draw.
    """
    import itertools
    import random

    out = []
    for number, picks in enumerate(itertools.product(*(range(count) for count in counts))):
        for index in range(per):
            rng = random.Random(number * 1000 + index)
            size = (24, 96, 256, 600)[index % 4]
            out.append(bytes(rng.randrange(256) for _ in range(size)) + bytes(reversed(picks)))
    return out
