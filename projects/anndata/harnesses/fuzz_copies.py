#!/usr/bin/env python3
"""Fuzz that AnnData objects and views survive ``pickle`` and ``copy``.

Each input builds a random object, may take a view of some cells and genes, and copies it with ``pickle``,
``copy.copy`` or ``copy.deepcopy``. The copy must hold what ``.copy()`` holds, and a copied object must not share its
data with the original when the copy is deep.
"""

import copy
import pickle
import warnings

import adgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("anndata"):
    import anndata as ad

warnings.filterwarnings("ignore")
WAYS = {"pickle.loads(pickle.dumps(adata))": lambda a: pickle.loads(pickle.dumps(a)), "copy.copy(adata)": copy.copy, "copy.deepcopy(adata)": copy.deepcopy,  # noqa: S301 -- made one step earlier
        "copy.deepcopy([adata])[0]": lambda a: copy.deepcopy([a])[0]}
WHY = "Parallel runs pickle their data, and settings or models that hold an AnnData object are copied with copy.deepcopy."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    way, view = p.pick(list(WAYS)), p.bool()
    adata, src = adgen.build(p)
    lines = [src] if isinstance(src, str) else list(src)
    if view:
        if adata.n_obs < 2 or adata.n_vars < 2:
            raise harness.Skipped("too small for a view")
        cells, genes = (sorted({p.int(0, n - 1) for _ in range(p.int(1, n))}) for n in adata.shape)
        adata = adata[cells, genes]
        lines.append(f"adata = adata[{cells}, {genes}]")
    harness.feature("copy", way.split("(")[0], "view" if view else "object")
    what = "a view" if view else "an object"
    harness.code(*lines, "want = adata.copy()", f"other = {way}", "print(other.shape, other.obs.shape, other.var.shape, None if other.X is None else other.X.shape)", imports=[*adgen.IMPORTS, "import copy", "import pickle"])
    want = adata.copy()
    other = WAYS[way](adata)
    shapes = [list(want.shape), list(other.shape)]
    harness.check(shapes[0] == shapes[1] and other.obs.shape == want.obs.shape, f"copy of {what} has another shape", check=f"copies: {way.split('(')[0]} of {what}", expected=shapes[0], got=shapes[1], why=WHY, priority=harness.MID)
    found = adgen.differences(want, other.copy() if other.is_view else other, strict_dtypes=False)
    harness.check(not found, f"copy of {what} holds other data", check=f"copies: {way.split('(')[0]} of {what}", expected="the data of adata.copy()", got=found[:4], why=WHY, priority=harness.MID)
    if not view and "deepcopy" in way and isinstance(adata.X, np.ndarray) and adata.X.size:
        harness.check(not np.shares_memory(adata.X, other.X), "copy.deepcopy shares the matrix with the original", check="copies: deepcopy shares data", expected="a matrix of its own", got="the same memory", why=WHY, priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: adgen.seeds(len(WAYS)))
