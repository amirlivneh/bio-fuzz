#!/usr/bin/env python3
"""Fuzz ``concat_on_disk`` on files whose matrices have different number types.

One study can store counts as whole numbers and another study can store decimals. Each input writes two to four small files,
joins them on disk along the cells (rows of a CSR matrix) or the genes (columns of a CSC matrix), or as dense matrices, and
compares every value with the values of the inputs. ``anndata.concat`` in memory keeps them. A relative difference below
1e-5, which a 32-bit decimal number can cause, is accepted.
"""

import tempfile
import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("anndata"):
    import anndata  # noqa: F401 - the calls are in the source text below
    from anndata.experimental import concat_on_disk  # noqa: F401

warnings.filterwarnings("ignore")
IMPORTS = ["import tempfile", "import anndata as ad", "import numpy as np", "import pandas as pd", "import scipy.sparse as sp", "from anndata.experimental import concat_on_disk"]
FORMS = [("sp.csr_matrix", "obs"), ("sp.csc_matrix", "var"), ("np.asarray", "obs"), ("np.asarray", "var")]
DTYPES = ["int32", "float32", "float64", "int64", "uint16"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    form, axis = p.pick(FORMS)
    suffix = p.pick(["h5ad", "zarr"])
    types = [p.pick(DTYPES) for _ in range(p.int(2, 4))]
    layer = p.bool()
    harness.feature("joined files", form, axis, suffix, types[0], len(set(types)))
    along, across = ("cell", "gene") if axis == "obs" else ("gene", "cell")
    names = "obs_names=[f'cell{k}_{i}' for i in range(4)], var_names=[f'gene{i}' for i in range(4)]" if axis == "obs" else "obs_names=[f'cell{i}' for i in range(4)], var_names=[f'gene{k}_{i}' for i in range(4)]"
    lines = [f"types = {types}  # of each file, joined {along} by {along}, all with the same {across}s", "parts, files = [], []", "folder = tempfile.mkdtemp()", "for k, dtype in enumerate(types):"]
    for k, dtype in enumerate(types):
        whole = np.dtype(dtype).kind in "iu"
        top = 60_000 if dtype == "uint16" else 3_000_000_000 if dtype == "int64" and p.bool() else 90
        values = [[(p.int(1, top) if p.bool() else 0) + (0 if whole else p.pick([0.5, 0.25, 0.0])) for _ in range(4)] for _ in range(4)]
        lines.insert(k, f"table{k} = {values}")
    lines += [
        f"    X = np.array([{', '.join(f'table{k}' for k in range(len(types)))}][k]).astype(dtype)", f"    parts.append(X.astype(float))\n    adata = ad.AnnData({form}(X))",
        *[f"    adata.{part.split('=')[0].strip()} = {part.split('=', 1)[1].strip()}" for part in names.split(", ")],
        *(["    adata.layers['counts'] = adata.X.copy()"] if layer else []),
        f"    files.append(f'{{folder}}/{{k}}.{suffix}')", f"    adata.write_{suffix}(files[-1])",
        f"concat_on_disk(files, folder + '/joined.{suffix}', axis='{axis}')", f"joined = ad.read_{suffix}(folder + '/joined.{suffix}')", f"found = joined.{'layers[' + repr('counts') + ']' if layer else 'X'}",
        "found = np.asarray(found.toarray() if sp.issparse(found) else found, dtype=float)", f"expected = np.concatenate(parts, axis={0 if axis == 'obs' else 1})", "print(found, 'expected', expected, sep='\\n')",
    ]
    harness.code(*lines, imports=IMPORTS)
    space = {}
    with tempfile.TemporaryDirectory() as folder:
        space["tempfile"] = type("T", (), {"mkdtemp": staticmethod(lambda: folder)})
        exec("\n".join([*IMPORTS[1:], *lines]), space)  # noqa: S102 -- source from the lines above
    found, expected = space["found"], space["expected"]
    harness.check(
        found.shape == expected.shape and np.allclose(found, expected, rtol=1e-5, atol=0), "concat_on_disk stores all values in the number type of the first file, so decimals and large counts change",
        check="joined files: number types", expected=expected.tolist(), got=found.tolist(),
        why="For sparse matrices, write_concat_sparse writes the first part and appends the others to it, and the append converts them to the type of the first part without a warning. With whole numbers in "
        "the first file, 0.5 becomes 0. anndata.concat in memory gives the right values.", priority=harness.HIGH,
    )


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(FORMS), per=12))
