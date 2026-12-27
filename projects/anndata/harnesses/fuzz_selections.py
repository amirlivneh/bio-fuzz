#!/usr/bin/env python3
"""Fuzz what anndata returns for selected cells and genes of large data: files on disk and collections of objects.

1. ``raw_genes``: ``adata.raw[:, genes].X`` of an object opened with ``backed="r"`` holds the chosen genes, as it does in memory.
2. ``loose_order``: ``AnnCollection(indices_strict=False)`` may change the order of the cells, but data and labels of a batch stay together.
3. ``one_object``: a selection of a selection of an ``AnnCollection`` with one object holds the genes that its names say.
4. ``outer_join``: ``concat(join="outer")`` of objects from ``read_lazy`` works with text columns, as it does in memory.
5. ``value_types``: ``AnnCollection.lazy_attr("X").dtype`` gives the type of the values, as it does for layers.
"""

import os
import tempfile
import warnings

from biofuzz import harness

with harness.instrumented_imports("anndata"):
    import anndata  # noqa: F401
    import anndata.experimental  # noqa: F401

warnings.filterwarnings("ignore")
MODES = ["raw_genes", "loose_order", "one_object", "outer_join", "value_types"]
IMPORTS = ["import anndata as ad", "import numpy as np", "import pandas as pd", "from anndata.experimental import AnnCollection, read_lazy"]
MAKE = [
    "def make(first, cells, genes):",
    "    # The value of cell 12 and gene 3 is 1203.",
    "    numbers = np.arange(first, first + cells)",
    "    values = numbers[:, None] * 100.0 + np.array(genes)",
    "    obs = pd.DataFrame({'number': numbers}, index=[f'cell{i}' for i in numbers])",
    "    var = pd.DataFrame({'symbol': [f'S{i}' for i in genes]}, index=[f'gene{i}' for i in genes])",
    "    return ad.AnnData(values, obs=obs, var=var)",
]


def run(lines):
    harness.code(*lines, 'print("expected", expected)', 'print("got     ", got)', imports=IMPORTS)
    space = {}
    before = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="biofuzz-") as folder:
        os.chdir(folder)
        try:
            exec("\n".join([*IMPORTS, *lines]), space)  # noqa: S102 -- source from the lines above
        finally:
            for name in ("adata", "a", "b"):
                if getattr(space.get(name), "file", None) is not None and space[name].file.is_open:
                    space[name].file.close()
            os.chdir(before)
    return space["expected"], space["got"]


def some(p, size, count):
    """``count`` different numbers below ``size``, in any order."""
    left = list(range(size))
    return [left.pop(p.int(0, len(left) - 1)) for _ in range(count)]


def mode_raw_genes(p):
    size = p.int(3, 6)
    genes = some(p, size, p.int(1, size - 1))
    want, got = run([
        *MAKE,
        f"full = make(0, {p.int(2, 5)}, range({size}))",
        f"small = full[:, :{p.int(1, size - 1)}].copy()",
        "small.raw = full",
        "small.write_h5ad('a.h5ad')",
        "adata = ad.read_h5ad('a.h5ad', backed='r')",
        f"genes = {[f'gene{i}' for i in genes]}",
        "expected = ad.read_h5ad('a.h5ad').raw[:, genes].X[0].tolist()",
        "got = adata.raw[:, genes].X[0].tolist()",
    ])
    harness.check(got == want, "adata.raw[:, genes].X of a file-backed object ignores the genes and returns all of them", check="genes of backed raw",
                  expected=want, got=got, priority=harness.HIGH,
                  why="Its var_names list only the chosen genes, so the columns do not belong to the names. The first column of raw[:, 'CD3E'].X is the first gene of the file. "
                      "The same line is right for an object in memory, and there is no warning.")


def mode_loose_order(p):
    one, two = p.int(2, 4), p.int(2, 4)
    cells = some(p, one + two, p.int(2, one + two))
    want, got = run([
        *MAKE,
        f"cells = AnnCollection([make(0, {one}, range(2)), make({one}, {two}, range(2))], indices_strict=False)",
        f"batch = cells[{cells}]",
        "# Any order of the cells is fine, but row i of X and row i of obs must be the same cell.",
        "expected = batch.obs['number'].tolist()",
        "got = (batch.X[:, 0] / 100).astype(int).tolist()",
    ])
    harness.check(got == want, "AnnCollection(indices_strict=False) returns the data in another order than the labels", check="labels of a loose batch",
                  expected=want, got=got, priority=harness.HIGH,
                  why="The documentation recommends this option for stochastic gradient descent. X is grouped by object, but obs and obs_names keep the order of the request. "
                      "A model is then trained with the labels of other cells, without a warning.")


def mode_one_object(p):
    size = p.int(4, 8)
    genes = some(p, size, p.int(2, size - 1))
    again = some(p, len(genes), p.int(1, len(genes) - 1))
    want, got = run([
        *MAKE,
        f"cells = AnnCollection([make(0, 3, range({size}))])",
        f"view = cells[:, {genes}]",
        f"part = view[:, {again}]",
        f"expected = {[f'gene{genes[i]}' for i in again]}",
        "got = part.var_names.tolist()",
    ])
    harness.check(got == want, "A selection of a selection of an AnnCollection with one object has the wrong genes", check="genes of a view of one object",
                  expected=want, got=got, priority=harness.MID,
                  why="With one object the code returns before it combines the two selections of genes, so the second one counts from the first gene of the object. "
                      "Two or more objects give the right genes.")


def mode_outer_join(p):
    size, shift = p.int(2, 4), p.int(1, 3)
    text = p.int(0, 3) > 0
    want, got = run([
        *MAKE,
        f"objects = [make(0, 2, range({size})), make(2, 2, range({shift}, {shift + size}))]",
        *([] if text else ["for data in objects:", "    data.var = data.var.assign(symbol=1.0)"]),
        "for name, data in zip('ab', objects):",
        "    data.write_h5ad(f'{name}.h5ad')",
        "a, b = read_lazy('a.h5ad'), read_lazy('b.h5ad')",
        "expected = sorted(ad.concat(objects, join='outer', merge='first').var_names)",
        "try:",
        "    got = sorted(ad.concat([a, b], join='outer', merge='first').var_names)",
        "except TypeError as error:",
        "    got = f'{type(error).__name__}: {error}'",
    ])
    harness.check(got == want, "concat(join='outer') of objects from read_lazy fails if var has a text column", check="outer join of lazy text",
                  expected=want, got=got, priority=harness.MID,
                  why="Nearly every file has gene symbols or Ensembl numbers in var. The missing genes are filled with a number, which does not fit a text column. "
                      "The same objects can be joined in memory.")


def mode_value_types(p):
    kind = p.pick(["float32", "float64", "int32"])
    want, got = run([
        *MAKE,
        "objects = [make(0, 2, range(3)), make(2, 2, range(3))]",
        "for data in objects:",
        f"    data.X = data.X.astype({kind!r})",
        f"expected = {kind!r}",
        "try:",
        "    got = str(AnnCollection(objects).lazy_attr('X').dtype)",
        "except KeyError as error:",
        "    got = f'{type(error).__name__}: {error}'",
    ])
    harness.check(got == want, "AnnCollection.lazy_attr('X').dtype raises a KeyError", check="type of lazy X",
                  expected=want, got=got, priority=harness.MID,
                  why="The property looks up a key in the type of X, which is not a dictionary as the types of layers are. It fails for every collection of two or more objects.")


def test_one_input(data):
    p = harness.Params(data)
    globals()[f"mode_{p.pick(MODES)}"](p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
