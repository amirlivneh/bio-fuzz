#!/usr/bin/env python3
"""Fuzz ``read_lazy`` of anndata with tables whose index has the name of a column.

``frame.set_index("gene_names", drop=False)`` gives such a table, and public files have it too (pbmc3k_processed.h5ad from the
scverse tutorials). anndata writes it when the index and the column hold the same values. The object that ``read_lazy`` gives
must have the columns of the file, before and after ``to_memory()``.
"""

import os
import tempfile
import warnings

from biofuzz import harness
import numpy as np
import pandas as pd

with harness.instrumented_imports("anndata"):
    import anndata as ad

warnings.filterwarnings("ignore")
INDEXES = ["other name", "name of a column", "no name"]
WHY = "The column is in the file and read_h5ad gives it. With read_lazy it is gone, and there is no warning. Code that asks for the column then fails, and a file that is written from this object no longer has it."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    kind = p.pick(INDEXES)
    axis = p.pick(["var", "obs"])
    suffix = p.pick(["h5ad", "zarr"])
    size = p.int(2, 6)
    names = [p.pick(["CD3E", "MS4A1", "LYZ", "GNLY"]) + f"-{k}" for k in range(size)]
    columns = {"gene_names" if axis == "var" else "barcode": names, "n_counts": [p.int(0, 99) for _ in range(size)]}
    if p.bool():
        columns["group"] = [p.pick(["a", "b"]) for _ in range(size)]
    first = next(iter(columns))
    if p.bool():
        columns = dict(reversed(columns.items()))
    index = {"other name": "id", "name of a column": first, "no name": None}[kind]
    shape = (3, size) if axis == "var" else (size, 3)
    write = "write_h5ad" if suffix == "h5ad" else "write_zarr"
    lines = [
        f"frame = pd.DataFrame({columns!r}, index=pd.Index({names!r}, name={index!r}))",
        f"adata = ad.AnnData(np.ones({shape}, dtype='float32'), {axis}=frame)",
        f"adata.{write}('a.{suffix}')",
        f"lazy = ad.experimental.read_lazy('a.{suffix}')",
        f"expected = list(adata.{axis}.columns)",
        f"found = list(lazy.{axis}.columns)",
    ]
    harness.feature("lazy files", kind, axis, suffix)
    harness.code(*lines, imports=["import numpy as np", "import pandas as pd", "import anndata as ad"])
    space = {"np": np, "pd": pd, "ad": ad}
    before = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="biofuzz-") as folder:
        os.chdir(folder)
        try:
            exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
            memory = getattr(space["lazy"].to_memory(), axis)
            if getattr(space["lazy"], "file", None) is not None:
                space["lazy"].file.close()
        finally:
            os.chdir(before)
    found, want = space["found"], space["expected"]
    harness.check(sorted(found) == sorted(want), "read_lazy drops a column that has the name of the index", check="lazy files: columns", expected=want, got=found, why=WHY, priority=harness.MID)
    frame = getattr(space["adata"], axis)
    if sorted(memory.columns) == sorted(frame.columns):
        same = list(memory.index) == list(frame.index) and memory.index.name == frame.index.name and all(memory[c].tolist() == frame[c].tolist() for c in frame)
        harness.check(same, "read_lazy and to_memory give other values than the table that was written", check="lazy files: values", expected=frame.to_dict(), got=memory.to_dict(), priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(INDEXES), per=12))
