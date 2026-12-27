#!/usr/bin/env python3
"""Fuzz ``read_csv`` and ``read_text`` with the gene names of real databases, in tables that pandas wrote.

``DataFrame.to_csv`` starts the header with an empty field when the rows have names, so the header is always clear.
The genes have symbols, Ensembl accessions, Entrez numbers, or yeast names with a comma such as ``ARG5,6``, which pandas
puts in quotes. The object must have the cells, genes and numbers of the table.
"""

import io
import warnings

import numpy as np
import pandas as pd

from biofuzz import harness

harness.no_jit_when_fuzzing()
with harness.instrumented_imports("anndata"):
    import anndata as ad

warnings.filterwarnings("ignore")
IMPORTS = ["import io", "import numpy as np", "import pandas as pd", "import anndata as ad"]
GENES = {
    "symbols": ["TP53", "BRCA1", "MT-CO1", "HLA-A", "NKX2-5", "C1orf112", "7SK", "GAPDH"],
    "accessions": ["ENSG00000141510.18", "ENSG00000012048", "NM_000546.6", "AC004556.3", "ENSMUSG00000059552", "RP11-34P13.7"],
    "Entrez numbers": ["7157", "672", "1017", "2597", "3105", "4512", "1956"],
    "names with a comma": ["ARG5,6", "ADE5,7", "DUR1,2", "ACT1", "GAL4", "HIS3"],
}
CELLS = ["AAACCTGAGAAACCAT-1", "cell_1", "Patient 3 T cell", "s1:x7", "GTTACAGTCTTGAC-2", "plate2_A12"]
WHY = "The object gets a wrong cell or wrong names, or a table from pandas cannot be read."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    family = p.pick(list(GENES))
    names = GENES[family]
    start = p.int(0, len(names) - 1)
    genes = (names[start:] + names[:start])[: p.int(2, 6)]
    cells = CELLS[: p.int(2, 6)]
    tab, seed = p.bool() and family != "names with a comma", p.int(0, 999)
    call = "ad.io.read_text(text, delimiter='\\t')" if tab else "ad.io.read_csv(text)"
    lines = [
        f"values = np.random.default_rng({seed}).poisson(2, ({len(cells)}, {len(genes)})).astype(float)", f"table = pd.DataFrame(values, index={cells}, columns={genes})",
        f"text = io.StringIO(table.to_csv({'sep=chr(9)' if tab else ''}))", f"adata = {call}",
    ]
    harness.feature("text names", family, tab, len(genes))
    harness.code(*lines, imports=IMPORTS)
    space = {"io": io, "np": np, "pd": pd, "ad": ad}
    try:
        exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    except ValueError as e:
        harness.check(False, f"a table from pandas with {family} as genes cannot be read", check=f"text names: {family}", expected=genes, got=repr(e)[:200], why=WHY, priority=harness.MID)
    adata = space["adata"]
    harness.code("print(adata.obs_names.tolist(), adata.var_names.tolist())")
    found = (adata.obs_names.tolist(), adata.var_names.tolist())
    harness.check(found == (cells, genes) and np.array_equal(np.asarray(adata.X), space["values"]), f"a table from pandas with {family} as genes gives other cells or genes", check=f"text names: {family}", expected=(cells, genes), got=found, why=WHY, priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=12))
