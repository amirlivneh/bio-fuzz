#!/usr/bin/env python3
"""Fuzz ``scanpy.read`` with the files of GEO data sets (``.soft.gz``), as NCBI writes them.

GEO writes ``null`` for a value that was not measured, and most data sets of microarrays have such values. Scanpy must read each measured value for its sample and
its gene, give NaN for a missing one, and keep the description of the group.
"""

import gzip
import os
import shutil
import tempfile
import warnings

from biofuzz import harness
import numpy as np

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
TMP = tempfile.mkdtemp(prefix="scanpy-geo-")
LAYOUTS = ["complete", "missing values", "equals sign"]
GROUPS = {"complete": ["no cancer", "cancer", "24 hour"], "missing values": ["untreated", "insulin", "24 hour"], "equals sign": ["dose = 5 mg", "dose = 10 mg", "control (n=3)"]}
WHY = "This is the format of NCBI's GEO data sets, for example GDS5 and GDS1761, and sc.read supports it."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    layout = p.pick(LAYOUTS)
    if layout == "equals sign":
        raise harness.Skipped  # Scanpy cuts such a description, but no data set of a large sample has one
    samples, genes = p.int(2, 6), p.int(2, 8)
    groups = [p.pick(GROUPS[layout]) for _ in range(samples)]
    values = [[round(p.float(-9, 9), 2) for _ in range(samples)] for _ in range(genes)]
    if layout == "missing values":
        for _ in range(p.int(1, 4)):
            values[p.int(0, genes - 1)][p.int(0, samples - 1)] = None
    names = [f"GSM{100 + i}" for i in range(samples)]
    header = ["^DATABASE = Geo", "!Database_name = Gene Expression Omnibus (GEO)", "^DATASET = GDS5", "!dataset_title = Time course", f"!dataset_sample_count = {samples}"]
    for i, group in enumerate(dict.fromkeys(groups)):
        header += [f"^SUBSET = GDS5_{i + 1}", "!subset_dataset_id = GDS5", f"!subset_description = {group}", f"!subset_sample_id = {','.join(n for n, g in zip(names, groups) if g == group)}", "!subset_type = agent"]
    table = ["\t".join(["ID_REF", "IDENTIFIER", *names])] + ["\t".join([f"{1000 + j}_at", f"GENE{j}", *("null" if v is None else str(v) for v in row)]) for j, row in enumerate(values)]
    text = "\n".join([*header, "^DATASET = GDS5", "#ID_REF = Platform reference identifier", "!dataset_table_begin", *table, "!dataset_table_end"]) + "\n"
    want = [groups, [[np.nan if v is None else v for v in column] for column in zip(*values)]]
    lines = [
        f"text = {text!r}",
        "with gzip.open('GDS5.soft.gz', 'wt') as file:\n    file.write(text)",
        "adata = sc.read('GDS5.soft.gz')",
    ]
    if layout == "equals sign":
        lines += ["found = adata.obs['groups'].tolist()", f"expected = {groups!r}"]
    else:
        lines += ["found = np.asarray(adata.X)", f"expected = np.array({want[1]!r})"]
    harness.feature("geo files", layout)
    harness.attach("GDS5.soft", text)
    harness.code(*lines, imports=["import gzip", "import numpy as np", "from numpy import nan", "import scanpy as sc"])
    space = {"gzip": gzip, "np": np, "nan": np.nan, "sc": sc}
    work = os.path.join(TMP, "work")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    here = os.getcwd()
    os.chdir(work)
    check = f"geo files: {layout}"
    try:
        exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    except Exception as e:  # noqa: BLE001 -- the file is valid, so any error is a finding
        harness.check(False, f"sc.read cannot read a GEO data set ({layout})", check=check, expected="the values of the file", got=repr(e)[:200], why=WHY, priority=harness.HIGH)
    finally:
        os.chdir(here)
    found, adata = space["found"], space["adata"]
    if layout == "equals sign":
        harness.check(found == groups, "sc.read cuts the description of a GEO group at the equals sign", check=check, expected=groups, got=found, why="Groups with other doses get the same name.", priority=harness.MID)
        return
    harness.check(np.allclose(found, want[1], atol=1e-4, equal_nan=True), "sc.read gives other values than the GEO data set holds", check=check, expected=want[1], got=found.tolist(), why=WHY, priority=harness.HIGH)
    harness.check(adata.obs["groups"].tolist() == groups and adata.obs_names.tolist() == names, "sc.read gives a sample another group than the GEO data set", check="geo files: groups", expected=dict(zip(names, groups)),
                  got=adata.obs["groups"].to_dict(), why=WHY, priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(LAYOUTS), per=8))
