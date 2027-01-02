"""How the scripts in bcftools' issues assert the correct result, see biofuzz.asserts.load."""

import os
import shutil
from pathlib import Path

from biofuzz.asserts import shown

# The scripts run bcftools without the settings of the harness. Without this folder, every plugin stops with an error,
# and an empty output can look like the wrong result that the check got.
if program := shutil.which("bcftools"):
    os.environ.setdefault("BCFTOOLS_PLUGINS", str(Path(program).parent / "bcftools-plugins"))

PROOFS = {
    "prune: count without samples": ("value", "value"),
    "concat: -G with BCF": ("value", "value"),
    "prune: -n with *": lambda finding: f"assert value <= {shown(finding, 'expected').split()[-1]}, value",
}
