#!/usr/bin/env python3
"""Fuzz ``DsspApp`` of Biotite with proteins in which some residues lack a backbone atom.

Many PDB entries have such residues, for example an arginine without its O atom at the end of a chain (1BRS) or a
glycine without O before a gap (1DLH). DSSP 4 leaves these residues out of its output, or writes a line with "!" in
their place. ``DsspApp`` promises one value for each residue. The harness installs a small program in place of
``mkdssp`` that writes the same lines as DSSP 4.2 does for these residues, so the check needs no other software.
"""

import os
import sys
import tempfile
import warnings

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc
    from biotite.application.dssp import DsspApp, DsspElement

warnings.filterwarnings("ignore")
btgen.use_ccd()
IMPORTS = ["import os", "import sys", "import numpy as np", "import biotite.structure as struc", "from biotite.application.dssp import DsspApp, DsspElement"]
SUMMARY = "DsspApp returns too few values when a residue lacks a backbone atom, so the values belong to the wrong residues"
WHY = (
    "DSSP writes no values for a residue without N, CA, C or O. DsspApp joins the other lines, although its documentation promises one value for each residue. "
    "All later residues then get the value of a neighbor, without a warning. In 2 of 57 ordinary PDB entries the result is too short (1DLH and 1BRS)."
)
NAMES = {"GLY": "G", "ALA": "A", "LEU": "L", "SER": "S", "GLU": "E", "LYS": "K"}
VERSION = "mkdssp version 4.2.2"


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    count = p.int(3, 30)
    names = [p.pick(sorted(NAMES)) for _ in range(count)]
    letters = [p.pick("HHHEETSGB ") for _ in range(count)]
    missing = {p.int(0, count - 1): p.pick(["O", "O", "C", "N", "CA"]) for _ in range(p.int(0, 2))}
    first = p.int(1, 200)
    table = [(first + k, name, atom) for k, name in enumerate(names) for atom in ("N", "CA", "C", "O") if missing.get(k) != atom]
    output = ["==== Secondary Structure Definition by the program DSSP, NKI version 4.2                           ==== DATE=2026-01-01        .", "  #  RESIDUE AA STRUCTURE BP1 BP2  ACC     N-H-->O    O-->H-N    N-H-->O    O-->H-N    TCO  KAPPA ALPHA  PHI   PSI    X-CA   Y-CA   Z-CA"]
    tail = "          0   0  100      0, 0.0     0, 0.0     0, 0.0     0, 0.0   0.000 360.0 360.0 360.0 360.0    0.0    0.0    0.0"
    for k, name in enumerate(names):
        if k not in missing:
            output.append(f"{k + 1:5d}{k + 1:5d} A {NAMES[name]}  {letters[k]}{tail}")
        elif 0 < k < count - 1 and k - 1 not in missing:
            output.append(f"{k + 1:5d}        !   {tail[1:]}")
    program = f"#!{{sys.executable}}\nimport sys\nif sys.argv[1:] == ['--version']:\n    print({VERSION!r})\nelse:\n    open(sys.argv[2], 'w').write({chr(10).join(output) + chr(10)!r})\n"
    lines = [
        f"table = {table!r}  # number, residue, atom",
        "atoms = struc.AtomArray(len(table))",
        "atoms.chain_id[:] = 'A'",
        "atoms.res_id, atoms.res_name, atoms.atom_name = (np.array(column) for column in zip(*table))",
        "atoms.element = np.array([name[0] for name in atoms.atom_name])",
        "atoms.coord = np.arange(3 * len(table), dtype=np.float32).reshape(-1, 3)",
        "# a program that writes the lines that DSSP 4.2 writes for this protein",
        f"program = {program!r}.replace('{{sys.executable}}', sys.executable)",
        "with open('mkdssp', 'w') as file:",
        "    file.write(program)",
        "os.chmod('mkdssp', 0o755)",
        "result = DsspApp(os.path.abspath('mkdssp')).run(atoms).result()",
        "found = len(result)",
        "expected = struc.get_residue_count(atoms)",
    ]
    harness.feature("dssp gaps", len(missing), *sorted(set(missing.values())))
    harness.note("protein", f"{count} residues, without {', '.join(f'{atom} of residue {first + k}' for k, atom in sorted(missing.items())) or 'gaps'}")
    harness.attach("output.dssp", "\n".join(output) + "\n")
    harness.code(*lines, "assert found == expected, f'{expected} residues, but {found} values'", imports=IMPORTS)
    space = {"os": os, "sys": sys, "np": np, "struc": struc, "DsspApp": DsspApp, "DsspElement": DsspElement}
    before = os.getcwd()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        try:
            exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
        finally:
            os.chdir(before)
    if missing:
        harness.check(space["found"] == space["expected"], SUMMARY, check="dssp gaps: number of residues", expected=space["expected"], got=space["found"], why=WHY, priority=harness.HIGH)
        return
    found = "".join(DsspElement.to_symbols(space["result"]))
    expected = "".join(letters).replace(" ", "C")
    harness.check(found == expected, "DsspApp gives other values than DSSP writes", check="dssp gaps: letters", expected=expected, got=found, priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(3, per=16))
