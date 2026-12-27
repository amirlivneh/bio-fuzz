#!/usr/bin/env python3
"""Fuzz ``PDBFile`` of Biotite with PDB files as simulation programs write them.

GROMACS, CHARMM and NAMD often leave out the element column, and CHARMM and NAMD add the segment name behind the B-factor.
Biotite then takes the elements from the atom names. The harness reads such files with each choice of ``altloc`` and
``model`` and compares the atoms with the file.
"""

import io
import warnings

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    from biotite.structure.io.pdb import PDBFile

warnings.filterwarnings("ignore")
WHY = "Files of GROMACS, CHARMM and NAMD often have no element column. altloc=\"first\" and altloc=\"occupancy\" read the same file."
RESIDUES = {"GLY": ["N", "H", "CA", "C", "O"], "ALA": ["N", "H", "CA", "CB", "C", "O"], "SER": ["N", "CA", "CB", "OG", "C", "O"], "CYS": ["N", "CA", "CB", "SG", "C", "O"], "SOL": ["OW", "HW1", "HW2"], "TIP": ["OH2", "H1", "H2"]}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    altloc = p.pick(["first", "occupancy", "all"])
    columns = p.pick(["no elements", "segment name", "elements"])
    names = [p.pick(sorted(RESIDUES)) for _ in range(p.int(1, 5))]
    models = p.int(1, 3)
    model = p.pick([1, None])
    chain = p.pick(["A", " "])
    rows, want = [], []
    for number in range(models):
        rows.append(f"MODEL     {number + 1:4d}")
        for k, name in enumerate(names, 1):
            for atom in RESIDUES[name]:
                place = [round(p.float(-90, 90), 3) for _ in range(3)] if len(want) < 20 else [1.0 * len(want), 2.0, 3.0]
                end = {"no elements": "", "segment name": "      PROA", "elements": f"          {atom[0]:>2}"}[columns]
                rows.append(f"ATOM  {len(want) + 1:5d}  {atom:<3} {name} {chain}{k:4d}    {place[0]:8.3f}{place[1]:8.3f}{place[2]:8.3f}  1.00  0.00{end}".rstrip())
                if number == 0 or model is None:
                    want.append((k, name, atom, atom[0], place))
        rows.append("ENDMDL")
    text = "\n".join([*rows, "END", ""])
    options = {"altloc": altloc} | ({"model": 1} if model else {})
    call = ", ".join(f"{key}={value!r}" for key, value in options.items())
    harness.feature("pdb simulation", altloc, columns, model)
    harness.attach("input.pdb", text)
    harness.code(f"text = {text!r}", f"atoms = PDBFile.read(io.StringIO(text)).get_structure({call})", imports=["import io", "from biotite.structure.io.pdb import PDBFile"])
    try:
        atoms = PDBFile.read(io.StringIO(text)).get_structure(**options)
    except ValueError as error:
        harness.check(False, "PDBFile cannot read a file without the element column with altloc=\"all\"", check="pdb simulation: altloc without elements", expected="the atoms of the file", got=f"ValueError: {error}", why=WHY, priority=harness.MID)
        return
    first = atoms if model else atoms[0]
    found = [(int(first.res_id[k]), str(first.res_name[k]), str(first.atom_name[k]), str(first.element[k])) for k in range(first.array_length())]
    size = sum(len(RESIDUES[name]) for name in names)
    harness.check(found == [row[:4] for row in want[:size]], "PDBFile gives other residues, names or elements than the file", check="pdb simulation: atoms", expected=[row[:4] for row in want[:size]], got=found, priority=harness.HIGH)
    places = atoms.coord.reshape(-1, 3).round(3).tolist()
    good = len(places) == len(want) and all(abs(x - y) < 2e-3 for place, row in zip(places, want) for x, y in zip(place, row[4]))
    harness.check(good, "PDBFile gives other coordinates than the file", check="pdb simulation: coordinates", expected=[row[4] for row in want], got=places, priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(3, per=16))
