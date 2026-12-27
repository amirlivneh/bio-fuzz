#!/usr/bin/env python3
"""Fuzz Biotite's structure files at their size limits: PDB numbers have five columns, MOL counts have three.

Each input writes a structure with a size near a limit and reads it again. The atoms, coordinates and bonds must be the same.
A PDB file with plain numbers must use the same numbers for its atoms and its bonds.

1. ``pdb``: about 99,999 atoms, with bonds, with plain numbers (Biotite warns that they start again) and with ``hybrid36``.
2. ``mol``: about 999 atoms or bonds, where the format changes from V2000 to V3000.
3. ``cif``: the PDBx formats with the same large structures.
4. ``residues``: residue numbers around 9,999 with ``hybrid36``, and GRO files.
"""

import io
import warnings

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc
    import biotite.structure.io.gro as gro
    import biotite.structure.io.mol as mol
    import biotite.structure.io.pdb as pdb
    import biotite.structure.io.pdbx as pdbx

btgen.use_ccd()
warnings.filterwarnings("ignore")
IMPORTS = ["import io", "import numpy as np", "import biotite.structure as struc", "import biotite.structure.io.gro as gro", "import biotite.structure.io.mol as mol",
           "import biotite.structure.io.pdb as pdb", "import biotite.structure.io.pdbx as pdbx"]
WHY = "Assemblies and simulation systems pass these limits. The file is written without an error, and the structure read from it is another one."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(["pdb", "mol", "mol", "cif", "residues", "residues"])
    count, first = {"pdb": (99_990 + p.int(0, 30), 1), "mol": (990 + p.int(0, 20), 1), "cif": (99_990 + p.int(0, 30), p.pick([1, 9_990])), "residues": (p.int(5, 90), 9_990)}[mode]
    size = p.int(2, 6)  # atoms per residue
    lines = [
        f"n, size = {count}, {size}", "i = np.arange(n)", "atoms = struc.AtomArray(n)", "atoms.coord = np.stack([i % 90, i // 90 % 80, i // 7200], axis=1).astype('float32')",
        f"atoms.chain_id[:], atoms.res_name[:], atoms.element[:], atoms.hetero[:] = 'A', 'LIG', 'C', True", f"atoms.res_id = {first} + i // size", "atoms.atom_name = np.array([f'C{k}' for k in range(size)])[i % size]",
        "inside = i[1:][i[1:] % size != 0]  # a chain of bonds in each residue", "atoms.bonds = struc.BondList(n, np.stack([inside - 1, inside, np.ones(len(inside), int)], axis=1))",
    ]
    bonds = True
    if mode == "pdb" or (mode == "residues" and p.bool()):
        form = f"pdb {'hybrid36' if mode == 'residues' or p.bool() else 'plain numbers'}"
        lines += ["file = pdb.PDBFile()", f"file.set_structure(atoms, hybrid36={'hybrid36' in form})", "text = io.StringIO()", "file.write(text)", "text.seek(0)", "found = pdb.PDBFile.read(text).get_structure(model=1, include_bonds=True)"]
        if form == "pdb plain numbers":
            # the numbers start again, so two atoms can share one: check that the file itself is consistent
            lines[-4:], bonds = ["numbers = {line[6:11] for line in file.lines if line.startswith('HETATM')}", "bonded = {line[6:11] for line in file.lines if line.startswith('CONECT')}", "unknown = sorted(bonded - numbers)"], False
    elif mode == "mol":
        form = "mol"
        lines += ["file = mol.MOLFile()", "file.set_structure(atoms)", "text = io.StringIO()", "file.write(text)", "text.seek(0)", "found = mol.MOLFile.read(text).get_structure()"]
    elif mode == "cif":
        kind = p.pick(["CIFFile", "BinaryCIFFile"])
        form, bonds, buffer = kind, False, "io.StringIO()" if kind == "CIFFile" else "io.BytesIO()"
        lines += [f"file = pdbx.{kind}()", "pdbx.set_structure(file, atoms)", f"text = {buffer}", "file.write(text)", "text.seek(0)", f"found = pdbx.get_structure(pdbx.{kind}.read(text), model=1)"]
    else:
        form, bonds = "gro", False
        lines += ["file = gro.GROFile()", "file.set_structure(atoms)", "text = io.StringIO()", "file.write(text)", "text.seek(0)", "found = gro.GROFile.read(text).get_structure(model=1)"]
    harness.feature("large", form, count >= 100_000, count >= 1_000)
    harness.code(*lines, imports=IMPORTS)
    space = {"io": io, "np": np, "struc": struc, "gro": gro, "mol": mol, "pdb": pdb, "pdbx": pdbx}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    if form == "pdb plain numbers":
        harness.check(not space["unknown"], "a PDB file with more than 99,999 atoms has bonds of atoms that are not in the file", check="large file: pdb bond numbers", expected=[], got=space["unknown"][:5], why=WHY, priority=harness.MID)
        return
    atoms, found = space["atoms"], space["found"]
    harness.check(len(found) == count and np.allclose(atoms.coord, found.coord, atol=0.011), f"{form}: atoms change in a large file", check=f"large file: {form} atoms", expected=count, got=len(found), why=WHY)
    if mode != "mol" and form != "gro":
        harness.check((atoms.res_id == found.res_id).all(), f"{form}: residue numbers change in a large file", check=f"large file: {form} residues", expected=atoms.res_id[-3:].tolist(), got=found.res_id[-3:].tolist(), why=WHY)
    if bonds:
        want, got = ({tuple(sorted(b)) for b in x.bonds.as_array()[:, :2].tolist()} for x in (atoms, found))
        harness.code("before, after = ({tuple(sorted(b)) for b in x.bonds.as_array()[:, :2].tolist()} for x in (atoms, found))", "print('lost bonds:', sorted(before - after)[:5], 'new bonds:', sorted(after - before)[:5])")
        harness.check(want == got, f"{form}: a large file loses bonds and connects other atoms", check=f"large file: {form} bonds", expected=sorted(want - got)[:5], got=sorted(got - want)[:5], why=WHY, priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(6, per=6))
