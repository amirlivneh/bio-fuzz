#!/usr/bin/env python3
"""Fuzz Biotite's MOL, SDF, GRO and PDBQT files and its RDKit interface, with RDKit as the reference.

Each input is a small molecule with free-form bonds and charges, or real residues. Checks:

1. Writing and reading a molecule keeps its atoms, charges and bonds, in both versions of the format.
2. RDKit reads the same molecule from the text, and the conversion to and from RDKit keeps it.
3. SDF records, headers and metadata, GRO frames and PDBQT atoms are read back as they were written.
"""

import datetime
import io

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.interface.rdkit as birdkit
    import biotite.structure as struc
    import biotite.structure.io.gro as gro
    import biotite.structure.io.mol as mol
    import biotite.structure.io.pdbqt as pdbqt

    btgen.use_ccd()

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
T = struc.BondType
IMPORTS = [*btgen.IMPORTS, "import biotite.structure.io.mol as mol", "import biotite.structure.io.gro as gro", "import biotite.structure.io.pdbqt as pdbqt", "import biotite.interface.rdkit as birdkit"]
WHY = "Docking and chemistry programs take molecules from these files; a changed bond or charge makes it another molecule."
KNOWN = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "ANY", "AROMATIC_SINGLE", "AROMATIC_DOUBLE")


def text_of(file):
    buffer = io.StringIO()
    file.write(buffer)
    return buffer.getvalue()


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    [ctab, ctab, rdkit, metadata, gro_file, pdbqt_file][p.int(0, 5)](p)


def molecule(p, types=KNOWN, limit=900.0):
    atoms, src = btgen.atoms(p, 1, 10, with_bonds=True, limit=limit, bond_types=types)
    n = atoms.array_length()
    charge = np.array([p.pick([0, 0, 1, -1, 2, -3, 4, -5]) for _ in range(n)])
    atoms.set_annotation("charge", charge)
    src.append(f"atoms.set_annotation('charge', {btgen.lit(charge)})")
    return atoms, src


def compare(a, b, what, atol):
    n = a.array_length()
    harness.check(b.array_length() == n and b.element.tolist() == a.element.tolist(), f"The elements change in {what}", check=f"{what}: elements", expected=a.element.tolist(), got=b.element.tolist(), why=WHY)
    harness.check(np.allclose(a.coord, b.coord, atol=atol), f"The coordinates change in {what}", check=f"{what}: coordinates", expected=a.coord.tolist(), got=b.coord.tolist(), why=WHY)
    harness.check(b.charge.tolist() == a.charge.tolist(), f"The charges change in {what}", check=f"{what}: charges", expected=a.charge.tolist(), got=b.charge.tolist(), why=WHY)


def ctab(p):
    types = KNOWN if p.bool() else tuple(btgen.BOND_NAMES)
    atoms, src = molecule(p, types)
    version = harness.setting("version", p.pick([None, "V2000", "V3000"]), None)
    default = harness.setting("default_bond_type", p.pick(["ANY", "SINGLE"]), "ANY")
    harness.code(*src, "file = mol.MOLFile()", f"file.set_structure(atoms, default_bond_type=struc.BondType.{default}, version={version!r})", "file.write('out.mol')",
                 "again = mol.MOLFile.read('out.mol').get_structure()", "print(again.charge, again.bonds)", imports=IMPORTS)
    file = mol.MOLFile()
    file.set_structure(atoms, default_bond_type=T[default], version=version)
    text = text_of(file)
    harness.attach("out.mol", text)
    again = mol.MOLFile.read(io.StringIO(text)).get_structure()
    what = f"a MOL file ({version or 'V2000'})"
    compare(atoms, again, what, 6e-5 + 1e-7 * float(np.abs(atoms.coord).max()))
    want = {(int(i), int(j), int(t) if T(t).name in KNOWN else int(T[default])) for i, j, t in atoms.bonds.as_array()}
    got = {tuple(map(int, b)) for b in again.bonds.as_array()}
    harness.check(got == want, f"The bonds change in {what}", check=f"{what}: bonds", expected=sorted(want), got=sorted(got), why=WHY)
    theirs = Chem.MolFromMolBlock(text, sanitize=False, removeHs=False, strictParsing=False)
    if theirs is not None:
        got = ([a.GetSymbol().upper() for a in theirs.GetAtoms()], [a.GetFormalCharge() for a in theirs.GetAtoms()], sorted(tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in theirs.GetBonds()))
        want = (atoms.element.tolist(), atoms.charge.tolist(), sorted((i, j) for i, j, _ in want))
        for name, x, y in zip(("elements", "charges", "bonds"), want, got):
            harness.check(x == y, f"RDKit reads other {name} from the MOL file that Biotite writes", check=f"RDKit: {name}", expected=x, got=y, why=WHY)
        block = Chem.MolToMolBlock(theirs, kekulize=False, forceV3000=version == "V3000")
        harness.attach("rdkit.mol", block)
        with harness.rejects(NotImplementedError):
            again = mol.MOLFile.read(io.StringIO(block)).get_structure()
            compare(atoms, again, "a MOL file from RDKit", 2e-4)


def rdkit(p):
    """from_mol(to_mol(atoms)) and the molecule that RDKit sees."""
    if p.bool():
        atoms, src = btgen.residues(p, ["ALA", "PHE", "TRP", "HIS", "A", "DC", "ATP", "NAG", "HOH", "CYS"], 1, 2)
        atoms.set_annotation("charge", atoms.charge if "charge" in atoms.get_annotation_categories() else np.zeros(atoms.array_length(), dtype=int))
    else:
        atoms, src = molecule(p, ("SINGLE", "DOUBLE", "TRIPLE", "ANY", "QUADRUPLE"), 90.0)
    kek = harness.setting("kekulize", p.bool(), False)
    harness.code(*src, f"m = birdkit.to_mol(atoms, kekulize={kek}, explicit_hydrogen=True)", "print(birdkit.from_mol(m, add_hydrogen=False)[0])", imports=IMPORTS)
    m = birdkit.to_mol(atoms, kekulize=kek, explicit_hydrogen=True)
    again = birdkit.from_mol(m, add_hydrogen=False)[0]
    compare(atoms, again, "a conversion to RDKit and back", 1e-4)
    diff = btgen.differences(atoms, again, atol=1e-4)
    harness.check(not diff, "The annotations change in a conversion to RDKit and back", check="RDKit conversion: annotations", expected="no difference", got=diff, why=WHY)
    pairs = lambda a: {tuple(map(int, b[:2])) for b in a.bonds.as_array()}  # noqa: E731
    harness.check(pairs(atoms) == pairs(again), "The bonds change in a conversion to RDKit and back", check="RDKit conversion: bonds", expected=sorted(pairs(atoms)), got=sorted(pairs(again)), why=WHY)
    plain = lambda a: {tuple(map(int, b)) for b in a.bonds.as_array()}  # noqa: E731
    aromatic = any(T(t).name.startswith("AROMATIC") for *_, t in atoms.bonds.as_array())
    if not aromatic:
        harness.check(plain(atoms) == plain(again), "The bond types change in a conversion to RDKit and back", check="RDKit conversion: bond types", expected=sorted(plain(atoms)), got=sorted(plain(again)), why=WHY)


def metadata(p):
    """An SD file with several records."""
    words = ["x", "1.5", "two words", "> <a>", "line\nbreak", "-", "$$", "é", "0"]
    names = ["name", "a", "IC50", "x_1", "a.b"]
    records, src = {}, []
    for i in range(p.int(1, 3)):
        atoms, s = molecule(p)
        meta = {}
        for _ in range(p.int(0, 3)):
            kind = p.int(0, 3)
            key = p.pick(names) if kind < 3 else mol.Metadata.Key(number=p.int(0, 99), name=p.pick([None, "a"]), registry_internal=p.pick([None, 7]), registry_external=p.pick([None, "X-1", ""]))
            meta[key] = p.pick(words)
        when = p.pick([None, datetime.datetime(2024, 2, 29, 23, 59), datetime.datetime(1999, 1, 2, 3, 4)])
        head = {"mol_name": p.pick([f"mol{i}", f"m {i}"]), "initials": p.pick(["", "AB"]), "program": p.pick(["", "Biotite", "x"]), "time": when, "dimensions": p.pick(["3D", "2D", ""]),
                "energy": p.pick(["", "1.5"]), "registry_number": p.pick(["", "42"]), "comments": p.pick(["", "a comment"])}
        record = mol.SDRecord(header=mol.Header(**head), metadata=meta)
        record.set_structure(atoms)
        records[head["mol_name"]] = (record, atoms, meta, head)
        text = ", ".join(f"{k!r}: {v!r}" if isinstance(k, str) else f"mol.Metadata.Key({k.number}, {k.name!r}, {k.registry_internal}, {k.registry_external!r}): {v!r}" for k, v in meta.items())
        src += [*s, f"record = mol.SDRecord(header=mol.Header(**{head!r}), metadata={{{text}}})", "record.set_structure(atoms)", f"file[{head['mol_name']!r}] = record"]
    harness.code("import datetime", "file = mol.SDFile()", *src, "file.write('out.sdf')", "print({k: (r.header, dict(r.metadata)) for k, r in mol.SDFile.read('out.sdf').items()})", imports=IMPORTS)
    file = mol.SDFile({k: r[0] for k, r in records.items()})
    text = text_of(file)
    harness.attach("out.sdf", text)
    again = mol.SDFile.read(io.StringIO(text))
    harness.check(list(again) == list(records), "The names of the records change in an SD file", check="SDF: names", expected=list(records), got=list(again), why=WHY)
    for name, (record, atoms, meta, head) in records.items():
        got = again[name]
        compare(atoms, got.get_structure(), "an SD file", 6e-5 + 1e-7 * float(np.abs(atoms.coord).max()))
        have = {str(k): v for k, v in got.metadata.items()}
        want = {str(k): v for k, v in record.metadata.items()}
        harness.check(have == want, "The metadata of a record changes in an SD file", check="SDF: metadata", expected=want, got=have, why=WHY)
        harness.check(got.header == record.header, "The header of a record changes in an SD file", check="SDF: header", expected=record.header, got=got.header, why=WHY)


def gro_file(p):
    atoms, src = btgen.atoms(p, 1, 8, limit=900.0, decimals=2)
    n = atoms.array_length()
    depth = p.int(1, 3)
    if p.bool():
        atoms.res_id = np.array([p.pick([0, 1, 99999, 100000, 12345, -5]) for _ in range(n)])
        src.append(f"atoms.res_id = {btgen.lit(atoms.res_id)}")
    box = p.pick([None, np.diag([30.0, 40.0, 50.0]), np.array([[50.0, 0, 0], [10.0, 40, 0], [5.0, 6, 30]])])
    atoms.box = box
    src.append(f"atoms.box = {None if box is None else btgen.lit(box)}")
    stack = struc.stack([atoms] * depth)
    stack.coord = stack.coord + np.arange(depth, dtype=np.float32)[:, None, None]
    harness.code(*src, f"stack = struc.stack([atoms] * {depth})", f"stack.coord = stack.coord + np.arange({depth}, dtype=np.float32)[:, None, None]", "file = gro.GROFile()", "file.set_structure(stack)",
                 "file.write('out.gro')", "print(gro.GROFile.read('out.gro').get_structure())", imports=IMPORTS)
    file = gro.GROFile()
    file.set_structure(stack)
    text = text_of(file)
    harness.attach("out.gro", text)
    file = gro.GROFile.read(io.StringIO(text))
    harness.check(file.get_model_count() == depth, "The number of frames changes in a GRO file", check="GRO: frames", expected=depth, got=file.get_model_count(), why=WHY)
    for model in (None, 1, -1, depth):
        got = file.get_structure(model=model)
        want = stack if model is None else stack[model - 1 if model > 0 else model]
        harness.check(got.coord.shape == want.coord.shape and np.allclose(got.coord, want.coord, atol=5.1e-3), "The coordinates change in a GRO file", check="GRO: coordinates", expected=want.coord.tolist(),
                      got=got.coord.tolist(), why=WHY)
        for name in ("res_name", "atom_name"):
            harness.check(got.get_annotation(name).tolist() == atoms.get_annotation(name).tolist(), f"The {name} changes in a GRO file", check=f"GRO: {name}", expected=atoms.get_annotation(name).tolist(),
                          got=got.get_annotation(name).tolist(), why=WHY)
        number = [r if r <= 0 else (r - 1) % 99999 + 1 for r in atoms.res_id.tolist()]
        harness.check(got.res_id.tolist() == number, "The residue numbers change in a GRO file", check="GRO: residue numbers", expected=number, got=got.res_id.tolist(), why=WHY)
        if box is not None:
            b = got.box if model is not None else got.box[0]
            harness.check(np.allclose(b, box, atol=1e-3), "The box changes in a GRO file", check="GRO: box", expected=box.tolist(), got=b.tolist(), why=WHY)


def pdbqt_file(p):
    atoms, src = btgen.residues(p, ["ALA", "PHE", "TRP", "SER", "LYS", "ATP", "NAG", "CYS", "HIS", "A"], 1, 1)
    bonds = harness.setting("rotatable_bonds", p.pick([None, "rigid", "all"]), None)
    n = atoms.array_length()
    heavy = np.flatnonzero(~np.isin(atoms.element, ["H", "D"])).tolist()
    root = harness.setting("root", p.pick(heavy) if p.bool() else None, None)
    harness.code(*src, "file = pdbqt.PDBQTFile()", f"mask = file.set_structure(atoms, rotatable_bonds={bonds!r}, root={root})", "file.write('out.pdbqt')", "print(pdbqt.PDBQTFile.read('out.pdbqt').get_structure(model=1))",
                 imports=IMPORTS)
    file = pdbqt.PDBQTFile()
    mask = file.set_structure(atoms, rotatable_bonds=bonds, root=root)
    text = text_of(file)
    harness.attach("out.pdbqt", text)
    lines = text.splitlines()
    want = atoms[mask]
    got = pdbqt.PDBQTFile.read(io.StringIO(text)).get_structure(model=1)
    harness.check(got.array_length() == want.array_length(), "A PDBQT file has another number of atoms than was written", check="PDBQT: number of atoms", expected=want.array_length(), got=got.array_length(), why=WHY)
    if got.array_length() == want.array_length():
        diff = btgen.differences(want, got, atol=6e-4, skip=["element"])
        harness.check(not diff, "A structure changes when it is written to a PDBQT file and read again", check="PDBQT: round trip", expected="no difference", got=diff, why=WHY)
    count = lambda word: sum(x.split()[0] == word for x in lines if x.strip())  # noqa: E731
    harness.check(count("BRANCH") == count("ENDBRANCH") and count("ROOT") == count("ENDROOT"), "The branches of a PDBQT file are not closed", check="PDBQT: branches", got=text[:500], why=WHY)
    torsions = [int(x.split()[1]) for x in lines if x.startswith("TORSDOF")]
    harness.check(torsions == [count("BRANCH")], "TORSDOF is not the number of branches of a PDBQT file", check="PDBQT: TORSDOF", expected=[count("BRANCH")], got=torsions, why=WHY)
    harness.check(all(len(x) <= 80 for x in lines) and n >= want.array_length(), "A line of a PDBQT file is too long", check="PDBQT: line length", got=max(map(len, lines)), why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(6))
