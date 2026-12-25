#!/usr/bin/env python3
"""Fuzz Biotite's PDB reader and writer, with Biopython's PDBParser as the reference.

Each input is a small structure with one or more models, written with every optional annotation, or a
file with alternate locations that this harness writes itself. Checks:

1. Writing and reading gives the same atoms, annotations, models, box and bonds.
2. Biopython reads the same atoms from the file that Biotite writes.
3. Hybrid-36 numbers, wrapped numbers and alternate locations are read as the format defines them.
"""

import io

import btgen
import numpy as np
from Bio.PDB import PDBParser

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc
    import biotite.structure.io.pdb as pdb

    btgen.use_ccd()

IMPORTS = [*btgen.IMPORTS, "import biotite.structure.io.pdb as pdb", "import io"]
WHY = "PDB files are the most common way to pass a structure between programs, so every changed atom reaches the next step unnoticed."


def text_of(file):
    buffer = io.StringIO()
    file.write(buffer)
    return buffer.getvalue()


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    [round_trip, round_trip, models, numbers, altlocs][p.int(0, 4)](p)


def annotate(p, atoms, src):
    n = atoms.array_length()
    extra = []
    for name, draw in (("b_factor", lambda: p.pick([0.0, 1.0, 99.99, -5.25, 123.45, float(p.int(0, 999))])), ("occupancy", lambda: p.pick([1.0, 0.5, 0.33, 0.0])),
                       ("charge", lambda: p.pick([0, 1, -1, 2, -2, 9]))):
        if p.bool():
            values = np.array([draw() for _ in range(n)])
            atoms.set_annotation(name, values)
            src.append(f"atoms.set_annotation({name!r}, {btgen.lit(values)})")
            extra.append(name)
    return extra


def unique(atoms):
    keys = list(zip(atoms.chain_id.tolist(), atoms.res_id.tolist(), atoms.ins_code.tolist(), atoms.atom_name.tolist()))
    return len(set(keys)) == len(keys)


def biopython(text, atoms, extra, start=1):
    """Compare with the atoms that Biopython keeps, matched by their serial number."""
    try:
        s = PDBParser(QUIET=True, PERMISSIVE=True).get_structure("x", io.StringIO(text))
        found = list(s[0].get_atoms())
    except Exception:  # noqa: BLE001 - Biopython refuses some odd residues
        return
    for a in found:
        i = a.get_serial_number() - start
        het, number, ins = a.get_parent().get_id()
        got = (a.get_parent().get_parent().id.strip(), number, ins.strip(), a.get_parent().get_resname().strip(), a.get_name().strip(), a.element.upper())
        want = tuple(atoms.get_annotation(k)[i].item() for k in ("chain_id", "res_id", "ins_code", "res_name", "atom_name", "element"))
        harness.check(got == want, "Biopython reads another atom from the PDB file that Biotite writes", check="Biopython: atom", expected=want, got=got, why=WHY)
        harness.check(np.allclose(a.coord, atoms.coord[i], atol=6e-4), "Biopython reads other coordinates from the PDB file that Biotite writes", check="Biopython: coordinates", expected=atoms.coord[i].tolist(),
                      got=a.coord.tolist(), why=WHY)
        if "b_factor" in extra:
            harness.check(abs(a.get_bfactor() - atoms.b_factor[i]) < 0.006, "Biopython reads another B factor from the PDB file that Biotite writes", check="Biopython: B factor", expected=float(atoms.b_factor[i]),
                          got=a.get_bfactor(), why=WHY)
        if "occupancy" in extra:
            harness.check(abs(a.get_occupancy() - atoms.occupancy[i]) < 0.006, "Biopython reads another occupancy from the PDB file that Biotite writes", check="Biopython: occupancy",
                          expected=float(atoms.occupancy[i]), got=a.get_occupancy(), why=WHY)


def box_of(p):
    lengths = [p.pick([10.0, 25.5, 100.123, 999.0]) for _ in range(3)]
    angles = [p.pick([90.0, 90.0, 120.0, 75.5]) for _ in range(3)]
    return lengths, angles


def round_trip(p):
    hybrid = harness.setting("hybrid36", p.bool(), False)
    atoms, src = btgen.atoms(p, 1, 12, with_bonds=p.bool(), sorted_chains=p.bool(), limit=p.pick([100.0, 990.0]))
    extra = annotate(p, atoms, src)
    if p.bool():
        lengths, angles = box_of(p)
        box = struc.vectors_from_unitcell(*lengths, *np.deg2rad(angles))
        if not np.isnan(box).any() and np.linalg.det(box) > 1:
            atoms.box = box
            src.append(f"atoms.box = struc.vectors_from_unitcell(*{lengths}, *np.deg2rad({angles}))")
    harness.code(*src, "file = pdb.PDBFile()", f"file.set_structure(atoms, hybrid36={hybrid})", "file.write('out.pdb')", imports=IMPORTS)
    with harness.rejects(struc.BadStructureError):
        file = pdb.PDBFile()
        file.set_structure(atoms, hybrid36=hybrid)
        text = text_of(file)
        harness.attach("out.pdb", text)
        lines = [x for x in text.splitlines() if x[:6] in ("ATOM  ", "HETATM")]
        harness.check(len(lines) == atoms.array_length() and all(len(x) == 80 for x in lines), "An atom line of a PDB file is not 80 characters long", check="line length", expected=80, got=[len(x) for x in lines],
                      why=WHY)
        harness.code(f"again = pdb.PDBFile.read('out.pdb').get_structure(model=1, extra_fields={extra + ['atom_id']})", "print(again)")
        again = pdb.PDBFile.read(io.StringIO(text)).get_structure(model=1, extra_fields=extra + ["atom_id"], altloc="all")
        diff = btgen.differences(atoms, again, atol=6e-4)
        harness.check(not diff, "A structure changes when it is written to a PDB file and read again", check="round trip", expected="no difference", got=diff, why=WHY)
        for name in extra:
            harness.check(np.allclose(again.get_annotation(name), atoms.get_annotation(name), atol=0.006), f"The {name} changes when it is written to a PDB file and read again", check=f"round trip: {name}",
                          expected=atoms.get_annotation(name).tolist(), got=again.get_annotation(name).tolist(), why=WHY)
        harness.check(again.atom_id.tolist() == list(range(1, atoms.array_length() + 1)), "Atoms are not numbered from 1", check="atom numbers", got=again.atom_id.tolist(), why=WHY)
        if atoms.box is not None:
            harness.check(again.box is not None and np.allclose(again.box, atoms.box, atol=0.02 + 2e-4 * np.abs(atoms.box).max()), "The box changes when it is written to a PDB file and read again", check="round trip: box",
                          expected=atoms.box.tolist(), got=None if again.box is None else again.box.tolist(), why=WHY)
        else:
            harness.check(again.box is None, "A structure without a box has one after a PDB round trip", check="round trip: no box", got=str(again.box), why=WHY)
        biopython(text, atoms, extra)
        if atoms.bonds is not None:
            harness.code("print(pdb.PDBFile.read('out.pdb').get_structure(model=1, include_bonds=True).bonds)")
            got = {tuple(map(int, b[:2])) for b in pdb.PDBFile.read(io.StringIO(text)).get_structure(model=1, include_bonds=True).bonds.as_array()}
            water = struc.filter_solvent(atoms)
            place = struc.get_residue_positions(atoms, np.arange(atoms.array_length()))
            want = {(int(i), int(j)) for i, j, _ in atoms.bonds.as_array() if place[i] != place[j] or any(atoms.hetero[k] and not water[k] for k in (i, j))}
            harness.check(want <= got, "A bond of a hetero atom or between residues is lost in a PDB round trip", check="round trip: bonds", expected=sorted(want), got=sorted(got), why=WHY)


def models(p):
    """Several models: a stack, or a list of structures with different atoms."""
    first, src = btgen.atoms(p, 1, 6)
    depth = p.int(1, 3)
    if p.bool():
        many = struc.stack([first] * depth)
        many.coord = many.coord + np.arange(depth, dtype=np.float32)[:, None, None]
        code = [*src, f"atoms = struc.stack([atoms] * {depth})", f"atoms.coord = atoms.coord + np.arange({depth}, dtype=np.float32)[:, None, None]"]
        parts, equal = [many[k] for k in range(depth)], True
    else:
        parts, code, equal = [first], [*src, "models = [atoms]"], False
        for _ in range(depth - 1):
            a, s = btgen.atoms(p, 1, 6)
            parts.append(a)
            code += [*s, "models.append(atoms)"]
        code.append("atoms = models")
        many = parts
    harness.code(*code, "file = pdb.PDBFile()", "file.set_structure(atoms)", "file.write('out.pdb')", "file = pdb.PDBFile.read('out.pdb')", "print(file.get_model_count())", imports=IMPORTS)
    file = pdb.PDBFile()
    file.set_structure(many)
    text = text_of(file)
    harness.attach("out.pdb", text)
    file = pdb.PDBFile.read(io.StringIO(text))
    harness.check(file.get_model_count() == depth, "A PDB file has another number of models than was written", check="models: count", expected=depth, got=file.get_model_count(), why=WHY)
    for k in range(depth):
        for number in (k + 1, k - depth):
            harness.code(f"print(file.get_structure(model={number}))")
            diff = btgen.differences(parts[k], file.get_structure(model=number, altloc="all"), atol=6e-4)
            harness.check(not diff, "A model of a PDB file differs from the one that was written", check="models: atoms", expected="no difference", got=diff, why=WHY)
            got = file.get_coord(model=number)
            harness.check(np.allclose(got, parts[k].coord, atol=6e-4), "get_coord gives other coordinates than the model has", check="models: get_coord", expected=parts[k].coord.tolist(), got=got.tolist(), why=WHY)
    if equal:
        got = file.get_structure()
        diff = btgen.differences(many, got, atol=6e-4)
        harness.check(not diff, "A stack changes when it is written to a PDB file and read again", check="models: stack", expected="no difference", got=diff, why=WHY)


def h36(value, width):
    """The hybrid-36 text of a number, from its definition: decimal, then A000.., then a000.."""
    if value < 10**width:
        return str(value)
    value -= 10**width
    block = 26 * 36 ** (width - 1)
    digits, first = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    lower = value >= block
    if lower:
        value -= block
    out = ""
    for _ in range(width - 1):
        value, r = divmod(value, 36)
        out = digits[r] + out
    out = first[value] + out
    return out.lower() if lower else out


def numbers(p):
    """Residue and atom numbers beyond four and five digits."""
    hybrid = harness.setting("hybrid36", p.bool(), True)
    pick = lambda width: p.pick([1, 10**width - 1, 10**width, 10**width + p.int(0, 5000), 10**width + 26 * 36 ** (width - 1) + p.int(-2, 2000), p.int(0, 2 * 10**width)])  # noqa: E731
    atoms, src = btgen.atoms(p, 1, 4)
    n = atoms.array_length()
    res = np.array([pick(4) for _ in range(n)])
    ids = np.array([pick(5) for _ in range(n)])
    atoms.res_id = res
    atoms.set_annotation("atom_id", ids)
    harness.code(*src, f"atoms.res_id = {btgen.lit(res)}", f"atoms.set_annotation('atom_id', {btgen.lit(ids)})", "file = pdb.PDBFile()", f"file.set_structure(atoms, hybrid36={hybrid})", "file.write('out.pdb')",
                 "again = pdb.PDBFile.read('out.pdb').get_structure(model=1, extra_fields=['atom_id'])", "print(again.res_id, again.atom_id)", imports=IMPORTS)
    file = pdb.PDBFile()
    file.set_structure(atoms, hybrid36=hybrid)
    text = text_of(file)
    harness.attach("out.pdb", text)
    lines = [x for x in text.splitlines() if x[:6] in ("ATOM  ", "HETATM")]
    if hybrid:
        want = [(h36(int(a), 5), h36(int(r), 4)) for a, r in zip(ids, res)]
        got = [(x[6:11].strip(), x[22:26].strip()) for x in lines]
        harness.check(got == want, "A hybrid-36 number is not what the format defines", check="hybrid-36: text", expected=want, got=got, why=WHY)
    again = pdb.PDBFile.read(io.StringIO(text)).get_structure(model=1, extra_fields=["atom_id"], altloc="all")
    if hybrid:
        harness.check(again.res_id.tolist() == res.tolist(), "A residue number changes in a hybrid-36 round trip", check="hybrid-36: residue numbers", expected=res.tolist(), got=again.res_id.tolist(), why=WHY)
        harness.check(again.atom_id.tolist() == ids.tolist(), "An atom number changes in a hybrid-36 round trip", check="hybrid-36: atom numbers", expected=ids.tolist(), got=again.atom_id.tolist(), why=WHY)
    diff = btgen.differences(atoms, again, atol=6e-4, skip=["res_id"])
    harness.check(not diff, "Large numbers change other columns of a PDB file", check="numbers: other columns", expected="no difference", got=diff, why=WHY)


def altlocs(p):
    """A file with alternate locations: the options must keep the atoms that their names say."""
    lines, kept = [], []  # kept: (residue, altloc, occupancy, serial)
    serial = 0
    for r in range(p.int(1, 3)):
        ins = p.pick(["", "", "A"])
        for a in range(p.int(1, 3)):
            for loc in p.pick([[""], ["A", "B"], ["B", "A"], ["1", "2"], ["A", "B", "C"]]):
                serial += 1
                occ = p.pick([1.0, 0.5, 0.25, 0.75, 0.6])
                lines.append(f"ATOM  {serial:5d}  {['N', 'CA', 'C'][a]:<3s}{loc:1s}SER A{r + 1:4d}{ins:1s}   {float(serial):8.3f}{0.0:8.3f}{0.0:8.3f}{occ:6.2f}{10.0:6.2f}          {'NCC'[a]:>2s}  ")
                kept.append((r, loc, occ, serial))
    text = "\n".join([*lines, "END"]) + "\n"
    harness.attach("alt.pdb", text)
    harness.code("file = pdb.PDBFile.read('alt.pdb')", "for option in ['first', 'occupancy', 'all']:", "    print(file.get_structure(model=1, altloc=option, extra_fields=['atom_id']).atom_id)", imports=IMPORTS)
    file = pdb.PDBFile.read(io.StringIO(text))
    want = {"first": [], "occupancy": [], "all": [k[3] for k in kept]}
    for r in sorted({k[0] for k in kept}):
        rows = [k for k in kept if k[0] == r]
        ids = [k[1] for k in rows if k[1]]
        total = {x: sum(k[2] for k in rows if k[1] == x) for x in sorted(set(ids))}
        # with equal sums the reading order is not defined
        if len(total) > 1 and sorted(total.values())[-1] - sorted(total.values())[-2] < 1e-6:
            return
        first, best = (ids[0], max(total, key=total.get)) if ids else ("", "")
        want["first"] += [k[3] for k in rows if k[1] in ("", first)]
        want["occupancy"] += [k[3] for k in rows if k[1] in ("", best)]
    for option, ids in want.items():
        got = file.get_structure(model=1, altloc=option, extra_fields=["atom_id"])
        harness.check(got.atom_id.tolist() == ids, f"altloc={option!r} keeps the wrong atoms", check=f"altloc: {option}", expected=ids, got=got.atom_id.tolist(), why=WHY)
        harness.check(np.allclose(got.coord[:, 0], ids), f"altloc={option!r} gives an atom the position of another one", check=f"altloc: {option} coordinates", expected=ids, got=got.coord[:, 0].tolist(), why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(5))
