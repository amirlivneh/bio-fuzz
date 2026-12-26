#!/usr/bin/env python3
"""Fuzz conversions of structures and alignments with the options that name what to convert.

Checks:

1. Every model of a stack can be read from the RDKit molecule by its conformer number.
2. Extra annotations become atom properties in RDKit and come back unchanged.
3. ``get_residue_starts`` and ``get_chain_starts`` with extra categories start a new part at every change of these.
4. SD files with several records return each record by its name.
5. FASTA alignments with other gap letters put every letter in its column.
6. ``find_stacking_interactions`` follows its three limits for two rings in any position.
"""

import io

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.interface.rdkit as birdkit
    import biotite.sequence.io.fasta as fasta
    import biotite.structure as struc
    import biotite.structure.io.mol as mol

btgen.use_ccd()
IMPORTS = [*btgen.IMPORTS, "import biotite.structure.info as info", "import io", "import biotite.interface.rdkit as birdkit", "import biotite.structure.io.mol as mol", "import biotite.sequence.io.fasta as fasta"]
WHY = "The option names the part to convert, so the result must be exactly that part."
POOL = ("ALA", "PHE", "SER", "LYS", "NAG", "A")


def models(p):
    size, count = p.int(2, 8), p.int(2, 4)
    src = [f"atoms = struc.AtomArray({size})", "atoms.element[:] = 'C'", f"atoms.coord[:, 0] = 1.5 * np.arange({size})", f"atoms.bonds = struc.BondList({size}, np.array([(i, i + 1, struc.BondType.SINGLE) for i in range({size - 1})]))"]
    atoms = struc.AtomArray(size)
    atoms.element[:] = "C"
    atoms.coord[:, 0] = 1.5 * np.arange(size)
    atoms.bonds = struc.BondList(size, np.array([(i, i + 1, struc.BondType.SINGLE) for i in range(size - 1)]))
    chosen = p.int(0, count - 1)
    stack = struc.stack([atoms] * count)
    stack.coord += 5 * np.arange(count, dtype=np.float32)[:, None, None]
    harness.code(*src, f"stack = struc.stack([atoms] * {count})", f"stack.coord += 5 * np.arange({count}, dtype=np.float32)[:, None, None]  # every model lies elsewhere", "molecule = birdkit.to_mol(stack, explicit_hydrogen=True)", "found = [conformer.GetId() for conformer in molecule.GetConformers()]", "print(found)", imports=IMPORTS)
    molecule = birdkit.to_mol(stack, explicit_hydrogen=True)
    found = [c.GetId() for c in molecule.GetConformers()]
    harness.check(found == list(range(count)), "to_mol gives every model the same conformer number", check="conformer numbers", expected=list(range(count)), got=found, why="The documentation promises numbers from 0. RDKit and from_mol(conformer_id=...) then reach only the first model.", priority=harness.MID)
    got = birdkit.from_mol(molecule, conformer_id=chosen, add_hydrogen=False).coord
    harness.check(np.allclose(got, stack.coord[chosen], atol=1e-3), "from_mol returns another conformer than the chosen one", check="chosen conformer", expected=stack.coord[chosen].tolist(), got=got.tolist(), why=WHY)


def properties(p):
    atoms, src = btgen.residues(p, POOL, 1, 2)
    n = len(atoms)
    rng = np.random.default_rng(p.int(0, 65535))
    kind = p.pick(["int", "float", "bool", "str"])
    values = {"int": rng.integers(-50, 50, n), "float": np.round(rng.normal(size=n), 3), "bool": rng.random(n) < 0.5, "str": np.array([f"t{i}" for i in rng.integers(0, 9, n)])}[kind]
    harness.code(*src, f"atoms.set_annotation('extra', np.array({values.tolist()}))", "molecule = birdkit.to_mol(atoms, explicit_hydrogen=True, include_extra_annotations=['extra'])", "found = birdkit.from_mol(molecule, add_hydrogen=False).extra.tolist()", "print(found)", imports=IMPORTS)
    atoms.set_annotation("extra", values)
    molecule = birdkit.to_mol(atoms, explicit_hydrogen=True, include_extra_annotations=["extra"])
    found = birdkit.from_mol(molecule, add_hydrogen=False).extra.tolist()
    harness.check(found == values.tolist(), "An extra annotation changes in a conversion to RDKit and back", check="extra annotation", expected=values.tolist(), got=found, why=WHY)


def parts(p):
    atoms, src = btgen.residues(p, POOL, 2, 5)
    n = len(atoms)
    rng = np.random.default_rng(p.int(0, 65535))
    segment = np.cumsum(rng.random(n) < 0.08) % 3
    name, keys = p.pick([("get_residue_starts", ("chain_id", "res_id", "ins_code", "res_name")), ("get_chain_starts", ("chain_id",))])
    stop = p.bool()
    function = getattr(struc, name)
    atoms.set_annotation("segment", segment)
    harness.code(*src, f"atoms.set_annotation('segment', np.array({segment.tolist()}))", f"found = struc.{name}(atoms, add_exclusive_stop={stop}, extra_categories=('segment',)).tolist()", "print(found)", imports=IMPORTS)
    usual = function(atoms).tolist()
    want = sorted({*usual, *(i for i in range(1, n) if segment[i] != segment[i - 1])}) + [n] * stop
    found = function(atoms, add_exclusive_stop=stop, extra_categories=("segment",)).tolist()
    harness.check(found == want, f"{name} misses a change of the extra category", check=f"{name}: extra categories", expected=want, got=found, why=WHY)


def records(p):
    names = ["first", "second", "third"][: p.int(2, 3)]
    made = [btgen.residues(p, POOL, 1, 1) for _ in names]
    file = mol.SDFile()
    lines = []
    for name, (atoms, src) in zip(names, made):
        lines += [*src, f"mol.set_structure(file, atoms, record_name={name!r})"]
        mol.set_structure(file, atoms, record_name=name)
    buffer = io.StringIO()
    file.write(buffer)
    pick = p.pick(names)
    harness.code("file = mol.SDFile()", *lines, "buffer = io.StringIO()", "file.write(buffer)", f"found = mol.get_structure(mol.SDFile.read(io.StringIO(buffer.getvalue())), record_name={pick!r}).element.tolist()", "print(found)", imports=IMPORTS)
    back = mol.SDFile.read(io.StringIO(buffer.getvalue()))
    found = mol.get_structure(back, record_name=pick)
    want = made[names.index(pick)][0]
    harness.check(found.element.tolist() == want.element.tolist(), "An SD file returns another record than the chosen one", check="SD file: record", expected=want.element.tolist(), got=found.element.tolist(), why=WHY)


def letters(p):
    rng = np.random.default_rng(p.int(0, 65535))
    width, rows = p.int(5, 30), []
    for _ in range(p.int(2, 4)):
        rows.append("".join(rng.choice(list("ACGT-._"), width, p=[0.2, 0.2, 0.2, 0.2, 0.08, 0.06, 0.06])))
    if any(not set(r) & set("ACGT") for r in rows):
        return
    text = "".join(f">s{i}\n{r}\n" for i, r in enumerate(rows))
    harness.code(f"file = fasta.FastaFile.read(io.StringIO({text!r}))", "found = fasta.get_alignment(file, additional_gap_chars=('_', '.')).trace.tolist()", "print(found)", imports=IMPORTS)
    found = fasta.get_alignment(fasta.FastaFile.read(io.StringIO(text)), additional_gap_chars=("_", ".")).trace.tolist()
    want = [[sum(c in "ACGT" for c in r[:i]) if r[i] in "ACGT" else -1 for r in rows] for i in range(width)]
    harness.check(found == want, "Other gap letters put letters of the alignment in another place", check="FASTA alignment: gap letters", expected=want, got=found, why=WHY)


RING = np.array([[np.cos(k * np.pi / 3), np.sin(k * np.pi / 3), 0] for k in range(6)]) * 1.39


def rings(p):
    rng = np.random.default_rng(p.int(0, 65535))
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    tilt, slide = np.radians(p.pick([0, 15, 35, 50, 75, 90])), np.radians(p.pick([0, 15, 40, 60, 90]))
    distance = p.pick([3.8, 5.0, 6.0, 8.0])
    c, s = np.cos(tilt), np.sin(tilt)
    second = RING @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) + distance * np.array([0, np.sin(slide), np.cos(slide)])
    coord = np.round(np.concatenate([RING, second]) @ turn.T, 4)
    options = {"centroid_cutoff": p.pick([4.5, 5.5, 7.0]), "plane_angle_tol": p.pick([0.35, 0.55]), "shift_angle_tol": p.pick([0.35, 0.55])}
    harness.code("bonds = [(r + k, r + (k + 1) % 6, struc.BondType.AROMATIC_SINGLE) for r in (0, 6) for k in range(6)]", "atoms = struc.AtomArray(12)", f"atoms.coord = np.array({coord.tolist()}, dtype=np.float32)", "atoms.element[:] = 'C'", "atoms.res_id = np.repeat([1, 2], 6)", "atoms.bonds = struc.BondList(12, np.array(bonds))", f"found = [kind.name for _, _, kind in struc.find_stacking_interactions(atoms, **{options!r})]", "print(found)", imports=IMPORTS)
    atoms = struc.AtomArray(12)
    atoms.coord = coord.astype(np.float32)
    atoms.element[:] = "C"
    atoms.res_id = np.repeat([1, 2], 6)
    atoms.bonds = struc.BondList(12, np.array([(r + k, r + (k + 1) % 6, struc.BondType.AROMATIC_SINGLE) for r in (0, 6) for k in range(6)]))
    found = [kind.name for _, _, kind in struc.find_stacking_interactions(atoms, **options)]
    line = np.array([0, np.sin(slide), np.cos(slide)])
    first, other = (np.arccos(np.clip(abs(v @ line), 0, 1)) for v in (np.array([0, 0, 1.0]), np.array([0, -s, c])))
    plane, shift = options["plane_angle_tol"], options["shift_angle_tol"]
    flat, upright = tilt < plane, np.pi / 2 - tilt < plane
    level = [abs(np.pi / 2 - x) < shift for x in (first, other)]
    above = [x < shift for x in (first, other)]
    want = []
    if distance < options["centroid_cutoff"]:
        if flat and any(above):
            want = ["PARALLEL"]
        elif not flat and upright and ((above[0] and level[1]) or (above[1] and level[0])):
            want = ["PERPENDICULAR"]
    harness.feature("rings", str(want))
    harness.check(found == want, "Two rings count as stacked against the limits that the caller gave", check="stacking: limits", expected=want, got=found, why=WHY)


MODES = [models, properties, parts, records, letters, rings]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    p.pick(MODES)(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
