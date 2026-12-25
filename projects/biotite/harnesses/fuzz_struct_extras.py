#!/usr/bin/env python3
"""Fuzz Biotite's assemblies, unit cells, stacks of models, structural alphabets and file loading by name.

The checks compute each answer a second way, with plain NumPy:

1. ``assembly``: the biological assembly of an mmCIF file holds one copy of the chosen chains for
   each operation of the expression, at the place that the matrices give.
2. ``unit_cell``: the unit cell of an mmCIF file holds one copy for each symmetry operation of the
   space group, and a centered copy differs from it by whole cell vectors only.
3. ``pdb_records``: the assembly and the unit cell of a PDB file follow its ``BIOMT`` and ``SMTRY``
   records; the space group, the temperature factors and the ``SEQRES`` sequences read back.
4. ``cif_fields``: optional atom columns, the box of a stack, alternative locations, entity
   sequences, secondary structure records and a single component read back from an mmCIF file.
5. ``stacks``: indexing, assignment, deletion, comparison, joining and repeating of atom arrays
   and stacks agree with the same operation on plain arrays, and wrong shapes are refused.
6. ``load_save``: ``save_structure`` and ``load_structure`` choose the format by the file name and
   give the structure back, for structure files, molecule files and trajectories.
7. ``alphabets``: 3Di, Protein Blocks and CLePAPS letters depend on the shape only, so a rotated
   copy has the same letters; the TM-score follows its formula; a rotated copy is superimposed
   exactly on the original.
"""

import atexit
import io
import itertools
import os
import shutil
import tempfile
import warnings

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc
    import biotite.structure.alphabet as strucalph
    import biotite.structure.io as strucio
    import biotite.structure.io.pdb as pdb
    import biotite.structure.io.pdbx as pdbx
    from biotite import InvalidFileError

btgen.use_ccd()
warnings.filterwarnings("ignore")
IMPORTS = btgen.IMPORTS + ["import io", "import biotite.structure.io as strucio", "import biotite.structure.io.pdb as pdb", "import biotite.structure.io.pdbx as pdbx",
                           "import biotite.structure.info as info", "import biotite.structure.alphabet as strucalph"]
WHY = ("An assembly, a unit cell or a loaded file is the start of an analysis. If a copy of a chain is at a wrong place, an atom is lost or a value "
       "belongs to another atom, every later result is about a different molecule, and nothing reports it.")
TMP = tempfile.mkdtemp(prefix="biofuzz-biotite-")  # one folder for each process: parallel workers must not share files
atexit.register(shutil.rmtree, TMP, ignore_errors=True)


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode.__name__)
    mode(p)


def small_atoms(p, lo=1, hi=8, **kw):
    """Atoms that every structure file format can hold (-1 as a residue number is a known issue)."""
    atoms, source = btgen.atoms(p, lo, hi, **kw)
    atoms.res_id[atoms.res_id == -1] = 7
    return atoms, source + ["atoms.res_id[atoms.res_id == -1] = 7"]


def movements(p, count):
    """Rigid movements (rotation, shift), with the values that a file with six decimals holds."""
    return [(np.round(btgen.rotation(p), 6), np.array([float(p.int(-30, 30)) for _ in range(3)])) for _ in range(count)]


def copies_match(want, got, atol=0.02):
    """Pair each expected copy (annotation, coord) with one found copy. Returns a text on failure."""
    left = list(got)
    for names, coord in want:
        for k, (names2, coord2) in enumerate(left):
            if names == names2 and coord.shape == coord2.shape and np.allclose(coord, coord2, atol=atol):
                del left[k]
                break
        else:
            return f"no copy with atoms {names[:6]} at {np.round(coord.reshape(-1, 3)[:2], 2).tolist()}"
    return f"{len(left)} copies too many" if left else ""


def by_sym_id(atoms):
    out = []
    for sym in sorted(set(atoms.sym_id.tolist())):
        part = atoms[..., atoms.sym_id == sym]
        out.append((list(zip(part.chain_id.tolist(), part.atom_name.tolist())), part.coord.astype(float)))
    return out


def box_for(p):
    kind = p.pick(["ortho", "ortho", "cube", "triclinic", "mono"])
    a, b, c = (float(p.int(20, 60)) for _ in range(3))
    if kind == "cube":
        return struc.vectors_from_unitcell(a, a, a, np.pi / 2, np.pi / 2, np.pi / 2), kind
    if kind == "triclinic":
        return struc.vectors_from_unitcell(a, b, c, np.deg2rad(80), np.deg2rad(95), np.deg2rad(110)), kind
    if kind == "mono":
        return struc.vectors_from_unitcell(a, b, c, np.pi / 2, np.deg2rad(105), np.pi / 2), kind
    return struc.vectors_from_unitcell(a, b, c, np.pi / 2, np.pi / 2, np.pi / 2), kind


# ----------------------------------------------------------------------------------------------- 1


def expression(p, steps):
    """mmCIF text of an operation expression, for example ``(1-3)(4,5)``."""
    parts = []
    for ids in steps:
        if len(ids) > 2 and ids == list(range(ids[0], ids[-1] + 1)) and p.bool():
            parts.append(f"{ids[0]}-{ids[-1]}")
        else:
            parts.append(",".join(str(i) for i in ids))
    if len(parts) == 1 and len(steps[0]) == 1 and p.bool():
        return parts[0]
    return "".join(f"({part})" for part in parts)


def mode_assembly(p):
    atoms, source = small_atoms(p)
    depth = p.pick([0, 0, 0, 2])
    given = atoms
    if depth:
        second = atoms.copy()
        second.coord = second.coord + np.float32(1.5)
        given = struc.stack([atoms, second])
    moves = movements(p, p.int(1, 4))
    chains = sorted(set(atoms.chain_id.tolist()))
    rows = []
    for number in range(p.int(1, 3)):
        for _ in range(p.int(1, 2)):
            steps = [sorted({p.int(1, len(moves)) for _ in range(p.int(1, 3))}) for _ in range(p.int(1, 2))]
            rows.append((str(number + 1), steps, [c for c in chains if p.bool()] or chains[:1]))
    file = pdbx.CIFFile()
    pdbx.set_structure(file, given)
    block = file.block
    columns = {"id": [str(i + 1) for i in range(len(moves))]}
    for i, j in itertools.product(range(3), range(3)):
        columns[f"matrix[{i + 1}][{j + 1}]"] = np.array([m[0][i, j] for m in moves])
    for i in range(3):
        columns[f"vector[{i + 1}]"] = np.array([m[1][i] for m in moves])
    block["pdbx_struct_oper_list"] = pdbx.CIFCategory(columns)
    block["pdbx_struct_assembly_gen"] = pdbx.CIFCategory({"assembly_id": [r[0] for r in rows], "oper_expression": [expression(p, r[1]) for r in rows],
                                                          "asym_id_list": [",".join(r[2]) for r in rows]})
    known = sorted({r[0] for r in rows})
    details = {i: p.pick(["author_defined_assembly", "complete icosahedral assembly", "software_defined_assembly"]) for i in known}
    block["pdbx_struct_assembly"] = pdbx.CIFCategory({"id": known, "details": [details[i] for i in known]})
    text = file.serialize()
    file = pdbx.CIFFile.deserialize(text)
    chosen = p.pick([None, "1", "1", "2", "3", "9"])
    model = 1 if depth == 0 or p.bool() else None
    harness.code(f"file = pdbx.CIFFile.deserialize({text!r})", f"assembly = pdbx.get_assembly(file, {chosen!r}, model={model})", "print(assembly.coord, assembly.sym_id)", imports=IMPORTS)
    harness.feature("assembly", len(rows), max(len(r[1]) for r in rows), depth, chosen)
    listed = pdbx.list_assemblies(file)
    check(listed == details, "The list of assemblies of an mmCIF file is not the list in the file", "assembly: list", details, listed, harness.MID)
    try:
        got = pdbx.get_assembly(file, chosen, model=model)
    except KeyError as e:
        check(chosen not in known and chosen is not None and harness.is_refusal(e), "An assembly that the file describes is not found", "assembly: not found", "an assembly", repr(e))
        return
    check(chosen is None or chosen in known, "An assembly that the file does not describe is returned", "assembly: unknown accepted", "KeyError", f"{got.array_length()} atoms")
    base = pdbx.get_structure(file, model=model, extra_fields=["label_asym_id"])
    target = chosen or rows[0][0]
    groups: dict = {}
    for number, steps, chain_set in rows:
        if number != target:
            continue
        mask = np.isin(base.label_asym_id, chain_set)
        names = list(zip(base.chain_id[mask].tolist(), base.atom_name[mask].tolist()))
        for combo in itertools.product(*steps):
            coord = base.coord[..., mask, :].astype(float)
            for op in reversed(combo):  # the rightmost operation is applied first
                coord = coord @ moves[op - 1][0].T + moves[op - 1][1]
            entry = groups.setdefault(combo, [[], []])
            entry[0] += names
            entry[1].append(coord)
    want = [(names, np.concatenate(coords, axis=-2)) for names, coords in groups.values()]
    total = sum(len(names) for names, _ in want)
    check(got.array_length() == total, "An assembly does not have one copy of the chosen chains for each operation", "assembly: atom count", total, got.array_length())
    check(type(got) is (struc.AtomArray if model else struc.AtomArrayStack), "An assembly of all models is not a stack, or the assembly of one model is", "assembly: type", priority=harness.MID)
    problem = copies_match(want, by_sym_id(got))
    check(not problem, "A copy in an assembly is not at the place that the operations of the file give", "assembly: coordinates",
          [np.round(c.reshape(-1, 3)[:3], 2).tolist() for _, c in want][:4], problem)
    check("label_asym_id" not in got.get_annotation_categories(), "An assembly has an annotation that was not asked for", "assembly: extra annotation", priority=harness.LOW)


# ----------------------------------------------------------------------------------------------- 2

# Fractional symmetry operations (rotation rows, shift) of space groups, from the International Tables.
_I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
SPACE_GROUPS = {
    "P 1": [(_I, [0, 0, 0])],
    "P -1": [(_I, [0, 0, 0]), ([[-1, 0, 0], [0, -1, 0], [0, 0, -1]], [0, 0, 0])],
    "P 1 21 1": [(_I, [0, 0, 0]), ([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], [0, 0.5, 0])],
    "C 1 2 1": [(_I, [0, 0, 0]), ([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], [0, 0, 0]), (_I, [0.5, 0.5, 0]), ([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], [0.5, 0.5, 0])],
    "P 21 21 21": [(_I, [0, 0, 0]), ([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], [0.5, 0, 0.5]), ([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], [0, 0.5, 0.5]),
                   ([[1, 0, 0], [0, -1, 0], [0, 0, -1]], [0.5, 0.5, 0])],
    "P 41": [(_I, [0, 0, 0]), ([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], [0, 0, 0.5]), ([[0, -1, 0], [1, 0, 0], [0, 0, 1]], [0, 0, 0.25]), ([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], [0, 0, 0.75])],
}
GROUP_SIZES = {"P 61 2 2": 12, "P 43 21 2": 8, "I 41 3 2": 48, "F m -3 m": 192, "H 3": 9, "P 63": 6}


def mode_unit_cell(p):
    atoms, source = small_atoms(p, 1, 6)
    box, kind = box_for(p)
    atoms.box = box
    group = p.pick(list(SPACE_GROUPS) + list(GROUP_SIZES) + ["P 7"])
    center = p.bool()
    depth = p.pick([0, 0, 2])
    file = pdbx.CIFFile()
    pdbx.set_structure(file, struc.stack([atoms, atoms]) if depth else atoms)
    file.block["symmetry"] = pdbx.CIFCategory({"space_group_name_H-M": group})
    text = file.serialize()
    file = pdbx.CIFFile.deserialize(text)
    model = None if depth and p.bool() else 1
    harness.code(f"file = pdbx.CIFFile.deserialize({text!r})", f"cell = pdbx.get_unit_cell(file, center={center}, model={model})", "print(cell.coord, cell.sym_id)", imports=IMPORTS)
    harness.feature("unit cell", group, kind, center, model)
    try:
        got = pdbx.get_unit_cell(file, center=center, model=model)
    except ValueError as e:
        check(group == "P 7" and harness.is_refusal(e), "A unit cell of a known space group is refused", "unit cell: refused", "a unit cell", repr(e))
        return
    check(group != "P 7", "A space group that does not exist is accepted", "unit cell: unknown group", "ValueError", f"{got.array_length()} atoms", harness.LOW)
    base = pdbx.get_structure(file, model=model)
    n = base.array_length()
    size = len(SPACE_GROUPS[group]) if group in SPACE_GROUPS else GROUP_SIZES[group]
    check(got.array_length() == n * size and sorted(set(got.sym_id.tolist())) == list(range(size)), "A unit cell does not have one copy for each symmetry operation of its space group",
          "unit cell: copies", (n * size, size), (got.array_length(), len(set(got.sym_id.tolist()))))
    cell = np.asarray(base.box if base.box.ndim == 2 else base.box[0], dtype=float)
    inverse = np.linalg.inv(cell)
    found = by_sym_id(got)
    names = list(zip(base.chain_id.tolist(), base.atom_name.tolist()))
    for names2, coord in found:
        check(names2 == names, "A copy in a unit cell does not have the atoms of the asymmetric unit in their order", "unit cell: atoms", names[:6], names2[:6])
        if center:
            middle = (coord @ inverse).reshape(-1, n, 3).mean(axis=1)
            check(np.all(middle > -1e-3) and np.all(middle < 1 + 1e-3), "The center of a centered copy is outside of the unit cell", "unit cell: center", "0 to 1", np.round(middle, 4).tolist())
    if group not in SPACE_GROUPS:
        first = base.coord.astype(float).reshape(-1, n, 3)
        for _, coord in found:  # every symmetry operation keeps the distances in the copy
            coord = coord.reshape(-1, n, 3)
            if n > 1 and kind == "cube" and group != "H 3" and "6" not in group:
                check(np.allclose(np.linalg.norm(coord[:, 1:] - coord[:, :1], axis=-1), np.linalg.norm(first[:, 1:] - first[:, :1], axis=-1), atol=0.02),
                      "A copy in a unit cell has other distances between its atoms than the asymmetric unit", "unit cell: distances")
        return
    fraction = base.coord.astype(float) @ inverse
    left = list(found)
    for rot, shift in SPACE_GROUPS[group]:
        want = fraction @ np.array(rot, dtype=float).T + np.array(shift)
        for k, (_, coord) in enumerate(left):
            delta = (coord @ inverse - want).reshape(-1, n, 3)
            whole = np.round(delta[:, :1])
            if np.allclose(delta, whole, atol=2e-3) and (center or not whole.any()):
                del left[k]
                break
        else:
            check(False, "A unit cell has no copy at the place that a symmetry operation of its space group gives", "unit cell: coordinates",
                  np.round((want @ cell).reshape(-1, 3)[:3], 2).tolist(), [np.round(c.reshape(-1, 3)[:3], 2).tolist() for _, c in found])


# ----------------------------------------------------------------------------------------------- 3

ONE_LETTER = {"ALA": "A", "GLY": "G", "SER": "S", "CYS": "C", "LYS": "K", "PHE": "F", "TRP": "W", "PRO": "P", "HIS": "H", "ASP": "D", "SEC": "C", "PYL": "K", "HOH": "X", "NAG": "X"}
NUCLEOTIDE_LETTER = {"A": "A", "G": "G", "C": "C", "U": "T", "DA": "A", "DC": "C", "DG": "G", "DT": "T", "HOH": "N", "ALA": "N"}


def movement_lines(number, tag, moves):
    out = []
    for k, (rot, shift) in enumerate(moves):
        for row in range(3):
            out.append(f"REMARK {number}   {tag}{row + 1} {k + 1:3d}{rot[row, 0]:10.6f}{rot[row, 1]:10.6f}{rot[row, 2]:10.6f}{shift[row]:15.5f}")
    return out


def mode_pdb_records(p):
    atoms, source = small_atoms(p, 1, 8, sorted_chains=True)
    n = atoms.array_length()
    factors = np.array([p.int(0, 9999) / 100 for _ in range(n)])
    atoms.set_annotation("b_factor", factors)
    depth = p.pick([0, 0, 2])
    with_box = p.bool()
    if with_box:
        atoms.box, _ = box_for(p)
    given = atoms
    if depth:
        second = atoms.copy()
        second.coord = second.coord + np.float32(2.0)
        given = struc.stack([atoms, second])
    file = pdb.PDBFile()
    file.set_structure(given)
    lines = list(file.lines)
    chains = sorted(set(atoms.chain_id.tolist()))
    # Assemblies: each has sets of chains with their own movements.
    assemblies = []
    for number in range(p.int(0, 3)):
        assemblies.append((str(number + 1), [([c for c in chains if p.bool()] or chains[:1], movements(p, p.int(1, 3))) for _ in range(p.int(1, 2))]))
    extra = []
    if assemblies:
        extra += ["REMARK 300", "REMARK 300 BIOMOLECULE: " + ", ".join(a[0] for a in assemblies), "REMARK 350"]
        for number, sets in assemblies:
            extra.append(f"REMARK 350 BIOMOLECULE: {number}")
            for chain_set, moves in sets:
                half = max(1, len(chain_set) // 2) if p.bool() else len(chain_set)
                extra.append("REMARK 350 APPLY THE FOLLOWING TO CHAINS: " + ", ".join(chain_set[:half]))
                if chain_set[half:]:
                    extra.append("REMARK 350                    AND CHAINS: " + ", ".join(chain_set[half:]))
                extra += movement_lines(350, "BIOMT", moves)
    symmetry = movements(p, p.int(1, 4)) if p.bool() else []
    if symmetry:
        extra += ["REMARK 290", "REMARK 290 CRYSTALLOGRAPHIC SYMMETRY TRANSFORMATIONS"] + movement_lines(290, "SMTRY", symmetry)
    # Sequences of the chains, as SEQRES records.
    sequences = {}
    for chain in chains[: p.int(0, 3)]:
        kind = p.pick(["protein", "protein", "nucleotide", "other"])
        pool = {"protein": list(ONE_LETTER), "nucleotide": list(NUCLEOTIDE_LETTER), "other": ["HOH", "NAG"]}[kind]
        names = [p.pick(pool) for _ in range(p.int(1, 30))]
        sequences[chain] = (kind, names)
        for start in range(0, len(names), 13):
            extra.append(f"SEQRES {start // 13 + 1:3d} {chain} {len(names):4d}  " + " ".join(f"{name:>3}" for name in names[start:start + 13]))
    head = 1 if lines and lines[0].startswith("CRYST1") else 0
    lines = lines[:head] + extra + lines[head:]
    text = "\n".join(lines) + "\n"
    file = pdb.PDBFile.read(io.StringIO(text))
    what = p.pick(["assembly", "assembly", "unit cell", "space group", "b factor", "sequence", "remark"])
    model = 1 if depth == 0 or p.bool() else None
    harness.code(f"file = pdb.PDBFile.read(io.StringIO({text!r}))", f"# checked: {what}, model={model}", imports=IMPORTS)
    harness.feature("pdb records", what, len(assemblies), bool(symmetry), depth, with_box)
    base = file.get_structure(model=model)

    def placed(chain_set, moves):
        mask = np.isin(base.chain_id, chain_set)
        coord = base.coord[..., mask, :].astype(float)
        return np.concatenate([coord @ rot.T + shift for rot, shift in moves], axis=-2), base.atom_name[mask].tolist() * len(moves), mask

    if what == "assembly":
        chosen = p.pick([None, "1", "2", "3", "7"])
        known = [a[0] for a in assemblies]
        try:
            listed = file.list_assemblies()
        except InvalidFileError as e:
            check(not assemblies and harness.is_refusal(e), "The list of assemblies of a PDB file with assemblies is refused", "pdb: list refused", known, repr(e), harness.MID)
            listed = []
        check(listed == known, "The list of assemblies of a PDB file is not the list in its REMARK 300", "pdb: assembly list", known, listed, harness.MID)
        try:
            got = file.get_assembly(chosen, model=model)
        except (KeyError, InvalidFileError) as e:
            check((chosen not in known or not assemblies) and not (chosen is None and assemblies) and harness.is_refusal(e), "An assembly that the PDB file describes is not found",
                  "pdb: assembly not found", "an assembly", repr(e))
            return
        check(chosen in known or (chosen is None and assemblies), "An assembly that the PDB file does not describe is returned", "pdb: unknown assembly", "an error", f"{got.array_length()} atoms")
        sets = dict(assemblies)[chosen or known[0]]
        parts = [placed(chain_set, moves) for chain_set, moves in sets]
        want = np.concatenate([part[0] for part in parts], axis=-2)
        want_names = sum((part[1] for part in parts), [])
        want_sym, offset = [], 0
        for (chain_set, moves), part in zip(sets, parts):
            want_sym += np.repeat(np.arange(len(moves)) + offset, int(part[2].sum())).tolist()
            offset += len(moves)
        check(got.atom_name.tolist() == want_names, "An assembly of a PDB file does not have one copy of the chosen chains for each BIOMT movement", "pdb: assembly atoms", want_names[:12],
              got.atom_name.tolist()[:12])
        check(np.allclose(got.coord, want, atol=0.02), "A copy in an assembly of a PDB file is not at the place that its BIOMT movement gives", "pdb: assembly coordinates",
              np.round(want.reshape(-1, 3)[:4], 2).tolist(), np.round(got.coord.reshape(-1, 3)[:4], 2).tolist())
        check(got.sym_id.tolist() == want_sym, "The copies of an assembly of a PDB file are not numbered in their order", "pdb: assembly numbers", want_sym[:16], got.sym_id.tolist()[:16], harness.MID)
    elif what == "unit cell":
        try:
            got = file.get_unit_cell(model=model)
        except InvalidFileError as e:
            check(not symmetry and harness.is_refusal(e), "The unit cell of a PDB file with symmetry records is refused", "pdb: unit cell refused", "a unit cell", repr(e))
            return
        check(symmetry, "A unit cell is returned for a PDB file without symmetry records", "pdb: unit cell without records", "an error", f"{got.array_length()} atoms", harness.MID)
        want, want_names, _ = placed(chains, symmetry)
        check(got.atom_name.tolist() == want_names and np.allclose(got.coord, want, atol=0.02), "A copy in the unit cell of a PDB file is not at the place that its SMTRY movement gives",
              "pdb: unit cell", np.round(want.reshape(-1, 3)[:4], 2).tolist(), np.round(got.coord.reshape(-1, 3)[:4], 2).tolist())
    elif what == "space group":
        try:
            first = file.get_space_group()
        except InvalidFileError as e:
            check(not with_box and harness.is_refusal(e), "The space group of a PDB file with a box is refused", "pdb: space group refused", "P 1", repr(e), harness.MID)
            return
        check(with_box and first.space_group == "P 1" and first.z_val == 1, "A PDB file written from a structure does not have the default space group", "pdb: default space group", "P 1, 1",
              repr(first), harness.MID)
        group, z_val = p.pick([("P 21 21 21", 4), ("C 1 2 1", 4), ("P 61 2 2", 12), ("F m -3 m", 192)])
        file.set_space_group(pdb.SpaceGroupInfo(space_group=group, z_val=z_val))
        out = io.StringIO()
        file.write(out)
        again = pdb.PDBFile.read(io.StringIO(out.getvalue()))
        back = again.get_space_group()
        check((back.space_group, back.z_val) == (group, z_val), "A space group does not read back from a PDB file", "pdb: space group", (group, z_val), repr(back), harness.MID)
        check(np.allclose(again.get_structure(model=1).box, atoms.box, atol=0.01), "Setting the space group of a PDB file changes its box", "pdb: box kept", atoms.box.tolist(),
              again.get_structure(model=1).box.tolist())
    elif what == "b factor":
        got = file.get_b_factor(model=model)
        want = factors if model else np.stack([factors, factors])
        check(got.shape == want.shape and np.allclose(got, want, atol=0.006), "The temperature factors of a PDB file do not belong to their atoms", "pdb: b factor", want.tolist()[:8],
              got.tolist()[:8])
        count = file.get_model_count()
        check(count == max(depth, 1), "The model count of a PDB file is wrong", "pdb: model count", max(depth, 1), count)
    elif what == "sequence":
        got = {chain: str(seq) for chain, seq in file.get_sequence().items()}
        want = {}
        for chain, (kind, names) in sequences.items():
            in_protein = sum(name in ONE_LETTER and ONE_LETTER[name] != "X" for name in names)
            in_nucleotide = sum(name in NUCLEOTIDE_LETTER and NUCLEOTIDE_LETTER[name] != "N" for name in names)
            if in_protein == 0 and in_nucleotide == 0:
                continue
            if in_protein > in_nucleotide:
                want[chain] = "".join(ONE_LETTER.get(name, "X") for name in names)
            else:
                want[chain] = "".join(NUCLEOTIDE_LETTER.get(name, "N") if NUCLEOTIDE_LETTER.get(name, "N") != "N" or name not in ONE_LETTER else "N" for name in names)
        check(got == want, "The sequences of the SEQRES records of a PDB file are not read as written", "pdb: sequence", want, got)
    else:
        check(file.get_remark(999) is None, "A remark that the PDB file does not have is returned", "pdb: missing remark", None, file.get_remark(999), harness.LOW)
        if symmetry:
            got = file.get_remark(290)
            check(got is not None and len(got) == 1 + 3 * len(symmetry) and got[0].startswith("CRYSTALLOGRAPHIC"), "A remark of a PDB file does not have its lines", "pdb: remark",
                  1 + 3 * len(symmetry), got, harness.MID)


# ----------------------------------------------------------------------------------------------- 4


def mode_cif_fields(p):
    what = p.pick(["fields", "fields", "box", "altloc", "sequence", "sse", "component"])
    binary = p.bool()
    harness.feature("cif fields", what, binary)

    def through_file(file):
        """The file after one trip through its text or binary form."""
        if binary:
            out = io.BytesIO()
            file.write(out)
            return pdbx.BinaryCIFFile.read(io.BytesIO(out.getvalue()))
        return pdbx.CIFFile.deserialize(file.serialize())

    new = pdbx.BinaryCIFFile if binary else pdbx.CIFFile
    Category = pdbx.BinaryCIFCategory if binary else pdbx.CIFCategory
    name = "pdbx.BinaryCIFFile" if binary else "pdbx.CIFFile"
    if what == "fields":
        atoms, source = small_atoms(p)
        n = atoms.array_length()
        values = {"b_factor": np.array([p.int(0, 9999) / 100 for _ in range(n)]), "occupancy": np.array([p.int(0, 100) / 100 for _ in range(n)]),
                  "charge": np.array([p.int(-3, 3) for _ in range(n)]), "atom_id": np.array([p.int(1, 9999) for _ in range(n)]), "entity_id": np.array([str(p.int(1, 3)) for _ in range(n)])}
        present = [key for key in values if p.int(0, 3) > 0]
        for key in present:
            atoms.set_annotation(key, values[key])
            source.append(f"atoms.set_annotation({key!r}, {btgen.lit(values[key])})")
        custom = p.bool()
        if custom:
            atoms.set_annotation("my_note", np.array([f"n{i % 3}" for i in range(n)]))
            source.append("atoms.set_annotation('my_note', np.array([f'n{i % 3}' for i in range(atoms.array_length())]))")
        asked = [key for key in values if p.bool()] + (["my_note"] if custom else [])
        harness.code(*source, f"file = {name}()", f"pdbx.set_structure(file, atoms{', extra_fields=[\"my_note\"]' if custom else ''})",
                     f"back = pdbx.get_structure(file, model=1, extra_fields={asked!r})", imports=IMPORTS)
        file = new()
        pdbx.set_structure(file, atoms, extra_fields=["my_note"] if custom else [])
        back = pdbx.get_structure(through_file(file), model=1, extra_fields=asked)
        diff = btgen.differences(atoms, back, atol=1e-3)
        check(not diff, "A structure does not read back from an mmCIF file", "cif fields: structure", [], diff)
        defaults = {"b_factor": None, "occupancy": 1.0, "charge": 0, "atom_id": None, "entity_id": None}
        for key in asked:
            got = back.get_annotation(key)
            if key == "my_note":
                check(got.tolist() == atoms.my_note.tolist(), "A custom atom column does not read back from an mmCIF file", "cif fields: custom", atoms.my_note.tolist(), got.tolist())
            elif key in present and key != "atom_id":
                check(np.array_equal(got, values[key]) if got.dtype.kind in "iU" else np.allclose(got, values[key], atol=1e-3), f"The {key} values do not read back from an mmCIF file",
                      f"cif fields: {key}", values[key].tolist(), got.tolist())
            elif key == "atom_id":
                check(got.tolist() == list(range(1, n + 1)), "The atoms of a written mmCIF file are not numbered from 1", "cif fields: atom numbers", list(range(1, n + 1)), got.tolist(),
                      harness.MID)
            elif defaults[key] is not None:
                check(np.all(got == defaults[key]), f"A missing {key} column does not give the documented default value", f"cif fields: default {key}", defaults[key], got.tolist(), harness.MID)
    elif what == "box":
        atoms, source = small_atoms(p)
        box, kind = box_for(p)
        depth = p.int(1, 3)
        models = []
        for k in range(depth):
            model = atoms.copy()
            model.coord = model.coord + np.float32(k)
            model.box = box
            models.append(model)
        as_list = p.bool()
        given = models if as_list else struc.stack(models)
        harness.code(*source, f"atoms.box = np.array({box.tolist()!r})", f"given = {'[atoms] * ' + str(depth) if as_list else 'struc.stack([atoms] * ' + str(depth) + ')'}", f"file = {name}()",
                     "pdbx.set_structure(file, given)", "back = pdbx.get_structure(file)", imports=IMPORTS)
        file = new()
        pdbx.set_structure(file, given)
        file = through_file(file)
        count = pdbx.get_model_count(file)
        check(count == depth, "The model count of an mmCIF file is not the number of models written", "cif fields: model count", depth, count)
        back = pdbx.get_structure(file)
        check(isinstance(back, struc.AtomArrayStack) and back.stack_depth() == depth, "An mmCIF file with several models is not read as a stack of that depth", "cif fields: depth", depth,
              getattr(back, "shape", None))
        check(back.box is not None and back.box.shape == (depth, 3, 3) and np.allclose(back.box, box, atol=0.01), "The box of each model does not read back from an mmCIF file", "cif fields: box",
              box.tolist(), None if back.box is None else back.box[-1].tolist())
        for k in range(depth):
            check(np.allclose(back.coord[k], models[k].coord, atol=1e-3), "The coordinates of a model do not read back from an mmCIF file", "cif fields: model coordinates",
                  models[k].coord.tolist()[:3], back.coord[k].tolist()[:3])
        last = pdbx.get_structure(file, model=-1)
        check(np.allclose(last.coord, models[-1].coord, atol=1e-3), "Model -1 of an mmCIF file is not its last model", "cif fields: last model")
        for wrong in (0, depth + 1, -depth - 1):
            try:
                pdbx.get_structure(file, model=wrong)
            except ValueError as e:
                if not harness.is_refusal(e):
                    raise
            else:
                check(False, "A model number that the mmCIF file does not have is accepted", "cif fields: model accepted", "ValueError", wrong, harness.MID)
    elif what == "altloc":
        atoms, source = small_atoms(p, 2, 9)
        n = atoms.array_length()
        starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
        labels, occupancy = ["."] * n, [1.0] * n
        for start, stop in zip(starts[:-1], starts[1:]):
            size = int(stop - start)
            if size >= 2 and p.bool():  # the last atoms of the residue exist at two places
                pairs = p.int(1, size // 2)
                high = p.pick(["A", "B"])
                for k in range(pairs):
                    for which, at in (("A", stop - 2 * pairs + 2 * k), ("B", stop - 2 * pairs + 2 * k + 1)):
                        labels[at], occupancy[at] = which, 0.7 if which == high else 0.3
        for at in range(n):  # two places of one atom have one name
            if labels[at] == "B":
                atoms.atom_name[at] = atoms.atom_name[at - 1]
                atoms.element[at] = atoms.element[at - 1]
        file = new()
        pdbx.set_structure(file, atoms)
        site = file.block["atom_site"]
        site["label_alt_id"] = np.array(labels)
        site["occupancy"] = np.array(occupancy)
        file = through_file(file)
        option = p.pick(["first", "occupancy", "all", "nope"])
        harness.code(*source, f"file = {name}()", "pdbx.set_structure(file, atoms)", f"file.block['atom_site']['label_alt_id'] = np.array({labels!r})",
                     f"file.block['atom_site']['occupancy'] = np.array({occupancy!r})", f"back = pdbx.get_structure(file, model=1, altloc={option!r})", imports=IMPORTS)
        try:
            back = pdbx.get_structure(file, model=1, altloc=option)
        except ValueError as e:
            check(option == "nope" and harness.is_refusal(e), "A valid option for alternative locations is refused", "cif fields: altloc refused", "a structure", repr(e))
            return
        if option == "nope":
            check(set(labels) == {"."}, "An unknown option for alternative locations is accepted", "cif fields: altloc option accepted", "ValueError", priority=harness.LOW)
            return
        if option == "all":
            keep = list(range(n))
            check(back.altloc_id.tolist() == labels, "The labels of alternative locations do not read back", "cif fields: altloc labels", labels, back.altloc_id.tolist())
        elif option == "first":
            keep = [i for i in range(n) if labels[i] in (".", "A")]
        else:
            keep = [i for i in range(n) if labels[i] == "." or occupancy[i] == 0.7]
        got = [(back.atom_name[i], np.round(back.coord[i], 2).tolist()) for i in range(back.array_length())]
        want = [(atoms.atom_name[i], np.round(atoms.coord[i].astype(float), 2).tolist()) for i in keep]
        check(len(got) == len(want) and all(a[0] == b[0] and np.allclose(a[1], b[1], atol=0.011) for a, b in zip(got, want)),
              f"Reading alternative locations with the option '{option}' does not keep the right place of each atom", "cif fields: altloc", want[:10], got[:10])
    elif what == "sequence":
        kinds = {"polypeptide(L)": "ACDEFGHIKLMNPQRSTVWYUO", "polypeptide(D)": "ACDEFGUO", "polyribonucleotide": "ACGU", "polydeoxyribonucleotide": "ACGT", "other": "ACGT",
                 "polysaccharide(D)": "X", "peptide nucleic acid": "ACGT"}
        entities = []
        for number in range(p.int(1, 4)):
            kind = p.pick(list(kinds))
            text = "".join(p.pick(kinds[kind]) for _ in range(p.int(1, 40)))
            entities.append((str(number + 1), kind, text))
        chains = [(chr(65 + k), p.pick(entities + [("9", "polypeptide(L)", "")])[0]) for k in range(p.int(1, 5))]
        broken = p.int(0, 9) == 9
        file = new()
        file["x"] = (pdbx.BinaryCIFBlock if binary else pdbx.CIFBlock)()
        block = file.block
        folded = [text if len(text) < 20 or binary else text[:20] + "\n" + text[20:] for _, _, text in entities]
        block["entity_poly"] = Category({"entity_id": [e[0] for e in entities], "type": [e[1] if not broken else "polymer" for e in entities], "pdbx_seq_one_letter_code_can": folded})
        block["struct_asym"] = Category({"id": [c[0] for c in chains], "entity_id": [c[1] for c in chains]})
        harness.code(f"# entities: {entities!r}", f"# chains: {chains!r}", "sequences = pdbx.get_sequence(file)", imports=IMPORTS)
        try:
            got = {chain: (type(seq).__name__, str(seq)) for chain, seq in pdbx.get_sequence(through_file(file)).items()}
        except InvalidFileError as e:
            check(broken and harness.is_refusal(e), "The sequences of an mmCIF file with valid entity types are refused", "cif fields: sequence refused", "sequences", repr(e))
            return
        check(not broken, "An unknown type of entity is accepted", "cif fields: entity type accepted", "InvalidFileError", priority=harness.LOW)
        by_id = {e[0]: e for e in entities}
        want = {}
        for chain, entity in chains:
            if entity not in by_id:
                continue
            _, kind, text = by_id[entity]
            if kind.startswith("polypeptide"):
                want[chain] = ("ProteinSequence", text.replace("U", "C").replace("O", "K"))
            elif "nucleotide" in kind:
                want[chain] = ("NucleotideSequence", text.replace("U", "T"))
        check(got == want, "The sequences of the chains of an mmCIF file are not the sequences of their entities", "cif fields: sequence", want, got)
    elif what == "sse":
        lengths = {chr(65 + k): p.int(1, 30) for k in range(p.int(1, 3))}
        file = new()
        file["x"] = (pdbx.BinaryCIFBlock if binary else pdbx.CIFBlock)()
        block = file.block
        block["entity_poly"] = Category({"entity_id": [str(k + 1) for k in range(len(lengths))], "type": ["polypeptide(L)"] * len(lengths),
                                         "pdbx_seq_one_letter_code_can": ["A" * size for size in lengths.values()]})
        block["struct_asym"] = Category({"id": list(lengths), "entity_id": [str(k + 1) for k in range(len(lengths))]})
        want = {chain: np.zeros(size, dtype=int) for chain, size in lengths.items()}
        records = {"struct_conf": [], "struct_sheet_range": []}
        for table, value in (("struct_conf", 1), ("struct_sheet_range", 2)):
            for _ in range(p.int(0, 3)):
                chain = p.pick(list(lengths))
                start = p.int(1, lengths[chain])
                stop = p.int(start, lengths[chain])
                kind = p.pick(["HELX_P", "HELX_RH_AL_P", "TURN_P", "BEND"]) if table == "struct_conf" else "sheet"
                records[table].append((kind, chain, start, stop))
                if kind.startswith("HELX") or table == "struct_sheet_range":
                    want[chain][start - 1:stop] = value
        for table, rows in records.items():
            if rows:
                columns = {"beg_label_asym_id": [r[1] for r in rows], "beg_label_seq_id": np.array([r[2] for r in rows]), "end_label_seq_id": np.array([r[3] for r in rows])}
                if table == "struct_conf":
                    columns["conf_type_id"] = [r[0] for r in rows]
                block[table] = Category(columns)
        harness.code(f"# chain lengths: {lengths!r}", f"# records (kind, chain, first, last): {records!r}", "sse = pdbx.get_sse(file)", imports=IMPORTS)
        got = pdbx.get_sse(through_file(file))
        check({c: [int(v) for v in a] for c, a in got.items()} == {c: a.tolist() for c, a in want.items()}, "The secondary structure records of an mmCIF file are not placed at their residues",
              "cif fields: sse", {c: a.tolist() for c, a in want.items()}, {c: [int(v) for v in a] for c, a in got.items()})
    else:
        atoms, source = btgen.residues(p, lo=1, hi=2)
        single = struc.get_residue_count(atoms) == 1
        charged = p.bool()
        if charged:
            atoms.set_annotation("charge", np.array([p.int(-1, 1) for _ in range(atoms.array_length())]))
            source.append(f"atoms.set_annotation('charge', {btgen.lit(atoms.charge)})")
        harness.code(*source, f"file = {name}()", "pdbx.set_component(file, atoms)", "back = pdbx.get_component(file)", imports=IMPORTS)
        file = new()
        try:
            pdbx.set_component(file, atoms)
        except struc.BadStructureError as e:
            check(not single and harness.is_refusal(e), "A single residue is refused as a component", "cif fields: component refused", "a component", repr(e))
            return
        check(single, "Several residues are written as one component", "cif fields: component accepted", "BadStructureError", priority=harness.MID)
        back = pdbx.get_component(through_file(file), use_ideal_coord=p.bool())
        diff = btgen.differences(atoms, back, atol=1e-3, skip=("chain_id", "res_id", "ins_code", "hetero"), with_bonds=atoms.bonds.get_bond_count() > 0)
        check(not diff, "A component does not read back from an mmCIF file with its atoms and bonds", "cif fields: component", [], diff)
        if charged:
            check(back.charge.tolist() == atoms.charge.tolist(), "The charges of a component do not read back", "cif fields: component charge", atoms.charge.tolist(), back.charge.tolist())


# ----------------------------------------------------------------------------------------------- 5


def refused(action, errors, summary, name, priority=harness.MID):
    try:
        got = action()
    except errors as e:
        if not harness.is_refusal(e):
            raise
        return
    check(False, summary, name, " or ".join(e.__name__ for e in errors), repr(got)[:200], priority)


def mode_stacks(p):
    atoms, source = btgen.atoms(p, 1, 6, with_bonds=p.bool())
    n = atoms.array_length()
    depth = p.int(1, 4)
    with_box = p.bool()
    models = []
    for k in range(depth):
        model = atoms.copy()
        model.coord = model.coord + np.float32(1.5 * k)
        if with_box:
            model.box = np.diag([30.0 + k, 40.0, 50.0])
        models.append(model)
    stack = struc.stack(models)
    coord = np.stack([m.coord for m in models])
    what = p.pick(["index", "index", "assign", "delete", "equal", "join", "repeat", "text", "refuse", "atom"])
    harness.code(*source, f"models = [atoms.copy() for _ in range({depth})]", "for k, model in enumerate(models):", "    model.coord = model.coord + np.float32(1.5 * k)",
                 *(["    model.box = np.diag([30.0 + k, 40.0, 50.0])"] if with_box else []), "stack = struc.stack(models)", f"# checked: {what}", imports=IMPORTS)
    harness.feature("stacks", what, depth, with_box, atoms.bonds is not None)
    check(stack.shape == (depth, n) and stack.stack_depth() == depth and len(stack) == depth and stack.array_length() == n, "A stack does not report its depth and length", "stacks: shape",
          (depth, n), stack.shape)
    if what == "index":
        i = p.int(-depth, depth - 1)
        lo, hi = sorted((p.int(0, depth), p.int(0, depth)))
        mask = np.array([p.bool() for _ in range(n)])
        j = p.int(-n, n - 1)
        order = list(dict.fromkeys(p.int(0, n - 1) for _ in range(p.int(0, 4))))  # an atom twice is not supported
        cases = [("stack[i]", stack[i], coord[i], slice(None)), ("stack[lo:hi]", stack[lo:hi], coord[lo:hi], slice(None)), ("stack[:, mask]", stack[:, mask], coord[:, mask], mask),
                 ("stack[i, mask]", stack[i, mask], coord[i, mask], mask), ("stack[..., mask]", stack[..., mask], coord[..., mask, :], mask),
                 ("stack[lo:hi, j]", stack[lo:hi, j], coord[lo:hi, j][:, None, :], np.array([j])), ("stack[:, order]", stack[:, order], coord[:, order], np.array(order, dtype=int)),
                 ("stack.get_array(i)", stack.get_array(i % depth), coord[i], slice(None)), ("stack[lo:hi, lo:hi]", stack[lo:hi, lo:hi], coord[lo:hi, lo:hi], slice(lo, hi))]
        harness.note("index", {"i": i, "lo": lo, "hi": hi, "mask": mask.astype(int).tolist(), "j": j, "order": order})
        for text, got, want, picked in cases:
            check(got.coord.shape == want.shape and np.array_equal(got.coord, want), f"{text} does not hold the coordinates of that part of the stack", f"stacks: {text}", want.tolist(),
                  got.coord.tolist())
            for key in btgen.ANNOTATIONS:
                check(got.get_annotation(key).tolist() == atoms.get_annotation(key)[picked].tolist(), f"{text} does not hold the annotations of its atoms", f"stacks: {text} annotations",
                      atoms.get_annotation(key)[picked].tolist(), got.get_annotation(key).tolist())
            check((got.box is None) == (not with_box), f"{text} loses or invents the box", f"stacks: {text} box", priority=harness.MID)
            if atoms.bonds is not None and not isinstance(picked, slice):
                check(got.bonds.as_set() == atoms.bonds[picked].as_set(), f"{text} does not hold the bonds between its atoms", f"stacks: {text} bonds", sorted(atoms.bonds[picked].as_set()),
                      sorted(got.bonds.as_set()))
        one = stack[i, j]
        check(isinstance(one, struc.Atom) and np.array_equal(one.coord, coord[i, j]) and one.atom_name == atoms.atom_name[j], "stack[i, j] is not that atom of that model", "stacks: one atom",
              (coord[i, j].tolist(), atoms.atom_name[j]), repr(one))
        if with_box:
            check(np.array_equal(stack[i].box, models[i].box) and np.array_equal(stack[lo:hi].box, np.stack([m.box for m in models])[lo:hi]), "A part of a stack does not have the boxes of its models",
                  "stacks: box of part")
    elif what == "assign":
        i = p.int(0, depth - 1)
        new = atoms.copy()
        new.coord = new.coord + np.float32(7)
        if with_box:
            new.box = np.diag([11.0, 12.0, 13.0])
        stack[i] = new
        check(np.array_equal(stack.coord[i], new.coord) and all(np.array_equal(stack.coord[k], coord[k]) for k in range(depth) if k != i), "Assigning a model changes other coordinates than its own",
              "stacks: assign", new.coord.tolist(), stack.coord[i].tolist())
        if with_box:
            check(np.array_equal(stack.box[i], new.box), "Assigning a model does not set its box", "stacks: assign box", new.box.tolist(), stack.box[i].tolist())
        other = atoms.copy()
        other.atom_name[0] = "ZZ"
        refused(lambda: stack.__setitem__(i, other), (ValueError,), "A model with other annotations is accepted into a stack", "stacks: assign other annotations")
        refused(lambda: stack.__setitem__(slice(0, 1), new), (TypeError, ValueError), "A model is assigned to a slice of a stack", "stacks: assign slice")
        single = atoms.copy()
        k = p.int(0, n - 1)
        single[k] = struc.Atom([1.0, 2.0, 3.0], **{key: atoms.get_annotation(key)[n - 1 - k] for key in btgen.ANNOTATIONS})
        check(single.coord[k].tolist() == [1.0, 2.0, 3.0] and single.atom_name[k] == atoms.atom_name[n - 1 - k] and np.array_equal(np.delete(single.coord, k, 0), np.delete(atoms.coord, k, 0)),
              "Assigning an atom changes other atoms than its own", "stacks: assign atom", [1.0, 2.0, 3.0], single.coord[k].tolist())
        single.set_annotation("extra", np.zeros(n, dtype=int))
        refused(lambda: single.__setitem__(k, struc.Atom([1.0, 2.0, 3.0])), (KeyError,), "An atom that lacks an annotation of the array is accepted into it", "stacks: assign other atom")
    elif what == "delete":
        i = p.int(0, depth - 1)
        del stack[i]
        want = np.delete(coord, i, axis=0)
        check(stack.stack_depth() == depth - 1 and np.array_equal(stack.coord, want), "Deleting a model does not remove exactly that model", "stacks: delete model", want.tolist(), stack.coord.tolist())
        check(stack.box is None or stack.box.shape[0] == depth - 1, "Deleting a model keeps its box", "stacks: delete box", depth - 1, None if stack.box is None else stack.box.shape[0])
        refused(lambda: stack.__delitem__(slice(0, 1)), (TypeError,), "A slice of models is deleted", "stacks: delete slice")
        array = atoms.copy()
        k = p.int(0, n - 1)
        keep = np.arange(n) != k
        del array[k]
        diff = btgen.differences(array, atoms[keep], with_bonds=atoms.bonds is not None)
        check(not diff, "Deleting an atom does not give the array without that atom", "stacks: delete atom", [], diff)
    elif what == "equal":
        twin = stack.copy()
        check(stack == twin and not (stack != twin) and atoms == atoms.copy(), "A copy does not compare as equal", "stacks: copy equal")
        check(twin.coord is not stack.coord and twin.chain_id is not stack.chain_id, "A copy shares its arrays with the original", "stacks: copy shares")
        change = p.pick(["coord", "annotation", "box", "bonds", "extra", "type"])
        if change == "coord":
            twin.coord[p.int(0, depth - 1), p.int(0, n - 1), p.int(0, 2)] += 1
        elif change == "annotation":
            twin.res_id[p.int(0, n - 1)] += 1
        elif change == "box":
            twin.box = np.diag([1.0, 2.0, 3.0]) if not with_box else None
        elif change == "bonds":
            twin.bonds = struc.BondList(n) if atoms.bonds is None else None
        elif change == "extra":
            twin.set_annotation("extra", np.zeros(n, dtype=int))
        else:
            twin = twin[0] if depth == 1 else twin[:1] if depth > 1 else twin
        check(stack != twin and not (stack == twin), f"Two stacks with a different {change} compare as equal", "stacks: unequal", change, priority=harness.MID)
        check(stack.equal_annotations(twin) == (change in ("coord", "box", "bonds", "type")), "equal_annotations does not compare the annotations only", "stacks: equal annotations", change,
              priority=harness.MID)
    elif what == "join":
        other = stack.copy()
        other.coord = other.coord + np.float32(3)
        joined = struc.concatenate([stack, other]) if p.bool() else stack + other
        want = np.concatenate([coord, coord + np.float32(3)], axis=1)
        check(joined.shape == (depth, 2 * n) and np.array_equal(joined.coord, want), "Joining two stacks does not put the atoms of the second behind the first in each model", "stacks: join",
              want.tolist(), joined.coord.tolist())
        check(joined.atom_name.tolist() == atoms.atom_name.tolist() * 2, "Joining two stacks does not join their annotations", "stacks: join annotations")
        if atoms.bonds is not None:
            want_bonds = {(a, b, t) for a, b, t in atoms.bonds.as_set()} | {(a + n, b + n, t) for a, b, t in atoms.bonds.as_set()}
            check(joined.bonds.as_set() == want_bonds, "Joining two stacks does not keep the bonds of each", "stacks: join bonds", sorted(want_bonds), sorted(joined.bonds.as_set()))
        deeper = struc.stack(models + [models[0]])
        refused(lambda: struc.concatenate([stack, deeper]), (IndexError, ValueError), "Stacks of unequal depth are joined", "stacks: join depths")
        refused(lambda: struc.concatenate([stack, atoms]), (TypeError, IndexError, ValueError), "A stack and an array are joined", "stacks: join types")
        refused(lambda: struc.stack([atoms, atoms[:-1]] if n > 1 else [atoms, struc.AtomArray(n + 1)]), (ValueError,), "Arrays of unequal length are stacked", "stacks: stack lengths")
        again = struc.array(list(atoms))
        diff = btgen.differences(atoms, again)
        check(not diff, "An array built from its own atoms is another array", "stacks: array of atoms", [], diff)
    elif what == "repeat":
        times = p.int(1, 3)
        shifts = np.array([float(p.int(-5, 5)) for _ in range(times)], dtype=np.float32)
        on_stack = p.bool()
        if on_stack:
            new = coord[None] + shifts[:, None, None, None]
            got = struc.repeat(stack, new)
            want = np.concatenate(list(new), axis=1)
        else:
            new = coord[0][None] + shifts[:, None, None]
            got = struc.repeat(atoms, new)
            want = np.concatenate(list(new), axis=0)
        check(got.coord.shape == want.shape and np.array_equal(got.coord, want), "Repeating a structure does not give one copy for each set of coordinates", "stacks: repeat", want.tolist(),
              got.coord.tolist())
        check(got.atom_name.tolist() == atoms.atom_name.tolist() * times, "Repeating a structure does not repeat its annotations", "stacks: repeat annotations")
        if atoms.bonds is not None:
            want_bonds = {(a + k * n, b + k * n, t) for k in range(times) for a, b, t in atoms.bonds.as_set()}
            check(got.bonds.as_set() == want_bonds, "Repeating a structure does not repeat its bonds", "stacks: repeat bonds", sorted(want_bonds), sorted(got.bonds.as_set()))
        refused(lambda: struc.repeat(atoms, coord[0]), (ValueError,), "Coordinates without a dimension for the copies are accepted", "stacks: repeat dimensions")
        try:
            struc.repeat(coord, coord[None])
        except TypeError:
            pass
        except AttributeError as e:
            check(False, "Repeating something that is not a structure fails inside the function, before its own check of the type", "stacks: repeat type", "TypeError", repr(e), harness.LOW)
    elif what == "text":
        limits = (p.int(1, 3), p.int(1, 4))
        struc.set_print_limits(max_models=limits[0], max_atoms=limits[1])
        try:
            text, short = str(stack), repr(stack)
            check(text.count("Model ") == min(depth, limits[0]) and ("..." in text) == (depth > limits[0] or n > limits[1]), "The text of a stack does not follow the print limits", "stacks: text",
                  (min(depth, limits[0]), depth > limits[0] or n > limits[1]), text[:300], harness.LOW)
            check(short.startswith("stack([") and short.count("array([") == min(depth, limits[0]) + min(depth, limits[0]) * min(n, limits[1]), "The repr of a stack does not follow the print limits",
                  "stacks: repr", None, short[:300], harness.LOW)
            lines = str(atoms).splitlines()
            check(len(lines) == min(n, limits[1]) + (n > limits[1]), "The text of an array does not have one line for each atom up to the print limit", "stacks: array text", min(n, limits[1]),
                  lines, harness.LOW)
        finally:
            struc.set_print_limits(max_models=10, max_atoms=1000)
        atom = atoms[0]
        again = eval(repr(atom), {"Atom": struc.Atom, "np": np, "float32": np.float32})
        check(again == atom and not (again != atom) and atom != atoms[0].coord, "The repr of an atom does not build an equal atom", "stacks: atom repr", repr(atom), repr(again), harness.LOW)
        check("coord" in dir(stack) and "chain_id" in dir(stack) and stack.get_annotation_categories()[:3] == ["chain_id", "res_id", "ins_code"], "A stack does not list its attributes",
              "stacks: dir", priority=harness.LOW)
    elif what == "refuse":
        refused(lambda: setattr(stack, "coord", coord[:, :, :2]), (TypeError, ValueError), "Coordinates with two values for each atom are accepted", "stacks: coord width")
        refused(lambda: setattr(stack, "coord", coord[0]), (ValueError,), "Coordinates of one model are accepted for a stack", "stacks: coord dimensions")
        refused(lambda: setattr(stack, "coord", np.zeros((depth, n + 1, 3), dtype=np.float32)), (ValueError,), "Coordinates for another number of atoms are accepted", "stacks: coord length")
        refused(lambda: setattr(stack, "coord", coord.tolist()), (TypeError,), "A list is accepted as coordinates", "stacks: coord type")
        refused(lambda: setattr(stack, "box", np.zeros((depth, 2, 3))), (TypeError, ValueError), "A box with two vectors is accepted", "stacks: box shape")
        refused(lambda: setattr(stack, "box", "box"), (TypeError,), "A text is accepted as a box", "stacks: box type")
        refused(lambda: setattr(stack, "bonds", struc.BondList(n + 1)), (ValueError,), "Bonds for another number of atoms are accepted", "stacks: bonds length")
        refused(lambda: setattr(stack, "bonds", [(0, 0, 1)]), (TypeError,), "A list is accepted as bonds", "stacks: bonds type")
        refused(lambda: stack.set_annotation("new", np.zeros(n + 1)), (IndexError, ValueError), "An annotation for another number of atoms is accepted", "stacks: annotation length")
        refused(lambda: stack.get_annotation("nothing"), (ValueError,), "An annotation that does not exist is returned", "stacks: annotation unknown")
        refused(lambda: stack[0, 0, 0], (IndexError,), "A stack accepts three indices", "stacks: three indices")
        refused(lambda: atoms[0, 0], (IndexError,), "An array accepts two indices", "stacks: two indices")
        refused(lambda: struc.Atom([1.0, 2.0]), (ValueError,), "An atom with two coordinates is accepted", "stacks: atom coordinates")
        stack.box = np.diag([5.0, 6.0, 7.0])  # one box for all models
        check(stack.box.shape == (depth, 3, 3) and np.all(stack.box == np.diag([5.0, 6.0, 7.0])), "One box is not given to each model of a stack", "stacks: box for all", priority=harness.MID)
        stack.del_annotation("ins_code")
        check("ins_code" not in stack.get_annotation_categories(), "A deleted annotation is still there", "stacks: delete annotation", priority=harness.LOW)
        refused(lambda: setattr(stack, "box", np.zeros((depth + 1, 3, 3))), (ValueError,), "Boxes for another number of models are accepted", "stacks: box depth", harness.LOW)
    else:
        values = [struc.coord(stack), struc.coord(atoms), struc.coord(coord), struc.coord(coord[0].tolist())]
        check(np.array_equal(values[0], coord) and np.array_equal(values[1], coord[0]) and np.array_equal(values[2], coord) and np.array_equal(values[3], coord[0]),
              "coord() does not give the coordinates of a stack, an array or a list", "stacks: coord function")
        atom = atoms[p.int(0, n - 1)]
        check(struc.coord(atom).shape == (3,) and atom.shape == () and atom.copy() == atom, "An atom does not report its coordinates and shape", "stacks: atom", (3,), struc.coord(atom).shape)
        back = struc.stack(list(stack))
        check(back == stack, "A stack built from its own models is another stack", "stacks: stack of models")
        grown = struc.array([atoms[k] for k in range(n)] + [atoms[0]])
        check(grown.array_length() == n + 1 and grown.atom_name[-1] == atoms.atom_name[0], "An array built from atoms does not hold them in their order", "stacks: array order")


# ----------------------------------------------------------------------------------------------- 6

FORMATS = [".pdb", ".cif", ".pdbx", ".bcif", ".gro", ".mol", ".sdf", ".sd", ".pdbqt", ".xtc", ".trr", ".dcd", ".netcdf", ".xyz"]
TRAJECTORIES = (".xtc", ".trr", ".dcd", ".netcdf")


def mode_load_save(p):
    suffix = p.pick(FORMATS)
    path = os.path.join(TMP, "structure" + suffix)
    depth = p.pick([0, 0, 1, 2, 3])
    harness.feature("load save", suffix, depth)
    if suffix in (".mol", ".sdf", ".sd", ".pdbqt"):
        atoms, source = btgen.residues(p, lo=1, hi=1, hydrogens=True)
        atoms.set_annotation("charge", np.zeros(atoms.array_length(), dtype=int))
        source.append("atoms.set_annotation('charge', np.zeros(atoms.array_length(), dtype=int))")
    else:
        atoms, source = small_atoms(p, 1, 8)
        if suffix == ".gro" or suffix in TRAJECTORIES or p.bool():
            atoms.box = np.diag([30.0, 40.0, 50.0])
            source.append("atoms.box = np.diag([30.0, 40.0, 50.0])")
    given = atoms if depth == 0 else struc.stack([atoms] * depth)
    if depth:
        given.coord = given.coord + np.arange(depth, dtype=np.float32)[:, None, None]
        source += [f"atoms = struc.stack([atoms] * {depth})", f"atoms.coord = atoms.coord + np.arange({depth}, dtype=np.float32)[:, None, None]"]
    harness.code(*source, f"strucio.save_structure('structure{suffix}', atoms)", f"back = strucio.load_structure('structure{suffix}')", imports=IMPORTS)
    if os.path.exists(path):
        os.remove(path)
    if suffix == ".xyz":
        refused(lambda: strucio.save_structure(path, given), (ValueError,), "A file name with an unknown ending is accepted for saving", "load save: unknown saved")
        refused(lambda: strucio.load_structure(path), (ValueError,), "A file name with an unknown ending is accepted for loading", "load save: unknown loaded")
        return
    if suffix in (".mol", ".sdf", ".sd", ".pdbqt") and depth:
        refused(lambda: strucio.save_structure(path, given), (ValueError,), f"Several models are saved to a {suffix} file, which holds one", "load save: models accepted")
        return
    if suffix in TRAJECTORIES:
        if depth == 0:
            given = struc.stack([atoms])
        strucio.save_structure(path, given)
        refused(lambda: strucio.load_structure(path), (TypeError,), "A trajectory is loaded without a template for its atoms", "load save: no template")
        template = atoms
        if p.bool():
            template = os.path.join(TMP, "template.pdb")
            strucio.save_structure(template, atoms)
        subset = None
        if suffix != ".trr" and p.bool():  # a known crash: TRR files with a choice of atoms
            subset = sorted({p.int(0, atoms.array_length() - 1) for _ in range(p.int(1, 3))})
        back = strucio.load_structure(path, template=template, **({"atom_i": np.array(subset)} if subset is not None else {}))
        want = given.coord if subset is None else given.coord[:, subset]
        check(isinstance(back, struc.AtomArrayStack) and back.coord.shape == want.shape and np.allclose(back.coord, want, atol=0.011), "A trajectory does not load with the coordinates that were saved",
              "load save: trajectory", want.tolist()[:2], back.coord.tolist()[:2])
        names = atoms.atom_name if subset is None else atoms.atom_name[subset]
        check(back.atom_name.tolist() == names.tolist(), "A loaded trajectory does not have the atoms of its template", "load save: trajectory atoms", names.tolist(), back.atom_name.tolist())
        check(back.box is not None and np.allclose(back.box, np.diag([30.0, 40.0, 50.0]), atol=0.01), "A trajectory does not load with the box that was saved", "load save: trajectory box",
              [30.0, 40.0, 50.0], None if back.box is None else back.box[0].tolist(), harness.MID)
        return
    strucio.save_structure(path, given)
    kwargs = {}
    if suffix in (".pdb", ".cif", ".pdbx", ".bcif") and p.bool() and depth > 1:
        kwargs["model"] = p.int(1, depth)
    back = strucio.load_structure(path, **kwargs)
    one = depth <= 1 or "model" in kwargs
    check(type(back) is (struc.AtomArray if one else struc.AtomArrayStack), "A loaded file with one model is not an array, or one with several models is not a stack", "load save: type",
          "AtomArray" if one else "AtomArrayStack", type(back).__name__)
    want = atoms.coord if depth == 0 else given.coord[kwargs["model"] - 1] if "model" in kwargs else given.coord[0] if depth == 1 else given.coord
    if suffix == ".pdbqt":
        heavy = atoms.element != "H"
        check(set(atoms.atom_name[heavy].tolist()) <= set(back.atom_name.tolist()) and back.array_length() <= atoms.array_length(),
              "A molecule does not load from a PDBQT file with all atoms that are not hydrogen", "load save: pdbqt atoms", sorted(atoms.atom_name[heavy].tolist()), sorted(back.atom_name.tolist()))
        return
    tolerance = 0.011 if suffix == ".gro" else 2e-3
    check(back.coord.shape == want.shape and np.allclose(back.coord, want, atol=tolerance), "A structure does not load with the coordinates that were saved", "load save: coordinates",
          want.tolist()[:4], back.coord.tolist()[:4])
    if suffix in (".mol", ".sdf", ".sd"):
        check(back.element.tolist() == atoms.element.tolist() and back.bonds.as_set() == atoms.bonds.as_set(), "A molecule does not load with the elements and bonds that were saved",
              "load save: molecule", (atoms.element.tolist(), sorted(atoms.bonds.as_set())[:8]), (back.element.tolist(), sorted(back.bonds.as_set())[:8]))
    else:
        check(back.atom_name.tolist() == atoms.atom_name.tolist() and back.res_name.tolist() == atoms.res_name.tolist() and back.res_id.tolist() == atoms.res_id.tolist(),
              "A structure does not load with the atom names, residue names and residue numbers that were saved", "load save: annotations",
              (atoms.atom_name.tolist(), atoms.res_name.tolist(), atoms.res_id.tolist()), (back.atom_name.tolist(), back.res_name.tolist(), back.res_id.tolist()))
        if atoms.box is not None:
            check(back.box is not None and np.allclose(back.box, atoms.box, atol=0.01), "A structure does not load with the box that was saved", "load save: box", atoms.box.tolist(),
                  None if back.box is None else back.box.tolist())


# ----------------------------------------------------------------------------------------------- 7

_PEPTIDES: list = []
# The 24 rotations that only swap or flip axes: a copy moved by one of them has exactly the same shape.
TURNS = [m for m in (np.array([[s * (j == perm[i]) for j in range(3)] for i, s in enumerate(signs)], dtype=np.float32) for perm in itertools.permutations(range(3))
                     for signs in itertools.product((1, -1), repeat=3)) if np.linalg.det(m) > 0]


def peptides():
    """Protein chains of Biotite's own test files (first model, amino acids only)."""
    if not _PEPTIDES:
        for parts in (("pdb", "1l2y.bcif"), ("pdb", "1aki.bcif"), ("alphabet", "1ay7.bcif"), ("alphabet", "1mol.bcif"), ("pdb", "1gya.bcif")):
            path = harness.upstream("tests", "structure", "data", *parts)
            if path is not None:
                atoms = pdbx.get_structure(pdbx.BinaryCIFFile.read(path), model=1)
                _PEPTIDES.append((parts[1], atoms[struc.filter_amino_acids(atoms)]))
    return _PEPTIDES


def own_tm_score(distances, length):
    d0 = max(1.24 * max(length - 15, 0) ** (1 / 3) - 1.8, 0.5)
    return float(np.sum(1 / (1 + (distances / d0) ** 2)) / length)


def same_letters(a, b):
    """Two lists of letter sequences are equal, but for one letter that sits on the border of two states."""
    if [len(x) for x in a] != [len(x) for x in b]:
        return False
    return sum(int(np.count_nonzero(x.code != y.code)) for x, y in zip(a, b)) <= 1


def mode_alphabets(p):
    pool = peptides()
    if not pool:
        return
    name, whole = p.pick(pool)
    starts = struc.get_residue_starts(whole, add_exclusive_stop=True)
    count = len(starts) - 1
    size = min(count, p.int(5, 70))
    first = p.int(0, count - size)
    chain = whole[starts[first]:starts[first + size]]
    dropped = []
    if p.int(0, 3) == 3:  # atoms that are missing from the model
        dropped = sorted({p.int(0, chain.array_length() - 1) for _ in range(p.int(1, 4))})
        chain = chain[~np.isin(np.arange(chain.array_length()), dropped)]
    turn = p.pick(TURNS)
    shift = np.array([float(p.int(-40, 40)) for _ in range(3)], dtype=np.float32)
    moved = chain.copy()
    moved.coord = chain.coord @ turn.T + shift
    what = p.pick(["3di", "pb", "clepaps", "tm", "superimpose"])
    harness.code(f"whole = pdbx.get_structure(pdbx.BinaryCIFFile.read('tests/structure/data/.../{name}'), model=1)  # in the source tree of Biotite", "whole = whole[struc.filter_amino_acids(whole)]",
                 "starts = struc.get_residue_starts(whole, add_exclusive_stop=True)", f"chain = whole[starts[{first}]:starts[{first + size}]]",
                 f"chain = chain[~np.isin(np.arange(chain.array_length()), {dropped!r})]", "moved = chain.copy()",
                 f"moved.coord = chain.coord @ np.array({turn.tolist()!r}, dtype=np.float32).T + np.array({shift.tolist()!r}, dtype=np.float32)", f"# checked: {what}", imports=IMPORTS)
    harness.feature("alphabets", what, name, min(size // 10, 4), bool(dropped))
    chain_starts = struc.get_chain_starts(chain, add_exclusive_stop=True)
    lengths = [struc.get_residue_count(chain[a:b]) for a, b in zip(chain_starts[:-1], chain_starts[1:])]
    if what in ("3di", "pb", "clepaps"):
        convert = {"3di": strucalph.to_3di, "pb": strucalph.to_protein_blocks, "clepaps": strucalph.to_clepaps}[what]
        letters, begins = convert(chain)
        check([len(s) for s in letters] == lengths and begins.tolist() == chain_starts[:-1].tolist(), f"The {what} letters are not one for each residue of each chain", f"alphabets: {what} lengths",
              (lengths, chain_starts[:-1].tolist()), ([len(s) for s in letters], begins.tolist()))
        again, _ = convert(moved)
        check(same_letters(letters, again), f"A rotated and shifted copy of a chain has other {what} letters, although its shape is the same", f"alphabets: {what} moved", [str(s) for s in letters],
              [str(s) for s in again])
        if what == "pb" and not dropped and len(lengths) == 1 and size >= 9:
            cut = p.int(1, 2)
            inner_starts = struc.get_residue_starts(chain, add_exclusive_stop=True)
            inner, _ = convert(chain[inner_starts[cut]:inner_starts[size - cut]])
            check(str(inner[0])[2:-2] == str(letters[0])[cut + 2:size - cut - 2], "The Protein Blocks letter of a residue depends on residues that are more than two places away",
                  "alphabets: pb window", str(letters[0])[cut + 2:size - cut - 2], str(inner[0])[2:-2])
        return
    ca = np.where(chain.atom_name == "CA")[0]
    if len(ca) < 3:
        return
    if what == "tm":
        rng = np.random.default_rng(p.int(0, 65535))
        noisy = moved.copy()
        noisy.coord = chain.coord + rng.normal(0, p.pick([0.0, 0.5, 2.0, 8.0]), chain.coord.shape).astype(np.float32)
        option = p.pick(["shorter", "longer", "reference", "fixed", "subject", "mobile", 20, 150, "nope"])
        residues = struc.get_residue_count(chain)
        try:
            got = struc.tm_score(chain, noisy, ca, ca, option)
        except ValueError as e:
            check(option == "nope" and harness.is_refusal(e), "A valid reference length for the TM-score is refused", "alphabets: tm refused", "a score", repr(e))
            return
        check(option != "nope", "An unknown reference length for the TM-score is accepted", "alphabets: tm option", "ValueError", got, harness.LOW)
        length = option if isinstance(option, int) else residues
        want = own_tm_score(np.linalg.norm(chain.coord[ca].astype(float) - noisy.coord[ca].astype(float), axis=-1), length)
        check(abs(got - want) < 1e-4, "The TM-score is not the value of its formula", "alphabets: tm score", want, got)
        same = struc.tm_score(chain, chain, ca, ca, "shorter")
        check(abs(same - len(ca) / residues) < 1e-6, "The TM-score of a chain with itself is not 1 for a complete chain", "alphabets: tm self", len(ca) / residues, same)
        water = chain.copy()
        water.res_name[:] = "HOH"
        refused(lambda: struc.tm_score(chain, water, ca, ca), (ValueError,), "A TM-score is computed for a structure that is not a protein", "alphabets: tm not a protein")
        return
    alphabet = p.pick(["3di", "pb", "3Di", "PB", "nope"])
    rounds = p.pick([float("inf"), 1, 3, 100])
    try:
        transform, fixed_i, mobile_i = struc.superimpose_structural_homologs(chain, moved, alphabet, max_iterations=rounds)
    except ValueError as e:
        if not harness.is_refusal(e):
            raise
        check(alphabet == "nope" or size < 12 or dropped, "A chain is not superimposed on its own rotated copy", "alphabets: superimpose refused", "a superimposition", repr(e), harness.MID)
        return
    check(alphabet != "nope", "An unknown structural alphabet is accepted", "alphabets: superimpose alphabet", "ValueError", priority=harness.LOW)
    check(np.all(chain.atom_name[fixed_i] == "CA") and np.all(moved.atom_name[mobile_i] == "CA"), "The anchors of a superimposition are not CA atoms", "alphabets: anchors", "CA",
          chain.atom_name[fixed_i].tolist()[:8])
    if dropped or len(lengths) != 1 or size < 12:
        return
    fitted = transform.apply(moved)
    check(fixed_i.tolist() == mobile_i.tolist() and len(fixed_i) == len(ca), "A chain and its rotated copy are not paired residue by residue", "alphabets: superimpose pairs", ca.tolist()[:12],
          (fixed_i.tolist()[:12], mobile_i.tolist()[:12]), harness.MID)
    worst = float(np.abs(fitted.coord - chain.coord).max())
    check(worst < 0.01, "A rotated copy of a chain is not superimposed exactly on the original", "alphabets: superimpose", 0.0, worst)


def mode_equality(p):
    """Two objects with the same content are equal, and a change of content makes them unequal."""
    import biotite.sequence as seq
    import biotite.sequence.align as align
    import biotite.structure.io.mol as mol

    size = p.int(1, 4)
    values = [p.int(0, 9) for _ in range(size)]
    texts = [str(v) for v in values]
    dna = seq.NucleotideSequence("".join("ACGT"[v % 4] for v in values) + "AC")
    matrix = align.SubstitutionMatrix.std_nucleotide_matrix()

    def category(v, binary):
        if binary:
            return pdbx.BinaryCIFCategory({"x": np.array(values) + v, "label": np.array(texts)})
        return pdbx.CIFCategory({"x": [value + v for value in values], "label": texts})

    def alignment(v):
        other = seq.NucleotideSequence(str(dna)[: len(dna) - v] if len(dna) - v > 0 else "A")
        return align.align_optimal(dna, other, matrix)[0]

    makers = {
        "CIFData": lambda v: pdbx.CIFData([str(value + v) for value in values]),
        "CIFColumn": lambda v: pdbx.CIFColumn(texts, mask=[v] * size),
        "CIFCategory": lambda v: category(v, False),
        "CIFBlock": lambda v: pdbx.CIFBlock({"cat": category(v, False)}),
        "CIFFile": lambda v: pdbx.CIFFile({"block": pdbx.CIFBlock({"cat": category(v, False)})}),
        "BinaryCIFData": lambda v: pdbx.BinaryCIFData(np.array(values) + v),
        "BinaryCIFColumn": lambda v: pdbx.BinaryCIFColumn(np.array(values), mask=np.full(size, v)),
        "BinaryCIFCategory": lambda v: category(v, True),
        "BinaryCIFBlock": lambda v: pdbx.BinaryCIFBlock({"cat": category(v, True)}),
        "BinaryCIFFile": lambda v: pdbx.BinaryCIFFile({"block": pdbx.BinaryCIFBlock({"cat": category(v, True)})}),
        "FixedPointEncoding": lambda v: pdbx.FixedPointEncoding(factor=10 + v),
        "encoding kinds": lambda v: pdbx.RunLengthEncoding() if v else pdbx.DeltaEncoding(),
        "Metadata": lambda v: mol.Metadata({"key": str(values[0] + v)}),
        "SDRecord": lambda v: mol.SDRecord(metadata={"key": str(values[0] + v)}),
        "SDFile": lambda v: mol.SDFile({"mol": mol.SDRecord(metadata={"key": str(values[0] + v)})}),
        "SubstitutionMatrix": lambda v: align.SubstitutionMatrix(matrix.get_alphabet1(), matrix.get_alphabet2(), matrix.score_matrix() + v),
        "Alignment": alignment,
        "SequenceProfile": lambda v: seq.SequenceProfile.from_alignment(alignment(v)),
        "KmerAlphabet": lambda v: align.KmerAlphabet(dna.alphabet, 2 + v),
        "spaced KmerAlphabet": lambda v: align.KmerAlphabet(dna.alphabet, 3, spacing=[0, 1, 2 + v]),
        "RigidTransformation": lambda v: struc.RigidTransformation(np.eye(3), np.array(values[:1] * 2 + [v], dtype=float)),
        "Feature": lambda v: seq.Feature("gene", [seq.Location(1 + values[0], 20 + v)], {"note": texts[0]}),
        "Annotation": lambda v: seq.Annotation([seq.Feature("gene", [seq.Location(1, 5 + v)])]),
        "LetterAlphabet": lambda v: seq.LetterAlphabet("ABC" + "D" * v),
    }
    name = p.pick(sorted(makers))
    harness.feature("equality", name)
    harness.note("equality", dict(kind=name, values=values))
    harness.code(f"# two {name} objects built from the same content ({values}), and one built from changed content")
    make = makers[name]
    first, same, changed = make(0), make(0), make(1)
    why = ("Code compares these objects to decide whether a file or a result changed. Equal content that compares unequal, or changed content that compares equal, makes "
           "such a decision wrong without an error.")
    harness.check(bool(first == same) and not bool(first != same), f"Two {name} objects with the same content are not equal", check=f"equality: same content is equal ({name})",
                  expected=True, got=False, why=why)
    harness.check(not bool(first == changed), f"Two {name} objects with different content are equal", check=f"equality: changed content is unequal ({name})",
                  expected=False, got=True, why=why)
    for foreign in (None, 3, "text", [first]):
        with harness.rejects(strict=True) as r:
            verdict = first == foreign
        harness.check(r.ok and not bool(verdict), f"A {name} object is equal to an object of another kind, or the comparison fails", check="equality: another kind is unequal",
                      expected=False, got=repr(foreign), why=why)
    if name in ("CIFCategory", "CIFBlock"):
        return  # a category or block alone has no name, so it has no text form
    text = str(first)
    harness.check(isinstance(text, str) and isinstance(repr(first), str), f"A {name} object has no text form", check="equality: text form", expected="text", got=type(text).__name__, why=why)
    if name == "Feature":
        harness.check((first < changed) != (first > changed) or first == changed, "The order of two features is not one of before and after", check="equality: features have one order",
                      expected="one of < and >", got=(first < changed, first > changed), why=why)
    if name in ("CIFFile", "Metadata"):  # a block or category alone has no name to write; a record without atoms gains an empty table
        again = type(first).deserialize(first.serialize())
        harness.check(again == first, f"A {name} object is not equal to itself after it is written and read", check=f"equality: written and read ({name})",
                      expected=str(first.serialize())[:200], got=str(again.serialize())[:200], why=why)


MODES = [mode_assembly, mode_unit_cell, mode_pdb_records, mode_cif_fields, mode_stacks, mode_load_save, mode_alphabets, mode_equality]

if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(len(MODES)))
