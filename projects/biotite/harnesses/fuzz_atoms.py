#!/usr/bin/env python3
"""Fuzz Biotite's atom arrays and stacks, and the residue, chain and filter functions on them.

Each input is a small structure with free-form annotations (insertion codes, repeated residue
numbers, several chains) and a few operations. The references are plain Python lists and loops.
Checks:

1. Indexing, concatenating, stacking, repeating, copying and pickling keep every atom's data and bonds.
2. Residue and chain starts, counts, positions, masks and iteration agree with a loop over the atoms.
3. Filters, duplicate and continuity checks, element and name inference equal their definitions.
"""

import copy
import pickle

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc
    import biotite.structure.info as info

    btgen.use_ccd()

IMPORTS = btgen.IMPORTS
WHY = "Every selection and per-residue result goes through these functions, so a mistake silently moves data to another atom."


def same(a, b, summary, check, **kw):
    diff = btgen.differences(a, b, **kw)
    harness.check(not diff, summary, check=check, expected="no difference", got=diff, why=WHY)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.int(0, 5)
    atoms, src = btgen.atoms(p, 1, 12, with_bonds=p.bool(), sorted_chains=p.bool())
    harness.code(*src, imports=IMPORTS)
    if p.bool():
        n = atoms.array_length()
        atoms.set_annotation("b_factor", np.array([float(p.int(0, 99)) for _ in range(n)]))
        harness.code(f"atoms.set_annotation('b_factor', {btgen.lit(atoms.b_factor)})")
    [indexing, joining, segments, segments, filters, inference][mode](p, atoms)


def rows(a):
    names = sorted(a.get_annotation_categories())
    return [tuple(a.get_annotation(k)[i].item() for k in names) + tuple(a.coord[..., i, :].ravel().tolist()) for i in range(a.array_length())]


def bond_rows(a):
    return None if a.bonds is None else {tuple(map(int, r)) for r in a.bonds.as_array()}


def draw_index(p, n):
    kind = p.int(0, 3)
    if kind == 0:
        s = slice(p.int(-n, n), p.int(-n, n), p.pick([None, 1, 2, -1]))
        return s, f"slice({s.start}, {s.stop}, {s.step})"
    if kind == 1:
        m = np.array([p.bool() for _ in range(n)])
        return m, f"np.array({m.tolist()})"
    if kind == 2:
        keep = sorted({p.int(0, n - 1) for _ in range(p.int(0, n))}, reverse=p.bool())
        return np.array(keep, dtype=int), f"np.array({keep}, dtype=int)"
    keep = sorted({p.int(-n, -1) for _ in range(p.int(1, n))})
    return keep, repr(keep)


def indexing(p, atoms):
    n = atoms.array_length()
    index, src = draw_index(p, n)
    harness.code(f"index = {src}", "print(atoms[index])")
    before = rows(atoms)
    part = atoms[index]
    kept = np.arange(n)[index].tolist()
    harness.check(rows(part) == [before[i] for i in kept], "Indexing an atom array gives other atoms", check="index: atoms", expected=[before[i] for i in kept], got=rows(part), why=WHY)
    if atoms.bonds is not None:
        place = {o: k for k, o in enumerate(kept)}
        want = {(min(place[i], place[j]), max(place[i], place[j]), t) for i, j, t in bond_rows(atoms) if i in place and j in place}
        harness.check(bond_rows(part) == want, "Indexing an atom array gives other bonds", check="index: bonds", expected=sorted(want), got=sorted(bond_rows(part)), why=WHY)
    depth = p.int(1, 3)
    models = []
    for k in range(depth):
        m = atoms.copy()
        m.coord = m.coord + k
        models.append(m)
    stack = struc.stack(models)
    harness.code(f"models = [atoms.copy() for _ in range({depth})]", "for k, m in enumerate(models): m.coord = m.coord + k", "stack = struc.stack(models)", "print(stack[..., index])", "print(stack[0])")
    k = p.int(-depth, depth - 1)
    same(models[k], stack[k], "A model of a stack differs from the array that was stacked", "stack: model", with_bonds=True)
    same(models[k][index], stack[..., index][k], "Indexing the atoms of a stack differs from indexing its models", "stack: atoms of every model", with_bonds=True)
    same(models[k][index], stack[k, index], "Indexing a stack by model and atoms differs from indexing in two steps", "stack: model and atoms", with_bonds=True)
    j = p.int(-n, n - 1)
    atom = atoms[j]
    harness.check(atom.coord.tolist() == atoms.coord[j].tolist() and all(atom._annot[c] == atoms.get_annotation(c)[j] for c in atoms.get_annotation_categories()),
                  "An atom of an atom array has other data than the array", check="index: single atom", expected=before[j], got=str(atom), why=WHY)
    again = struc.array([atoms[i] for i in range(n)])
    same(atoms, again, "An array built from the atoms of an array differs from it", "array of atoms")
    twin = p.pick([copy.copy, copy.deepcopy, lambda a: a.copy(), lambda a: pickle.loads(pickle.dumps(a))])(atoms)
    same(atoms, twin, "A copy of an atom array differs from it", "copy", with_bonds=True)
    harness.check(twin == atoms, "A copy of an atom array does not compare equal", check="copy: ==", why=WHY)
    if n:
        twin = atoms.copy()
        twin.coord[0] += 1
        twin.res_id[0] += 1
        harness.check(rows(atoms) == before, "Changing a copy of an atom array changes the original", check="copy is independent", expected=before[0], got=rows(atoms)[0], why=WHY)


def joining(p, atoms):
    other, src = btgen.atoms(p, 1, 6, with_bonds=p.bool())
    harness.code("first = atoms", *src, "second = atoms", "print(first + second)", "print(struc.concatenate([first, second, first]))")
    joined = atoms + other if p.bool() else struc.concatenate([atoms, other])
    n, m = atoms.array_length(), other.array_length()
    harness.check(joined.array_length() == n + m, "Concatenated atom arrays have the wrong length", check="concatenate: length", expected=n + m, got=joined.array_length(), why=WHY)
    same(atoms, joined[:n], "Concatenating changes the first atom array", "concatenate: first part")
    same(other, joined[n:], "Concatenating changes the second atom array", "concatenate: second part")
    if atoms.bonds is not None or other.bonds is not None:
        want = {*(bond_rows(atoms) or set()), *((i + n, j + n, t) for i, j, t in (bond_rows(other) or set()))}
        harness.check(bond_rows(joined) == want, "Concatenating changes the bonds", check="concatenate: bonds", expected=sorted(want), got=sorted(bond_rows(joined)), why=WHY)
    times = p.int(1, 3)
    coord = np.stack([atoms.coord + 10 * k for k in range(times)])
    harness.code(f"print(struc.repeat(first, np.stack([first.coord + 10 * k for k in range({times})])))")
    many = struc.repeat(atoms, coord)
    for k in range(times):
        part = many[k * n: (k + 1) * n]
        want = atoms.copy()
        want.coord = coord[k]
        same(want, part, "repeat() gives a copy with other data", "repeat", with_bonds=True)
    # the text of a structure names its atoms in order
    text = str(atoms).splitlines()
    harness.check(len(text) == n, "str() of an atom array does not have one line for each atom", check="str: lines", expected=n, got=len(text), why=WHY, priority=harness.LOW)
    hits = struc.filter_intersection(atoms, other)
    keys = ["chain_id", "res_id", "ins_code", "res_name", "hetero", "atom_name", "element"]
    if "b_factor" not in atoms.get_annotation_categories():
        theirs = {tuple(other.get_annotation(k)[i].item() for k in keys) for i in range(m)}
        want = [tuple(atoms.get_annotation(k)[i].item() for k in keys) in theirs for i in range(n)]
        harness.code("print(struc.filter_intersection(first, second))")
        harness.check(hits.tolist() == want, "filter_intersection selects other atoms than both structures have", check="filter_intersection", expected=want, got=hits.tolist(), why=WHY)


def loop_starts(atoms, keys):
    n = atoms.array_length()
    # by its documentation, a chain also starts where the residue number goes down
    down = keys == ["chain_id"]
    return [i for i in range(n) if i == 0 or any(atoms.get_annotation(k)[i] != atoms.get_annotation(k)[i - 1] for k in keys) or down and atoms.res_id[i] < atoms.res_id[i - 1]]


def segments(p, atoms):
    n = atoms.array_length()
    chain = p.bool()
    word = "chain" if chain else "residue"
    keys = ["chain_id"] if chain else ["chain_id", "res_id", "ins_code"]
    starts = loop_starts(atoms, keys)
    f = lambda name: getattr(struc, name)  # noqa: E731
    harness.code(f"print(struc.get_{word}_starts(atoms), struc.get_all_{word}_positions(atoms))")
    got = f(f"get_{word}_starts")(atoms).tolist()
    harness.check(got == starts, f"get_{word}_starts gives the wrong atoms", check=f"{word}: starts", expected=starts, got=got, why=WHY)
    got = f(f"get_{word}_starts")(atoms, add_exclusive_stop=True).tolist()
    harness.check(got == starts + [n], f"get_{word}_starts with the stop gives the wrong atoms", check=f"{word}: starts and stop", expected=starts + [n], got=got, why=WHY)
    harness.check(f(f"get_{word}_count")(atoms) == len(starts), f"get_{word}_count is wrong", check=f"{word}: count", expected=len(starts), got=f(f"get_{word}_count")(atoms), why=WHY)
    position = [sum(s <= i for s in starts) - 1 for i in range(n)]
    got = f(f"get_all_{word}_positions")(atoms).tolist()
    harness.check(got == position, f"get_all_{word}_positions is wrong", check=f"{word}: all positions", expected=position, got=got, why=WHY)
    index = [p.int(0, n - 1) for _ in range(p.pick([1, 3, n, n + 2]))]
    harness.code(f"index = np.array({index})", f"print(struc.get_{word}_positions(atoms, index), struc.get_{word}_starts_for(atoms, index), struc.get_{word}_masks(atoms, index))")
    got = f(f"get_{word}_positions")(atoms, np.array(index)).tolist()
    harness.check(got == [position[i] for i in index], f"get_{word}_positions is wrong", check=f"{word}: positions", expected=[position[i] for i in index], got=got, why=WHY)
    got = f(f"get_{word}_starts_for")(atoms, np.array(index)).tolist()
    harness.check(got == [starts[position[i]] for i in index], f"get_{word}_starts_for is wrong", check=f"{word}: starts for", expected=[starts[position[i]] for i in index], got=got, why=WHY)
    got = f(f"get_{word}_masks")(atoms, np.array(index)).tolist()
    want = [[position[j] == position[i] for j in range(n)] for i in index]
    harness.check(got == want, f"get_{word}_masks is wrong", check=f"{word}: masks", expected=want, got=got, why=WHY)
    parts = list(f(f"{word}_iter")(atoms))
    bounds = starts + [n]
    harness.check(len(parts) == len(starts) and all(rows(x) == rows(atoms)[a:b] for x, a, b in zip(parts, bounds, bounds[1:])), f"{word}_iter gives other atoms", check=f"{word}: iteration",
                  expected=np.diff(bounds).tolist(), got=[x.array_length() for x in parts], why=WHY)
    values = np.array([float(p.int(-5, 5)) for _ in range(n)])
    got = np.asarray(f(f"apply_{word}_wise")(atoms, values, np.sum)).tolist()
    want = [float(values[a:b].sum()) for a, b in zip(bounds, bounds[1:])]
    harness.code(f"values = {btgen.lit(values)}", f"print(struc.apply_{word}_wise(atoms, values, np.sum))")
    harness.check(got == want, f"apply_{word}_wise gives the wrong values", check=f"{word}: apply", expected=want, got=got, why=WHY)
    got = np.asarray(f(f"apply_{word}_wise")(atoms, atoms.coord.astype(float), np.mean, axis=0))
    want = np.array([atoms.coord[a:b].astype(float).mean(0) for a, b in zip(bounds, bounds[1:])])
    harness.check(np.allclose(got, want), f"apply_{word}_wise along an axis gives the wrong values", check=f"{word}: apply with axis", expected=want.tolist(), got=got.tolist(), why=WHY)
    spread = f(f"spread_{word}_wise")(atoms, np.arange(len(starts))).tolist()
    harness.check(spread == position, f"spread_{word}_wise gives a value to the wrong atoms", check=f"{word}: spread", expected=position, got=spread, why=WHY)
    if not chain:
        ids, names = struc.get_residues(atoms)
        want = ([int(atoms.res_id[s]) for s in starts], [str(atoms.res_name[s]) for s in starts])
        harness.check((ids.tolist(), names.tolist()) == want, "get_residues gives the wrong residues", check="get_residues", expected=want, got=(ids.tolist(), names.tolist()), why=WHY)
        restart = p.bool()
        harness.code(f"print(struc.create_continuous_res_ids(atoms, restart_each_chain={restart}))")
        got = struc.create_continuous_res_ids(atoms, restart_each_chain=restart).tolist()
        first = [max(s for s in loop_starts(atoms, ["chain_id"]) if s <= i) for i in range(n)]
        want = [position[i] - (position[first[i]] if restart else 0) + 1 for i in range(n)]
        harness.check(got == want, "create_continuous_res_ids does not count the residues", check="continuous residue ids", expected=want, got=got, why=WHY)


SOLVENT = {"HOH", "DOD", "SOL", "WAT", "H2O", "TIP3", "TIP4", "TIP5"}


def filters(p, atoms):
    n = atoms.array_length()
    harness.code("print(struc.filter_solvent(atoms), struc.filter_heavy(atoms), struc.filter_amino_acids(atoms), struc.check_duplicate_atoms(atoms), struc.check_res_id_continuity(atoms))")
    aa, nuc, sugar = set(info.amino_acid_names()), set(info.nucleotide_names()), set(info.carbohydrate_names())
    canonical = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO PYL SER THR TRP TYR VAL SEC".split())
    cases = {
        "filter_solvent": [r in SOLVENT for r in atoms.res_name],
        "filter_heavy": [e not in ("H", "D") for e in atoms.element],
        "filter_amino_acids": [r in aa for r in atoms.res_name],
        "filter_nucleotides": [r in nuc for r in atoms.res_name],
        "filter_carbohydrates": [r in sugar for r in atoms.res_name],
        "filter_canonical_amino_acids": [r in canonical for r in atoms.res_name],
        "filter_canonical_nucleotides": [r in {"A", "DA", "G", "DG", "C", "DC", "U", "DT"} for r in atoms.res_name],
        "filter_peptide_backbone": [r in aa and a in ("N", "CA", "C") for r, a in zip(atoms.res_name, atoms.atom_name)],
    }
    for name, want in cases.items():
        got = getattr(struc, name)(atoms).tolist()
        harness.check(got == want, f"{name} selects the wrong atoms", check=name, expected=want, got=got, why=WHY)
    kind, least = p.pick([("peptide", aa), ("nucleotide", nuc), ("carbohydrate", sugar)]), harness.setting("min_size", p.pick([2, 1, 3]), 2)
    member = cases[{"peptide": "filter_amino_acids", "nucleotide": "filter_nucleotides", "carbohydrate": "filter_carbohydrates"}[kind[0]]]
    # a polymer is a run of such residues with consecutive numbers in one chain
    runs, residue_starts = [], set(loop_starts(atoms, ["chain_id", "res_id", "ins_code"]))
    for i in range(n):
        if not member[i]:
            continue
        joined = i > 0 and member[i - 1] and atoms.chain_id[i] == atoms.chain_id[i - 1] and atoms.res_id[i] - atoms.res_id[i - 1] in (0, 1)
        if joined:
            runs[-1].append(i)
        else:
            runs.append([i])
    want = [False] * n
    for run in runs:
        if 1 + sum(i in residue_starts for i in run[1:]) >= least:
            for i in run:
                want[i] = True
    harness.code(f"print(struc.filter_polymer(atoms, min_size={least}, pol_type={kind[0]!r}))")
    got = struc.filter_polymer(atoms, min_size=least, pol_type=kind[0]).tolist()
    harness.check(got == want, "filter_polymer selects other atoms than the runs of connected residues", check="filter_polymer", expected=want, got=got, why=WHY)
    names = sorted(atoms.get_annotation_categories())
    seen, want = set(), []
    for i in range(n):
        key = tuple(atoms.get_annotation(k)[i].item() for k in names)
        if key in seen:
            want.append(i)
        seen.add(key)
    got = struc.check_duplicate_atoms(atoms).tolist()
    harness.check(got == want, "check_duplicate_atoms gives the wrong atoms", check="check_duplicate_atoms", expected=want, got=got, why=WHY)
    want = [i for i in range(1, n) if atoms.res_id[i] - atoms.res_id[i - 1] not in (0, 1)]
    got = struc.check_res_id_continuity(atoms).tolist()
    harness.check(got == want, "check_res_id_continuity gives the wrong atoms", check="check_res_id_continuity", expected=want, got=got, why=WHY)
    d = np.linalg.norm(np.diff(atoms.coord.astype(float), axis=0), axis=1)
    if not ((np.abs(d - 1.2) < 1e-4) | (np.abs(d - 1.8) < 1e-4)).any():
        want = [i + 1 for i, x in enumerate(d) if not 1.2 <= x <= 1.8]
        got = struc.check_linear_continuity(atoms).tolist()
        harness.check(got == want, "check_linear_continuity gives the wrong atoms", check="check_linear_continuity", expected=want, got=got, why=WHY)
    ids = np.array([p.pick([".", "?", "A", "B", " ", "1"]) for _ in range(n)])
    occ = np.array([p.pick([1.0, 0.5, 0.25, 0.75]) for _ in range(n)])
    harness.code(f"ids, occupancy = {btgen.lit(ids)}, {btgen.lit(occ)}", "print(struc.filter_first_altloc(atoms, ids), struc.filter_highest_occupancy_altloc(atoms, ids, occupancy))")
    bounds = loop_starts(atoms, ["chain_id", "res_id", "ins_code"]) + [n]
    first, best = [], []
    for a, b in zip(bounds, bounds[1:]):
        named = [i for i in range(a, b) if ids[i].isalnum()]
        total = {x: sum(occ[i] for i in named if ids[i] == x) for x in sorted({ids[i] for i in named})}
        x, y = (ids[named[0]], max(total, key=lambda k: total[k])) if named else (None, None)
        first += [i not in named or ids[i] == x for i in range(a, b)]
        best += [i not in named or ids[i] == y for i in range(a, b)]
    got = struc.filter_first_altloc(atoms, ids).tolist()
    harness.check(got == first, "filter_first_altloc keeps the wrong atoms", check="filter_first_altloc", expected=first, got=got, why=WHY)
    got = struc.filter_highest_occupancy_altloc(atoms, ids, occ).tolist()
    harness.check(got == best, "filter_highest_occupancy_altloc keeps the wrong atoms", check="filter_highest_occupancy_altloc", expected=best, got=got, why=WHY)


def inference(p, atoms):
    n = atoms.array_length()
    elements = [p.pick(["C", "N", "O", "H", "S", "P"]) for _ in range(n)]
    atoms.element = np.array(elements, dtype="U2")
    harness.code(f"atoms.element = np.array({elements!r}, dtype='U2')", "atoms.atom_name = struc.create_atom_names(atoms)", "print(atoms.atom_name, struc.infer_elements(atoms))")
    names = struc.create_atom_names(atoms)
    harness.check(len(set(names.tolist())) == n, "create_atom_names gives two atoms the same name", check="atom names: unique", got=names.tolist(), why=WHY)
    atoms.atom_name = names
    got = struc.infer_elements(atoms).tolist()
    harness.check(got == elements, "infer_elements does not recover the elements from the names that create_atom_names gives", check="infer_elements", expected=elements, got=got, why=WHY)
    name = p.pick(btgen.RESIDUES)
    r = info.residue(name)
    order = list(range(r.array_length()))
    np.random.default_rng(p.int(0, 255)).shuffle(order)
    order = order[: p.int(1, len(order))]
    mixed = r[np.array(order)]
    harness.code("import biotite.structure.info as info", f"r = info.residue({name!r})[np.array({order})]", "print(r[info.standardize_order(r)].atom_name)")
    got = mixed[info.standardize_order(mixed)].atom_name.tolist()
    want = [a for a in r.atom_name.tolist() if a in set(mixed.atom_name.tolist())]
    harness.check(got == want, "standardize_order does not put the atoms in the order of the dictionary", check="standardize_order", expected=want, got=got, why=WHY)
    weight = float(info.mass(r))
    total = sum(float(info.mass(e, is_residue=False)) for e in r.element)
    harness.check(abs(weight - total) < 1e-2, "The mass of a residue is not the sum of its atoms", check="mass", expected=total, got=weight, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(6))
