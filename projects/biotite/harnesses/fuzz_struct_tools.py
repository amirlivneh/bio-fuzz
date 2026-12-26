#!/usr/bin/env python3
"""Fuzz Biotite's structure analysis on parts of real structures, with motions that must not matter.

Each input picks a structure of Biotite's test data, a part of it, a motion and an analysis. Checks:

1. Hydrogen bonds, base pairs, stacking, secondary structure, structure alphabets, rings and surfaces
   are the same after the structure is turned (by quarter turns, which are exact in floating point).
2. Superposition undoes any rotation and translation, and a structure has TM-score 1 with itself.
3. Hydrogen bonds and base pairs have the elements and residues that their definitions ask for.
4. ``infer_bond_types`` gives a molecule of the Chemical Component Dictionary its valences back, after its bond types were removed.
5. Breaks of the backbone, atoms outside the box and the glycosidic angle of nucleotides follow their definitions.
"""

import functools

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc
    import biotite.structure.alphabet as strucalph
    import biotite.structure.io.pdbx as pdbx

    btgen.use_ccd()

IMPORTS = [*btgen.IMPORTS, "import biotite.structure.alphabet as strucalph", "import biotite.structure.io.pdbx as pdbx"]
WHY = "The result must depend on the structure, not on where it lies in space."
PROTEIN = ["pdb/1l2y.bcif", "pdb/1gya.bcif", "pdb/1aki.bcif", "pdb/1dix.bcif", "alphabet/1mol.bcif", "alphabet/1ay7.bcif", "homologs/1hml.bcif", "homologs/3lzm.bcif", "pdb/1igy.bcif"]
NUCLEIC = ["base_pairs/1bna.cif", "base_pairs/1qxb.cif", "pdb/4p5j.bcif", "base_pairs/1gid.cif"]
TURNS = [np.eye(3), np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]), np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]]), np.array([[-1.0, 0, 0], [0, -1, 0], [0, 0, 1]])]


@functools.lru_cache(maxsize=None)
def load(name):
    root = harness.upstream("tests", "structure", "data")
    file = (pdbx.BinaryCIFFile if name.endswith(".bcif") else pdbx.CIFFile).read(root / name)
    return pdbx.get_structure(file, model=1, include_bonds=True)


def part(p, names, most=60):
    """A run of residues of a real structure."""
    name = p.pick(names)
    a = load(name)
    starts = struc.get_residue_starts(a, add_exclusive_stop=True)
    k = p.int(0, len(starts) - 2)
    size = p.pick([most, 20, 5, 1])
    lo, hi = int(starts[k]), int(starts[min(k + size, len(starts) - 1)])
    kind = "BinaryCIFFile" if name.endswith(".bcif") else "CIFFile"
    harness.code(f"file = pdbx.{kind}.read('tests/structure/data/{name}')  # from the Biotite repository", f"atoms = pdbx.get_structure(file, model=1, include_bonds=True)[{lo}:{hi}]", imports=IMPORTS)
    return a[lo:hi]


def turned(p, atoms):
    k = p.int(1, len(TURNS) - 1)
    b = atoms.copy()
    b.coord = (atoms.coord @ TURNS[k].T).astype(np.float32)
    harness.code("turned = atoms.copy()", f"turned.coord = atoms.coord @ np.array({TURNS[k].T.tolist()}, dtype=np.float32)")
    return b


def test_one_input(data: bytes) -> None:
    if harness.upstream("tests", "structure", "data") is None:
        return
    p = harness.Params(data)
    [hbonds, pairs, secondary, superposition, chemistry, surface, sequence, homologs, bond_orders, backbone][p.int(0, 9)](p)


def equal(a, b, what, call):
    harness.code(f"print({call.format('atoms')}, {call.format('turned')})")
    harness.check(a == b, f"{what} changes when the structure is turned", check=f"{what}: turned", expected=a, got=b, why=WHY)


def hbonds(p):
    atoms = part(p, ["pdb/1l2y.bcif", "pdb/1gya.bcif", "pdb/4p5j.bcif"])
    dist, angle = harness.setting("cutoff_dist", p.pick([2.5, 2.0, 3.5]), 2.5), harness.setting("cutoff_angle", p.pick([120, 90, 150]), 120)
    call = f"struc.hbond({{}}, cutoff_dist={dist}, cutoff_angle={angle})"
    rows = lambda a: sorted(map(tuple, struc.hbond(a, cutoff_dist=dist, cutoff_angle=angle).tolist()))  # noqa: E731
    got = rows(atoms)
    equal(got, rows(turned(p, atoms)), "hbond", call)
    bonded = atoms.bonds.as_set()
    pairs_ = {(i, j) for i, j, _ in bonded} | {(j, i) for i, j, _ in bonded}
    for d, h, a in got:
        ok = atoms.element[d] in ("O", "N", "S") and atoms.element[a] in ("O", "N", "S") and atoms.element[h] == "H" and d != a and (d, h) in pairs_
        ok = ok and struc.distance(atoms[h], atoms[a]) <= dist + 1e-4 and np.rad2deg(struc.angle(atoms[d], atoms[h], atoms[a])) >= angle - 1e-2
        harness.check(bool(ok), "hbond gives a bond that does not meet its own cutoffs", check="hbond: definition", expected=(dist, angle), got=(d, h, a), why=WHY)
    n = atoms.array_length()
    first = np.arange(n) < p.int(0, n)
    harness.code(f"first = np.arange({n}) < {int(first.sum())}", "print(struc.hbond(atoms, first, ~first))")
    cross = sorted(map(tuple, struc.hbond(atoms, first, ~first, cutoff_dist=dist, cutoff_angle=angle).tolist()))
    want = [x for x in got if first[x[0]] != first[x[2]] and first[x[0]] == first[x[1]]]
    harness.check(cross == want, "hbond between two selections differs from the bonds of the whole structure", check="hbond: selections", expected=want, got=cross, why=WHY)
    if p.bool() and (atoms.element == "H").any():
        bare = atoms.copy()
        bare.bonds = None
        harness.code("bare = atoms.copy()", "bare.bonds = None", f"print({call.format('bare')})")
        with harness.rejects(strict=True) as r:
            by_distance = rows(bare)
        if r.ok:
            harness.check(by_distance == got, "hbond finds other bonds when the hydrogens are found by distance instead of the bond list", check="hbond: without a bond list",
                          expected=got[:12], got=by_distance[:12], why=WHY)


def pairs(p):
    atoms = part(p, NUCLEIC, 40)
    b = turned(p, atoms)
    found = struc.base_pairs(atoms)
    equal(sorted(map(tuple, found.tolist())), sorted(map(tuple, struc.base_pairs(b).tolist())), "base_pairs", "struc.base_pairs({})")
    starts = set(struc.get_residue_starts(atoms).tolist())
    harness.check(all(i in starts and j in starts and i != j for i, j in found.tolist()), "base_pairs gives an atom that does not start a residue", check="base_pairs: residues", got=found.tolist(), why=WHY)
    equal(sorted(map(tuple, struc.base_stacking(atoms).tolist())), sorted(map(tuple, struc.base_stacking(b).tolist())), "base_stacking", "struc.base_stacking({})")
    with harness.rejects(struc.BadStructureError):  # a pair that was found without hydrogen atoms has no edge
        equal(struc.base_pairs_edge(atoms, found).tolist(), struc.base_pairs_edge(b, found).tolist(), "base_pairs_edge", "struc.base_pairs_edge({0}, struc.base_pairs({0}))")
        equal(struc.base_pairs_glycosidic_bond(atoms, found).tolist(), struc.base_pairs_glycosidic_bond(b, found).tolist(), "base_pairs_glycosidic_bond", "struc.base_pairs_glycosidic_bond({0}, struc.base_pairs({0}))")
        flipped = struc.base_pairs_edge(atoms, found[:, ::-1])[:, ::-1]
        harness.check(np.array_equal(flipped, struc.base_pairs_edge(atoms, found)), "base_pairs_edge depends on the order of the two bases", check="base_pairs_edge: order", why=WHY)
    text = struc.dot_bracket_from_structure(atoms)
    harness.check(all(len(t) == struc.get_residue_count(atoms) for t in text), "dot_bracket_from_structure has another length than the strand", check="dot_bracket: length", expected=struc.get_residue_count(atoms),
                  got=[len(t) for t in text], why=WHY)


def secondary(p):
    atoms = part(p, PROTEIN)
    atoms = atoms[struc.filter_amino_acids(atoms)]
    if not atoms.array_length():
        return
    harness.code("atoms = atoms[struc.filter_amino_acids(atoms)]")
    b = turned(p, atoms)
    sse = struc.annotate_sse(atoms)
    equal([int(x) for x in sse], [int(x) for x in struc.annotate_sse(b)], "annotate_sse", "struc.annotate_sse({})")
    harness.check(len(sse) == struc.get_residue_count(atoms), "annotate_sse has another length than the structure", check="annotate_sse: length", expected=struc.get_residue_count(atoms), got=len(sse), why=WHY)
    for name in ("to_protein_blocks", "to_clepaps"):  # the network behind to_3di rounds, so it is not compared here
        f = getattr(strucalph, name)
        equal([str(s) for s in f(atoms)[0]], [str(s) for s in f(b)[0]], name, f"strucalph.{name}({{}})[0]")
    if p.int(0, 3) == 3:
        got = [len(s) for s in strucalph.to_3di(atoms)[0]]
        ends = struc.get_chain_starts(atoms, add_exclusive_stop=True)
        want = [struc.get_residue_count(atoms[i:j]) for i, j in zip(ends, ends[1:])]
        harness.code("print([len(s) for s in strucalph.to_3di(atoms)[0]])")
        harness.check(got == want, "to_3di has another length than the chain", check="to_3di: length", expected=want, got=got, why=WHY)
    phi, psi, omega = struc.dihedral_backbone(atoms)
    for name, x, y in zip(("phi", "psi", "omega"), (phi, psi, omega), struc.dihedral_backbone(b)):
        close = np.array_equal(np.isnan(x), np.isnan(y)) and np.nanmax(np.abs(np.sin((x - y) / 2)), initial=0) < 2e-3
        harness.check(bool(close), f"The backbone angle {name} changes when the structure is turned", check="dihedral_backbone: turned", expected=x.tolist(), got=y.tolist(), why=WHY)


def superposition(p):
    atoms = part(p, PROTEIN, 40)
    R, t = btgen.rotation(p), np.array([p.float(-100, 100) for _ in range(3)])
    moved = atoms.copy()
    moved.coord = (atoms.coord.astype(float) @ R.T + t).astype(np.float32)
    harness.code("moved = atoms.copy()", f"moved.coord = (atoms.coord.astype(float) @ np.array({R.T.tolist()}) + np.array({t.tolist()})).astype(np.float32)")
    n = atoms.array_length()
    size = float(np.abs(atoms.coord).max() + 100)
    if n >= 4:
        harness.code("print(struc.rmsd(atoms, struc.superimpose(atoms, moved).apply(moved)))")
        T = struc.superimpose(atoms, moved)
        r = float(struc.rmsd(atoms, T.apply(moved)))
        harness.check(r < 1e-5 * size + 1e-3, "superimpose does not undo a rotation and translation", check="superimpose: undo", expected=0.0, got=r, why=WHY)
        det = float(np.linalg.det(T.rotation[0] if T.rotation.ndim == 3 else T.rotation))
        harness.check(abs(det - 1) < 1e-3, "superimpose gives a mirror image", check="superimpose: rotation", expected=1.0, got=det, why=WHY)
    ca = atoms[(atoms.atom_name == "CA") & (atoms.element == "C") & struc.filter_amino_acids(atoms)]
    if ca.array_length() < 5:
        return
    k = ca.array_length()
    harness.code("ca = atoms[(atoms.atom_name == 'CA') & (atoms.element == 'C') & struc.filter_amino_acids(atoms)]", f"print(struc.tm_score(ca, ca, np.arange({k}), np.arange({k})))")
    score = float(struc.tm_score(ca, ca, np.arange(k), np.arange(k)))
    harness.check(abs(score - 1) < 1e-5, "The TM-score of a structure with itself is not 1", check="tm_score: itself", expected=1.0, got=score, why=WHY)
    keep = p.int(3, k)
    score = float(struc.tm_score(ca, ca[:keep], np.arange(keep), np.arange(keep), reference_length="reference"))
    harness.check(abs(score - keep / k) < 1e-5, "The TM-score of a part is not its share of the reference", check="tm_score: part", expected=keep / k, got=score, why=WHY)


def chemistry(p):
    atoms = part(p, PROTEIN + NUCLEIC, 20)
    b = turned(p, atoms)
    rings = lambda a: sorted(sorted(map(int, r)) for r in struc.find_aromatic_rings(a))  # noqa: E731
    equal(rings(atoms), rings(b), "find_aromatic_rings", "struc.find_aromatic_rings({})")
    key = lambda out: sorted((sorted(map(int, x)), sorted(map(int, y)), int(k)) for x, y, k in out)  # noqa: E731
    equal(key(struc.find_stacking_interactions(atoms)), key(struc.find_stacking_interactions(b)), "find_stacking_interactions", "struc.find_stacking_interactions({})")
    n = atoms.array_length()
    charge = np.zeros(n, dtype=int)
    charge[p.int(0, n - 1)] = p.pick([0, 1, -1])
    for a in (atoms, b):
        a.set_annotation("charge", charge)
    harness.code(f"charge = {btgen.lit(charge)}", "atoms.set_annotation('charge', charge); turned.set_annotation('charge', charge)")
    cation = lambda a: sorted((sorted(map(int, r)), int(i)) for r, i in struc.find_pi_cation_interactions(a))  # noqa: E731
    equal(cation(atoms), cation(b), "find_pi_cation_interactions", "struc.find_pi_cation_interactions({})")
    harness.code("print(struc.partial_charges(atoms).sum(), charge.sum())")
    got = struc.partial_charges(atoms)
    if not np.isnan(got).any():
        harness.check(abs(float(got.sum()) - charge.sum()) < 1e-3 * n, "partial_charges changes the total charge", check="partial_charges: total", expected=int(charge.sum()), got=float(got.sum()), why=WHY)
    order = np.random.default_rng(p.int(0, 255)).permutation(n)
    harness.code(f"order = np.random.default_rng(0).permutation({n})", "print(struc.partial_charges(atoms[order]) - struc.partial_charges(atoms)[order])")
    harness.check(np.allclose(struc.partial_charges(atoms[order]), got[order], atol=2e-3, equal_nan=True), "partial_charges depends on the order of the atoms", check="partial_charges: atom order", why=WHY)


def surface(p):
    atoms = part(p, PROTEIN + NUCLEIC, 20)
    radii = harness.setting("vdw_radii", p.pick(["ProtOr", "Single"]), "ProtOr")
    ions = harness.setting("ignore_ions", p.bool(), True)
    call = f"struc.sasa({{}}, vdw_radii={radii!r}, ignore_ions={ions})"
    harness.code(f"print({call.format('atoms')})")
    with harness.rejects(KeyError, ValueError):  # an atom without a tabulated radius, or nothing but ions
        area = struc.sasa(atoms, vdw_radii=radii, ignore_ions=ions, point_number=300)
        shuffled = np.random.default_rng(p.int(0, 255)).permutation(atoms.array_length())
        again = struc.sasa(atoms[shuffled], vdw_radii=radii, ignore_ions=ions, point_number=300)
        harness.check(np.allclose(area[shuffled], again, atol=1.5, equal_nan=True), "sasa depends on the order of the atoms", check="sasa: atom order", why=WHY)
        harness.check(not (area < 0).any(), "sasa gives a negative area", check="sasa: negative", got=float(np.nanmin(area)), why=WHY)
    if not p.bool():
        return
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    if len(starts) < 3:
        return
    cut = int(starts[p.int(1, len(starts) - 2)])
    first, second = atoms[:cut], atoms[cut:]
    options = {"vdw_radii": radii, "point_density": p.pick([15.0, 5.0]), "interface_distance": p.pick([8.0, 4.0, 12.0]), "band_width": p.pick([1.5, 0.0])}
    harness.code(f"first, second = atoms[:{cut}], atoms[{cut}:]", f"print(struc.shape_complementarity(first, second, **{options!r}), struc.shape_complementarity(second, first, **{options!r}))")
    with harness.rejects(KeyError, ValueError) as r:
        one = struc.shape_complementarity(first, second, **options)
        other = struc.shape_complementarity(second, first, **options)
    if not r.ok:
        return
    why = "Shape complementarity scores how well two molecules fit. It ranks docking models and designed binders."
    harness.check(np.isnan(one) or -1.0 - 1e-6 <= one <= 1.0 + 1e-6, "shape_complementarity is outside -1 to 1", check="shape complementarity: range", expected="-1 to 1", got=float(one), why=why)
    harness.check((np.isnan(one) and np.isnan(other)) or abs(one - other) <= 1e-6, "shape_complementarity depends on which molecule is given first",
                  check="shape complementarity: order of the molecules", expected=float(one), got=float(other), why=why)


def sequence(p):
    atoms = part(p, PROTEIN + NUCLEIC)
    chains = atoms[struc.filter_amino_acids(atoms) | struc.filter_nucleotides(atoms)]
    if not chains.array_length():
        return
    harness.code("atoms = atoms[struc.filter_amino_acids(atoms) | struc.filter_nucleotides(atoms)]", "print(struc.to_sequence(atoms, allow_hetero=True))")
    found, starts = struc.to_sequence(chains, allow_hetero=True)
    ends = [*starts.tolist(), chains.array_length()]
    want = [struc.get_residue_count(chains[i:j]) for i, j in zip(ends, ends[1:])]
    harness.check([len(s) for s in found] == want, "to_sequence has another length than the chain", check="to_sequence: length", expected=want, got=[len(s) for s in found], why=WHY)
    one = dict(zip("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL A C G U DA DC DG DT".split(), "ARNDCQEGHILKMFPSTWYVACGTACGT"))
    names = struc.get_residues(chains)[1].tolist()
    text = "".join(str(s) for s in found)
    if set(names) <= set(one) and len({len(x) == 3 for x in names}) == 1:
        expected = "".join(one[x] for x in names)
        harness.check(text == expected, "to_sequence gives other letters than the residues have", check="to_sequence: letters", expected=expected, got=text, why=WHY)


def homologs(p):
    """Superposition of a structure on a moved copy that lacks residues."""
    atoms = part(p, PROTEIN)
    atoms = atoms[struc.filter_amino_acids(atoms)]
    if struc.get_residue_count(atoms) < 12 or struc.get_chain_count(atoms) != 1:
        return
    R, t = btgen.rotation(p), np.array([p.float(-50, 50) for _ in range(3)])
    moved = atoms.copy()
    moved.coord = (atoms.coord.astype(float) @ R.T + t).astype(np.float32)
    drop = p.int(0, 4)
    starts = struc.get_residue_starts(moved)
    moved = moved[starts[drop]:]
    structural = harness.setting("structural", p.bool(), False)
    name = "superimpose_structural_homologs" if structural else "superimpose_homologs"
    harness.code("atoms = atoms[struc.filter_amino_acids(atoms)]", "moved = atoms.copy()", f"moved.coord = (atoms.coord.astype(float) @ np.array({R.T.tolist()}) + np.array({t.tolist()})).astype(np.float32)",
                 f"moved = moved[{starts[drop]}:]", f"transform, i, j = struc.{name}(atoms, moved)", "fitted = transform.apply(moved)", "print(struc.rmsd(atoms[i], fitted[j]))")
    with harness.rejects(ValueError) as r:  # too few residues in common
        transform, i, j = getattr(struc, name)(atoms, moved)
    if r.ok:
        fitted = transform.apply(moved)
        same = (atoms.res_id[i] == moved.res_id[j]) & (atoms.res_name[i] == moved.res_name[j])
        share = float(np.mean(same))
        error = float(struc.rmsd(atoms[i][same], fitted[j][same])) if same.any() else 99.0
        kinds = len(set(struc.get_residues(atoms)[1].tolist()))
        # The structural search is a heuristic for whole proteins: on a peptide it can end with one or two pairs, which do not fix a rotation.
        if kinds >= 6 and (not structural or struc.get_residue_count(moved) >= 30):  # a varied sequence has only one good alignment
            harness.check(share > 0.9 and error < 0.1, f"{name} does not put a structure on its moved copy", check=f"{name}: moved copy", expected=(1.0, 0.0), got=(share, error), why=WHY, priority=harness.MID)





SMALL = ["ALA", "GLY", "TRP", "HIS", "ARG", "ASP", "PHE", "TYR", "MET", "CYS", "PRO", "ATP", "ADP", "GTP", "BEN", "SO4", "PO4", "GOL", "EDO", "ACT", "CIT", "NAG", "MAN",
         "GLC", "PLP", "DMS", "EPE", "MES", "TRS", "IMD", "FMT", "ACE", "HOH", "CO3", "NO3", "AZI", "CYN", "OXY", "PEG", "BME", "URE", "SCN", "CLR", "SAM"]


def _valence(length, bonds):
    total = np.zeros(length, dtype=int)
    np.add.at(total, bonds[:, 0], bonds[:, 2])
    np.add.at(total, bonds[:, 1], bonds[:, 2])
    return total


def bond_orders(p):
    """``infer_bond_types`` on a molecule of the Chemical Component Dictionary whose bond types were removed."""
    import warnings

    import biotite.structure.info as info

    if not hasattr(struc, "infer_bond_types"):
        return
    why = ("Many files give the bonds of a molecule without their types. The function must find single, double and triple bonds that give "
           "every atom a valence that its element and charge allow; wrong bond types give a wrong molecule to every tool that reads it.")
    name = p.pick(SMALL)
    with harness.rejects(KeyError, strict=False) as r:
        reference = info.residue(name)
    if not r.ok or reference.bonds is None:
        return
    keep_charge = p.int(0, 3) != 0
    order = np.arange(reference.array_length())
    if p.bool():  # the result must not depend on the order of the atoms
        order = np.random.default_rng(p.int(0, 255)).permutation(order)
    atoms = reference[order]
    known = atoms.bonds.copy()
    known.remove_aromaticity()
    known = known.as_array()
    blank = known.copy()
    blank[:, 2] = struc.BondType.ANY if p.bool() else struc.BondType.SINGLE
    atoms.bonds = struc.BondList(atoms.array_length(), blank)
    total = int(reference.charge.sum())
    if not keep_charge:
        atoms.del_annotation("charge")
    limit = p.pick([None, None, 20000, 1])
    harness.note("molecule", dict(name=name, atoms=atoms.array_length(), charge_annotation=keep_charge, total_charge=total, max_iterations=limit, shuffled=not np.array_equal(order, np.sort(order))))
    harness.code("import biotite.structure.info as info", f"atoms = info.residue({name!r})", "known = atoms.bonds.copy()", "known.remove_aromaticity()",
                 "blank = known.as_array()", "blank[:, 2] = struc.BondType.ANY", "atoms.bonds = struc.BondList(atoms.array_length(), blank)",
                 *([] if keep_charge else ["atoms.del_annotation('charge')"]),
                 f"bonds, charges = struc.infer_bond_types(atoms, total_charge={total}, max_iterations={limit})", "print(bonds.as_array(), known.as_array(), charges)", imports=IMPORTS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bonds, charges = struc.infer_bond_types(atoms, total_charge=total, max_iterations=limit)
    got = bonds.as_array()
    gave_up = any("Inconsistent" in type(w.message).__name__ for w in caught)
    harness.check(np.array_equal(got[:, :2], known[:, :2]), "infer_bond_types changes which atoms are bonded", check="bond orders: same bonds", expected=known[:, :2], got=got[:, :2], why=why)
    harness.check(set(got[:, 2].tolist()) <= {int(struc.BondType.SINGLE), int(struc.BondType.DOUBLE), int(struc.BondType.TRIPLE)},
                  "infer_bond_types returns another bond type than single, double or triple", check="bond orders: types", expected=[1, 2, 3], got=sorted(set(got[:, 2].tolist())), why=why)
    if keep_charge:
        harness.check(np.array_equal(charges, atoms.charge), "infer_bond_types changes the given formal charges", check="bond orders: given charges", expected=atoms.charge, got=charges, why=why)
    if gave_up or limit == 1:
        return
    harness.check(int(np.sum(charges)) == total, "infer_bond_types returns formal charges that do not add up to the total charge, without a warning", check="bond orders: total charge",
                  expected=total, got=int(np.sum(charges)), why=why)
    if keep_charge:
        want, have = _valence(atoms.array_length(), known), _valence(atoms.array_length(), got)
        harness.check(np.array_equal(want, have), "infer_bond_types gives an atom another number of bonds than the molecule has in the Chemical Component Dictionary, without a warning",
                      check="bond orders: valences", expected=dict(zip(atoms.atom_name.tolist(), want.tolist())), got=dict(zip(atoms.atom_name.tolist(), have.tolist())), why=why)


def backbone(p):
    """Breaks of the backbone, atoms outside the box, and the glycosidic angle of nucleotides."""
    nucleic = p.bool()
    atoms = part(p, NUCLEIC if nucleic else PROTEIN)
    if atoms.array_length() < 4:
        return
    why = "A gap in a chain, or an atom outside the unit cell, changes how a structure is simulated and drawn; the checks must find exactly these places."
    kind = p.pick(["continuity", "box", "chi"])
    if kind == "continuity":
        starts = struc.get_residue_starts(atoms)
        cut = None
        work = atoms
        if len(starts) > 3 and p.bool():  # take one residue out of the middle
            cut = p.int(1, len(starts) - 2)
            mask = np.ones(atoms.array_length(), dtype=bool)
            mask[starts[cut]:starts[cut + 1]] = False
            work = atoms[mask]
            harness.code(f"atoms = atoms[np.delete(np.arange(atoms.array_length()), np.arange({int(starts[cut])}, {int(starts[cut + 1])}))]")
        harness.code("print(struc.check_backbone_continuity(atoms))")
        before = struc.check_backbone_continuity(atoms)
        after = struc.check_backbone_continuity(work)
        moved = turned(p, work)
        equal(after.tolist(), struc.check_backbone_continuity(moved).tolist(), "check_backbone_continuity", "struc.check_backbone_continuity({})")
        is_backbone = struc.filter_peptide_backbone(work) | struc.filter_phosphate_backbone(work)
        harness.check(bool(is_backbone[after].all()), "check_backbone_continuity names an atom that is not a backbone atom", check="continuity: backbone atoms", expected="backbone atoms",
                      got=work.atom_name[after].tolist(), why=why)
        whole = struc.filter_peptide_backbone(atoms) | struc.filter_phosphate_backbone(atoms)
        if cut is not None and len(before) == 0 and whole[:starts[cut]].any() and whole[starts[cut]:starts[cut + 1]].any() and whole[starts[cut + 1]:].any():
            harness.check(len(after) == 1, "check_backbone_continuity does not find the one gap where a residue was removed from an unbroken chain", check="continuity: removed residue",
                          expected="one break", got=after.tolist(), why=why)
        return
    if kind == "box":
        lengths = [float(p.int(5, 60)) for _ in range(3)]
        angles = [p.pick([90.0, 90.0, 60.0, 110.0]) for _ in range(3)]
        with harness.rejects(ValueError):  # three angles that no cell can have
            box = struc.vectors_from_unitcell(*lengths, *np.deg2rad(angles))
        if "box" not in dir() or not np.isfinite(box).all():
            return
        work = atoms.copy()
        work.box = box
        harness.code(f"atoms.box = struc.vectors_from_unitcell(*{lengths}, *np.deg2rad({angles}))", "print(struc.check_in_box(atoms))")
        outside = struc.check_in_box(work)
        fractions = np.linalg.solve(box.T.astype(np.float64), work.coord.T.astype(np.float64)).T
        clear_in = ((fractions > 1e-4) & (fractions < 1 - 1e-4)).all(axis=1)
        clear_out = ((fractions < -1e-4) | (fractions > 1 + 1e-4)).any(axis=1)
        flagged = np.zeros(work.array_length(), dtype=bool)
        flagged[outside] = True
        harness.check(not (flagged & clear_in).any() and (flagged | ~clear_out).all(), "check_in_box does not name exactly the atoms outside the box", check="box: atoms outside",
                      expected=np.where(clear_out)[0].tolist(), got=outside.tolist(), why=why)
        inside = struc.move_inside_box(work.coord, box)
        again = work.copy()
        again.coord = inside
        left = struc.check_in_box(again)
        fr = np.linalg.solve(box.T.astype(np.float64), inside.T.astype(np.float64)).T
        really = [i for i in left.tolist() if ((fr[i] < -1e-3) | (fr[i] > 1 + 1e-3)).any()]
        harness.check(not really, "After move_inside_box, check_in_box still finds atoms outside the box", check="box: moved inside", expected=[], got=really, why=why)
        bare = atoms.copy()
        bare.box = None
        with harness.rejects(TypeError) as r:
            struc.check_in_box(bare)
        harness.check(not r.ok, "check_in_box accepts a structure without a box", check="box: no box", expected="TypeError", got="a result", why=why)
        return
    if not hasattr(struc, "nucleotide_dihedral_side_chain"):
        return
    harness.code("print(struc.nucleotide_dihedral_side_chain(atoms))")
    chi = struc.nucleotide_dihedral_side_chain(atoms)
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    harness.check(len(chi) == len(starts) - 1, "nucleotide_dihedral_side_chain does not return one angle for each residue", check="chi: one per residue", expected=len(starts) - 1, got=len(chi), why=why)
    want = np.full(len(chi), np.nan)
    for i in range(len(starts) - 1):
        res = atoms[starts[i]:starts[i + 1]]
        names = res.atom_name.tolist()
        quad = ["O4'", "C1'", "N9", "C4"] if "N9" in names else ["O4'", "C1'", "N1", "C2"]
        if all(names.count(n) == 1 for n in quad) and struc.filter_nucleotides(res).all():
            want[i] = struc.dihedral(*[res.coord[names.index(n)] for n in quad])
    harness.check(np.allclose(chi, want, atol=1e-4, equal_nan=True), "nucleotide_dihedral_side_chain differs from the dihedral angle of the four atoms of its definition",
                  check="chi: definition", expected=want, got=chi, why=why)
    moved = turned(p, atoms)
    again = struc.nucleotide_dihedral_side_chain(moved)
    harness.check(np.allclose(chi, again, atol=1e-3, equal_nan=True), "The glycosidic angles change when the structure is turned", check="chi: turned", expected=chi, got=again, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(10))
