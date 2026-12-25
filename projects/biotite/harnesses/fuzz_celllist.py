#!/usr/bin/env python3
"""Fuzz Biotite's neighbour search and what is built on it, against all-pairs distances and Biopython.

Each input is a set of atoms, a cell size, an optional box and selection, and query points. Checks:

1. ``CellList.get_atoms`` returns exactly the atoms within the radius, in all three result formats,
   with one radius or one for each query, with and without periodic images.
2. ``get_atoms_in_cells`` returns at least the atoms that a radius of that many cells guarantees.
3. ``create_adjacency_matrix`` equals the matrix of all distances, for any cell size and after pickling.
4. ``sasa`` is close to ``Bio.PDB.SASA.ShrakeRupley``; ``rdf`` and ``hbond`` equal a count over all pairs.
"""

import pickle

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc
    btgen.use_ccd()
from Bio.PDB.Atom import Atom as BioAtom
from Bio.PDB.Residue import Residue as BioResidue
from Bio.PDB.SASA import ShrakeRupley

IMPORTS = btgen.IMPORTS
WHY = "Contacts, bonds, surfaces and hydrogen bonds are all found with this search; a missing neighbour is missing in each of them."
Result = struc.CellList.Result


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.int(0, 7)
    if mode <= 5:
        neighbours(p)
    elif mode == 6:
        surface(p)
    else:
        hydrogen_bonds(p) if p.bool() else radial(p)


def neighbours(p):
    n = p.int(1, 14)
    xyz = btgen.coords(p, n, p.pick([10.0, 40.0]))
    size = harness.setting("cell_size", float(p.pick([5.0, 1.0, 2.0, 12.5, p.float(0.8, 30)])), 5.0)
    periodic = harness.setting("periodic", p.bool(), False)
    box = None
    lines = [f"xyz = {btgen.lit(xyz)}"]
    if periodic:
        side = [float(p.pick([12.0, 20.0, 33.0])) for _ in range(3)]
        angles = [90.0] * 3 if p.bool() else [float(p.pick([90, 75, 100])) for _ in range(3)]
        box = struc.vectors_from_unitcell(*side, *np.deg2rad(angles))
        lines.append(f"box = struc.vectors_from_unitcell({', '.join(map(str, side))}, *np.deg2rad({angles}))")
    selection = np.array([p.int(0, 2) != 2 for _ in range(n)]) if p.int(0, 2) == 2 else None
    if selection is not None and not selection.any():
        selection = None
    harness.setting("selection", None if selection is None else selection.tolist(), None)
    lines.append(f"cells = struc.CellList(xyz, {size}, periodic={periodic}, box={'box' if periodic else None}, selection={None if selection is None else btgen.lit(selection)})")
    harness.code(*lines, imports=IMPORTS)
    cells = struc.CellList(xyz, size, periodic=periodic, box=box, selection=selection)
    if p.int(0, 5) == 5:
        harness.code("import pickle; cells = pickle.loads(pickle.dumps(cells))")
        cells = pickle.loads(pickle.dumps(cells))
    m = p.int(1, 4)
    query = xyz[[p.int(0, n - 1) for _ in range(m)]] if p.bool() else btgen.coords(p, m, 45.0)
    limit = 11.0 if periodic else 60.0  # only one layer of periodic copies is searched
    radius = float(p.pick([1.5, 4.0, 0.0, p.float(0, limit)]))
    radii = np.array([radius] + [float(p.pick([1.0, 6.0, radius])) for _ in range(m - 1)], dtype=np.float32)
    many = p.bool()
    X, Q = xyz.astype(np.float64), query.astype(np.float64)
    if periodic:
        V = box.astype(np.float64)
        inv = np.linalg.inv(V)
        shifts = np.array(np.meshgrid(*[range(-3, 4)] * 3)).reshape(3, -1).T @ V
        inside = lambda x: (x @ inv - np.floor(x @ inv)) @ V  # noqa: E731
        d = np.sqrt(((inside(Q)[:, None, None] - inside(X)[None, :, None] - shifts[None, None]) ** 2).sum(-1))  # (query, atom, image)
        near = np.sort(d, axis=-1)[..., :60]
    else:
        near = np.sqrt(((Q[:, None] - X[None]) ** 2).sum(-1))[..., None]
    r = (radii if many else np.full(m, radius)).astype(np.float64)
    if (np.abs(near - r[:, None, None]) < 1e-3 * (1 + r[:, None, None] / 10)).any():
        return  # an atom on the surface of the search sphere: rounding decides
    counts = (near <= r[:, None, None]).sum(-1)
    if selection is not None:
        counts[:, ~selection] = 0
    harness.code(f"query = {btgen.lit(query)}", f"radius = {btgen.lit(radii) if many else radius}", "for f in (struc.CellList.Result.MAPPING, struc.CellList.Result.MASK, struc.CellList.Result.PAIRS):",
                 "    print(cells.get_atoms(query, radius, result_format=f))")
    arg = radii if many else radius
    mapping = cells.get_atoms(query, arg)
    got = np.zeros((m, n), dtype=int)
    for i, row in enumerate(mapping):
        for j in row[row != -1]:
            got[i, j] += 1
    harness.check(np.array_equal(got > 0, counts > 0), f"CellList.get_atoms finds other atoms than a search over all pairs ({'periodic' if periodic else 'not periodic'})",
                  check=f"get_atoms equals all pairs (periodic={periodic})", expected=[np.flatnonzero(c).tolist() for c in counts], got=[np.flatnonzero(c).tolist() for c in got], why=WHY)
    harness.check(np.array_equal(got, counts), "CellList.get_atoms lists an atom another number of times than it has images within the radius", check=f"get_atoms: number of images (periodic={periodic})",
                  expected=counts.tolist(), got=got.tolist(), why=WHY, priority=harness.MID)
    mask = cells.get_atoms(query, arg, result_format=Result.MASK)
    harness.check(np.array_equal(mask, counts > 0), "CellList.get_atoms as a mask differs from the list of atoms", check="get_atoms: MASK", expected=(counts > 0).tolist(), got=mask.tolist(), why=WHY)
    pairs = cells.get_atoms(query, arg, result_format=Result.PAIRS)
    again = np.zeros((m, n), dtype=int)
    np.add.at(again, (pairs[:, 0], pairs[:, 1]), 1)
    harness.check(np.array_equal(again, counts), "CellList.get_atoms as pairs differs from the list of atoms", check="get_atoms: PAIRS", expected=counts.tolist(), got=again.tolist(), why=WHY)
    single = cells.get_atoms(query[0], radius)
    one = np.zeros(n, dtype=int)
    np.add.at(one, single[single != -1], 1)
    harness.check(np.array_equal(one, counts[0]), "CellList.get_atoms of one position differs from the same position in a list", check="get_atoms: single query", expected=counts[0].tolist(), got=one.tolist(), why=WHY)
    steps = p.int(0, 2)
    if steps * size < limit:
        harness.code(f"print(cells.get_atoms_in_cells(query, {steps}))")
        coarse = cells.get_atoms_in_cells(query, steps, result_format=Result.MASK)
        must = (near.min(-1) < steps * size - 1e-3)
        if selection is not None:
            must[:, ~selection] = False
        harness.check(np.all(coarse[must]), "CellList.get_atoms_in_cells misses an atom that is nearer than the cell radius", check=f"get_atoms_in_cells (periodic={periodic})",
                      expected=[np.flatnonzero(c).tolist() for c in must], got=[np.flatnonzero(c).tolist() for c in coarse], why=WHY)
    if (np.array_equal(query, xyz)) or p.bool():
        D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)) if not periodic else np.sqrt(((inside(X)[:, None, None] - inside(X)[None, :, None] - shifts[None, None]) ** 2).sum(-1)).min(-1)
        if (np.abs(D - radius) < 2e-3).any():
            return
        want = D <= radius
        if selection is not None:
            want &= selection[:, None] & selection[None]
        harness.code(f"print(cells.create_adjacency_matrix({radius}))")
        got = cells.create_adjacency_matrix(radius)
        harness.check(np.array_equal(got, want), "create_adjacency_matrix differs from the matrix of all distances", check=f"adjacency matrix (periodic={periodic})", expected=want.tolist(), got=got.tolist(), why=WHY)


def surface(p):
    n = p.int(1, 8)
    xyz = btgen.coords(p, n, 8.0)
    radii = np.array([p.pick([1.7, 1.5, 1.2, 2.0]) for _ in range(n)])
    probe = harness.setting("probe_radius", p.pick([1.4, 0.5, 2.5]), 1.4)
    atoms = struc.AtomArray(n)
    atoms.coord = xyz
    atoms.element[:] = "C"
    atoms.res_name[:] = "LIG"
    harness.code(f"atoms = struc.AtomArray({n})", f"atoms.coord = {btgen.lit(xyz)}", "atoms.element[:] = 'C'", "atoms.res_name[:] = 'LIG'",
                 f"print(struc.sasa(atoms, probe_radius={probe}, vdw_radii={btgen.lit(radii)}, point_number=1000))", imports=IMPORTS)
    got = struc.sasa(atoms, probe_radius=probe, vdw_radii=radii, point_number=1000)
    d = np.sqrt(((xyz[:, None].astype(float) - xyz[None]) ** 2).sum(-1)) + np.eye(n) * 99
    if d.min() < 0.05:
        return  # two atoms in one place hide each other or not, depending on rounding
    residue = BioResidue((" ", 1, " "), "LIG", "")
    element = {1.7: "C", 1.5: "O", 1.2: "H", 2.0: "S"}  # one element for each radius
    for i in range(n):
        residue.add(BioAtom(f"C{i}", xyz[i], 0, 1, " ", f"C{i}", i, element[radii[i]]))
    ShrakeRupley(probe_radius=probe, n_points=1000, radii_dict={e: r for r, e in element.items()}).compute(residue, level="A")
    want = np.array([a.sasa for a in residue])
    area = 4 * np.pi * (radii + probe) ** 2
    harness.check(np.all(np.abs(got - want) < 0.03 * area + 1e-3), "sasa differs from Biopython's Shrake-Rupley surface", check="sasa equals Biopython", expected=want.tolist(), got=got.tolist(), why=WHY)
    if n > 1:
        order = np.arange(n)[::-1]
        turned = struc.sasa(atoms[order], probe_radius=probe, vdw_radii=radii[order], point_number=1000)
        harness.check(np.allclose(turned[order], got, atol=0.02 * area.max()), "sasa depends on the order of the atoms", check="sasa: atom order", expected=got.tolist(), got=turned[order].tolist(), why=WHY)


def radial(p):
    n = p.int(1, 10)
    xyz = btgen.coords(p, n, 9.0)
    side = 20.0
    box = np.eye(3, dtype=np.float32) * side
    centre = btgen.coords(p, p.int(1, 3), 9.0)
    periodic = harness.setting("periodic", p.bool(), False)
    top, bins = p.pick([8, 5]), p.pick([10, 4])
    atoms = struc.AtomArray(n)
    atoms.coord = xyz
    harness.code(f"atoms = struc.AtomArray({n})", f"atoms.coord = {btgen.lit(xyz)}", f"print(struc.rdf({btgen.lit(centre)}, atoms, interval=(0, {top}), bins={bins}, box=np.eye(3) * {side}, periodic={periodic}))",
                 imports=IMPORTS)
    middle, g = struc.rdf(centre, atoms, interval=(0, top), bins=bins, box=box, periodic=periodic)
    diff = xyz[None].astype(float) - centre[:, None]
    if periodic:
        diff -= side * np.round(diff / side)
    d = np.sqrt((diff ** 2).sum(-1)).ravel()
    edges = np.linspace(0, top, bins + 1)
    if np.abs(d[:, None] - edges[None]).min() < 1e-3:
        return
    hist, _ = np.histogram(d, edges)
    shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    want = hist / len(centre) / shell / (n / side ** 3)
    harness.check(np.allclose(middle, (edges[1:] + edges[:-1]) / 2) and np.allclose(g, want, rtol=1e-3, atol=1e-4), "rdf differs from a count over all pairs", check=f"rdf (periodic={periodic})", expected=want.tolist(),
                  got=np.asarray(g).tolist(), why=WHY)


def hydrogen_bonds(p):
    n = p.int(3, 12)
    atoms, src = btgen.atoms(p, n, n, limit=4.0)
    elements = [p.pick(["O", "N", "H", "H", "C"]) for _ in range(n)]
    atoms.element = np.array(elements, dtype="U2")
    drawn = []
    for i, e in enumerate(elements):  # each hydrogen has one heavy partner
        heavy = [j for j, x in enumerate(elements) if x != "H"]
        if e == "H" and heavy:
            j = p.pick(heavy)
            drawn.append((min(i, j), max(i, j), "SINGLE"))
    atoms.bonds = btgen.bond_list(n, drawn)
    dist, angle = harness.setting("cutoff_dist", p.pick([2.5, 1.0, 4.0]), 2.5), harness.setting("cutoff_angle", p.pick([120, 90, 150, 0]), 120)
    harness.code(*src, f"atoms.element = np.array({elements!r}, dtype='U2')", f"atoms.bonds = {btgen.bond_code(n, drawn)}", f"print(struc.hbond(atoms, cutoff_dist={dist}, cutoff_angle={angle}))", imports=IMPORTS)
    got = sorted(map(tuple, struc.hbond(atoms, cutoff_dist=dist, cutoff_angle=angle).tolist()))
    X = atoms.coord.astype(float)
    want = []
    for i, j, _ in drawn:
        h, d = (i, j) if elements[i] == "H" else (j, i)
        if elements[d] not in "ON":
            continue
        for a in range(n):
            if a == d or elements[a] not in ("O", "N"):
                continue
            u, v = X[d] - X[h], X[a] - X[h]
            if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-2:
                return
            theta = np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
            if abs(np.linalg.norm(v) - dist) < 1e-3 or abs(theta - angle) < 0.1:
                return  # on a limit: rounding decides
            if np.linalg.norm(v) < dist and theta > angle:
                want.append((d, h, a))
    harness.check(got == sorted(want), "hbond finds other hydrogen bonds than its criteria give", check="hbond equals its criteria", expected=sorted(want), got=got, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(8))
