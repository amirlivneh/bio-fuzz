#!/usr/bin/env python3
"""Fuzz Biotite's geometry, superposition and periodic box functions against NumPy and Biopython.

Each input is one or more sets of coordinates (as arrays, atom arrays or stacks), a box and the
options of one function. Checks:

1. Displacement, distance, angle and dihedral equal their formulas in double precision and
   ``Bio.PDB.vectors``; with a box, the shortest periodic image is used.
2. ``superimpose`` finds the RMSD that Biopython's ``SVDSuperimposer`` finds, with a proper rotation.
3. Rotations and translations keep all distances, compose and invert like matrices.
4. Unit cells, fractions, ``move_inside_box``, ``repeat_box`` and ``remove_pbc`` are consistent with the box vectors.
5. RMSD, RMSF, RMSPD, lDDT, radius of gyration and density equal their published formulas.
6. Side chain angles of amino acids and backbone angles of nucleotides equal the dihedral angle
   of the atoms that define them.
"""

import btgen
import numpy as np
from Bio.PDB.vectors import Vector, calc_angle, calc_dihedral
from Bio.SVDSuperimposer import SVDSuperimposer

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc
    import biotite.structure.info as info

    btgen.use_ccd()

IMPORTS = btgen.IMPORTS
WHY = "Distances, angles and superpositions are the raw numbers of every structural comparison."


def norm(v):
    return np.sqrt((np.asarray(v, dtype=np.float64) ** 2).sum(-1))


def draw_box(p, orthogonal=None):
    """(box vectors, unit cell) with sides of at least 8 angstrom."""
    a, b, c = (float(p.pick([10.0, 20.0, 35.5, p.float(8, 60)])) for _ in range(3))
    orthogonal = p.bool() if orthogonal is None else orthogonal
    angles = [90.0] * 3 if orthogonal else [float(p.pick([90.0, 80.0, 105.0, p.float(70, 110)])) for _ in range(3)]
    box = struc.vectors_from_unitcell(a, b, c, *np.deg2rad(angles))
    return box, (a, b, c, *angles)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    [measures, measures, superposition, transforms, boxes, boxes, comparison, shape, torsions][p.int(0, 8)](p)


def container(p, xyz):
    """The same coordinates as an array, an AtomArray or an AtomArrayStack, with source code."""
    kind = p.int(0, 1)
    harness.feature("container", kind, xyz.ndim)
    if kind == 0:
        return xyz, btgen.lit(xyz)
    if xyz.ndim == 2:
        a = struc.AtomArray(len(xyz))
    else:
        a = struc.AtomArrayStack(len(xyz), xyz.shape[1])
    a.coord = xyz
    return a, btgen.lit(xyz)


def measures(p):
    n = p.int(1, 6)
    stack = p.int(0, 3) == 3
    if stack:
        m = p.int(1, 3)
        sets = [np.stack([btgen.coords(p, n) for _ in range(m)]) for _ in range(4)]
    else:
        sets = [btgen.coords(p, n) for _ in range(4)]
    if p.int(0, 4) == 4:
        sets[1] = sets[0].copy()  # atoms on top of each other
    harness.note("coordinates", [x.tolist() for x in sets], limit=300)
    harness.code(*[f"{k} = {btgen.lit(x)}" for k, x in zip("abcd", sets)], imports=IMPORTS)
    a, b, c, d = sets
    A, B, C, D = (x.astype(np.float64) for x in sets)
    box, cell = (None, None)
    if p.int(0, 2) == 2:
        box, cell = draw_box(p)
        harness.setting("box", cell, None)
        harness.code(f"box = struc.vectors_from_unitcell({cell[0]}, {cell[1]}, {cell[2]}, *np.deg2rad({list(cell[3:])}))")
        if stack:
            box = np.repeat(box[np.newaxis], len(a), axis=0)
            harness.code(f"box = np.repeat(box[np.newaxis], {len(a)}, axis=0)")
    else:
        harness.code("box = None")
    harness.code("print(struc.displacement(a, b, box), struc.distance(a, b, box), struc.angle(a, b, c, box), struc.dihedral(a, b, c, d, box))")
    disp, dist = struc.displacement(a, b, box), struc.distance(a, b, box)
    tol = 1e-5 * (1 + max(np.abs(x).max() for x in sets))
    if box is None:
        harness.check(np.allclose(disp, B - A, atol=tol), "displacement is not the difference of the coordinates", check="displacement", expected=(B - A).tolist(), got=disp.tolist(), why=WHY)
        harness.check(np.allclose(dist, norm(B - A), atol=tol), "distance is not the length of the displacement", check="distance", expected=norm(B - A).tolist(), got=np.asarray(dist).tolist(), why=WHY)
        flat = [x.reshape(-1, 3) for x in (A, B, C, D)]
        ang, dih = np.asarray(struc.angle(a, b, c)).reshape(-1), np.asarray(struc.dihedral(a, b, c, d)).reshape(-1)
        for i in range(len(flat[0])):
            v = [Vector(x[i]) for x in flat]
            if min(norm(flat[0][i] - flat[1][i]), norm(flat[2][i] - flat[1][i])) < 0.01:
                continue
            want = calc_angle(v[0], v[1], v[2])
            # the arc cosine is steep near 0 and 180 degrees, so compare the cosine
            harness.check(abs(np.cos(want) - np.cos(ang[i])) < 1e-3, "angle differs from Biopython", check="angle", expected=want, got=float(ang[i]), why=WHY)
            u, w, x = flat[1][i] - flat[0][i], flat[2][i] - flat[1][i], flat[3][i] - flat[2][i]
            if norm(w) < 0.01 or norm(x) < 0.01:
                continue
            s1, s2 = norm(np.cross(u, w)) / (norm(u) * norm(w)), norm(np.cross(w, x)) / (norm(w) * norm(x))
            if min(s1, s2) < 0.05:  # nearly on one line: the dihedral angle is not defined
                continue
            want = calc_dihedral(*v)
            off = abs((dih[i] - want + np.pi) % (2 * np.pi) - np.pi)
            harness.check(off < 1e-2, "dihedral differs from Biopython", check="dihedral", expected=want, got=float(dih[i]), why=WHY)
    else:
        vectors = (box if box.ndim == 2 else box[0]).astype(np.float64)
        diff = B - A
        inv = np.linalg.inv(vectors)
        moved = (np.asarray(disp, dtype=np.float64) - diff) @ inv
        tol2 = 2e-3 * (1 + np.abs(diff).max() / 10)
        harness.check(np.allclose(moved, np.round(moved), atol=tol2), "displacement in a box is not the difference plus whole box vectors", check="periodic displacement: whole box vectors",
                      expected=np.round(moved).tolist(), got=moved.tolist(), why=WHY)
        frac = diff @ inv
        frac -= np.round(frac)
        shifts = np.array(np.meshgrid(*[range(-2, 3)] * 3)).reshape(3, -1).T
        best = norm((frac[..., None, :] + shifts) @ vectors).min(-1)
        got = norm(disp)
        harness.check(np.all(got >= best - tol2 * 40), "displacement in a box is shorter than the shortest periodic image", check="periodic displacement: not too short", expected=best.tolist(),
                      got=got.tolist(), why=WHY)
        if cell[3:] == (90.0, 90.0, 90.0):  # for other boxes the shortest image is not guaranteed
            harness.check(np.allclose(got, best, atol=tol2 * 40), "displacement in a rectangular box is not the shortest periodic image", check="periodic displacement: shortest image",
                          expected=best.tolist(), got=got.tolist(), why=WHY)
        harness.check(np.allclose(dist, got, atol=1e-3), "distance in a box is not the length of the displacement", check="periodic distance", expected=got.tolist(), got=np.asarray(dist).tolist(), why=WHY)
    # the same by index into one structure
    if not stack:
        whole = np.concatenate(sets)
        index = np.arange(4 * n).reshape(4, n).T
        atoms, _ = container(p, whole)
        kw = dict(periodic=box is not None, box=box)
        harness.code(f"whole, index = np.concatenate([a, b, c, d]), np.arange({4 * n}).reshape(4, {n}).T", "print(struc.index_distance(whole, index[:, :2], periodic=box is not None, box=box))")
        for f, k, direct in ((struc.index_displacement, 2, disp), (struc.index_distance, 2, dist), (struc.index_angle, 3, struc.angle(a, b, c, box)), (struc.index_dihedral, 4, struc.dihedral(a, b, c, d, box))):
            got = np.asarray(f(atoms, index[:, :k], **kw))
            harness.check(np.allclose(got, direct, atol=1e-3, equal_nan=True) or k > 2 and np.allclose(np.cos(got), np.cos(direct), atol=1e-2, equal_nan=True),
                          f"{f.__name__} differs from {f.__name__[6:]} of the same atoms", check=f"{f.__name__} equals direct call", expected=np.asarray(direct).tolist(), got=got.tolist(), why=WHY)


def superposition(p):
    n = p.int(1, 12)
    fixed = btgen.coords(p, n, 30)
    if p.bool():
        rot = btgen.rotation(p)
        mobile = (fixed.astype(np.float64) @ rot.T + np.array([p.float(-20, 20) for _ in range(3)])).astype(np.float32)
        if p.bool():
            mobile = mobile + np.random.default_rng(p.int(0, 255)).normal(0, 0.5, mobile.shape).astype(np.float32)
        if p.int(0, 4) == 4:
            mobile[:, 0] *= -1  # a mirror image has no perfect rotation
    else:
        mobile = btgen.coords(p, n, 30)
    mask = None
    if n > 4 and p.int(0, 2) == 2:
        mask = np.array([p.bool() for _ in range(n)])
        if mask.sum() < 3:
            mask = None
    harness.setting("atom_mask", None if mask is None else mask.tolist(), None)
    harness.code(f"fixed = {btgen.lit(fixed)}", f"mobile = {btgen.lit(mobile)}", f"t = struc.superimpose(fixed, mobile, atom_mask={None if mask is None else btgen.lit(mask)})",
                 "print(t.rotation, t.translation, struc.rmsd(fixed, t.apply(mobile)))", imports=IMPORTS)
    t = struc.superimpose(container(p, fixed)[0], container(p, mobile)[0], atom_mask=mask)
    rot = np.asarray(t.rotation, dtype=np.float64).reshape(3, 3)
    harness.check(np.allclose(rot @ rot.T, np.eye(3), atol=1e-3) and np.linalg.det(rot) > 0.99, "superimpose returns something that is not a rotation", check="superimpose: rotation",
                  expected="orthogonal with determinant 1", got=rot.tolist(), why="Applying it would deform or mirror the molecule.")
    fitted = np.asarray(t.apply(mobile))
    use = slice(None) if mask is None else mask
    x, y = fixed[use].astype(np.float64), mobile[use].astype(np.float64)
    ref = SVDSuperimposer()
    ref.set(x, y)
    ref.run()
    want, got = float(ref.get_rms()), float(np.sqrt(((fitted[use].astype(np.float64) - x) ** 2).sum(-1).mean()))
    tol = 2e-3 * (1 + max(np.abs(x).max(), np.abs(y).max()) / 10)
    apart = np.linalg.norm(x[:, None] - x[None], axis=-1) + np.linalg.norm(y[:, None] - y[None], axis=-1) + np.eye(len(x)) * 1e3
    clash = apart.min() < 1e-2  # two atoms at one place in both structures, which no molecule has
    harness.check(clash or abs(want - got) < tol + 0.01 * want, "superimpose does not reach the RMSD that Biopython reaches", check="superimpose: RMSD", expected=want, got=got, why=WHY)
    matrix = np.asarray(t.as_matrix()).reshape(4, 4)
    moved = (np.c_[mobile, np.ones(n)] @ matrix.T)[:, :3]
    harness.check(np.allclose(moved, fitted, atol=tol), "RigidTransformation.as_matrix moves the atoms elsewhere than apply", check="transformation: as_matrix", expected=fitted.tolist(), got=moved.tolist(), why=WHY)


def transforms(p):
    n = p.int(1, 6)
    xyz = btgen.coords(p, n, 50)
    X = xyz.astype(np.float64)
    angles = [p.pick([0.0, np.pi / 2, np.pi, p.float(-7, 7)]) for _ in range(3)]
    shift = [p.float(-20, 20) for _ in range(3)]
    harness.code(f"xyz = {btgen.lit(xyz)}", imports=IMPORTS)
    atoms, _ = container(p, xyz)
    get = lambda a: np.asarray(struc.coord(a), dtype=np.float64)  # noqa: E731
    tol = 2e-3
    (sx, sy, sz), (cx, cy, cz) = np.sin(angles), np.cos(angles)
    R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    kind = p.int(0, 5)
    if kind == 0:
        harness.code(f"print(struc.rotate(xyz, {angles}))")
        got, want = get(struc.rotate(atoms, angles)), X @ R.T
        name = "rotate"
    elif kind == 1:
        harness.code(f"print(struc.rotate_centered(xyz, {angles}))")
        got, want = get(struc.rotate_centered(atoms, angles)), (X - X.mean(0)) @ R.T + X.mean(0)
        name = "rotate_centered"
    elif kind == 2:
        harness.code(f"print(struc.translate(xyz, {shift}))")
        got, want = get(struc.translate(atoms, shift)), X + shift
        name = "translate"
    elif kind == 3:
        axis = np.array([float(p.pick([0, 1, -1, 2])) for _ in range(3)])
        if not axis.any():
            axis[2] = 1.0
        support = shift if p.bool() else None
        harness.code(f"print(struc.rotate_about_axis(xyz, {axis.tolist()}, {angles[0]}, support={support}))")
        got = get(struc.rotate_about_axis(atoms, axis, angles[0], support))
        k, o = axis / norm(axis), np.array(support or [0.0, 0, 0])
        v = X - o
        want = v * np.cos(angles[0]) + np.cross(k, v) * np.sin(angles[0]) + k * (v @ k)[:, None] * (1 - np.cos(angles[0])) + o
        name = "rotate_about_axis"
    elif kind == 4:
        t1, t2 = struc.RigidTransformation(btgen.rotation(p), shift), struc.RigidTransformation(R, [1.0, -2.0, 3.0])
        harness.code(f"t1 = struc.RigidTransformation({btgen.lit(t1.rotation[0])}, {shift})", f"t2 = struc.RigidTransformation({btgen.lit(R)}, [1.0, -2.0, 3.0])",
                     "print((t1 * t2).apply(xyz), t1.apply(t2.apply(xyz)), (-t1).apply(t1.apply(xyz)))")
        got, want = np.concatenate([get((t1 * t2).apply(atoms)), get((-t1).apply(t1.apply(atoms)))]), np.concatenate([get(t1.apply(t2.apply(atoms))), X])
        name = "combined transformation"
    else:
        a, b = (np.array([float(p.pick([0, 1, -1, 3, p.float(-2, 2)])) for _ in range(3)]) for _ in range(2))
        if norm(a) < 0.1 or norm(b) < 0.1:
            return
        if p.int(0, 3) == 3:
            b = -a * 2
        harness.code(f"t = struc.align_vectors({a.tolist()}, {b.tolist()}, {shift}, [1.0, 2.0, 3.0])", f"print(t.apply(np.array({(shift + a).tolist()})))  # must point along the target")
        t = struc.align_vectors(a, b, shift, [1.0, 2.0, 3.0])
        got = np.asarray(t.apply(np.array([shift, shift + a], dtype=np.float32)), dtype=np.float64)
        want = np.array([[1.0, 2.0, 3.0], np.array([1.0, 2.0, 3.0]) + b / norm(b) * norm(a)])
        name = "align_vectors"
    harness.check(np.allclose(got, want, atol=tol * (1 + np.abs(want).max() / 50)), f"{name} moves the atoms to the wrong place", check=f"transform: {name}", expected=want.tolist(), got=got.tolist(), why=WHY)
    harness.check(np.array_equal(struc.coord(atoms), xyz), f"{name} changes the atoms it is given", check=f"transform: {name} leaves the input alone", expected=xyz.tolist(),
                  got=struc.coord(atoms).tolist(), why=WHY)


def boxes(p):
    box, cell = draw_box(p)
    V = box.astype(np.float64)
    n = p.int(1, 6)
    xyz = btgen.coords(p, n, 80)
    X = xyz.astype(np.float64)
    harness.note("unit cell", cell)
    harness.code(f"box = struc.vectors_from_unitcell({cell[0]}, {cell[1]}, {cell[2]}, *np.deg2rad({list(cell[3:])}))", f"xyz = {btgen.lit(xyz)}", imports=IMPORTS)
    lengths = norm(V)
    cosines = [V[1] @ V[2] / lengths[1] / lengths[2], V[0] @ V[2] / lengths[0] / lengths[2], V[0] @ V[1] / lengths[0] / lengths[1]]
    got = [*lengths, *np.rad2deg(np.arccos(cosines))]
    harness.check(np.allclose(got, cell, atol=2e-3 * max(cell) / 20 + 5e-3), "vectors_from_unitcell gives vectors with other lengths or angles", check="unit cell to vectors", expected=list(cell), got=got, why=WHY)
    back = struc.unitcell_from_vectors(box)
    got = [*map(float, back[:3]), *np.rad2deg([float(x) for x in back[3:]])]
    harness.check(np.allclose(got, cell, atol=0.05), "unitcell_from_vectors does not undo vectors_from_unitcell", check="vectors to unit cell", expected=list(cell), got=got, why=WHY)
    volume = abs(np.linalg.det(V))
    harness.check(abs(float(struc.box_volume(box)) - volume) < 1e-3 * volume, "box_volume is not the volume of the box", check="box volume", expected=volume, got=float(struc.box_volume(box)), why=WHY)
    harness.check(bool(struc.is_orthogonal(box)) == (cell[3:] == (90.0, 90.0, 90.0)) or max(abs(a - 90) for a in cell[3:]) < 0.1, "is_orthogonal is wrong", check="is_orthogonal",
                  expected=cell[3:], got=bool(struc.is_orthogonal(box)), why=WHY)
    frac = np.asarray(struc.coord_to_fraction(xyz, box), dtype=np.float64)
    harness.code("print(struc.coord_to_fraction(xyz, box), struc.move_inside_box(xyz, box), struc.remove_pbc_from_coord(struc.move_inside_box(xyz, box), box))")
    want = X @ np.linalg.inv(V)
    harness.check(np.allclose(frac, want, atol=1e-3), "coord_to_fraction gives the wrong fractions", check="fractions", expected=want.tolist(), got=frac.tolist(), why=WHY)
    again = np.asarray(struc.fraction_to_coord(frac.astype(np.float32), box))
    harness.check(np.allclose(again, X, atol=5e-3), "fraction_to_coord does not undo coord_to_fraction", check="fractions round trip", expected=X.tolist(), got=again.tolist(), why=WHY)
    inside = np.asarray(struc.move_inside_box(xyz, box), dtype=np.float64)
    f = inside @ np.linalg.inv(V)
    steps = (inside - X) @ np.linalg.inv(V)
    harness.check(np.all(f > -2e-3) and np.all(f < 1 + 2e-3) and np.allclose(steps, np.round(steps), atol=3e-3), "move_inside_box leaves an atom outside of the box or moves it by a part of a box vector",
                  check="move_inside_box", expected="fractions from 0 to 1 and whole steps", got=(f.tolist(), steps.tolist()), why=WHY)
    amount = p.int(1, 2)
    many, index = struc.repeat_box_coord(xyz, box, amount)
    harness.code(f"print(struc.repeat_box_coord(xyz, box, {amount}))")
    size = (1 + 2 * amount) ** 3
    harness.check(np.array_equal(index, np.tile(np.arange(n), size)) and np.allclose(many[:n], xyz), "repeat_box_coord does not start with the original atoms or returns the wrong indices",
                  check="repeat_box: indices", expected=n * size, got=len(index), why=WHY)
    moved = (np.asarray(many, dtype=np.float64) - X[index]) @ np.linalg.inv(V)
    copies = {tuple(row) for row in np.round(moved[::n]).astype(int).tolist()}
    harness.check(np.allclose(moved, np.round(moved), atol=3e-3) and len(copies) == size and np.abs(np.round(moved)).max() == amount, "repeat_box_coord does not make one copy for each neighbouring box",
                  check="repeat_box: copies", expected=size, got=len(copies), why=WHY)
    # a molecule cut by the box comes back in one piece; its steps must be shorter than half of the box
    chain = np.cumsum(np.array([[p.pick([1.5, -1.0, 0.0]), p.pick([1.0, -1.5]), p.pick([0.0, 1.2])] for _ in range(n)]), axis=0) + X[0]
    cut = struc.move_inside_box(chain.astype(np.float32), box)
    whole = np.asarray(struc.remove_pbc_from_coord(cut, box), dtype=np.float64)
    harness.check(np.allclose(whole - whole[0], chain - chain[0], atol=5e-3), "remove_pbc_from_coord does not put a molecule back together", check="remove_pbc", expected=(chain - chain[0]).tolist(),
                  got=(whole - whole[0]).tolist(), why=WHY)
    # the same for an atom array with two molecules in one chain
    atoms = struc.AtomArray(2 * n)
    atoms.coord = np.concatenate([cut, struc.move_inside_box((chain[::-1] + [7.0, 3.0, 1.0]).astype(np.float32), box)])
    atoms.box = box
    atoms.bonds = struc.BondList(2 * n, np.array([(i, i + 1) for i in range(n - 1)] + [(n + i, n + i + 1) for i in range(n - 1)]).reshape(-1, 2)) if n > 1 else struc.BondList(2 * n)
    done = np.asarray(struc.remove_pbc(atoms).coord, dtype=np.float64)
    for part, want in ((done[:n], chain), (done[n:], chain[::-1])):
        harness.check(np.allclose(part - part[0], want - want[0], atol=5e-3), "remove_pbc does not put a molecule back together", check="remove_pbc of a structure", expected=(want - want[0]).tolist(),
                      got=(part - part[0]).tolist(), why=WHY)
        middle = part.mean(0) @ np.linalg.inv(V)
        harness.check(np.all(middle > -5e-3) and np.all(middle < 1 + 5e-3), "remove_pbc leaves the centre of a molecule outside of the box", check="remove_pbc: centre", expected="0 to 1", got=middle.tolist(), why=WHY)


def comparison(p):
    n, m = p.int(1, 10), p.int(1, 3)
    ref = btgen.coords(p, n, 20)
    models = np.stack([ref + np.random.default_rng(p.int(0, 255)).normal(0, p.pick([0.0, 0.3, 2.0]), ref.shape).astype(np.float32) for _ in range(m)])
    R, M = ref.astype(np.float64), models.astype(np.float64)
    harness.code(f"ref = {btgen.lit(ref)}", f"models = {btgen.lit(models)}", "print(struc.rmsd(ref, models), struc.rmsf(ref, models), struc.rmspd(ref, models))", imports=IMPORTS)
    want = np.sqrt(((M - R) ** 2).sum(-1).mean(-1))
    harness.check(np.allclose(struc.rmsd(ref, models), want, atol=1e-3), "rmsd differs from its formula", check="rmsd", expected=want.tolist(), got=np.asarray(struc.rmsd(ref, models)).tolist(), why=WHY)
    want = np.sqrt(((M - R) ** 2).sum(-1).mean(0))
    harness.check(np.allclose(struc.rmsf(ref, models), want, atol=1e-3), "rmsf differs from its formula", check="rmsf", expected=want.tolist(), got=np.asarray(struc.rmsf(ref, models)).tolist(), why=WHY)
    dr = norm(R[:, None] - R[None])
    dm = norm(M[:, :, None] - M[:, None])
    want = np.sqrt(((dm - dr) ** 2).sum((-1, -2)) / n ** 2)
    harness.check(np.allclose(struc.rmspd(ref, models), want, atol=2e-3), "rmspd differs from its formula", check="rmspd", expected=want.tolist(), got=np.asarray(struc.rmspd(ref, models)).tolist(), why=WHY)
    harness.check(np.allclose(struc.average(models), M.mean(0), atol=1e-3), "average is not the mean of the models", check="average", expected=M.mean(0).tolist(), got=np.asarray(struc.average(models)).tolist(), why=WHY)
    # lDDT
    atoms, src = btgen.atoms(p, n, n, limit=20)
    atoms.coord = ref
    radius = harness.setting("inclusion_radius", p.pick([15, 4, 8.5]), 15)
    bins = harness.setting("distance_bins", p.pick([(0.5, 1.0, 2.0, 4.0), (0.1,), (1.0, 3.0)]), (0.5, 1.0, 2.0, 4.0))
    same_residue = harness.setting("exclude_same_residue", p.bool(), True)
    level = harness.setting("aggregation", p.pick(["all", "atom", "residue", "chain"]), "all")
    harness.code(*src, "atoms.coord = ref", f"print(struc.lddt(atoms, models[0], aggregation={level!r}, inclusion_radius={radius}, distance_bins={bins}, exclude_same_residue={same_residue}))")
    residue = np.zeros(n, dtype=int)
    for i in range(1, n):
        key = lambda j: (atoms.chain_id[j], atoms.res_id[j], atoms.ins_code[j], atoms.res_name[j])  # noqa: E731
        residue[i] = residue[i - 1] + (key(i) != key(i - 1))
    contact = (dr <= radius) & ~np.eye(n, dtype=bool)
    if same_residue:
        contact &= residue[:, None] != residue[None]
    edges = [abs(dr - radius)[~np.eye(n, dtype=bool)]] + [abs(np.abs(dm[0] - dr) - b)[~np.eye(n, dtype=bool)] for b in bins]
    if n > 1 and min(e.min() for e in edges) < 1e-3:
        return  # a distance on a limit: rounding decides
    kept = np.mean([np.abs(dm[0] - dr) <= b for b in bins], axis=0)
    got = struc.lddt(atoms, models[0], aggregation=level, inclusion_radius=radius, distance_bins=bins, exclude_same_residue=same_residue)
    chain = np.cumsum([0] + [atoms.chain_id[i] != atoms.chain_id[i - 1] for i in range(1, n)])
    group = {"all": np.zeros(n, dtype=int), "atom": np.arange(n), "residue": residue, "chain": chain}[level]
    with np.errstate(invalid="ignore"):
        want = [float((kept * contact)[group == g].sum() / contact[group == g].sum()) if contact[group == g].sum() else np.nan for g in range(group.max() + 1)]
    harness.check(np.allclose(np.atleast_1d(got), want, atol=1e-3, equal_nan=True), "lddt differs from its definition", check=f"lddt ({level})", expected=want, got=np.atleast_1d(got).tolist(), why=WHY)


def shape(p):
    atoms, src = btgen.atoms(p, 1, 10, limit=20)
    X, n = atoms.coord.astype(np.float64), atoms.array_length()
    masses = np.array([p.pick([1.0, 12.0, 16.0]) for _ in range(n)]) if p.bool() else None
    harness.code(*src, f"masses = {None if masses is None else btgen.lit(masses)}", "print(struc.gyration_radius(atoms, masses), struc.mass_center(atoms, masses), struc.centroid(atoms))", imports=IMPORTS)
    w = masses if masses is not None else np.array([info.mass(e, is_residue=False) for e in atoms.element])
    centre = (w[:, None] * X).sum(0) / w.sum()
    got = np.asarray(struc.mass_center(atoms, masses))
    harness.check(np.allclose(got, centre, atol=2e-3), "mass_center differs from its formula", check="mass_center", expected=centre.tolist(), got=got.tolist(), why=WHY)
    want = float(np.sqrt((w * ((X - centre) ** 2).sum(-1)).sum() / w.sum()))
    got = float(struc.gyration_radius(atoms, masses))
    harness.check(abs(got - want) < 2e-3, "gyration_radius differs from its formula", check="gyration_radius", expected=want, got=got, why=WHY)
    harness.check(np.allclose(struc.centroid(atoms), X.mean(0), atol=2e-3), "centroid is not the mean position", check="centroid", expected=X.mean(0).tolist(), got=np.asarray(struc.centroid(atoms)).tolist(), why=WHY)
    extent = np.sort(np.linalg.eigvalsh(np.cov(X.T, bias=True))) if n > 3 else np.zeros(3)
    if extent[0] > 1e-2:  # atoms on one line or plane have no third axis
        order = harness.setting("order", p.pick([(0, 1, 2), (2, 1, 0), (1, 2, 0), (2, 0, 1)]), (0, 1, 2))
        harness.code(f"t = struc.orient_principal_components(atoms, order={order})", "print(t.apply(atoms.coord).var(axis=0))")
        values = np.sort(np.linalg.eigvalsh(np.cov((X - X.mean(0)).T, bias=True)))[::-1]
        t = struc.orient_principal_components(atoms, order=order)
        got = np.asarray(t.apply(atoms.coord), dtype=np.float64)
        want = np.array([values[order.index(i)] for i in range(3)])
        alt = np.array([values[order[i]] for i in range(3)])  # the documentation supports both readings of ``order``
        harness.check(np.allclose(got.var(0), want, atol=1e-2 * (1 + values[0])) or np.allclose(got.var(0), alt, atol=1e-2 * (1 + values[0])),
                      "orient_principal_components does not put the largest variance on the axis asked for", check="principal components", expected=want.tolist(), got=got.var(0).tolist(), why=WHY)
        harness.check(np.linalg.det(np.asarray(t.rotation, dtype=np.float64).reshape(3, 3)) > 0.9, "orient_principal_components mirrors the molecule", check="principal components: no mirror",
                      expected=1.0, got=float(np.linalg.det(np.asarray(t.rotation).reshape(3, 3))), why="A mirrored protein has the wrong chirality.")
    delta = harness.setting("delta", p.pick([1.0, 5.0, 2.5]), 1.0)
    pick = np.array([p.int(0, 3) != 3 for _ in range(n)])
    if pick.any() and np.ptp(X, axis=0).max() < 60 and (np.ptp(atoms.coord, axis=0) > 0).all():
        harness.code(f"hist, edges = struc.density(atoms, selection={btgen.lit(pick)}, delta={delta})", "print(hist.sum())")
        hist, _ = struc.density(atoms, selection=pick, delta=delta)
        harness.check(hist.sum() == pick.sum(), "density does not count every selected atom once", check="density: count", expected=int(pick.sum()), got=float(hist.sum()), why=WHY)


# The atoms that define each side chain angle, from the IUPAC rules. Leucine uses CD1 by convention.
CHI = {"SER": [("N", "CA", "CB", "OG")], "CYS": [("N", "CA", "CB", "SG")], "ASP": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
       "PHE": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")], "TRP": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")], "HIS": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "ND1")],
       "PRO": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD")], "LYS": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "CE"), ("CG", "CD", "CE", "NZ")],
       "ALA": [], "GLY": [], "MSE": None}
BACKBONE = [(("O3'", -1), ("P", 0), ("O5'", 0), ("C5'", 0)), (("P", 0), ("O5'", 0), ("C5'", 0), ("C4'", 0)), (("O5'", 0), ("C5'", 0), ("C4'", 0), ("C3'", 0)),
            (("C5'", 0), ("C4'", 0), ("C3'", 0), ("O3'", 0)), (("C4'", 0), ("C3'", 0), ("O3'", 0), ("P", 1)), (("C3'", 0), ("O3'", 0), ("P", 1), ("O5'", 1))]


def torsions(p):
    """Side chain angles of amino acids and backbone angles of nucleotides against the plain dihedral formula."""
    nucleic = p.bool()
    pool = tuple(btgen.NUCLEOTIDES) if nucleic else tuple(btgen.AMINO)
    atoms, source = btgen.residues(p, pool, 1, 5, hydrogens=p.bool())
    atoms.chain_id[:] = "A"
    shake = np.asarray(p.floats(atoms.array_length() * 3, -0.4, 0.4), dtype=np.float32).reshape(-1, 3)
    atoms.coord = atoms.coord + shake
    drop = p.pick([None, None, "CB", "CG", "O3'", "P"])
    if drop:
        atoms = atoms[atoms.atom_name != drop]
    stacked = p.bool()
    given = struc.stack([atoms, atoms]) if stacked else atoms
    harness.feature("torsions", "nucleic" if nucleic else "protein", stacked, drop)
    harness.code(*source, "atoms.chain_id[:] = 'A'", f"atoms.coord += np.array({np.round(shake, 3).tolist()!r}, dtype=np.float32)",
                 f"atoms = atoms[atoms.atom_name != {drop!r}]" if drop else "", "given = struc.stack([atoms, atoms])" if stacked else "given = atoms",
                 "print(struc.nucleotide_dihedral_backbone(given))" if nucleic else "print(struc.dihedral_side_chain(given))", imports=btgen.IMPORTS)
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    names = [atoms.res_name[i] for i in starts[:-1]]

    def place(residue, name):
        if residue < 0 or residue >= len(names):
            return None
        part = np.arange(starts[residue], starts[residue + 1])
        hit = part[atoms.atom_name[part] == name]
        return atoms.coord[hit[0]].astype(float) if len(hit) == 1 else None

    def angle(points):
        if any(q is None for q in points):
            return np.nan
        return float(struc.dihedral(*points))

    def same(got, want):
        got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
        if got.shape != want.shape or not np.array_equal(np.isnan(got), np.isnan(want)):
            return False
        delta = np.abs(got - want)[~np.isnan(want)]
        return bool(np.all(np.minimum(delta, 2 * np.pi - delta) < 1e-3))

    why = "Torsion angles describe the shape of a side chain or of a nucleic acid backbone. An angle from the wrong atoms gives a wrong rotamer or sugar conformation."
    with harness.rejects(strict=True) as r:
        if nucleic:
            got = np.stack(struc.nucleotide_dihedral_backbone(given), axis=-1)
        else:
            got = struc.dihedral_side_chain(given)
    if not r.ok:
        return
    if stacked:
        check_same = np.allclose(got[0], got[1], equal_nan=True)
        harness.check(check_same, "Two equal models have different torsion angles", check="torsions: models agree", why=why)
        got = got[0]
    if nucleic:
        want = np.array([[angle([place(i + shift, name) for name, shift in atoms_]) for atoms_ in BACKBONE] for i in range(len(names))])
        got = np.asarray(got, dtype=float)
        harness.check(same(got[:, 1:4], want[:, 1:4]), "nucleotide_dihedral_backbone differs from the dihedral angle of the atoms that define each backbone angle",
                      check="torsions: nucleotide backbone", expected=np.round(want[:, 1:4], 3).tolist(), got=np.round(got[:, 1:4], 3).tolist(), why=why)
        # The angles that span two residues exist only where Biotite sees a continuous chain: where it gives a value, the value must be right.
        between = np.where(np.isnan(got), np.nan, want)
        harness.check(same(got[:, [0, 4, 5]], between[:, [0, 4, 5]]), "A backbone angle between two nucleotides differs from the dihedral angle of its atoms",
                      check="torsions: between nucleotides", expected=np.round(want[:, [0, 4, 5]], 3).tolist(), got=np.round(got[:, [0, 4, 5]], 3).tolist(), why=why)
        return
    if any(CHI.get(name) is None for name in names):
        harness.check(np.asarray(got).shape == (len(names), 4), "dihedral_side_chain does not return four angles for each residue", check="torsions: shape", expected=(len(names), 4),
                      got=np.asarray(got).shape, why=why)
        return
    want = np.full((len(names), 4), np.nan)
    for i, name in enumerate(names):
        for k, quad in enumerate(CHI[name]):
            want[i, k] = angle([place(i, atom) for atom in quad])
    harness.check(same(got, want), "dihedral_side_chain differs from the dihedral angle of the atoms that define each side chain angle", check="torsions: side chains",
                  expected=np.round(want, 3).tolist(), got=np.round(np.asarray(got, dtype=float), 3).tolist(), why=why)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(9))
