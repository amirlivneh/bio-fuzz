#!/usr/bin/env python3
"""Fuzz the points that Biotite puts on the surface of a molecule.

``solvent_accessible_surface`` and ``solvent_excluded_surface`` give points, normals and the atom of each point. Each input is
two atoms, or a cluster of 3 to 40 atoms, with radii of 1.2 to 2.2 Å.
Checks:

1. The point of an atom is on the sphere of that atom, and no point is inside another atom.
2. A water molecule that touches the surface at a point does not overlap an atom.
3. The number of points gives the area: the formula for two atoms (two caps and a saddle), and the area from ``sasa``.
4. With an ``atom_filter``, the points of the chosen atoms are the same points as without it.
"""

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc

IMPORTS = ["import numpy as np", "import biotite.structure as struc"]
WHY = "The points look like a normal surface, so a user cannot see that the area or the shape is wrong."
TOLERANCE = 2e-3  # Å, for coordinates in 32-bit numbers


def two_atom_area(r1, r2, distance, probe):
    """The two caps and the saddle between two atoms, or None when the probe does not touch both atoms."""
    a, b = r1 + probe, r2 + probe
    x = (distance**2 + a**2 - b**2) / (2 * distance)
    if abs(x) >= a or abs(distance - x) >= b:  # rounding decides which one it is when the spheres just touch
        return None
    ring = np.sqrt(a**2 - x**2)  # the probe center runs around the axis on this circle
    start = np.arccos(ring / probe) if ring < probe else 0.0
    ends = np.arcsin(x / a), np.arcsin((distance - x) / b)
    if min(ends) <= start:  # one atom is mostly behind the other, so the saddle has another shape
        return None
    saddle = sum(2 * np.pi * probe * (ring * (end - start) - probe * (np.sin(end) - np.sin(start))) for end in ends)
    return 2 * np.pi * r1**2 * (1 + x / a) + 2 * np.pi * r2**2 * (1 + (distance - x) / b) + saddle


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    pair = p.bool()
    n = 2 if pair else p.int(3, 40)
    rng = np.random.default_rng(p.int(0, 2**32 - 1))
    probe = p.pick([1.4, 1.7, 1.0])
    density = p.pick([60.0, 100.0])
    radii = rng.uniform(1.2, 2.2, n).round(2)
    if pair:
        coord = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, round(rng.uniform(1.2, radii.sum() + 2 * probe), 2)]])
    else:
        coord = rng.uniform(0, n ** (1 / 3) * p.float(1.5, 3.0), (n, 3)).round(2)
    chosen = rng.random(n) < 0.5
    harness.feature("kind", "pair" if pair else "cluster", probe)
    harness.code(f"radii = np.array({radii.tolist()})", f"atoms = struc.AtomArray({n})", f"atoms.coord = np.array({coord.tolist()}, dtype=np.float32)",
                 f"options = dict(probe_radius={probe}, point_density={density}, vdw_radii=radii, ignore_ions=False)",
                 "for surface in (struc.solvent_accessible_surface, struc.solvent_excluded_surface):", "    points, normals, index = surface(atoms, **options)",
                 f"    print(surface.__name__, len(points) / {density}, 'Å²')", imports=IMPORTS)
    atoms = struc.AtomArray(n)
    atoms.coord = coord.astype(np.float32)
    options = dict(probe_radius=probe, point_density=density, vdw_radii=radii, ignore_ions=False)
    for name in ("solvent_accessible_surface", "solvent_excluded_surface"):
        surface = getattr(struc, name)
        outer = probe if name == "solvent_accessible_surface" else 0.0
        points, normals, index = surface(atoms, **options)
        apart = np.linalg.norm(points[:, None].astype(float) - coord[None], axis=-1) - radii - outer
        water = points + (probe - outer) * normals
        free = np.linalg.norm(water[:, None].astype(float) - coord[None], axis=-1) - radii - probe
        own = index >= 0
        off = np.abs(apart[own, index[own]]).max(initial=0)
        harness.check(off <= TOLERANCE and apart.min(initial=0) >= -TOLERANCE, f"{name} puts points inside an atom or away from the atom they belong to", check=f"{name}: position",
                      expected=0.0, got=[float(off), float(apart.min(initial=0))], why=WHY)
        harness.check(free.min(initial=0) >= -TOLERANCE, f"The water molecule at a point of {name} overlaps an atom", check=f"{name}: water", expected=0.0,
                      got=float(free.min(initial=0)), why=WHY)
        part, _, part_index = surface(atoms, atom_filter=chosen, **options)
        want = points[own][chosen[index[own]]]
        got = part[part_index >= 0]
        harness.check(np.array_equal(want, got), f"{name} moves the points of an atom when only some atoms are chosen", check=f"{name}: atom_filter", expected=len(want), got=len(got), why=WHY)
        area = len(points) / density
        if outer:
            exact = float(np.nansum(struc.sasa(atoms, probe_radius=probe, point_number=2000, vdw_radii=radii, ignore_ions=False)))
        else:
            exact = two_atom_area(*radii, coord[1, 2], probe) if pair else None
        if exact is not None:
            # each of the n caps ends at a circle, where whole points are counted
            allowed = 0.03 * exact + 1.5
            harness.check(abs(area - exact) <= allowed, f"The points of {name} do not give the area of the surface", check=f"{name}: area", expected=exact, got=area, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(2, per=12))
