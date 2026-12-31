#!/usr/bin/env python3
"""Fuzz the MetersetMap, the picture of how much radiation passes through each part of the open field.

Each input is a delivery: monitor units (MU, the amount of radiation), leaves and jaws at a few control points. Checks:

1. Each cell holds the sum, over the intervals, of the MU times the mean open share of the cell, as documented.
2. Splitting an interval that does not move, or adding points where no radiation is delivered, changes nothing.
3. The maps per gantry angle add up to the map of the whole delivery, and each holds the MU delivered at its angle.
4. A mirrored delivery gives the mirrored map, and the map grows in proportion to the MU.
"""

import numpy as np
from pmpgen import equal, exact, rng, text

from biofuzz import harness

with harness.instrumented_imports("pymedphys"):
    import pymedphys

IMPORTS = ["import numpy as np", "import pymedphys"]
WHY = "The MetersetMap of the machine's record is compared with that of the plan before a treatment goes on. A wrong map hides or invents a delivery error."


def leaves(p, gen, points, pairs, reach, moving, digits=1):
    """Bipolar positions [point, pair, bank]: each opening is around a centre that can lie off the axis"""
    centre = gen.uniform(-reach / 2, reach / 2, pairs)[None] + (gen.uniform(-reach / 4, reach / 4, (points, 1)) if moving else 0)
    half = gen.uniform(-reach / 20, reach / 4, (points if moving else 1, pairs))  # negative: the tips overlap, which closes the pair
    out = np.stack([-(centre - half), centre + half], axis=2) * np.ones((points, 1, 1))
    return np.round(out, digits)


def defined_map(mu, mlc, jaw, spacing, gap, widths, steps):
    """The documented map, cell by cell. The travel that sets the number of steps is that of the pairs between the jaws."""
    columns = np.arange(-round(gap / 2 / spacing), round(gap / 2 / spacing) + 1) * spacing
    edges = np.cumsum([0, *widths]) - sum(widths) / 2
    rows = np.arange(edges[0] + spacing / 2, edges[-1], spacing)
    pair = np.searchsorted(edges, rows) - 1

    def share(centres, low, high):
        return np.clip(np.minimum(centres + spacing / 2, high) - np.maximum(centres - spacing / 2, low), 0, None) / spacing

    out = np.zeros((len(rows), len(columns)))
    for i in range(len(mu) - 1):
        if mu[i + 1] == mu[i]:
            continue
        between = (edges[:-1] < jaw[i:i + 2, 1].max()) & (edges[1:] > -jaw[i:i + 2, 0].max())
        travel = max(np.abs(mlc[i + 1] - mlc[i])[between].max(initial=0), np.abs(jaw[i + 1] - jaw[i]).max())
        n = int(max(10, np.ceil(travel / spacing) * steps))
        total = 0
        for t in np.linspace(0, 1, n):
            m, j = mlc[i] + t * (mlc[i + 1] - mlc[i]), jaw[i] + t * (jaw[i + 1] - jaw[i])
            across = share(columns[None, :], -m[pair, 0][:, None], m[pair, 1][:, None])
            total = total + across * share(rows, -j[0], j[1])[:, None]
        out += (mu[i + 1] - mu[i]) * total / n
    return rows, columns, out


def scene(p, gen):
    pairs = p.int(2, 6)
    widths = p.pick([[5.0] * pairs, [10.0] * pairs, [10.0, *[5.0] * (pairs - 2), 10.0]])
    gap = p.pick([40.0, 60.0])
    spacing = p.pick([1.0, 2.5, 5.0, 0.5])
    n = p.int(2, 5)
    moving = p.bool()
    mu = np.concatenate([[0.0], np.cumsum(np.round(gen.uniform(0.5, 20, n - 1), 2))])
    mlc = leaves(p, gen, n, pairs, gap / 2, moving)
    half = sum(widths) / 2
    jaw = np.round(np.stack([gen.uniform(-0.2 * half, half, n), gen.uniform(0.2 * half, half, n)], axis=1) if p.bool() else np.full((n, 2), p.pick([half, half * 0.7])), 1)
    # A jaw exactly on the line between two pairs: the travel of the closed pair may set the number of steps or not.
    inner = np.cumsum(widths)[:-1] - half
    jaw = np.where(np.isclose(np.abs(jaw)[..., None], np.abs(inner)).any(-1), np.round(jaw + 0.1, 1), jaw)
    return mu, mlc, jaw, {"spacing": spacing, "max_leaf_gap": gap, "leaf_pair_widths": widths}


def show(mu, mlc, jaw, options):
    harness.code(f"mu, mlc, jaw = {text(mu)}, {text(mlc)}, {text(jaw)}", f"options = {options}", imports=IMPORTS)


def defined(p, gen):
    mu, mlc, jaw, options = scene(p, gen)
    steps = harness.setting("min_step_per_pixel", p.pick([10, 3, 25]), 10)
    options = {**options, "min_step_per_pixel": steps} if steps != 10 else options
    show(mu, mlc, jaw, options)
    harness.code("print(pymedphys.metersetmap.calculate_grid(mu, mlc, jaw, **options).values.tolist())")
    got = pymedphys.metersetmap.calculate_grid(mu, mlc, jaw, **options)
    rows, columns, want = defined_map(mu, mlc, jaw, options["spacing"], options["max_leaf_gap"], options["leaf_pair_widths"], steps)
    equal(got.coords["mlc"], columns, "the map has other positions along the leaves than documented", "metersetmap: coordinates", WHY)
    equal(got.coords["jaw"][1:-1], rows, "the map has other positions along the jaws than documented", "metersetmap: coordinates", WHY)
    equal(got.values[[0, -1]], np.zeros((2, len(columns))), "the map is open beyond the leaves", "metersetmap: definition", WHY)
    equal(got.values[1:-1], want, "the map differs from the MU times the open share of each cell", "metersetmap: definition", WHY, atol=1e-7)


def symmetric(p, gen):
    mu, mlc, jaw, options = scene(p, gen)
    show(mu, mlc, jaw, options)
    calculate = pymedphys.metersetmap.calculate_grid
    base = calculate(mu, mlc, jaw, **options).values
    kind = p.pick(["mirror", "upside down", "units", "hold", "split", "backwards"])
    harness.note("change", kind)
    want = base
    if kind == "mirror":
        changed = (mu, mlc[:, :, ::-1], jaw)
        want = base[:, ::-1]
    elif kind == "upside down":
        changed = (mu, mlc[:, ::-1], jaw[:, ::-1])
        options = {**options, "leaf_pair_widths": options["leaf_pair_widths"][::-1]}
        want = base[::-1]
    elif kind == "units":
        changed = (mu * 3, mlc, jaw)
        want = base * 3
    elif kind == "hold":  # the machine moves away and back while the beam is off
        k = p.int(0, len(mu) - 1)
        changed = (np.insert(mu, k, [mu[k]] * 2), np.insert(mlc, [k + 1, k + 1], [np.zeros_like(mlc[k]), mlc[k]], axis=0), np.insert(jaw, [k + 1, k + 1], [[1.0, 1.0], jaw[k]], axis=0))
    elif kind == "split":  # one interval as two deliveries of the same shape
        mlc, jaw = np.repeat(mlc[:1], len(mu), 0), np.repeat(jaw[:1], len(mu), 0)
        want = calculate(mu, mlc, jaw, **options).values
        changed = (mu[[0, -1]], mlc[:2], jaw[:2])
    else:
        changed = (mu[-1] - mu[::-1], mlc[::-1], jaw[::-1])
    harness.code(f"changed = {tuple(np.asarray(c).tolist() for c in changed)}", f"options2 = {options}", "print(pymedphys.metersetmap.calculate_grid(mu, mlc, jaw, **options).values.tolist())", "print(pymedphys.metersetmap.calculate_grid(*changed, **options2).values.tolist())")
    equal(calculate(*changed, **options).values, want, f"the map of the changed delivery ({kind}) is not the changed map", "metersetmap: symmetry", WHY, atol=1e-7)


def fields(p, gen):
    """Several fixed fields in one delivery, split by gantry angle"""
    mu, mlc, jaw, options = scene(p, gen)
    angles = [float(a) for a in gen.choice([0, 45, 90, 135, 180, -45, -90, -135, 20], p.int(1, 4), replace=False)]
    parts, start = [], 0.0
    for angle in angles:
        order = gen.permutation(len(mu))
        noise = np.round(gen.uniform(-0.4, 0.4, len(mu)), 1)
        gantry = angle + noise
        gantry[gantry > 180] -= 360
        parts.append((mu * p.pick([1, 2, 0.5]), gantry, np.zeros(len(mu)), mlc[order], jaw[order]))
    whole = [[], [], [], [], []]
    for part in parts:
        whole[0].extend((part[0] + start).tolist())
        start += part[0][-1]
        for k in range(1, 5):
            whole[k].extend(part[k].tolist())
    whole = [np.array(w) for w in whole]
    delivery = pymedphys.Delivery(*whole)
    harness.code(f"delivery = pymedphys.Delivery(*{[w.tolist() for w in whole]})", f"options = {options}", f"maps = delivery.metersetmap_grid({angles}, **options)", "print([m.values.sum() for m in maps], delivery.metersetmap_grid(**options).values.sum())", imports=IMPORTS)
    maps = delivery.metersetmap_grid(angles, **options)
    exact(len(maps), len(angles), "metersetmap_grid returns another number of maps than angles", "metersetmap: gantry angles", WHY)
    for angle, part, one in zip(angles, parts, maps):
        want = pymedphys.metersetmap.calculate_grid(part[0], part[3], part[4], **options).values
        equal(one.values, want, "the map of a gantry angle differs from that of the field delivered there", "metersetmap: gantry angles", WHY, atol=1e-7)
    equal(sum(m.values for m in maps), delivery.metersetmap_grid(**options).values, "the maps of the gantry angles do not add up to the whole", "metersetmap: gantry angles", WHY, atol=1e-7)
    old = {k if k != "spacing" else "grid_resolution": v for k, v in options.items()}
    equal(delivery.metersetmap(**old), delivery.metersetmap_grid(**options).values, "metersetmap and metersetmap_grid differ", "metersetmap: two functions", WHY)
    merged = pymedphys.Delivery.combine(*[pymedphys.Delivery(*part) for part in parts])
    equal(merged.monitor_units, whole[0], "combining deliveries gives other monitor units", "Delivery: combine", WHY)
    equal(merged.metersetmap_grid(**options).values, delivery.metersetmap_grid(**options).values, "combining deliveries gives another map", "Delivery: combine", WHY, atol=1e-7)


MODES = [defined, defined, symmetric, fields]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    p.pick(MODES)(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=24))
