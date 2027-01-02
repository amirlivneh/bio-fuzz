#!/usr/bin/env python3
"""Fuzz ``pymedphys.gamma``, which compares a delivered dose with the planned one.

Each input is a reference and an evaluation dose on grids of their own spacing in 1, 2 or 3 dimensions. Checks:

1. Gamma is never below its definition, the smallest combined distance over the whole interpolated evaluation grid.
2. Away from the edges, it exceeds the definition by no more than the documented bound of the search.
3. Points below the dose cutoff, and only these, have no value.
4. The options keep their promises: early stopping keeps the points that pass, a cap changes larger values only, a list
   of criteria equals single calls, a subset and a smaller memory budget keep the values, and the order and direction of
   the dimensions do not matter.
"""

import numpy as np
from pmpgen import Beam, axis, close, compiled_kernels, equal, exact, linear_sample, rng, text

from biofuzz import harness

with harness.instrumented_imports("pymedphys"):
    import pymedphys

compiled_kernels()

IMPORTS = ["import numpy as np", "import pymedphys"]
WHY = "Gamma decides whether a radiation treatment is delivered as planned. A wrong value can pass a faulty treatment or fail a good one."
SHELLS = {1: 0.5, 2: 0.791, 3: 1.090}  # c of the documented bound
NAMES = {1: ("x",), 2: ("y", "x"), 3: ("z", "y", "x")}


def within(axes, point, radius, steps):
    """Fine sample points around a reference point, inside the evaluation grid"""
    lines = []
    for a, x in zip(axes, point):
        lo, hi = max(a[0], x - radius), min(a[-1], x + radius)
        if lo > hi:
            lo = hi = min(max(x, a[0]), a[-1])
        lines.append(np.unique(np.concatenate([np.linspace(lo, hi, steps), a[(a >= lo) & (a <= hi)], [min(max(x, a[0]), a[-1])]])))
    return np.stack([m.ravel() for m in np.meshgrid(*lines, indexing="ij")], axis=1), max(np.diff(x).max(initial=0) for x in lines)


def definition(axes, values, point, dose, dose_criterion, distance):
    """(smallest combined distance found, place, slack): the exact value lies in [found - slack, found].

    A search over a fine mesh, repeated around the best place with a finer mesh.
    """
    dims = len(axes)
    steps = {1: 401, 2: 61, 3: 21}[dims]

    def score(points):
        away = ((points - point) ** 2).sum(1) / distance**2
        return np.sqrt(away + ((linear_sample(axes, values, points) - dose) / dose_criterion) ** 2)

    start = np.clip(point, [a[0] for a in axes], [a[-1] for a in axes])[None]
    best, place = float(score(start)[0]), start[0]
    radius = best * distance * (1 + 1e-9)
    if radius == 0:
        return 0.0, place, 0.0
    points, step = within(axes, point, radius, steps)
    scores = score(points)
    if scores.min() < best:
        best, place = float(scores.min()), points[scores.argmin()]
    # The slope bounds how far the exact value can lie below the best mesh point.
    slack = steepest(axes, values, point, radius, dose_criterion, distance) * step * np.sqrt(dims) / 2 / distance
    for _ in range(4):
        points, step = within(axes, place, step, 11)
        scores = score(points)
        if scores.min() < best:
            best, place = float(scores.min()), points[scores.argmin()]
    return best, place, slack


def steepest(axes, values, place, radius, dose_criterion, distance):
    """sqrt(1 + G^2), with G the steepest slope of the dose near a place, in dose criteria per distance criterion"""
    index = [slice(max(0, int(np.searchsorted(a, x - radius, side="right")) - 1), int(np.searchsorted(a, x + radius, side="left")) + 1) for a, x in zip(axes, place)]
    piece, total = values[tuple(index)], 0.0
    for d, a in enumerate(axes):
        if piece.shape[d] > 1:
            shape = [-1 if i == d else 1 for i in range(len(axes))]
            total += (np.abs(np.diff(piece, axis=d)) / np.diff(a[index[d]]).reshape(shape)).max() ** 2
    return float(np.sqrt(1 + total * (distance / dose_criterion) ** 2))


def scene(p, gen):
    """Two dose grids over one region, and their criteria"""
    dims = p.pick([1, 1, 2, 2, 3])
    sizes = {1: (6, 40), 2: (4, 12), 3: (3, 5)}[dims]
    reference_axes = [axis(p, gen, *sizes) for _ in range(dims)]
    same = p.bool()
    evaluation_axes = []
    for a in reference_axes:
        if same:
            evaluation_axes.append(a)
            continue
        spacing = p.pick([1.0, 1.25, 2.0, 2.5, 3.0])
        margin = p.pick([0.0, 5.0, 10.0]) if dims < 3 else p.pick([0.0, 5.0])
        first = a[0] - margin + p.pick([0.0, 0.3, 0.5])
        evaluation_axes.append(np.round(first + spacing * np.arange(max(2, int((a[-1] + margin - first) / spacing) + 1)), 4))
    beam = Beam(gen, reference_axes, p.int(1, 3))
    # The search in three dimensions takes seconds where gamma is large, so the doses differ less there.
    noise = p.pick([0.0, 0.01, 0.03] if dims < 3 else [0.0, 0.01])
    reference = np.round(beam(reference_axes), 4)
    evaluation = beam(evaluation_axes, p.pick([0.0, 0.5, 1.0, 2.0, 4.0] if dims < 3 else [0.0, 0.5, 1.0])) * p.pick([1.0, 1.01, 1.02, 1.03, 1.05, 0.97] if dims < 3 else [1.0, 1.01, 1.02])
    evaluation = np.round(evaluation + noise * gen.normal(size=evaluation.shape), 4)
    return dims, reference_axes, reference, evaluation_axes, evaluation


def slow(ref_axes, ref, ev_axes, ev, percent, distance, dose, cutoff=20):
    """Whether gamma can exceed 5 in three dimensions, where the search then takes minutes, as documented for ``gamma_cap``"""
    if len(ref_axes) < 3:
        return False
    points = np.stack([m.ravel() for m in np.meshgrid(*ref_axes, indexing="ij")], axis=1)
    near = np.clip(points, [a[0] for a in ev_axes], [a[-1] for a in ev_axes])
    limit = np.hypot(np.linalg.norm(near - points, axis=1) / distance, (linear_sample(ev_axes, ev, near) - ref.ravel()) / (percent / 100 * dose))
    return bool(limit[ref.ravel() >= cutoff / 100 * ref.max()].max(initial=0) > 5)


def criteria(p, dims):
    values = [3, 2, 1, 5] if dims < 3 else [3, 5, 2]
    return p.pick(values), p.pick(values)


def grid(name, dims, axes, values):
    coords = ", ".join(f"{n!r}: {text(a)}" for n, a in zip(NAMES[dims], axes))
    harness.code(f"{name} = pymedphys.Grid({text(values)}, {{{coords}}})", imports=IMPORTS)
    return pymedphys.Grid(values, dict(zip(NAMES[dims], axes)))


def call(options):
    return "".join(f", {k}={v!r}" for k, v in options.items())


def defined(p, gen):
    dims, ref_axes, ref, ev_axes, ev = scene(p, gen)
    percent, distance = criteria(p, dims)
    options = {}
    local = harness.setting("normalisation", p.pick(["global", "global", "local"]), "global") == "local"
    if local:
        options["normalisation"] = "local"
    cutoff = harness.setting("lower_dose_cutoff_percent", p.pick([20, 10, 50]), 20)
    if cutoff != 20:
        options["lower_dose_cutoff_percent"] = cutoff
    step = harness.setting("search_step_fraction", p.pick([0.1, 0.1, 0.05, 0.2]), 0.1)
    if step != 0.1:
        options["search_step_fraction"] = step
    if p.bool():
        options["interpolator"] = harness.setting("interpolator", p.pick(["scipy", "pymedphys"]), None)
    normal = float(ref.max())
    if p.int(0, 3) == 0:
        normal = options["normalisation_dose"] = harness.setting("normalisation_dose", round(normal * p.pick([0.9, 1.1]), 3), None)
    if slow(ref_axes, ref, ev_axes, ev, percent, distance, normal * (cutoff / 100 if local else 1), cutoff * 0.9):
        return
    reference, evaluation = grid("reference", dims, ref_axes, ref), grid("evaluation", dims, ev_axes, ev)
    harness.code(f"result = pymedphys.gamma(reference, evaluation, {percent}, {distance}{call(options)})", "print(result.values.tolist())")
    got = pymedphys.gamma(reference, evaluation, percent, distance, **options).values
    limit = cutoff / 100 * normal
    clear = np.abs(ref - limit) > 1e-9
    exact(np.isnan(got[clear]).tolist(), (ref < limit)[clear].tolist(), "gamma leaves out other points than those below the dose cutoff", "gamma: analysed points", WHY)
    analysed = np.argwhere(~np.isnan(got))
    for index in analysed[gen.permutation(len(analysed))[: {1: 12, 2: 6, 3: 3}[dims]]]:
        index = tuple(int(i) for i in index)
        point = np.array([a[i] for a, i in zip(ref_axes, index)])
        criterion = percent / 100 * (ref[index] if local else normal)
        best, place, slack = definition(ev_axes, ev, point, ref[index], criterion, distance)
        value = float(got[index])
        harness.note("point", f"{index}: gamma {value:.6g}, definition {best:.6g}")
        harness.check(value >= best - slack - 1e-7, "gamma is lower than its definition allows, so a failing point can pass",
                      check="gamma: not below the definition", expected=best, got=value, why=WHY)
        bound = SHELLS[dims]
        reach = value * distance + bound * step * distance
        inside = all(a[0] + reach <= x <= a[-1] - reach for a, x in zip(ev_axes, point))
        if inside:
            slope = steepest(ev_axes, ev, place, bound * step * distance + 1e-6, criterion, distance)
            harness.check(value <= best + bound * step * slope + 1e-7, "gamma is higher than the documented bound of its search",
                          check="gamma: documented bound", expected=best, got=value, why=WHY)


def promised(p, gen):
    """The options against the plain call"""
    dims, ref_axes, ref, ev_axes, ev = scene(p, gen)
    percent, distance = criteria(p, dims)
    if slow(ref_axes, ref, ev_axes, ev, percent, distance, float(ref.max())):
        return
    reference, evaluation = grid("reference", dims, ref_axes, ref), grid("evaluation", dims, ev_axes, ev)
    base = pymedphys.gamma(reference, evaluation, percent, distance)
    plain = base.values
    harness.code(f"plain = pymedphys.gamma(reference, evaluation, {percent}, {distance}).values")
    kind = p.pick(["skip", "cap", "list", "subset", "memory", "layout", "scipy", "units", "counts", "nan"])
    harness.note("option", kind)
    done = ~np.isnan(plain)

    def run(options, first=percent, second=distance):
        harness.code(f"result = pymedphys.gamma(reference, evaluation, {first!r}, {second!r}{call(options)})")
        return pymedphys.gamma(reference, evaluation, first, second, **options)

    if kind == "skip":
        got = run({"skip_once_passed": True}).values
        harness.code("print((result.values <= 1).tolist(), (plain <= 1).tolist())")
        near = done & (np.abs(plain - 1) > 1e-9)
        exact((got <= 1)[near].tolist(), (plain <= 1)[near].tolist(), "skip_once_passed changes which points pass", "gamma: skip_once_passed", WHY)
        equal(got[done & (plain > 1)], plain[done & (plain > 1)], "skip_once_passed changes the values of failing points", "gamma: skip_once_passed", WHY)
    elif kind == "cap":
        cap = p.pick([1.1, 1.5, 2.0, 3.0])
        got = run({"gamma_cap": cap}).values
        harness.code("print(result.values.tolist(), plain.tolist())")
        equal(np.isnan(got), ~done, "gamma_cap changes which points have a value", "gamma: gamma_cap", WHY)
        harness.check((got[done] <= cap).all(), "gamma_cap does not cap the values", check="gamma: gamma_cap", expected=cap, got=float(got[done].max(initial=0)), why=WHY)
        far = done & (plain < cap) & (np.abs(plain - cap) > 1e-9)
        # The steps of the search depend on the cap beyond the distance criterion, so only values within it are the same.
        near = far & (plain <= 1)
        equal(got[near], plain[near], "gamma_cap changes the values of points that pass", "gamma: gamma_cap", WHY)
    elif kind == "list":
        percents, distances = [percent, 4, 2.5], [distance, 2.5]
        got = run({}, percents, distances)
        harness.code("print([r.values.tolist() for r in result])")
        exact(len(got), 6, "gamma returns another number of results than pairs of criteria", "gamma: lists of criteria", WHY)
        i, j = p.int(0, 2), p.int(0, 1)
        one = pymedphys.gamma(reference, evaluation, percents[i], distances[j]).values
        equal(got[2 * i + j].values, one, "gamma for a list of criteria differs from the call with one pair", "gamma: lists of criteria", WHY)
    elif kind == "subset":
        count = p.int(1, 30)
        got = run({"random_subset": count, "random_state": p.int(0, 99)}).values
        harness.code("print(result.values.tolist(), plain.tolist())")
        chosen = ~np.isnan(got)
        exact(int(chosen.sum()), min(count, int(done.sum())), "random_subset analyses another number of points", "gamma: random_subset", WHY)
        equal(got[chosen], plain[chosen], "random_subset changes the values", "gamma: random_subset", WHY)
    elif kind == "memory":
        got = run({"memory_budget_bytes": p.pick([10**5, 10**6]) * (50 if dims == 3 else 1)}).values
        harness.code("print(result.values.tolist(), plain.tolist())")
        equal(got, plain, "memory_budget_bytes changes gamma", "gamma: memory_budget_bytes", WHY)
    elif kind == "scipy":
        got = run({"interpolator": "scipy"}).values
        harness.code("print(result.values.tolist(), plain.tolist())")
        equal(got, plain, "the two interpolators give different gamma values", "gamma: interpolators", WHY, atol=1e-6)
    elif kind == "layout":
        names = NAMES[dims]
        moved = []
        for name, axes, values in (("reference", ref_axes, ref), ("evaluation", ev_axes, ev)):
            order = [int(i) for i in gen.permutation(dims)]
            flips = [p.bool() for _ in range(dims)]
            out = np.transpose(values, order)
            coords = {}
            for d, i in enumerate(order):
                a = axes[i]
                if flips[i]:
                    a, out = a[::-1], np.flip(out, d)
                coords[names[i]] = a
            harness.code(f"{name} = pymedphys.Grid({text(out)}, {{{', '.join(f'{k!r}: {text(v)}' for k, v in coords.items())}}})")
            moved.append((pymedphys.Grid(out, coords), order, flips))
        got = pymedphys.gamma(moved[0][0], moved[1][0], percent, distance)
        harness.code(f"result = pymedphys.gamma(reference, evaluation, {percent}, {distance})", "print(result.dims, result.values.tolist(), plain.tolist())")
        _, order, flips = moved[0]
        want = np.transpose(plain, order)
        for d, i in enumerate(order):
            want = np.flip(want, d) if flips[i] else want
        equal(got.values, want, "gamma depends on the order or direction of the dimensions", "gamma: layout", WHY)
    elif kind == "units":
        harness.code("scaled = [pymedphys.Grid(g.values * 100, dict(g.coords)) for g in (reference, evaluation)]", f"result = pymedphys.gamma(*scaled, {percent}, {distance})", "print(result.values.tolist(), plain.tolist())")
        near = np.abs(ref - 0.2 * ref.max()) > 1e-9
        got = pymedphys.gamma(*[pymedphys.Grid(g.values * 100, dict(g.coords)) for g in (reference, evaluation)], percent, distance).values
        equal(got[near], plain[near], "gamma changes when both doses are given in cGy instead of Gy", "gamma: dose units", WHY, atol=1e-6)
    elif kind == "counts":
        harness.code("counts = pymedphys.gamma_pass_counts(plain)", "print(counts, plain.tolist())")
        counts = pymedphys.gamma_pass_counts(plain)
        want = (int((plain[done] <= 1).sum()), int(done.sum()))
        exact((counts.passed, counts.analysed), want, "gamma_pass_counts counts other points", "gamma_pass_counts", WHY)
        exact((base.counts.passed, base.counts.analysed), want, "the counts of the result differ from its values", "gamma_pass_counts", WHY)
        rows = [np.ma.masked_invalid(row) for row in plain] if dims > 1 else [np.ma.masked_invalid(plain), np.ma.masked_invalid(plain)]
        harness.code(f"print(pymedphys.gamma_pass_counts([np.ma.masked_invalid(row) for row in {'plain' if dims > 1 else '[plain, plain]'}]))")
        counted = pymedphys.gamma_pass_counts(rows)
        twice = 1 if dims > 1 else 2
        exact((counted.passed, counted.analysed), (want[0] * twice, want[1] * twice), "gamma_pass_counts counts other points for a list of masked arrays", "gamma_pass_counts: masked arrays", WHY)
        if want[1]:
            equal(counts.percent_passed, 100 * want[0] / want[1], "percent_passed is wrong", "gamma_pass_counts", WHY)
        k = p.int(0, dims - 1)
        i = p.int(0, plain.shape[k] - 1)
        part = base.isel(**{NAMES[dims][k]: i})
        cut = np.take(plain, i, axis=k)
        exact((part.passed, part.counts.analysed), (int((cut <= 1).sum()), int((~np.isnan(cut)).sum())), "the counts of a slice of the result differ from its values", "gamma_pass_counts", WHY)
    elif kind == "nan":
        hidden = gen.random(ref.shape) < 0.2
        hidden.flat[int(ref.argmax())] = False  # the largest dose stays, so the normalisation does too
        values = np.where(hidden, np.nan, ref)
        harness.code(f"reference = pymedphys.Grid(np.where(np.array({text(hidden)}), np.nan, reference.values), dict(reference.coords))")
        reference = pymedphys.Grid(values, dict(zip(NAMES[dims], ref_axes)))
        got = run({"exclude_nan_reference": True}).values
        harness.code("print(result.values.tolist(), plain.tolist())")
        equal(got, np.where(hidden, np.nan, plain), "exclude_nan_reference changes the other points", "gamma: exclude_nan_reference", WHY)
    assert close(plain, base.values)


def slices(p, gen):
    """A measured plane or line (one position along a dimension) against a planned volume or plane, and the other way round"""
    axes = [axis(p, gen, 4, 9) for _ in range(2)]
    beam = Beam(gen, axes, 2)
    values = np.round(beam(axes), 4)
    line = np.round(beam(axes, p.pick([0.0, 1.0, 2.0])) * p.pick([1.0, 1.03]), 4)
    percent, distance = p.pick([3, 2, 5]), p.pick([3, 2, 5])
    k = p.int(0, len(axes[0]) - 1)
    away = p.pick([0.0, 0.0, 1.0, 2.5])
    at = round(float(axes[0][k]) + away, 4)
    if p.bool():
        # evaluation: one line. The search moves along it, and the distance to it adds in quadrature.
        reference = grid("reference", 2, axes, values)
        harness.code(f"evaluation = pymedphys.Grid({text(line[k:k + 1])}, {{'y': [{at}], 'x': {text(axes[1])}}})", f"result = pymedphys.gamma(reference, evaluation, {percent}, {distance})", "print(result.values.tolist())")
        got = pymedphys.gamma(reference, pymedphys.Grid(line[k:k + 1], {"y": [at], "x": axes[1]}), percent, distance).values
        ev_axes, ev = [np.array([at]), axes[1]], line[k:k + 1]
        ref_axes, ref = axes, values
    else:
        evaluation = grid("evaluation", 2, axes, line)
        harness.code(f"reference = pymedphys.Grid({text(values[k:k + 1])}, {{'y': [{at}], 'x': {text(axes[1])}}})", f"result = pymedphys.gamma(reference, evaluation, {percent}, {distance})", "print(result.values.tolist())")
        got = pymedphys.gamma(pymedphys.Grid(values[k:k + 1], {"y": [at], "x": axes[1]}), evaluation, percent, distance).values
        ref_axes, ref, ev_axes, ev = [np.array([at]), axes[1]], values[k:k + 1], axes, line
    criterion = percent / 100 * ref.max()
    analysed = np.argwhere(~np.isnan(got))
    for index in analysed[gen.permutation(len(analysed))[:6]]:
        index = tuple(int(i) for i in index)
        point = np.array([a[i] for a, i in zip(ref_axes, index)])
        best, _, slack = definition(ev_axes, ev, point, ref[index], criterion, distance)
        harness.check(got[index] >= best - slack - 1e-7, "gamma against a single plane is lower than its definition allows", check="gamma: single plane", expected=best, got=float(got[index]), why=WHY)
        nearest = np.clip(point, [a[0] for a in ev_axes], [a[-1] for a in ev_axes])
        there = float(np.hypot((linear_sample(ev_axes, ev, nearest[None])[0] - ref[index]) / criterion, np.linalg.norm(nearest - point) / distance))
        harness.check(got[index] <= there + 1e-7, "gamma against a single plane is higher than at the nearest point", check="gamma: single plane", expected=there, got=float(got[index]), why=WHY)


MODES = [defined, defined, promised, promised, slices]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=24), warm_up=bytes(40))
