#!/usr/bin/env python3
"""Fuzz linear interpolation and ``pymedphys.Grid``, on which gamma and the dose profiles rest.

Checks:

1. ``interp`` and the functions for 1, 2 and 3 dimensions give the multilinear formula, for points and for grids of points.
2. A grid keeps every value at its own coordinate through selections, reversals, transpositions and resampling.
3. The statistics of a grid equal those of NumPy, and the highest and lowest points are where the values say.
"""

import copy
import pickle

import numpy as np
from pmpgen import axis, equal, exact, linear_sample, rng, text

from biofuzz import harness

harness.no_jit_when_fuzzing("pymedphys")

with harness.instrumented_imports("pymedphys"):
    import pymedphys
    from pymedphys import interpolate

IMPORTS = ["import numpy as np", "import pymedphys"]
WHY = "Doses at the points of a comparison come from this interpolation, so a wrong value changes the result of a treatment check."
NAMES = ("z", "y", "x")


def scene(p, gen, uneven=False):
    dims = p.int(1, 3)
    axes = [axis(p, gen, 2, {1: 12, 2: 7, 3: 5}[dims]) for _ in range(dims)]
    if uneven:
        axes = [np.round(a + gen.uniform(0, 0.4, len(a)), 3) for a in axes]
    return dims, axes, np.round(gen.uniform(0, 3, [len(a) for a in axes]), 3)


def inside(p, gen, a, n):
    """Positions along a dimension: free, on the known coordinates, or its ends"""
    kind = p.int(0, 2)
    if kind == 0:
        return np.round(gen.uniform(a[0], a[-1], n), 3).clip(a[0], a[-1])
    return gen.choice(a if kind == 1 else a[[0, -1]], n)


def functions(p, gen):
    uneven = p.bool()
    dims, axes, values = scene(p, gen, uneven)
    known = "[" + ", ".join(f"np.array({text(a)})" for a in axes) + "]"
    harness.code("from pymedphys import interpolate", f"known = {known}", f"values = np.array({text(values)})", imports=IMPORTS)
    points = np.stack([inside(p, gen, a, p.int(1, 6)) if i < 0 else inside(p, gen, a, 6) for i, a in enumerate(axes)], axis=1)
    outside = p.bool()
    fill = p.pick([None, 0.0, -1.0])
    if outside:
        points[0, p.int(0, dims - 1)] = max(a[-1] for a in axes) + 1.0
    out = np.array([any(x < a[0] or x > a[-1] for x, a in zip(row, axes)) for row in points])
    want = np.full(len(points), np.nan if fill is None else fill)
    want[~out] = linear_sample(axes, values, points[~out])
    layout = p.pick(["C", "F", "float32"])
    given = np.asfortranarray(values) if layout == "F" else values.astype(np.float32) if layout == "float32" else values
    if layout == "float32":
        want[~out] = linear_sample(axes, given.astype(float), points[~out])
        harness.code("values = values.astype(np.float32)")
    harness.code(f"points = np.array({text(points)})")
    if uneven or p.bool():
        name = f"interp_linear_{dims}d"
        first = axes[0] if dims == 1 else axes
        harness.code(f"print(interpolate.{name}(known{'[0]' if dims == 1 else ''}, values, points, extrap_fill_value={fill}).tolist())")
        got = getattr(interpolate, name)(first, given, points, extrap_fill_value=fill)
        equal(got, want, f"{name} differs from linear interpolation", "interpolate: functions by dimension", WHY)
        return
    harness.code(f"print(interpolate.interp(known, values, points_interp=points, bounds_error=False, extrap_fill_value={fill}).tolist())")
    equal(interpolate.interp(axes, given, points_interp=points, bounds_error=False, extrap_fill_value=fill), want, "interp at points differs from linear interpolation", "interpolate: interp", WHY)
    lines = [np.sort(inside(p, gen, a, p.int(1, 4))) for a in axes]
    harness.code(f"lines = [{', '.join(f'np.array({text(x)})' for x in lines)}]", "print(interpolate.interp(known, values, coords_interp=lines, keep_dims=True).tolist())")
    mesh = np.stack([m.ravel() for m in np.meshgrid(*lines, indexing="ij")], axis=1)
    want = linear_sample(axes, given.astype(float), mesh).reshape([len(x) for x in lines])
    equal(interpolate.interp(axes, given, coords_interp=lines, keep_dims=True), want, "interp at a grid of points differs from linear interpolation", "interpolate: interp", WHY)


def lookup(grid):
    """{coordinates by name: value}, however the grid is stored"""
    out = {}
    fixed = tuple(grid.fixed_coords.items())
    for index in np.ndindex(grid.shape):
        key = fixed + tuple((name, float(grid.coords[name][i])) for name, i in zip(grid.dims, index))
        out[tuple(sorted(key))] = float(grid.values[index])
    return out


def grids(p, gen):
    dims, axes, values = scene(p, gen, p.bool())
    names = NAMES[3 - dims:]
    axes = [a[::-1] if p.int(0, 3) == 0 else a for a in axes]
    for i, a in enumerate(axes):
        values = values if a[0] < a[-1] else np.flip(values, i)
    if p.bool():
        values = np.round(values, 1)  # equal values, for ties
    grid = pymedphys.Grid(values, dict(zip(names, axes)))
    harness.code(f"grid = pymedphys.Grid({text(values)}, {{{', '.join(f'{n!r}: {text(a)}' for n, a in zip(names, axes))}}})", imports=IMPORTS)
    table = lookup(grid)

    def kept(new, part, what):
        harness.check(lookup(new) == part, f"{what} moves values to other coordinates", check="Grid: values stay at their coordinates", expected=part, got=lookup(new), why=WHY)

    for _ in range(p.int(1, 4)):
        step = p.pick(["ascending", "transpose", "isel", "sel", "reorder", "copy", "reduce", "extremes", "interp", "sample", "resample"])
        names_now = grid.dims
        if step == "ascending":
            grid = grid.ascending()
            harness.code("grid = grid.ascending()")
            exact(all((np.diff(c) > 0).all() for c in grid.coords.values()), True, "ascending leaves a dimension in descending order", "Grid: ascending", WHY)
            kept(grid, table, "ascending")
        elif step == "transpose" and names_now:
            order = [names_now[i] for i in gen.permutation(len(names_now))]
            harness.code(f"grid = grid.transpose(*{order})")
            grid = grid.transpose(*order)
            exact(grid.dims, tuple(order), "transpose gives another order", "Grid: transpose", WHY)
            kept(grid, table, "transpose")
        elif step == "isel" and names_now:
            name = p.pick(names_now)
            n = grid.coords[name].size
            if p.bool():
                i = p.int(-n, n - 1)
            else:
                i = slice(p.pick([None, 0, 1 if n > 1 else 0]), None, p.pick([None, 1, 2]))
            harness.code(f"grid = grid.isel({name}={i!r})")
            keep = set(np.atleast_1d(grid.coords[name][i]).tolist())
            grid = grid.isel(**{name: i})
            table = {k: v for k, v in table.items() if dict(k)[name] in keep}
            kept(grid, table, "isel")
        elif step == "sel" and names_now:
            name = p.pick(names_now)
            c = grid.coords[name]
            low, high = float(c.min()), float(c.max())
            at = float(inside(p, gen, np.sort(c), 1)[0]) if p.bool() else (low + float(np.sort(c)[min(1, c.size - 1)])) / 2
            if not low <= at <= high:
                continue
            harness.code(f"grid = grid.sel({name}={at!r}, method='nearest')")
            away = np.abs(c - at)
            nearest = float(c[away <= away.min()].min())
            grid = grid.sel(**{name: at}, method="nearest")
            exact(float(grid.fixed_coords[name]), nearest, "sel picks another coordinate than the nearest one", "Grid: sel nearest", WHY)
            table = {k: v for k, v in table.items() if dict(k)[name] == nearest}
            kept(grid, table, "sel")
        elif step == "reorder" and names_now:
            other = grid.transpose(*[names_now[i] for i in gen.permutation(len(names_now))]).isel(**{names_now[0]: slice(None, None, -1)})
            kept(grid.reorder_like(other), table, "reorder_like")
            exact(grid.reorder_like(other).dims, other.dims, "reorder_like gives another order", "Grid: reorder_like", WHY)
        elif step == "copy":
            grid = pickle.loads(pickle.dumps(grid)) if p.bool() else copy.deepcopy(grid)
            kept(grid, table, "a copy")
        elif step == "reduce" and names_now:
            dim = p.pick([None, *names_now])
            number = names_now.index(dim) if dim else None
            function = p.pick(["max", "min", "mean", "sum", "std"])
            harness.code(f"print(grid.{function}(dim={dim!r}))")
            result = getattr(grid, function)(dim=dim)
            got = getattr(result, "values", result)
            equal(got, getattr(np, function)(grid.values, axis=number), f"Grid.{function} differs from numpy.{function}", "Grid: statistics", WHY)
        elif step == "extremes":
            for method, extreme in (("max_point", np.max), ("min_point", np.min)):
                harness.code(f"print(grid.{method}())")
                point = getattr(grid, method)()
                value = extreme(grid.values)
                equal(point.values, value, f"{method} gives another value than the extreme of the grid", "Grid: extreme points", WHY)
                key = tuple(sorted((k, float(v)) for k, v in point.fixed_coords.items()))
                exact(table.get(key), float(value), f"{method} gives a place where the grid has another value", "Grid: extreme points", WHY)
        elif names_now:
            up = grid.ascending().transpose(*[n for n in NAMES if n in names_now])
            line = {n: np.sort(np.unique(inside(p, gen, up.coords[n], 3))) for n in up.dims}
            if step == "sample":
                pairs = np.stack([inside(p, gen, up.coords[n], 5) for n in up.dims], axis=1)
                harness.code(f"print(grid.sample({', '.join(f'{n}={text(pairs[:, i])}' for i, n in enumerate(up.dims))}))")
                got = grid.sample(**{n: pairs[:, i] for i, n in enumerate(up.dims)})
                equal(got, linear_sample([up.coords[n] for n in up.dims], up.values, pairs), "Grid.sample differs from linear interpolation", "Grid: sample", WHY)
                continue
            harness.code(f"new = grid.interp({', '.join(f'{n}={text(v)}' for n, v in line.items())})", "print(new.dims, new.values.tolist())")
            if step == "resample":
                like = pymedphys.Grid(np.zeros([len(line[n]) for n in names_now]), {n: line[n][::-1] for n in names_now})
                if grid.fixed_coords:
                    continue
                new = grid.resample_like(like)
            else:
                new = grid.interp(**line)
            flat = new.ascending().transpose(*up.dims)
            mesh = np.stack([m.ravel() for m in np.meshgrid(*[line[n] for n in up.dims], indexing="ij")], axis=1)
            want = linear_sample([up.coords[n] for n in up.dims], up.values, mesh).reshape(flat.shape)
            equal(flat.values, want, f"Grid.{'resample_like' if step == 'resample' else 'interp'} differs from linear interpolation", "Grid: interp", WHY)


MODES = [functions, grids, grids]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    p.pick(MODES)(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=24))
