#!/usr/bin/env python3
"""Fuzz ``pymedphys.electronfactors``, which predicts the dose factor of a lead insert from its shape.

Each input is the outline of an insert in cm, or a set of measured factors. Checks:

1. The width of an insert is the diameter of the largest circle within it, and the length gives the area of the insert.
2. The ratio of perimeter to area is that of the ellipse with this width and length.
3. The model gives a measured plane of factors back, and its error at a left-out point is the one of a model without it.
"""

import numpy as np
import shapely
from pmpgen import equal, rng, text

from biofuzz import harness

with harness.instrumented_imports("pymedphys"):
    from pymedphys import electronfactors

IMPORTS = ["import numpy as np", "from pymedphys import electronfactors"]
WHY = "The factor sets how long the electron beam is on. A wrong width or factor gives the patient a wrong dose."


def insert(p, gen):
    """A realistic outline in cm: an ellipse, a rectangle, a kidney or a free shape"""
    kind = p.pick(["ellipse", "rectangle", "free", "kidney", "dumbbell"])
    a, b = float(gen.uniform(2, 6)), float(gen.uniform(1.5, 5))
    t = np.linspace(0, 2 * np.pi, p.int(12, 40), endpoint=False)
    if kind == "rectangle":
        xy = np.array([[-a, -b], [a, -b], [a, b], [-a, b]])
    elif kind == "kidney":
        xy = np.stack([a * np.cos(t), b * np.sin(t) + 0.35 * b * np.cos(2 * t)], axis=1)
    elif kind == "dumbbell":  # two openings joined by a narrower one, and one a little larger
        r = 1 - 0.5 * np.sin(t) ** 2
        xy = np.stack([a * r * np.cos(t) * np.where(np.cos(t) > 0, 1.15, 1), b * r * np.sin(t) * np.where(np.cos(t) > 0, 1.15, 1)], axis=1)
    else:
        r = 1 + (np.interp(t, np.linspace(0, 2 * np.pi, 9), np.append(w := gen.uniform(-0.25, 0.25, 8), w[0])) if kind == "free" else 0)
        xy = np.stack([a * r * np.cos(t), b * r * np.sin(t)], axis=1)
    angle = gen.uniform(0, np.pi)
    xy = xy @ np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]) + gen.uniform(-1, 1, 2)
    harness.note("shape", kind)
    return np.round(xy, 2)


def shape(p, gen):
    xy = insert(p, gen)
    polygon = shapely.Polygon(xy)
    if not polygon.is_valid:
        return
    seed = p.int(0, 99)
    harness.code(f"np.random.seed({seed})  # the search draws random numbers", f"x, y = {text(xy.T)}", "print(electronfactors.parameterise_insert(x, y))", imports=IMPORTS)
    np.random.seed(seed)
    width, length, _ = electronfactors.parameterise_insert(*xy.T)
    line = shapely.maximum_inscribed_circle(polygon, tolerance=1e-4)
    best = 2 * line.length
    harness.check(abs(width - best) <= 0.03 * best, "the width of an insert is not that of the largest circle within it", check="parameterise_insert: width", expected=best, got=float(width), why=WHY)
    equal(np.pi / 4 * width * length, polygon.area, "the ellipse of an insert has another area than the insert", "parameterise_insert: length", WHY)
    ratio = electronfactors.convert2_ratio_perim_area(width, length)
    a, b = width / 2, length / 2
    t = np.linspace(0, 2 * np.pi, 4001)
    around = np.hypot(np.diff(a * np.cos(t)), np.diff(b * np.sin(t))).sum()
    harness.code("print(electronfactors.convert2_ratio_perim_area(*electronfactors.parameterise_insert(x, y)[:2]))")
    equal(ratio, around / (np.pi * a * b), "the ratio of perimeter to area is not that of the ellipse", "convert2_ratio_perim_area", WHY, rtol=2e-3)


def model(p, gen):
    n = p.int(10, 24)
    width = np.round(gen.uniform(2, 9, n), 2)
    length = np.round(width * gen.uniform(1, 2.5, n), 2)
    ratio = electronfactors.convert2_ratio_perim_area(width, length)
    c = gen.uniform(-0.01, 0.01, 3)
    exact_plane = 1.0 + c[0] * (width - 5) + c[1] * (ratio - ratio.mean()) + 0.2 * c[2] * (width - 5) ** 2  # within the order of the spline
    harness.code(f"width, length = np.array({text(width)}), np.array({text(length)})", "ratio = electronfactors.convert2_ratio_perim_area(width, length)", f"factor = np.array({text(exact_plane)})", imports=IMPORTS)
    at = gen.permutation(n)[:3]
    middle_w, middle_r = float(width[at].mean()), float(ratio[at].mean())
    harness.code(f"print(electronfactors.spline_model({middle_w}, {middle_r}, width, ratio, factor))")
    got = electronfactors.spline_model(middle_w, middle_r, width, ratio, exact_plane)
    want = 1.0 + c[0] * (middle_w - 5) + c[1] * (middle_r - ratio.mean()) + 0.2 * c[2] * (middle_w - 5) ** 2
    equal(got, want, "the model does not give a smooth plane of factors back", "spline_model", WHY, atol=2e-3)
    noisy = np.round(exact_plane + gen.normal(0, 0.003, n), 4)
    harness.code(f"factor = np.array({text(noisy)})", "print(electronfactors.calculate_percent_prediction_differences(width, ratio, factor).tolist())")
    got = electronfactors.calculate_percent_prediction_differences(width, ratio, noisy)
    want = []
    for i in range(n):
        rest = np.arange(n) != i
        value = electronfactors.spline_model_with_deformability(width[i], ratio[i], width[rest], ratio[rest], noisy[rest])
        want.append(100 * (noisy[i] - value) / value)
    harness.check(np.shape(got) == (n,), "the prediction differences have another length than the data", check="percent prediction differences", expected=n, got=np.shape(got), why=WHY)
    equal(np.isnan(got), np.isnan(want), "other points have a prediction than a model without them allows", "percent prediction differences", WHY)
    equal(np.abs(got), np.abs(want), "a prediction difference is not that of a model without the point", "percent prediction differences", WHY, rtol=0.03, atol=1e-6)


MODES = [shape, shape, model]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    p.pick(MODES)(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=5))
