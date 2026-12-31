#!/usr/bin/env python3
"""Fuzz ``pymedphys.dicom.merge_contours``, which joins overlapping outlines of an organ or a target on each image.

Each input is a structure of one or several outlines per image, as planning systems export them. Checks:

1. Every outline stays on its image: its position along the patient equals that of the image.
2. The joined outlines enclose the area of the outlines together, within the rounding to 0.1 mm.
3. Each new outline has as many points as it says, and still refers to its image.
"""

import numpy as np
import shapely
from pmpgen import exact, item, rng, source

from biofuzz import harness

with harness.instrumented_imports("pymedphys"):
    import pymedphys.dicom

IMPORTS = ["import numpy as np", "import pydicom", "import pymedphys.dicom"]
WHY = "The joined outlines define the organ or the target of the treatment. A moved or changed outline changes the dose that it seems to receive."


def outline(gen, centre, radius, n, kind):
    turn = gen.uniform(0, 2 * np.pi)
    angles = turn + np.sort(2 * np.pi * (np.arange(n) + gen.uniform(0, 0.6, n)) / n)
    radii = radius * (gen.uniform(0.7, 1.1, n) if kind else np.ones(n))
    return np.round(np.stack([centre[0] + radii * np.cos(angles), centre[1] + radii * np.sin(angles)], axis=1), 2)


def ring(gen, centre, radius):
    """Two halves of a ring that overlap at both ends: together they surround a hole"""
    out = []
    for start in (0, np.pi):
        a = np.linspace(start - 0.2, start + np.pi + 0.2, 12)
        outer = np.stack([np.cos(a), np.sin(a)], axis=1) * radius
        inner = np.stack([np.cos(a[::-1]), np.sin(a[::-1])], axis=1) * radius * 0.55
        out.append(np.round(np.concatenate([outer, inner]) + centre, 2))
    return out


def contour_sequence(slices):
    """``slices`` is a list of (z, list of outlines)"""
    contours = []
    for number, (z, outlines) in enumerate(slices):
        for points in outlines:
            image = item(ReferencedSOPClassUID="1.2.840.10008.5.1.4.1.1.2", ReferencedSOPInstanceUID=f"1.2.3.{number + 1}")
            data = [value for x, y in points for value in (x, y, z)]
            contours.append(item(ContourImageSequence=[image], ContourGeometricType="CLOSED_PLANAR", NumberOfContourPoints=len(points), ContourData=data))
    return item(ReferencedROINumber=1, ContourSequence=contours)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gen = rng(p)
    spacing = p.pick([1.0, 1.25, 2.0, 2.5, 3.0])
    start = p.pick([0.0, -150.3, -151.25, 20.5])
    slices = []
    hole = p.int(0, 4) == 0
    for k in range(p.int(1, 3)):
        centre = np.round(gen.uniform(-50, 50, 2), 1)
        if hole:
            outlines = ring(gen, centre, float(gen.uniform(15, 40)))
        else:
            outlines = [outline(gen, centre + gen.uniform(-20, 20, 2), float(gen.uniform(8, 25)), p.int(4, 24), p.bool()) for _ in range(p.int(1, 3))]
        slices.append((round(start + spacing * k, 2), [o.tolist() for o in outlines]))
    harness.note("holes", hole)
    harness.code(source(item), source(contour_sequence), f"slices = {slices}", "given = contour_sequence(slices)", "merged = pymedphys.dicom.merge_contours(given)", imports=IMPORTS)
    shapes = {z: [shapely.Polygon(o) for o in outlines] for z, outlines in slices}
    if not all(s.is_valid for part in shapes.values() for s in part):
        return
    given = contour_sequence(slices)
    merged = pymedphys.dicom.merge_contours(given)
    aspect = p.pick(["area", "position", "input"])  # one per input, so that one bug does not hide another
    if aspect == "input":
        harness.code("print(len(given.ContourSequence))")
        exact(len(given.ContourSequence), sum(len(o) for _, o in slices), "merge_contours changes the structure it was given", "merge_contours: input unchanged", WHY)
        return
    if aspect == "position":
        harness.code("print(sorted({float(z) for contour in merged.ContourSequence for z in contour.ContourData[2::3]}))")
    else:
        harness.code("print(sum(shapely.Polygon(np.reshape(contour.ContourData, (-1, 3))[:, :2]).area for contour in merged.ContourSequence))", imports=["import shapely"])
    found = {}
    for contour in merged.ContourSequence:
        points = np.array(contour.ContourData, dtype=float).reshape(-1, 3)
        exact(len(points), int(contour.NumberOfContourPoints), "an outline has another number of points than it says", "merge_contours: number of points", WHY)
        z = slices[int(contour.ContourImageSequence[0].ReferencedSOPInstanceUID.split(".")[-1]) - 1][0]
        found.setdefault(z, []).append(shapely.Polygon(points[:, :2]))
    if aspect == "position":
        exact(sorted({float(v) for contour in merged.ContourSequence for v in contour.ContourData[2::3]}), [z for z, _ in slices], "merge_contours moves an outline off its image", "merge_contours: image position", WHY)
        return
    want_total = got_total = difference = limit = 0
    for z, part in shapes.items():
        want = shapely.unary_union(part)
        got = shapely.unary_union([s.buffer(0) for s in found.get(z, [])])
        # Rounding to 0.1 mm moves an edge by at most 0.05 mm in x and in y.
        limit += 0.1 * want.length + 0.1
        difference += want.symmetric_difference(got).area
        want_total, got_total = want_total + want.area, got_total + got.area
    harness.check(difference <= limit, "the joined outlines fill the holes between the outlines", check="merge_contours: area",
                  expected=want_total, got=got_total, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
