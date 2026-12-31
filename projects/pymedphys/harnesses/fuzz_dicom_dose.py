#!/usr/bin/env python3
"""Fuzz the readers of DICOM dose files: grids, profiles, depth doses, doses within an organ, and sums.

Each input is an RT Dose dataset in one of the eight patient positions. Checks:

1. Every voxel is at the position that the DICOM standard gives it, with the stored value times the scaling.
2. Doses between voxels, along a profile and along the depth are the linear interpolation at those points.
3. The mask of an organ marks the voxels whose centre lies within its outline, and its doses are those voxels.
4. The sum of several doses is their sum at every voxel, within the precision of the file.
"""

import numpy as np
import pydicom
import shapely
from pmpgen import IMPORTS_DICOM, ORIENTATIONS, Beam, equal, exact, item, linear_sample, rng, rt_dose, saved, source, text

from biofuzz import harness

with harness.instrumented_imports("pymedphys"):
    import pymedphys
    from pymedphys._dicom import dose as dose_module

WHY = "These functions read the dose of a treatment plan. A value at the wrong place or a wrong sum misstates the dose to the tumour or to an organ."


def scene(p, gen, position=None, shape=None):
    position = position or p.pick(list(ORIENTATIONS))
    slices, rows, columns = shape or (p.int(1, 5), p.int(2, 7), p.int(2, 7))
    spacing = [p.pick([1.0, 2.5, 3.0]), p.pick([1.0, 2.5, 2.0])]
    thickness = p.pick([1.0, 2.5, 3.0])
    offsets = (np.arange(slices) * thickness).round(4)
    if p.int(0, 4) == 0:
        offsets = np.concatenate([[0.0], np.cumsum(gen.choice([2.0, 2.5, 5.0], slices - 1))])  # uneven slices
    if p.int(0, 3) == 0:
        offsets = -offsets
    corner = np.round(gen.uniform(-200, 200, 3), 1)
    if position == "HFS" and corner[2] != 0 and p.int(0, 3) == 0:
        offsets = (offsets + corner[2]).round(4)  # absolute positions, the other form that the standard allows
    values = Beam(gen, [np.arange(slices) * thickness, np.arange(rows) * spacing[0], np.arange(columns) * spacing[1]])([np.arange(slices) * thickness, np.arange(rows) * spacing[0], np.arange(columns) * spacing[1]])
    scaling = p.pick([1e-3, 1e-4, 2.5e-5])
    pixels = np.round(values / scaling).astype(np.int64)
    return dict(pixels=pixels.tolist(), scaling=scaling, position=corner.tolist(), orientation=ORIENTATIONS[position], spacing=spacing, offsets=(offsets + 0.0).tolist())


def build(parts, name="ds", **more):
    if name == "ds":
        harness.code(source(rt_dose), imports=IMPORTS_DICOM)
    harness.code(f"{name} = rt_dose(**{ {**parts, **more} })")
    return rt_dose(**parts, **more)


def voxels(parts):
    """(positions [slice, row, column, xyz], doses) from DICOM PS3.3 C.7.6.2.1.1 and C.8.8.3.2"""
    pixels = np.array(parts["pixels"])
    row, column = np.array(parts["orientation"][:3], float), np.array(parts["orientation"][3:], float)
    offsets = np.array(parts["offsets"])
    offsets = offsets - offsets[0]
    k, i, j = np.meshgrid(*[np.arange(n) for n in pixels.shape], indexing="ij")
    at = np.array(parts["position"]) + j[..., None] * parts["spacing"][1] * row + i[..., None] * parts["spacing"][0] * column + offsets[k][..., None] * np.cross(row, column)
    return at, pixels * parts["scaling"]


def table(parts):
    """(ascending z, y, x, doses [z, y, x])"""
    at, dose = voxels(parts)
    axes = [np.unique(np.round(at[..., d], 6)) for d in (2, 1, 0)]
    out = np.full([len(a) for a in axes], np.nan)
    index = [np.searchsorted(a, np.round(at[..., d], 6)) for a, d in zip(axes, (2, 1, 0))]
    out[tuple(index)] = dose
    return axes, out


def grid(p, gen):
    parts = scene(p, gen)
    ds = build(parts)
    ds = saved(ds) if p.bool() else ds
    axes, want = table(parts)
    harness.code("grid = pymedphys.dicom.dose_grid(ds)", "print({k: v.tolist() for k, v in grid.coords.items()}, grid.values.tolist())")
    got = pymedphys.dicom.dose_grid(ds)
    for name, a in zip("zyx", axes):
        equal(got.coords[name], a, "dose_grid gives other coordinates than the DICOM standard", "dose_grid: coordinates", WHY, atol=1e-5)
    equal(got.values, want, "dose_grid puts a dose at another position than the DICOM standard", "dose_grid: values", WHY)
    coords, values = pymedphys.dicom.zyx_and_dose_from_dataset(ds)
    equal(values, want, "zyx_and_dose_from_dataset puts a dose at another position than the DICOM standard", "zyx_and_dose_from_dataset", WHY)
    for a, b in zip(coords, axes):
        equal(a, b, "zyx_and_dose_from_dataset gives other coordinates than the DICOM standard", "zyx_and_dose_from_dataset", WHY, atol=1e-5)
    stored = pymedphys.dicom.dose_grid(ds, storage_order=True)
    equal(stored.values, np.array(parts["pixels"]) * parts["scaling"], "dose_grid with storage_order changes the order of the stored doses", "dose_grid: storage_order", WHY)
    equal(got.reorder_like(stored).values, stored.values, "reorder_like does not restore the stored order", "dose_grid: storage_order", WHY)
    if min(got.shape) > 1:
        points = np.stack([gen.uniform(a[0], a[-1], 5) for a in got.coords.values()], axis=1)
        points = np.sort(points, axis=0)
        harness.code(f"points = {text(points.T)}", "print(pymedphys.dicom.dicom_dose_interpolate(points, ds).tolist())")
        mesh = np.stack([m.ravel() for m in np.meshgrid(*points.T, indexing="ij")], axis=1)
        equal(pymedphys.dicom.dicom_dose_interpolate(tuple(points.T), ds), linear_sample(list(got.coords.values()), want, mesh).reshape(5, 5, 5), "dicom_dose_interpolate differs from linear interpolation", "dicom_dose_interpolate", WHY, atol=1e-7)


def lines(p, gen):
    """Depth dose and profiles in a phantom"""
    parts = scene(p, gen, "HFS", (p.int(2, 6), p.int(3, 7), p.int(2, 7)))
    ds = build(parts)
    axes, want = table(parts)
    z, y, x = axes
    surface = [round(float(gen.uniform(x[0], x[-1])), 1), round(float(y[0] + p.pick([0.0, 0.5])), 1), round(float(gen.uniform(z[0], z[-1])), 1)]
    surface = [round(float(np.clip(s, a[0], a[-1])), 4) for s, a in zip(surface, (x, y, z))]
    iso = [surface[0], round(surface[1] + 100.0, 4), surface[2]]
    points = [item(ControlPointIndex=0, GantryAngle=0, IsocenterPosition=iso)]
    if p.bool():
        points[0].SurfaceEntryPoint = surface
    points[0].SourceToSurfaceDistance = 900.0
    plan = item(PatientID="TEST", FrameOfReferenceUID="1.2.3", PatientSetupSequence=[item(PatientSetupNumber=1, PatientPosition="HFS")],
                BeamSequence=[item(BeamNumber=1, SourceAxisDistance=1000.0, TreatmentDeliveryType="TREATMENT", ReferencedPatientSetupNumber=1, NumberOfControlPoints=2, ControlPointSequence=[*points, item(ControlPointIndex=1)])])
    entry = f", SurfaceEntryPoint={surface}" if "SurfaceEntryPoint" in points[0] else ""
    harness.code(source(item), f"point = item(ControlPointIndex=0, GantryAngle=0, IsocenterPosition={iso}, SourceToSurfaceDistance=900.0{entry})",
                 "plan = item(PatientID='TEST', FrameOfReferenceUID='1.2.3', PatientSetupSequence=[item(PatientSetupNumber=1, PatientPosition='HFS')], BeamSequence=[item(BeamNumber=1, SourceAxisDistance=1000.0, TreatmentDeliveryType='TREATMENT', ReferencedPatientSetupNumber=1, NumberOfControlPoints=2, ControlPointSequence=[point, item(ControlPointIndex=1)])])")
    # The isocentre is 100 mm deep: source to axis 1000 mm, source to surface 900 mm.
    depths = np.round(gen.uniform(0, y[-1] - surface[1], 4), 3)
    harness.code(f"print(pymedphys.dicom.depth_dose(np.array({text(depths)}), ds, plan))")
    at = np.array([[surface[2], surface[1] + d, surface[0]] for d in depths])
    equal(pymedphys.dicom.depth_dose(depths, ds, plan), linear_sample(axes, want, at), "depth_dose differs from the dose at those depths", "depth_dose", WHY, atol=1e-7)
    direction = p.pick(["inplane", "inline", "crossplane", "crossline"])
    along = 2 if direction.startswith("cross") else 0
    here = surface[0] if along == 2 else surface[2]
    moves = np.round(gen.uniform(axes[along][0] - here, axes[along][-1] - here, 4), 3)
    moves = np.clip(moves, axes[along][0] - here + 1e-9, axes[along][-1] - here - 1e-9)
    harness.code(f"print(pymedphys.dicom.profile(np.array({text(moves)}), {float(depths[0])}, {direction!r}, ds, plan))")
    at = np.array([[surface[2], surface[1] + depths[0], surface[0]]] * len(moves))
    at[:, along] += moves
    equal(pymedphys.dicom.profile(moves, float(depths[0]), direction, ds, plan), linear_sample(axes, want, at), "profile differs from the dose at those points", "profile", WHY, atol=1e-7)


def structure(rings):
    """A structure set with one organ. ``rings`` is a list of (z, outline)."""
    contours = [item(ContourGeometricType="CLOSED_PLANAR", NumberOfContourPoints=len(points), ContourData=[v for x, y in points for v in (x, y, z)]) for z, points in rings]
    return item(StructureSetROISequence=[item(ROINumber=1, ROIName="organ", ReferencedFrameOfReferenceUID="1.2.3")],
                ROIContourSequence=[item(ReferencedROINumber=1, ContourSequence=contours)])


def organ(p, gen):
    parts = scene(p, gen, None, (p.int(1, 4), p.int(4, 8), p.int(4, 8)))
    at, dose = voxels(parts)
    planes = np.round(at[:, 0, 0, 2], 6)
    first = p.int(0, len(planes) - 1)
    last = p.int(first, len(planes) - 1)
    rings = []
    for k in range(first, last + 1):
        xy = at[k, :, :, :2].reshape(-1, 2)
        middle = xy.mean(0) + gen.uniform(-2, 2, 2)
        size = 0.5 * np.ptp(xy, axis=0) * p.pick([0.6, 0.9, 1.2])
        n = p.int(4, 14)
        angles = 2 * np.pi * (np.arange(n) + 0.5 * gen.uniform(0, 1, n)) / n
        radii = gen.uniform(0.35, 1, n) if p.bool() else np.ones(n)
        rings.append((float(planes[k]), np.round(middle + np.stack([np.cos(angles), np.sin(angles)], axis=1) * radii[:, None] * size, 2).tolist()))
    order = gen.permutation(len(rings))
    rings = [rings[i] for i in order]
    if not all(shapely.Polygon(r).is_valid and shapely.Polygon(r).area > 0 for _, r in rings):
        return
    ds = build(parts)
    harness.code("from pymedphys._dicom import dose", source(item), source(structure), f"organ = structure({rings})", "print(dose.get_dose_grid_structure_mask('organ', organ, ds).astype(int).tolist())")
    want, sure = np.zeros(dose.shape, bool), np.ones(dose.shape, bool)
    for z, ring in rings:
        k = int(np.argmin(np.abs(planes - z)))
        polygon = shapely.Polygon(ring)
        points = shapely.points(at[k, :, :, 0], at[k, :, :, 1])
        want[k] = shapely.contains(polygon, points)
        sure[k] = shapely.distance(polygon.exterior, points) > 1e-6
    got = dose_module.get_dose_grid_structure_mask("organ", structure(rings), ds)
    exact(got[sure].tolist(), want[sure].tolist(), "the mask of an organ marks other voxels than those within its outline", "structure mask", WHY)
    inside = dose_module.find_dose_within_structure("organ", structure(rings), ds)
    equal(np.sort(np.asarray(inside, float)), np.sort(dose[got]), "the doses within an organ are not those of its voxels", "doses within a structure", WHY)
    if got.any() and np.allclose(np.diff(np.abs(np.diff(planes))), 0):
        from matplotlib import pyplot as plt

        plt.close("all")
        harness.code("from matplotlib import pyplot as plt", "dose.create_dvh('organ', organ, ds)", "print(plt.gca().lines[0].get_xydata().tolist())")
        dose_module.create_dvh("organ", structure(rings), ds)
        x, y = plt.gca().lines[0].get_xydata().T
        plt.close("all")
        level = float(gen.uniform(0, dose[got].max()))
        if np.abs(dose[got] - level).min() > 1e-9:
            equal(np.interp(level, x, y), 100 * (dose[got] > level).mean(), "the dose-volume histogram gives another volume than the voxels above that dose", "dose-volume histogram", WHY, atol=1e-6)


def total(p, gen):
    parts = scene(p, gen)
    n = p.int(2, 4)
    datasets, want = [], 0
    for k in range(n):
        scaling = p.pick([1e-3, 1e-4, 3.7e-5])
        pixels = np.round(np.array(parts["pixels"]) * p.pick([1, 0.5, 2.3]) * gen.uniform(0.9, 1.1)).astype(np.int64)
        one = {**parts, "pixels": pixels.tolist(), "scaling": scaling}
        ds = build(one, "ds" if k == 0 else f"ds{k}")
        ds.SOPInstanceUID = f"1.2.3.4.{k + 1}"
        ds.ReferencedRTPlanSequence = [item(ReferencedSOPClassUID=pydicom.uid.RTPlanStorage, ReferencedSOPInstanceUID=f"1.2.3.5.{k + 1}")]
        datasets.append(ds)
        want = want + pixels * scaling
    names = ", ".join(["ds"] + [f"ds{k}" for k in range(1, n)])
    harness.code(source(item), f"doses = [{names}]", "for k, one in enumerate(doses, 1):", "    one.SOPInstanceUID = f'1.2.3.4.{k}'",
                 "    one.ReferencedRTPlanSequence = [item(ReferencedSOPClassUID=pydicom.uid.RTPlanStorage, ReferencedSOPInstanceUID=f'1.2.3.5.{k}')]",
                 "from pymedphys._dicom import dose", "total = dose.sum_doses_in_datasets(doses)", "print((total.pixel_array * float(total.DoseGridScaling)).tolist())")
    result = saved(dose_module.sum_doses_in_datasets(datasets))
    got = result.pixel_array.reshape(want.shape) * float(result.DoseGridScaling)
    equal(got, want, "the sum of doses differs from the doses added at each voxel", "sum of doses", WHY, atol=max(float(result.DoseGridScaling), 1e-7))
    axes, _ = table(parts)
    again = pymedphys.dicom.dose_grid(result)
    for name, a in zip("zyx", axes):
        equal(again.coords[name], a, "the sum of doses is at another position than the doses", "sum of doses", WHY, atol=1e-5)


def compare(p, gen):
    """Gamma of two dose files is that of their grids, whatever way each is stored"""
    parts = scene(p, gen, None, (p.int(2, 3), p.int(3, 5), p.int(3, 5)))
    ds = build(parts)
    axes, want = table(parts)
    plain = pymedphys.Grid(want, dict(zip("zyx", axes)))
    first = pymedphys.dicom.dose_grid(ds, storage_order=True)
    harness.code("grid = pymedphys.dicom.dose_grid(ds)", "print(grid.relative_to(2.0).values.tolist(), grid.max_point())")
    equal(pymedphys.dicom.dose_grid(ds).relative_to(2.0).values, want / 2, "relative_to scales the doses wrongly", "dose_grid: relative_to", WHY)
    top = first.max_point()
    exact({k: round(float(v), 5) for k, v in sorted(top.fixed_coords.items())}, {k: round(float(v), 5) for k, v in sorted(plain.max_point().fixed_coords.items())}, "the highest dose is at another place in storage order", "dose_grid: max_point", WHY)


MODES = [grid, lines, organ, total, compare]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    p.pick(MODES)(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=24))
