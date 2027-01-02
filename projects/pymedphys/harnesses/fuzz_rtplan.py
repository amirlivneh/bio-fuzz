#!/usr/bin/env python3
"""Fuzz the conversion of treatment plans (DICOM RT Plan) to deliveries, and of deliveries back to plans.

Each input is a plan with a few fixed or moving fields: monitor units (MU), gantry and collimator angles, leaves and jaws.
Checks:

1. A delivery read from a plan has the MU, angles and openings that the plan states at every control point.
2. A delivery written into another plan with the same fields and read back is the same delivery.
3. A plan with several fraction groups gives the delivery of each group, and a delivery goes back to its own group.
4. Ways to write one plan (a scaled weight, devices listed only when they move, a saved file) give one delivery.
"""

import copy

import numpy as np
from pmpgen import IMPORTS_DICOM, equal, exact, item, rng, rt_plan, saved, source

from biofuzz import harness

with harness.instrumented_imports("pymedphys"):
    import pymedphys

WHY = "The delivery read from a plan is what the machine's record is checked against. A wrong angle, opening or MU value hides or invents a delivery error."
AWAY = [0.0, 30.0, 90.0, 135.0, 180.0, 210.0, 270.0, 330.0, 357.0]


def field(p, gen, gantry, collimator, pairs, half, arc, final):
    n = p.int(2, 5)
    weights = np.concatenate([[0.0], np.sort(gen.integers(0, 10**6, n - 2)) / 10**6, [1.0]])
    if n > 3 and p.bool():
        weights[2] = weights[1]  # the leaves move while the beam is off
    moving = p.bool()
    centre = gen.uniform(-30, 30, (n if moving else 1, pairs))
    width = gen.uniform(0, 25, (n if moving else 1, pairs))
    leaves = np.round(np.concatenate([centre - width, centre + width], axis=1), 1) * np.ones((n, 1))
    jaws = np.round(np.stack([-gen.uniform(0.2, 1, n) * half, gen.uniform(0.2, 1, n) * half], axis=1), 1)
    jaws = jaws if p.bool() else np.repeat(jaws[:1], n, 0)
    turned = np.round(np.linspace(0, arc, n), 1)
    return [(round(float(w * final), 8), float((gantry + t) % 360), float(collimator), j.tolist(), x.tolist()) for w, t, j, x in zip(weights, turned, jaws, leaves)]


def scene(p, gen):
    pairs = p.int(2, 5)
    boundaries = (np.arange(pairs + 1) * 10.0 - 5.0 * pairs).tolist()
    angles = [float(a) for a in gen.choice(AWAY, p.int(1, 3), replace=False)]
    beams = []
    for a in angles:
        final = p.pick([1.0, 100.0, 0.5])
        beams.append((float(np.round(gen.uniform(1, 300), p.int(0, 2))), final, field(p, gen, a, p.pick([0.0, 10.0, 90.0, 350.0, 180.0]), pairs, 5.0 * pairs, 0.0, final)))
    return beams, boundaries


def bipolar(angle):
    return angle - 360 if angle > 180 else angle


def expected(beams, pairs):
    """(MU, gantry, collimator, leaves, jaws) in the documented order: leaf pairs reversed, each (bank 2, -bank 1), and jaws (Y2, -Y1)"""
    out, start = [], 0.0
    for units, final, points in beams:
        for weight, gantry, collimator, jaw, leaves in points:
            low, high = np.array(leaves[:pairs]), np.array(leaves[pairs:])
            out.append((start + units * weight / final, bipolar(gantry), bipolar(collimator), np.stack([high[::-1], -low[::-1]], axis=1), np.array([jaw[1], -jaw[0]])))
        start += units
    return [np.array(x) for x in zip(*out)]


def code(beams, boundaries, name="plan"):
    if name == "plan":
        harness.code(source(item), source(rt_plan), imports=IMPORTS_DICOM)
    harness.code(f"{name} = rt_plan({beams}, {boundaries})")


FIELDS = ["monitor_units", "gantry", "collimator", "mlc", "jaw"]


def same(delivery, want, summary, check, atol=1e-6):
    for name, w in zip(FIELDS, want):
        got = np.array(getattr(delivery, name), float)
        if name in ("gantry", "collimator"):  # 180 and -180 are one angle
            got, w = got % 360, np.asarray(w, float) % 360
            exact(got.shape, w.shape, f"{summary}: {name.replace('_', ' ')}", check, WHY)
            away = np.abs((got - w + 180) % 360 - 180)
            harness.check(away.max(initial=0) <= atol, f"{summary}: {name.replace('_', ' ')}", check=check, expected=w, got=got, why=WHY)
        else:
            equal(got, w, f"{summary}: {name.replace('_', ' ')}", check, WHY, atol=atol)


def read(p, gen):
    beams, boundaries = scene(p, gen)
    pairs = len(boundaries) - 1
    if p.int(0, 2) == 0:  # an arc that keeps its direction
        final = beams[0][1]
        start = p.pick([181.0, 200.0, 0.0, 90.0])
        points = field(p, gen, start, 0.0, pairs, 5.0 * pairs, p.pick([60.0, 120.0, 150.0]), final)
        beams = [(beams[0][0], final, points)]
        if any(q[1] == 180 for q in points):
            return  # documented: the sign of exactly 180 degrees can be ambiguous inside of an arc
    plan = rt_plan(beams, boundaries)
    code(beams, boundaries)
    if len({g for _, g, *_ in beams[0][2]}) > 1:
        plan.BeamSequence[0].ControlPointSequence[0].GantryRotationDirection = "CW"
        for point in plan.BeamSequence[0].ControlPointSequence[1:]:
            point.GantryRotationDirection = "CW"
        plan.BeamSequence[0].ControlPointSequence[-1].GantryRotationDirection = "NONE"
        harness.code("for point in plan.BeamSequence[0].ControlPointSequence[:-1]:", "    point.GantryRotationDirection = 'CW'")
    form = p.pick(["plain", "saved", "sparse", "scaled"])
    harness.note("form", form)
    if form == "saved":
        plan = saved(plan)
    elif form == "sparse":  # PS3.3 C.8.8.14: later points list only what changes
        for beam in plan.BeamSequence:
            points = beam.ControlPointSequence
            for device in (0, 1):
                positions = [list(point.BeamLimitingDevicePositionSequence[device].LeafJawPositions) for point in points]
                for point in points[1:]:
                    point.BeamLimitingDevicePositionSequence[device].keep = any(x != positions[0] for x in positions)
            for point in points[1:]:
                kept = [d for d in point.BeamLimitingDevicePositionSequence if d.keep]
                if kept:
                    point.BeamLimitingDevicePositionSequence = kept
                else:
                    del point.BeamLimitingDevicePositionSequence
                del point.BeamLimitingDeviceAngle
    elif form == "scaled":
        for beam in plan.BeamSequence:
            beam.FinalCumulativeMetersetWeight = float(beam.FinalCumulativeMetersetWeight) * 4
            for point in beam.ControlPointSequence:
                point.CumulativeMetersetWeight = float(point.CumulativeMetersetWeight) * 4
    harness.code("print(pymedphys.Delivery.from_dicom(plan))")
    got = pymedphys.Delivery.from_dicom(plan)
    same(got, expected(beams, pairs), "a delivery read from a plan differs from the plan", "Delivery.from_dicom")


def write(p, gen):
    beams, boundaries = scene(p, gen)
    pairs = len(boundaries) - 1
    angles = [points[0][1] for _, _, points in beams]
    template_beams = []
    for (_, _, points), angle in zip(beams, angles):
        final = p.pick([1.0, 100.0, 0.5])
        template_beams.append((float(np.round(gen.uniform(1, 300), 1)), final, field(p, gen, angle, points[0][2], pairs, 5.0 * pairs, 0.0, final)))
    measured = p.bool()  # a machine's record: the gantry is off by up to 0.3 degrees
    code(beams, boundaries)
    code(template_beams, boundaries, "template")
    delivery = pymedphys.Delivery.from_dicom(rt_plan(beams, boundaries))
    harness.code("delivery = pymedphys.Delivery.from_dicom(plan)")
    if measured:
        gantry = [a + b for a, b in zip(delivery.gantry, np.round(gen.uniform(-0.3, 0.3, len(delivery.gantry)), 1).tolist())]
        gantry = [round(g, 1) for g in gantry]
        if any(abs(abs(g) - 180) < 1 for g in gantry):
            return  # the direction of a step across 180 degrees is not known
        delivery = delivery._replace(gantry=tuple(gantry))
        harness.code(f"delivery = delivery._replace(gantry={tuple(gantry)})")
    template = rt_plan(template_beams, boundaries)
    before = copy.deepcopy(template)
    harness.code("written = delivery.to_dicom(template)", "print(delivery)", "print(pymedphys.Delivery.from_dicom(written))")
    written = delivery.to_dicom(template)
    exact(template == before, True, "to_dicom changes the template", "Delivery.to_dicom: template unchanged", WHY)
    written = saved(written)
    keep = np.ones(len(delivery.mu), bool)  # points without radiation on either side are left out
    mu = np.array(delivery.mu)
    keep[1:-1] = (np.diff(mu)[:-1] > 0) | (np.diff(mu)[1:] > 0)
    want = [np.array(getattr(delivery, name), float)[keep] for name in FIELDS]
    # Weights are rounded to a millionth of a beam, positions and angles to the digits of a decimal string.
    same(pymedphys.Delivery.from_dicom(written), want, "a delivery written to a plan and read back differs", "Delivery.to_dicom", atol=1e-3)
    exact([float(b.ControlPointSequence[0].GantryAngle) % 360 for b in written.BeamSequence] == [float(b[2][0][1]) for b in template_beams] or measured, True, "to_dicom writes a field at another gantry angle", "Delivery.to_dicom: gantry", WHY)
    metersets = [float(r.BeamMeterset) for r in written.FractionGroupSequence[0].ReferencedBeamSequence]
    equal(metersets, [b[0] for b in beams], "to_dicom writes other MU for a field than was delivered", "Delivery.to_dicom: MU per field", WHY, atol=1e-3)


def groups(p, gen):
    """A plan with two or three fraction groups: a delivery finds the group that it belongs to"""
    pairs = p.int(2, 4)
    boundaries = (np.arange(pairs + 1) * 10.0 - 5.0 * pairs).tolist()
    n = p.int(2, 3)
    same_angles = p.bool()
    angles = [[float(a) for a in gen.choice([30.0, 90.0, 210.0, 270.0, 330.0], p.int(1, 2), replace=False)] for _ in range(n)]
    sets = []
    for g in range(n):
        beams = []
        for i, a in enumerate(angles[0] if same_angles else angles[g]):
            units = round(float(20 + 60 * g + 15 * i + gen.uniform(0, 5)), 1)  # the groups differ by more than the tolerance
            beams.append((units, 1.0, field(p, gen, a, 0.0, pairs, 5.0 * pairs, 0.0, 1.0)))
        sets.append(beams)
    everything = [b for beams in sets for b in beams]
    numbers = [1, 2, 3][:n] if p.bool() else [2, 5, 7][:n]
    code(everything, boundaries)
    sizes = [len(beams) for beams in sets]
    split = [
        "references = list(plan.FractionGroupSequence[0].ReferencedBeamSequence)",
        "groups = []",
        f"for number, size in zip({numbers}, {sizes}):",
        "    groups.append(item(FractionGroupNumber=number, NumberOfBeams=size, ReferencedBeamSequence=references[:size]))",
        "    references = references[size:]",
        "plan.FractionGroupSequence = groups",
    ]
    harness.code(*split)
    plan = rt_plan(everything, boundaries)
    references = list(plan.FractionGroupSequence[0].ReferencedBeamSequence)
    made = []
    for number, size in zip(numbers, sizes):
        made.append(item(FractionGroupNumber=number, NumberOfBeams=size, ReferencedBeamSequence=references[:size]))
        references = references[size:]
    plan.FractionGroupSequence = made
    plan = saved(plan) if p.bool() else plan
    chosen = p.int(0, n - 1)
    number = numbers[chosen]
    harness.code(f"delivery = pymedphys.Delivery.from_dicom(plan, fraction_group_number={number})", "print(delivery)")
    delivery = pymedphys.Delivery.from_dicom(plan, fraction_group_number=number)
    same(delivery, expected(sets[chosen], pairs), "a delivery read from one fraction group differs from that group", "Delivery.from_dicom: fraction group")
    harness.code("written = delivery.to_dicom(plan)", "print([g.FractionGroupNumber for g in written.FractionGroupSequence], pymedphys.Delivery.from_dicom(written))")
    written = delivery.to_dicom(plan)
    exact([int(g.FractionGroupNumber) for g in written.FractionGroupSequence], [number], "to_dicom writes a delivery into another fraction group", "Delivery.to_dicom: fraction group", WHY)
    mu = np.array(delivery.mu)
    keep = np.ones(len(mu), bool)
    keep[1:-1] = (np.diff(mu)[:-1] > 0) | (np.diff(mu)[1:] > 0)
    same(pymedphys.Delivery.from_dicom(saved(written)), [np.array(getattr(delivery, name), float)[keep] for name in FIELDS], "a delivery written to its fraction group and read back differs", "Delivery.to_dicom: fraction group", atol=1e-3)


MODES = [read, write, groups]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    p.pick(MODES)(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=24))
