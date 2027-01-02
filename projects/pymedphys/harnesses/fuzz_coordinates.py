#!/usr/bin/env python3
"""Fuzz ``pymedphys.coordinate_systems``: positions in the patient against positions in the treatment room.

Checks:

1. A conversion equals the rotations of IEC 61217 multiplied one by one, for the eight patient positions.
2. Converting back gives the same points, lengths do not change, and two steps equal the direct conversion.
"""

import tempfile

import numpy as np
from pmpgen import equal, rng, text

from biofuzz import harness

with harness.instrumented_imports("pymedphys"):
    from pymedphys import coordinate_systems as cs

IMPORTS = ["import numpy as np", "from pymedphys import coordinate_systems as cs"]
WHY = "A wrong conversion places a point at another place in the patient or the treatment room."

# Where the patient's left, back and head point on the table: x to the right of an observer who faces the gantry, y to
# the gantry, z up. From the words of DICOM PS3.3 C.7.3.1.1.2: head or feet first, and lying on the back, front or a side.
HEAD = {"HF": np.array([0, 1, 0]), "FF": np.array([0, -1, 0])}
UP = np.array([0, 0, 1])


def patient_axes(position):
    head = HEAD[position[:2]]
    lying = position[2:]
    if lying in ("S", "P"):
        back = -UP if lying == "S" else UP
        left = np.cross(back, head)  # left, back, head are right-handed: left = back x head
    else:
        left = -UP if lying == "DL" else UP  # lying on the left side: left points down
        back = np.cross(head, left)
    return np.stack([left, back, head], axis=1).astype(float)


def turn(axis, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]], "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])


TO_IEC_PATIENT = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
ANGLES = [0.0, 90.0, 180.0, 270.0, 10.0, 350.0, 45.0, 359.9, 1.5]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gen = rng(p)
    position = p.pick([a + b for a in ("HF", "FF") for b in ("S", "P", "DL", "DR")])
    iso = np.round(gen.uniform(-300, 300, 3), 1)
    support, pitch, roll = (p.pick(ANGLES) for _ in range(3))
    eccentric = p.pick([0.0, 360.0])
    setup = cs.PatientSetup(patient_position=position, isocentre=iso.tolist(), patient_support_angle=support, table_top_eccentric_angle=eccentric, table_top_pitch_angle=pitch, table_top_roll_angle=roll)
    points = np.round(gen.uniform(-400, 400, (p.int(1, 4), 3)), 1)
    source, target = p.pick(["DICOM patient", "IEC patient", "IEC fixed"]), p.pick(["DICOM patient", "IEC patient", "IEC fixed"])
    room = (source == "IEC fixed") != (target == "IEC fixed")
    harness.code(
        f"setup = cs.PatientSetup(patient_position={position!r}, isocentre={iso.tolist()}, patient_support_angle={support}, table_top_eccentric_angle={eccentric}, table_top_pitch_angle={pitch}, table_top_roll_angle={roll})",
        f"points = np.array({text(points)})",
        f"print(cs.convert_points(points, {source!r}, {target!r}{', setup=setup' if room else ''}).tolist())", imports=IMPORTS)
    rotation = turn("z", support) @ turn("x", pitch) @ turn("y", roll) @ patient_axes(position)
    to_dicom = {"DICOM patient": np.eye(4), "IEC patient": np.eye(4), "IEC fixed": np.eye(4)}
    to_dicom["IEC patient"][:3, :3] = TO_IEC_PATIENT.T
    to_dicom["IEC fixed"][:3, :3], to_dicom["IEC fixed"][:3, 3] = rotation.T, iso
    matrix = np.linalg.inv(to_dicom[target]) @ to_dicom[source]
    options = {"setup": setup} if room else {}
    form = p.pick(["array", "array", "array", "unmasked", "file", "masked", "list"])
    given = points
    if form == "unmasked":  # a masked array that hides nothing is an ordinary array
        given = np.ma.array(points, mask=p.pick([np.ma.nomask, False]))
    elif form == "masked":
        hidden = np.zeros(points.shape, bool)
        hidden[p.int(0, len(points) - 1), p.int(0, 2)] = True
        given = np.ma.array(points, mask=hidden)
    elif form == "list":
        given = points.tolist()
    elif form == "file":
        with tempfile.TemporaryDirectory() as folder:
            np.save(f"{folder}/points.npy", points)
            given = np.load(f"{folder}/points.npy", mmap_mode="r")
    if form == "masked":
        harness.code(f"masked = np.ma.array(points, mask={hidden.tolist()})", f"print(cs.convert_points(masked, {source!r}, {target!r}{', setup=setup' if room else ''}))")
        try:
            out = cs.convert_points(given, source, target, **options)
        except (TypeError, ValueError):
            return  # refused, so no hidden value is used
        harness.check(np.ma.getmaskarray(out).any(), "convert_points uses a coordinate that the mask hides", check="coordinate systems: masked points", expected="a masked result or an error", got=out, why=WHY)
        return
    got = cs.convert_points(given, source, target, **options)
    want = (np.c_[points, np.ones(len(points))] @ matrix.T)[:, :3]
    equal(got, want, "convert_points differs from the rotations of IEC 61217", "coordinate systems: convert_points", WHY, atol=1e-8)
    equal(cs.transform(source, target, **options), matrix, "transform differs from the rotations of IEC 61217", "coordinate systems: transform", WHY, atol=1e-8)
    equal(cs.convert_points(got, target, source, **options), points, "converting points back gives other points", "coordinate systems: there and back", WHY, atol=1e-8)
    if room:
        half = cs.convert_points(points, source, "IEC patient" if source != "IEC patient" else "DICOM patient", **({"setup": setup} if source == "IEC fixed" else {}))
        middle = "IEC patient" if source != "IEC patient" else "DICOM patient"
        equal(cs.convert_points(half, middle, target, **({"setup": setup} if "IEC fixed" in (middle, target) else {})), want, "two conversions differ from the direct one", "coordinate systems: two steps", WHY, atol=1e-8)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
