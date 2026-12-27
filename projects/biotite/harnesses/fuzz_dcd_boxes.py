#!/usr/bin/env python3
"""Fuzz ``DCDFile`` of Biotite with the periodic boxes that NAMD and CHARMM write.

The two programs store the box of a frame in the same six numbers, but in different ways. NAMD stores the three lengths and
the cosines of the three angles. CHARMM has stored a symmetric box matrix since version 25. The version stands in the header.
The harness writes a small trajectory in either way. ``get_box()`` must give boxes with the right lengths and angles.
"""

import os
import struct
import tempfile
import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc
    from biotite.structure.io.dcd import DCDFile

warnings.filterwarnings("ignore")
PROGRAMS = ["NAMD", "CHARMM"]
WHY = {
    "NAMD": "Distances across the edge of the box need the right box.",
    "CHARMM": "CHARMM users often choose a hexagonal, truncated octahedral or rhombic dodecahedral box. Biotite takes the matrix for lengths and angles, so the box has NaN values or a wrong shape, and there is no warning. Distances across the edge of the box "
              "are then wrong. tip125_tric_C36.dcd from the tests of MDAnalysis is a real example.",
}
SCRIPT = '''def dcd(frames, cells, version):
    """A DCD file: a header, a title, the number of atoms, then the cell and x, y, z of each frame."""
    def block(data):
        return struct.pack("<i", len(data)) + data + struct.pack("<i", len(data))
    header = [len(frames), 1, 1, len(frames), 0, 0, 0, 0, 0, 0, 1, *[0] * 8, version]
    parts = [block(b"CORD" + struct.pack("<20i", *header)), block(struct.pack("<i", 1) + b"* TITLE".ljust(80)), block(struct.pack("<i", len(frames[0])))]
    for frame, cell in zip(frames, cells):
        parts += [block(struct.pack("<6d", *cell)), *(block(np.array(axis, "<f4").tobytes()) for axis in zip(*frame))]
    return b"".join(parts)'''


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    program = p.pick(PROGRAMS)
    shape = p.pick(["right angles", "hexagonal", "truncated octahedron", "rhombic dodecahedron", "any"])
    size = round(p.float(20, 120), 2)
    if shape == "right angles":
        cell = [size, round(p.float(20, 120), 2), round(p.float(20, 120), 2), 90.0, 90.0, 90.0]
    elif shape == "hexagonal":
        cell = [size, size, round(p.float(20, 120), 2), 90.0, 90.0, 120.0]
    elif shape == "truncated octahedron":
        cell = [size, size, size, 109.4712206, 109.4712206, 109.4712206]
    elif shape == "rhombic dodecahedron":
        cell = [size, size, size, 60.0, 90.0, 60.0]
    else:
        cell = [size, *(round(p.float(20, 120), 2) for _ in range(2)), *(round(p.float(70, 110), 1) for _ in range(3))]
    count = p.int(1, 3)
    frames = [[[round(p.float(0, 20), 2) for _ in range(3)] for _ in range(4)] for _ in range(count)]
    a, b, c = cell[:3]
    cosines = np.cos(np.deg2rad(cell[3:]))
    if program == "NAMD":
        alpha, beta, gamma = np.where(np.abs(cosines) < 1e-12, 0, cosines).tolist()
        stored = [a, gamma, b, beta, alpha, c]
    else:
        # The symmetric matrix whose rows are box vectors with these lengths and angles.
        gram = np.array([[a * a, a * b * cosines[2], a * c * cosines[1]], [a * b * cosines[2], b * b, b * c * cosines[0]], [a * c * cosines[1], b * c * cosines[0], c * c]])
        values, vectors = np.linalg.eigh(gram)
        matrix = (vectors * np.sqrt(values)) @ vectors.T
        stored = [round(float(matrix[i, j]), 9) + 0.0 for i, j in ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2))]
    lines = [
        *SCRIPT.split("\n"), "",
        f"with open('{program.lower()}.dcd', 'wb') as handle:",
        f"    handle.write(dcd({frames!r}, [{stored!r}] * {count}, {24 if program == 'NAMD' else 36}))",
        f"file = DCDFile.read('{program.lower()}.dcd')",
        "cells = [struc.unitcell_from_vectors(box) for box in file.get_box()]",
        "found = [[*np.round(cell[:3], 2).tolist(), *np.round(np.rad2deg(cell[3:]), 1).tolist()] for cell in cells]",
        f"expected = [{[*cell[:3], *(round(x, 1) for x in cell[3:])]!r}] * {count}  # three lengths and three angles",
    ]
    harness.feature("dcd boxes", program, shape)
    harness.code(*lines, imports=["import struct", "import numpy as np", "import biotite.structure as struc", "from biotite.structure.io.dcd import DCDFile"])
    space = {"struct": struct, "np": np, "struc": struc, "DCDFile": DCDFile}
    before = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="biofuzz-") as folder:
        os.chdir(folder)
        try:
            exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
        finally:
            os.chdir(before)
    found, want = space["found"], space["expected"]
    harness.check(np.allclose(space["file"].get_coord(), frames, atol=1e-3), "DCDFile gives other coordinates than the file", check="dcd boxes: coordinates", expected=frames, got=space["file"].get_coord(), priority=harness.HIGH)
    harness.check(np.allclose(found, want, atol=0.11), f"DCDFile gives a wrong box, or NaN values, for a trajectory of {program}", check=f"dcd boxes: {program}", expected=want, got=found, why=WHY[program], priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(PROGRAMS), per=20))
