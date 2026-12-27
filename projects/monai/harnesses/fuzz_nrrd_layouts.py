#!/usr/bin/env python3
"""Fuzz ``NrrdReader`` with the headers that other programs write.

The NRRD format accepts a short name for the patient space (``LPS``) next to the long one, and a file can have a channel
axis without a direction, such as a 3D Slicer segmentation with overlapping layers or a series of images. pynrrd writes
no directions when the user gives no header or only the voxel sizes. Each file must load with its voxels, and with the
position and size of each voxel that the header gives.
"""

import logging
import os
import shutil
import tempfile
import warnings

from biofuzz import harness
import nrrd
import numpy as np

with harness.instrumented_imports("monai"):
    from monai.data import NrrdReader
    from monai.transforms import LoadImage

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
TMP = tempfile.mkdtemp(prefix="monai-nrrd-")
IMPORTS = ["import nrrd", "import numpy as np", "from monai.data import NrrdReader", "from monai.transforms import LoadImage"]
LAYOUTS = ["long space name", "short space name", "channel axis", "voxel sizes only", "no header"]
WHY = "NRRD is the format of 3D Slicer. A wrong affine puts the image at the wrong side of the patient."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    layout = p.pick(LAYOUTS)
    shape, seed, angle = [p.int(3, 9) for _ in range(3)], p.int(0, 999), p.pick([0.0, 0.2, -0.5])
    size, origin = [p.pick([0.7, 1.0, 2.5]) for _ in range(3)], [p.int(-90, 90) for _ in range(3)]
    channels, ras = p.int(2, 4), p.bool()
    names = {"long space name": ("left-posterior-superior", "right-anterior-superior"), "short space name": ("LPS", "RAS")}.get(layout, ("left-posterior-superior", "right-anterior-superior"))
    lines = [
        f"voxels = np.random.default_rng({seed}).integers(0, 1000, {shape if layout != 'channel axis' else [channels, *shape]}).astype(np.int16)",
        f"turn = np.array([[np.cos({angle}), -np.sin({angle}), 0], [np.sin({angle}), np.cos({angle}), 0], [0, 0, 1]])",
        f"affine = np.eye(4)\naffine[:3, :3] = turn * {size}\naffine[:3, 3] = {origin}  # voxel to patient position, in {'RAS' if ras else 'LPS'}",
    ]
    directions = "np.vstack([[np.nan] * 3, affine[:3, :3].T])" if layout == "channel axis" else "affine[:3, :3].T"
    if layout == "no header":
        header = "{}"
    elif layout == "voxel sizes only":
        header = f"{{'spacings': {size}}}"
    else:
        kinds = ", 'kinds': ['list', 'domain', 'domain', 'domain']" if layout == "channel axis" else ""
        header = f"{{'space': {names[ras]!r}, 'space directions': {directions}, 'space origin': affine[:3, 3]{kinds}}}"
    work = os.path.join(TMP, "work")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    lines += [f"nrrd.write('image.nrrd', voxels, {header})", "image = LoadImage(reader=NrrdReader(), image_only=True)('image.nrrd')"]
    harness.feature("nrrd layouts", layout, ras, angle)
    harness.code(*lines, imports=IMPORTS)
    space = {"np": np, "nrrd": nrrd, "NrrdReader": NrrdReader, "LoadImage": LoadImage}
    check = f"nrrd layouts: {'no directions' if layout in ('no header', 'voxel sizes only') else layout}"
    here = os.getcwd()
    os.chdir(work)
    try:
        exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    except Exception as e:  # noqa: BLE001 -- the file is valid, so any error is a finding
        harness.check(False, f"NrrdReader cannot read a valid NRRD file ({layout})", check=check, expected="the image", got=repr(e)[:200], why=WHY, priority=harness.MID)
    finally:
        os.chdir(here)
    image, voxels = space["image"], space["voxels"]
    harness.check(np.array_equal(np.asarray(image), voxels), f"NrrdReader returns other voxels than the file holds ({layout})", check=f"{check} voxels", expected=voxels.shape, got=tuple(image.shape), why=WHY, priority=harness.HIGH)
    found = np.asarray(image.affine)
    if layout == "no header":
        return
    if layout == "voxel sizes only":
        got = np.linalg.norm(found[:3, :3], axis=0)
        harness.check(np.allclose(got, size, atol=1e-4), "NrrdReader loses the voxel sizes of the file", check=f"{check} sizes", expected=size, got=got.tolist(), why=WHY, priority=harness.MID)
        return
    harness.code("expected = affine" if ras else "expected = np.diag([-1, -1, 1, 1]) @ affine  # MONAI uses RAS", "found = np.asarray(image.affine)")
    want = space["affine"] if ras else np.diag([-1, -1, 1, 1]) @ space["affine"]
    same = found.shape == want.shape and np.allclose(found, want, atol=1e-4)
    harness.check(same, f"NrrdReader puts the voxels at other positions than the file ({layout})", check=check, expected=want.round(4).tolist(), got=found.round(4).tolist(), why=WHY, priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(LAYOUTS), per=8))
