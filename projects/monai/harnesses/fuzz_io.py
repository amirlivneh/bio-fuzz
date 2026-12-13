#!/usr/bin/env python3
"""Fuzz MONAI's NIfTI writing and reading: what is saved must be what is loaded.

A random image (1 to 3 spatial dimensions, optional channels, several dtypes) with a random affine
(voxel sizes, flips, axis permutations, translation) is written with ``NibabelWriter`` and read back
with ``LoadImage``:

* the voxels and the affine survive the round trip;
* nibabel, reading the same file directly, sees the same voxels and affine (differential);
* ``SaveImage`` followed by ``LoadImage`` returns the image too.
"""

import os
import shutil
import tempfile
import warnings

from biofuzz import harness
import nibabel as nib
import numpy as np

with harness.instrumented_imports("monai"):
    import torch
    from monai.data import MetaTensor, NibabelWriter
    from monai.transforms import LoadImage, SaveImage

warnings.filterwarnings("ignore")
WORK = tempfile.mkdtemp(prefix="fuzz_io_")
DTYPES = {"float32": np.float32, "int16": np.int16, "uint8": np.uint8, "float64": np.float64}
WHY = ("Every pipeline starts by reading an image and ends by writing a segmentation. A voxel or an affine that "
       "changes on the way puts the result in the wrong place in the patient.")
IMPORTS = ["import numpy as np", "import nibabel as nib", "from monai.data import NibabelWriter",
           "from monai.transforms import LoadImage"]


def _affine(p, rank):
    """Voxel sizes, flips, a translation, and a permutation of the image's own spatial axes."""
    aff = np.eye(4)
    perms = {3: [[0, 1, 2], [1, 0, 2], [2, 1, 0], [0, 2, 1], [1, 2, 0]], 2: [[0, 1, 2], [1, 0, 2]], 1: [[0, 1, 2]]}
    perm = p.pick(perms[rank])
    for i in range(3):
        aff[i, :3] = 0
        aff[i, perm[i]] = p.pick([1.0, 0.5, 2.0, 3.0, 0.75]) * (-1 if p.bool() else 1)
        aff[i, 3] = p.pick([0.0, 10.0, -25.5, 100.0])
    return aff


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    spatial = [p.int(1, 5) for _ in range(p.pick([3, 2, 1]))]
    channels = harness.setting("channels", p.pick([None, 1, 2, 3]), None)
    dtype = harness.setting("dtype", p.pick(list(DTYPES)), "float32")
    affine = _affine(p, len(spatial))
    n = int(np.prod(spatial)) * (channels or 1)
    seed = p.int(0, 50)
    values = (np.random.default_rng(seed).permutation(n) % 200).astype(DTYPES[dtype])
    img = values.reshape(([channels] if channels else []) + spatial)
    path = os.path.join(WORK, "img.nii.gz" if p.bool() else "img.nii")
    harness.note("image", f"shape {list(img.shape)} ({'channel first' if channels else 'no channel'}), dtype {dtype}")
    harness.note("affine", affine.tolist())
    harness.code(
        f"img = (np.random.default_rng({seed}).permutation({n}) % 200).astype(np.{dtype}).reshape({list(img.shape)})",
        f"affine = np.array({affine.tolist()})",
        f"w = NibabelWriter(output_dtype=np.{dtype})",
        f"w.set_data_array(img, channel_dim={0 if channels else None})",
        "w.set_metadata({'affine': affine, 'original_affine': affine}, resample=False)",
        f"w.write({os.path.basename(path)!r})",
        f"back = LoadImage(image_only=True, ensure_channel_first=True)({os.path.basename(path)!r})",
        "print(back.shape, back.affine)", imports=IMPORTS)
    try:
        w = NibabelWriter(output_dtype=DTYPES[dtype])
        w.set_data_array(img, channel_dim=0 if channels else None)
        w.set_metadata({"affine": affine, "original_affine": affine}, resample=False)
        w.write(path)

        back = LoadImage(image_only=True, ensure_channel_first=True)(path)
        got = back.as_tensor().numpy()
        want = img if channels else img[None]
        want3 = want.reshape([want.shape[0]] + spatial)
        # LoadImage drops nothing and adds nothing: channel first, then the spatial axes as written
        got_cmp = got.reshape(want3.shape) if got.size == want3.size else got
        harness.check(got.size == want3.size and np.array_equal(got_cmp, want3),
                      "An image written with NibabelWriter and read with LoadImage has different voxels",
                      check="nifti round trip voxels", expected=want3, got=got, why=WHY)
        harness.check(np.allclose(np.asarray(back.affine), affine, atol=1e-5),
                      "An image written with NibabelWriter and read with LoadImage has a different affine",
                      check="nifti round trip affine", expected=affine, got=np.asarray(back.affine), why=WHY)

        raw = nib.load(path)
        raw_data = np.asanyarray(raw.dataobj)
        harness.check(raw_data.size == want3.size and np.allclose(raw.affine, affine, atol=1e-5),
                      "nibabel reads a different affine or size from the file NibabelWriter wrote",
                      check="nifti file vs nibabel", expected=affine, got=raw.affine, why=WHY)
        if channels:  # NIfTI keeps channels last, after the three spatial axes
            raw_cmp = np.moveaxis(raw_data.reshape(spatial + [1] * (3 - len(spatial)) + [channels]), -1, 0)
            harness.check(np.array_equal(raw_cmp.reshape(want3.shape), want3),
                          "nibabel reads different voxels from the file NibabelWriter wrote",
                          check="nifti file voxels vs nibabel", expected=want3, got=raw_cmp, why=WHY)
        else:
            harness.check(np.array_equal(raw_data.reshape(spatial), img),
                          "nibabel reads different voxels from the file NibabelWriter wrote",
                          check="nifti file voxels vs nibabel", expected=img, got=raw_data, why=WHY)

        # Drawn after everything above, so inputs saved before decode to the same values.
        if p.bool():
            out_dir = tempfile.mkdtemp(dir=WORK)
            mt = MetaTensor(torch.from_numpy(want3.astype(np.float32)), affine=torch.from_numpy(affine),
                            meta={"filename_or_obj": "case.nii.gz"})
            SaveImage(output_dir=out_dir, output_postfix="", separate_folder=False, resample=False,
                      output_dtype=np.float32, print_log=False)(mt)
            saved = os.path.join(out_dir, "case.nii.gz")
            again = LoadImage(image_only=True, ensure_channel_first=True)(saved)
            a = again.as_tensor().numpy()
            harness.check(a.size == want3.size and np.array_equal(a.reshape(want3.shape), want3.astype(np.float32)),
                          "SaveImage followed by LoadImage returns different voxels", check="SaveImage round trip voxels",
                          expected=want3, got=a, why=WHY)
            harness.check(np.allclose(np.asarray(again.affine), affine, atol=1e-5),
                          "SaveImage followed by LoadImage returns a different affine", check="SaveImage round trip affine",
                          expected=affine, got=np.asarray(again.affine), why=WHY)
    finally:
        for name in os.listdir(WORK):
            full = os.path.join(WORK, name)
            shutil.rmtree(full, ignore_errors=True) if os.path.isdir(full) else os.unlink(full)


if __name__ == "__main__":
    harness.run(test_one_input)
