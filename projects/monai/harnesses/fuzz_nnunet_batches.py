#!/usr/bin/env python3
"""Fuzz ``ModelnnUNetWrapper`` with the batches that MONAI's own data loader makes.

The wrapper lets a trained nnU-Net predict inside a MONAI pipeline. It passes each image and its voxel spacing to nnU-Net. A small
stand-in replaces the nnU-Net predictor: it keeps the spacing and marks the voxels above zero. Reading the image, building
the batch and the wrapper are MONAI's own code. Each input writes files and compares with values known from the file:

1. ``one image``: NIfTI files, one image per batch, with the axes of the file in any order.
2. ``other format``: the same for NRRD files, whose metadata has an affine matrix but no ``pixdim``.
3. ``several images``: two or three images per batch. Each one needs its own prediction.
"""

import itertools
import tempfile
import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.apps.nnunet.nnunet_bundle  # noqa: F401
    import monai.data  # noqa: F401
    import monai.transforms  # noqa: F401

warnings.filterwarnings("ignore")
IMPORTS = [
    "import tempfile", "import nibabel as nib", "import nrrd", "import numpy as np", "import torch", "from monai.apps.nnunet.nnunet_bundle import ModelnnUNetWrapper",
    "from monai.data import DataLoader, Dataset", "from monai.transforms import LoadImage",
]
STAND_IN = '''# A stand-in for the nnU-Net predictor, so that the script needs no trained model. The wrapper calls it as usual.
class Predictor:
    def predict_from_list_of_npy_arrays(self, images, segmentations, properties, **options):
        single = not isinstance(images, list)
        images, properties = ([images], [properties]) if single else (images, properties)
        self.spacing = [list(map(float, one["spacing"])) for one in properties]
        return [(image[0] > 0).astype(np.uint8) for image in images]
wrapper = ModelnnUNetWrapper.__new__(ModelnnUNetWrapper)
torch.nn.Module.__init__(wrapper)
wrapper.predictor = Predictor()'''
MODES = ["one image", "other format", "several images"]
WHY = {
    "other format": "Without pixdim, forward reads the diagonal of meta['affine'] as if it were one matrix. In a batch it is a stack of matrices, so every NRRD, ITK or DICOM image stops with an error. "
                    "For one matrix, the diagonal is also wrong (even 0) when the axes of the file have another order than left-right, back-front, down-up.",
    "several images": "forward takes only the first image, x[0], although its documentation says that the output holds one prediction per image of the batch.",
}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    seed = p.int(0, 9999)
    count = p.int(2, 3) if mode == "several images" else 1
    shape = tuple(p.int(3, 9) for _ in range(3))
    spacing = [p.pick([1.0, 0.5, 0.8, 2.0, 5.0]) for _ in range(3)]
    order = p.pick(list(itertools.permutations(range(3))))
    signs = [p.pick([1, -1]) for _ in range(3)]
    axes = np.zeros((3, 3))
    for column in range(3):
        axes[order[column], column] = signs[column] * spacing[column]
    harness.feature("nnunet batches", mode, order, count)
    if mode == "other format":
        write = ["    file = f'{folder}/{i}.nrrd'", "    nrrd.write(file, image, {'space': 'left-posterior-superior', 'space directions': axes.T, 'space origin': np.zeros(3)})"]
    else:
        write = ["    file = f'{folder}/{i}.nii.gz'", "    nib.save(nib.Nifti1Image(image, nib.affines.from_matvec(axes)), file)"]
    lines = [
        f"random = np.random.default_rng({seed})", "folder = tempfile.mkdtemp()", f"spacing = {spacing}", f"axes = np.array({axes.tolist()})  # the direction and the spacing of each axis", "files, images = [], []",
        f"for i in range({count}):", f"    image = random.normal(size={shape}).astype(np.float32)", *write, "    files.append(file)", "    images.append(image)",
        f"batch = next(iter(DataLoader(Dataset(files, LoadImage(ensure_channel_first=True)), batch_size={count})))", "expected = np.stack([image[None] > 0 for image in images]).astype(int)",
        "try:", "    found = np.asarray(wrapper(batch)).astype(int)", "    found_spacing = wrapper.predictor.spacing[0]", "except RuntimeError as error:", "    found, found_spacing = str(error), None",
        "print('spacing for nnU-Net', found_spacing, 'in the file', spacing)", "print('predictions', getattr(found, 'shape', found), 'expected', expected.shape)",
    ]
    harness.code(STAND_IN, *lines, imports=IMPORTS)
    space = {}
    with tempfile.TemporaryDirectory() as folder:
        exec("\n".join(IMPORTS), space)  # noqa: S102 -- source from the lines above
        space["tempfile"] = type("T", (), {"mkdtemp": staticmethod(lambda: folder)})
        exec("\n".join([STAND_IN, *lines]), space)  # noqa: S102
    found, expected, step = space["found"], space["expected"], space["found_spacing"]
    good = step is not None and np.allclose(step, spacing, atol=1e-4) and found.shape == expected.shape and np.array_equal(found, expected)
    harness.check(
        good, f"ModelnnUNetWrapper fails or gives nnU-Net a wrong spacing or too few images ({mode})", check=f"nnunet batches: {mode}", expected=(spacing, expected.shape),
        got=(step, found if isinstance(found, str) else found.shape), why=WHY.get(mode, "nnU-Net uses the spacing to resample the image, so a wrong spacing gives a wrong segmentation."), priority=harness.MID,
    )


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
