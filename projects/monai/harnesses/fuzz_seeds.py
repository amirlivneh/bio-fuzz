#!/usr/bin/env python3
"""Fuzz the seeds of MONAI's random transforms.

``set_random_state(seed)`` controls the randomness of one transform. With the same seed and the same input, a
transform must return the same result, whatever else in the program draws random numbers in between. Each input runs
one transform twice, alone, as a dictionary transform or inside ``Compose``, with other global seeds of NumPy,
PyTorch and Python.
"""

import random
import warnings

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.transforms as T
    from monai.apps.pathology.transforms.stain.array import HEDJitter
    from monai.apps.reconstruction.transforms.array import RandomKspaceMask

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
IMPORTS = ["import random", "import numpy as np", "import torch", "import monai.transforms as T"]
WHY = "A seed makes an experiment repeatable. A transform that ignores its seed gives other training data in every run."

SIGNAL = [
    "SignalRandShift(boundaries=[-9.0, 9.0])", "SignalRandScale(boundaries=[-1.0, 1.0])", "SignalRandDrop(boundaries=[0.1, 0.3])",
    "SignalRandAddSine(boundaries=[0.1, 0.3], frequencies=[0.1, 0.2])", "SignalRandAddSquarePulse(boundaries=[0.1, 0.3], frequencies=[0.1, 0.2])",
    "SignalRandAddGaussianNoise(boundaries=[0.1, 0.3])", "SignalRandAddSinePartial(boundaries=[0.1, 0.3], frequencies=[0.1, 0.2], fraction=[0.2, 0.4])",
    "SignalRandAddSquarePulsePartial(boundaries=[0.1, 0.3], frequencies=[0.1, 0.2], fraction=[0.2, 0.4])",
]
IMAGE = [
    "RandFlip(prob=0.5)", "RandAxisFlip(prob=0.5)", "RandRotate90(prob=0.5)", "RandRotate(range_x=0.4, prob=1.0)", "RandZoom(prob=1.0, min_zoom=0.8, max_zoom=1.3)",
    "RandAffine(prob=1.0, rotate_range=(0.3,), translate_range=(3, 3), padding_mode='zeros')", "RandGridDistortion(prob=1.0)", "RandGaussianNoise(prob=1.0)",
    "RandRicianNoise(prob=1.0)", "RandGaussianSmooth(prob=1.0)", "RandGaussianSharpen(prob=1.0)", "RandAdjustContrast(prob=1.0)", "RandBiasField(prob=1.0)",
    "RandHistogramShift(prob=1.0)", "RandScaleIntensity(factors=0.3, prob=1.0)", "RandShiftIntensity(offsets=0.3, prob=1.0)", "RandStdShiftIntensity(factors=0.3, prob=1.0)",
    "RandScaleIntensityFixedMean(factors=0.3, prob=1.0)", "RandGibbsNoise(prob=1.0)", "RandKSpaceSpikeNoise(prob=1.0)", "RandCoarseDropout(holes=3, spatial_size=5, prob=1.0)",
    "RandCoarseShuffle(holes=3, spatial_size=5, prob=1.0)", "RandSpatialCrop(roi_size=(12, 12), random_size=False)", "RandSpatialCropSamples(roi_size=(12, 12), num_samples=2, random_size=False)",
    "RandScaleCrop(roi_scale=0.6)", "RandGridPatch(patch_size=(8, 8), num_patches=3, sort_fn='random')", "RandSimulateLowResolution(prob=1.0, upsample_mode='bilinear')",
    "RandSmoothFieldAdjustContrast(spatial_size=(24, 20), rand_size=(4, 4), prob=1.0)", "RandSmoothDeform(spatial_size=(24, 20), rand_size=(4, 4), prob=1.0)",
    "RandIntensityRemap(prob=1.0)", "Rand2DElastic(spacing=(6, 6), magnitude_range=(1, 2), prob=1.0)",
]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    kind = p.pick(["signal", "image", "image", "special"])
    form = p.pick(["array", "dictionary", "Compose"]) if kind == "image" else p.pick(["array", "Compose"])
    seed = p.int(0, 9999)
    if kind == "special":
        source = p.pick(["HEDJitter(theta=0.05)", "RandomKspaceMask(center_fractions=[0.1], accelerations=[4.0], spatial_dims=2)"])
        shape = "(24, 20, 3)" if source[0] == "H" else "(1, 24, 20, 2)"
        path = "monai.apps.pathology.transforms.stain.array" if source[0] == "H" else "monai.apps.reconstruction.transforms.array"
        imports, form = [*IMPORTS, f"from {path} import {source.split('(')[0]}"], "array"
    else:
        source, shape, imports = "T." + p.pick(SIGNAL if kind == "signal" else IMAGE), "(1, 200)" if kind == "signal" else "(1, 24, 20)", IMPORTS
    name = source.split("(")[0].removeprefix("T.")
    if form == "dictionary":
        if not hasattr(T, name + "d"):
            raise harness.Skipped
        source = source.replace("(", "d(keys='x', ", 1)
    image = f"image = np.random.default_rng({seed}).random({shape}).astype('float32')" + (" * 255" if name == "HEDJitter" else "")
    lines = [
        image, f"transform = {f'T.Compose([{source}])' if form == 'Compose' else source}", "results = []", "for other in (1, 2):  # random numbers of other parts of the program",
        "    np.random.seed(other), torch.manual_seed(other), random.seed(other)", f"    transform.set_random_state({seed})",
        f"    results.append(transform({'dict(x=image.copy())' if form == 'dictionary' else 'image.copy()'}))",
    ]
    space = {"np": np, "torch": torch, "random": random, "T": T, "HEDJitter": HEDJitter, "RandomKspaceMask": RandomKspaceMask}
    harness.feature("seed", name, form)
    harness.code(*lines, "first, second = results", imports=imports)
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above

    def arrays(value):
        parts = value if isinstance(value, (list, tuple)) else [value]  # several samples from one image
        return [np.asarray(v["x"] if isinstance(v, dict) else v) for v in parts]

    first, second = (arrays(r) for r in space["results"])
    same = len(first) == len(second) and all(a.shape == b.shape and np.allclose(a, b, atol=1e-5, equal_nan=True) for a, b in zip(first, second, strict=True))
    harness.check(same, f"{name} ignores the seed from set_random_state", check=f"seed: {name}", expected="the same result for the same seed", got="another result", why=WHY, priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=30))
