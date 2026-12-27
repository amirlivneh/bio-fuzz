#!/usr/bin/env python3
"""Fuzz MONAI's stain normalization with images of tissue whose two stains are known.

Pathologists stain tissue with hematoxylin (blue nuclei) and eosin (pink tissue). The images here follow the
Beer-Lambert law, which the transforms of MONAI use too: each pixel absorbs light in proportion to the amount of each
stain. The stain colors are close to the default colors of ``NormalizeHEStains``. ``ExtractHEStains`` must find both
colors, with hematoxylin in the first column and eosin in the second one, as its documentation says.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np

    from monai.apps.pathology.transforms.stain import ExtractHEStains, NormalizeHEStains

warnings.filterwarnings("ignore")

IMPORTS = ["import numpy as np", "from monai.apps.pathology.transforms.stain import ExtractHEStains, NormalizeHEStains"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    hematoxylin = [round(v + p.float(-0.05, 0.05), 3) for v in (0.563, 0.720, 0.406)]
    eosin = [round(v + p.float(-0.05, 0.05), 3) for v in (0.216, 0.801, 0.558)]
    lines = [
        "# how much red, green and blue light each stain absorbs, close to the default target_he of NormalizeHEStains",
        f"hematoxylin, eosin = np.array({hematoxylin}), np.array({eosin})",
        "expected = np.stack([hematoxylin / np.linalg.norm(hematoxylin), eosin / np.linalg.norm(eosin)], axis=1)",
        f"rng = np.random.default_rng({p.int(0, 65535)})",
        f"nucleus = rng.random((64, 64, 1)) < {p.float(0.25, 0.6):.2f}  # a pixel has either hematoxylin (nuclei) or eosin (other tissue)",
        "amount = rng.uniform(0.3, 1.8, (64, 64, 1))",
        "image = (240 * np.exp(-amount * np.where(nucleus, expected[:, 0], expected[:, 1]))).astype(np.uint8)",
        "found = ExtractHEStains()(image)",
        "normal = NormalizeHEStains()(image)",
    ]
    harness.code(*lines, 'print("expected stains, hematoxylin and eosin in columns:\\n", expected.round(2), "\\ngot:\\n", found.round(2))',
                 'print("mean color of the nuclei, before:", image[nucleus[..., 0]].mean(axis=0).round(), "after normalization:", normal[nucleus[..., 0]].mean(axis=0).round())', imports=IMPORTS)
    space = {"np": np, "ExtractHEStains": ExtractHEStains, "NormalizeHEStains": NormalizeHEStains}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    found, expected = space["found"], space["expected"]
    swapped = np.abs(found[:, ::-1] - expected).max() < 0.1
    harness.check(not swapped, "ExtractHEStains swaps hematoxylin and eosin, so NormalizeHEStains colors nuclei pink and other tissue blue", check="stain order",
                  expected=expected.round(3), got=found.round(3), priority=harness.HIGH,
                  why="The matrix holds absorbed light, not visible color. Hematoxylin looks blue because it absorbs much red light, so its red/blue ratio in the matrix is the higher one. "
                      "ExtractHEStains takes the column with the lower ratio as hematoxylin. The default target_he of NormalizeHEStains has the opposite order, so the two stains change places.")
    harness.check(np.abs(found - expected).max() < 0.1, "ExtractHEStains does not find the two stains of an image", check="stain colors", expected=expected.round(3), got=found.round(3),
                  why="Each pixel has one stain only, and there is no noise.", priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=6))
