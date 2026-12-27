#!/usr/bin/env python3
"""Fuzz MONAI's ``Resize`` with anti-aliasing.

Anti-aliasing blurs an image before it is made smaller. A blur and a linear interpolation both average neighboring pixels, so no
result can be below the smallest or above the largest value of the image. The images here are far from zero, like a bright
scan or a CT scan in Hounsfield units.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import torch

    from monai.transforms import Resize

warnings.filterwarnings("ignore")
torch.set_num_threads(1)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    dims = p.int(2, 3)
    size = [p.int(16, 40 if dims == 2 else 24) for _ in range(dims)]
    factor = p.pick([2, 3, 4])
    target = [max(4, n // factor) for n in size]
    low = p.pick([100, 1000, -1000, 10])
    spread = p.pick([0, 5, 50])
    mode = p.pick(["linear", "area", "nearest"])
    name = {2: "bilinear", 3: "trilinear"}[dims] if mode == "linear" else mode
    sigma = p.pick([None, 1.0, 2.0])
    lines = [
        f"torch.manual_seed({p.int(0, 999)})",
        f"image = {low} + {spread} * torch.rand({(1, *size)})",
        f"found = torch.as_tensor(Resize({tuple(target)}, mode={name!r}, anti_aliasing=True, anti_aliasing_sigma={sigma})(image))",
        "expected = [float(image.min()), float(image.max())]  # the result must stay in this range",
    ]
    harness.code(*lines, 'print("range: expected", expected, "got", [float(found.min()), float(found.max())])', imports=["import torch", "from monai.transforms import Resize"])
    space = {"torch": torch, "Resize": Resize}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    (least, most), found = space["expected"], space["found"]
    margin = 0.01 * abs(low) + 0.01
    harness.feature("resize", dims, mode, sigma is None)
    harness.check(least - margin <= float(found.min()) and float(found.max()) <= most + margin, "Resize with anti-aliasing changes the brightness at the edges of the image", check="anti-aliased edges",
                  expected=space["expected"], got=[float(found.min()), float(found.max())], priority=harness.MID,
                  why="The blur before the resize pads the image with zeros, so the pixels at the edges are averaged with zeros. An image with one value gets edges that are about 10 percent off, "
                      "and corners that are about 20 percent off. scikit-image, which the documentation of anti_aliasing refers to, reflects the image at its edges.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(3, per=10))
