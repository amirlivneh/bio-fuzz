#!/usr/bin/env python3
"""Fuzz MONAI's class activation maps with several images in one batch.

``CAM``, ``GradCAM`` and ``GradCAMpp`` show which part of an image leads to a class. They take a batch of images. The
map of an image must not depend on the other images of the batch, so the maps of the batch must equal the maps
of the single images.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import torch

    from monai.networks.nets import DenseNet
    from monai.visualize import CAM, GradCAM, GradCAMpp

    import saliency

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

METHODS = {"CAM": "CAM(network, 'class_layers.relu', 'class_layers.out')", "GradCAM": "GradCAM(network, 'class_layers.relu')", "GradCAMpp": "GradCAMpp(network, 'class_layers.relu')"}
IMPORTS = ["import torch", "from monai.networks.nets import DenseNet", "from monai.visualize import CAM, GradCAM, GradCAMpp"]


def test_one_input(data: bytes) -> None:
    saliency.release()
    p = harness.Params(data)
    method = p.pick([*METHODS])
    dims, batch = p.pick([2, 2, 3]), p.int(2, 6)
    size = p.pick([16, 32]) if dims == 2 else 16
    number = p.int(0, 2)
    one, every = (f"[{number}]", f"[{number}] * {batch}") if method == "CAM" else (number, number)  # CAM takes one class for each image
    harness.feature("method", method)
    lines = [
        f"torch.manual_seed({p.int(0, 65535)})",
        f"network = DenseNet({dims}, 1, 3, init_features=8, growth_rate=4, block_config=(2, 2)).eval()",
        f"images = 3 * torch.randn({(batch, 1, *[size] * dims)})",
        f"maps = {METHODS[method][:-1]}, postprocessing=lambda x: x)  # the values before they are scaled to 0 to 1",
        f"expected = torch.cat([maps(image[None], class_idx={one}) for image in images])  # one image at a time",
        f"found = maps(images, class_idx={every})  # all images in one batch",
    ]
    harness.code(*lines, "print(float((found - expected).abs().max()), float(expected.abs().max()))", imports=IMPORTS)
    space = {"torch": torch, "DenseNet": DenseNet, "CAM": CAM, "GradCAM": GradCAM, "GradCAMpp": GradCAMpp}
    exec("\n".join(lines[:-1]), space)  # noqa: S102 -- source from the lines above
    expected = space["expected"]
    problem = ""
    try:
        exec(lines[-1], space)  # noqa: S102
        largest = float((space["found"] - expected).abs().max())
        if largest > 1e-3 * float(expected.abs().max()) + 1e-9:
            problem = f"other maps, the largest difference is {largest / max(float(expected.abs().max()), 1e-12):.2f} of the largest value"
    except RuntimeError as error:
        problem = f"RuntimeError: {error}"
    harness.check(not problem, f"{method} gives other maps for a batch of images than for each image", check=f"batch maps: {method}", expected="the maps of the single images", got=problem,
                  why="GradCAMpp multiplies the scores, one for each image, with the last axis of the gradients instead of the first one. This fails for most batches. If the batch has as many images as the "
                      "feature map has columns, there is no error, and the maps are wrong. GradCAM takes the same batches." if method == "GradCAMpp" else "", priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(METHODS), per=8))
