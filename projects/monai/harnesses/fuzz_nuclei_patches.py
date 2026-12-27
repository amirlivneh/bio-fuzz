#!/usr/bin/env python3
"""Fuzz the first steps of MONAI's NuClick with ordinary microscope images.

``FlattenLabeld`` gives each nucleus in a mask its own number. A usual image has several hundred nuclei. ``ExtractPatchd`` cuts a
patch around the center of a nucleus, and it pads the patch if the image is smaller than the patch. No pixel of the image
that fits in the patch may be lost.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np

    from monai.apps.nuclick.transforms import ExtractPatchd, FlattenLabeld

warnings.filterwarnings("ignore")


def many_nuclei(p) -> None:
    rows, columns, step = p.int(2, 25), p.int(2, 25), p.pick([4, 5])
    lines = [
        f"mask = np.zeros(({rows * step}, {columns * step}), dtype='uint8')",
        *[f"mask[{i}::{step}, {j}::{step}] = 1" for i in (1, 2) for j in (1, 2)],
        "labels = FlattenLabeld(keys='label')({'label': mask})['label']",
        f"expected = {{'nuclei': {rows * columns}, 'pixels': int(mask.sum())}}",
        "found = {'nuclei': len(np.unique(labels[labels > 0])), 'pixels': int((labels > 0).sum())}",
    ]
    space = run(lines, "FlattenLabeld")
    harness.check(space["found"] == space["expected"], "FlattenLabeld gives several nuclei the same number if an image has more than 255", check="nuclei numbers", expected=space["expected"],
                  got=space["found"], priority=harness.HIGH,
                  why="FlattenLabeld stores the numbers of the nuclei as uint8. Nucleus 256 gets the number 0 and disappears, and nucleus 257 becomes a part of nucleus 1.")


def small_images(p) -> None:
    patch = p.pick([64, 128, 32])
    height, width = p.int(20, 150), p.int(20, 150)
    x, y = p.int(0, height - 1), p.int(0, width - 1)
    fits = min(patch, height) * min(patch, width)
    lines = [
        f"image = np.ones((1, {height}, {width}), dtype='float32')",
        f"patch = ExtractPatchd(keys='image', patch_size={patch})({{'image': image, 'centroid': ({x}, {y})}})['image']",
        f"expected = {fits}  # the pixels of the image that fit in the patch",
        "found = int((np.asarray(patch) > 0).sum())",
    ]
    space = run(lines, "ExtractPatchd")
    harness.check(tuple(space["patch"].shape) == (1, patch, patch), "ExtractPatchd returns a patch of another size", check="nuclei patch size", expected=(1, patch, patch), got=tuple(space["patch"].shape),
                  priority=harness.MID)
    harness.check(space["found"] == fits, "ExtractPatchd drops most of an image that is smaller than the patch", check="nuclei small image", expected=fits, got=space["found"], priority=harness.HIGH,
                  why="If the patch is larger than the image, the start of the patch becomes negative. Python counts a negative start from the end of the image, so only a strip at the edge is left. "
                      "The transform then fills the rest of the patch with zeros.")


def run(lines, name) -> dict:
    harness.code(*lines, 'print("expected", expected, "got", found)', imports=["import numpy as np", f"from monai.apps.nuclick.transforms import {name}"])
    space = {"np": np, "FlattenLabeld": FlattenLabeld, "ExtractPatchd": ExtractPatchd}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    return space


MODES = [many_nuclei, small_images]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode.__name__)
    mode(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
