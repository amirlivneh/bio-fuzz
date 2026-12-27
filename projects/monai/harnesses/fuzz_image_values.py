#!/usr/bin/env python3
"""Fuzz MONAI transforms that measure or change intensities, on images whose right answer is known.

1. ``masked_stats``: ``IntensityStats`` with a mask and ``channel_wise=True`` gives one value per channel, as documented.
2. ``coordinates``: ``AddCoordinateChannels`` gives coordinates from -0.5 to 0.5 for images of every data type.
3. ``hole_sizes``: ``RandCoarseDropout`` and ``RandCoarseShuffle`` draw the size of each hole between ``spatial_size`` and ``max_spatial_size``.
4. ``inverted``: ``AdjustContrast(invert_image=True)`` gives the same result for 8-bit and floating point images.
"""

import logging
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.transforms  # noqa: F401
    import torch

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)

MODES = ["masked_stats", "coordinates", "hole_sizes", "inverted"]
IMPORTS = ["import numpy as np", "from monai import transforms"]


def run(lines):
    harness.code(*lines, 'print("expected", expected)', 'print("got     ", got)', imports=IMPORTS)
    space = {}
    exec("\n".join([*IMPORTS, *lines]), space)  # noqa: S102 -- source from the lines above
    return space["expected"], space["got"]


def mode_masked_stats(p):
    op, channels, size = p.pick(["mean", "max", "min", "median"]), p.int(1, 3), p.int(3, 6)
    want, got = run([
        f"image = np.random.RandomState({p.int(0, 99)}).randint(0, 100, size=({channels}, {size}, {size})).astype(np.float32)",
        "mask = np.zeros(image.shape, dtype=bool)",
        "mask[:, 1:, 1:] = True",
        f"_, found = transforms.IntensityStats(ops={op!r}, key_prefix='image', channel_wise=True)(image, mask=mask)",
        f"expected = [round(float(np.{op}(c[m])), 3) for c, m in zip(image, mask)]",
        f"got = [round(float(v), 3) for v in found['image_{op}']]",
    ])
    harness.check(got == want, "IntensityStats with a mask and channel_wise=True returns every voxel instead of one value per channel", check="masked statistics per channel",
                  expected=want, got=got, priority=harness.MID,
                  why="The mask turns the image into one long list of voxels, and channel_wise=True then computes the statistic of each voxel alone. "
                      "The documentation promises one value for every channel.")


def mode_coordinates(p):
    dtype, size = p.pick(["uint8", "int16", "float32"]), p.int(3, 8)
    want, got = run([
        f"image = np.ones((1, {size}, {size}), dtype=np.{dtype})",
        "result = np.asarray(transforms.AddCoordinateChannels(spatial_dims=(0, 1))(image))",
        f"expected = np.linspace(-0.5, 0.5, {size}).round(3).tolist()",
        "got = result[1, :, 0].astype(float).round(3).tolist()",
    ])
    harness.check(got == want, "AddCoordinateChannels adds channels full of zeros to an image of whole numbers", check="coordinates of whole-number images",
                  expected=want, got=got, priority=harness.MID,
                  why="The coordinates run from -0.5 to 0.5 and are converted to the data type of the image, which rounds all of them to 0. "
                      "A network then gets no position at all, without a warning.")


def mode_hole_sizes(p):
    name = p.pick(["RandCoarseDropout", "RandCoarseShuffle"])
    low, high, holes = p.int(1, 4), p.int(14, 20), p.int(4, 8)
    want, got = run([
        "sizes = []",
        "for seed in range(150):",
        f"    drop = transforms.{name}(holes={holes}, spatial_size={low}, max_spatial_size={high}, prob=1.0).set_random_state(seed)",
        "    drop(np.ones((1, 40, 40), dtype=np.float32))",
        "    sizes.append([rows.stop - rows.start for _, rows, _ in drop.hole_coords])",
        "# The average height of the first hole, the second hole and so on.",
        "got = np.mean(sizes, axis=0).round(1).tolist()",
        f"expected = [{(low + high) / 2}] * {holes}",
    ])
    harness.check(all(abs(g - w) <= 2.5 for g, w in zip(got, want)), "RandCoarseDropout and RandCoarseShuffle make each hole at least as large as the hole before it", check="growing holes",
                  expected=want, got=got, priority=harness.HIGH,
                  why="The size of a hole becomes the smallest allowed size of the next hole. After a few holes nearly all of them have the largest size, "
                      "so the augmentation removes far more of the image than the settings say.")


def mode_inverted(p):
    want, got = run([
        f"image = np.array([[[0, {p.int(20, 90)}, {p.int(100, 180)}, {p.int(190, 255)}]]], dtype=np.{p.pick(['uint8', 'uint8', 'int16'])})",
        f"adjust = transforms.AdjustContrast(gamma={p.pick([0.7, 1.5, 2.0])}, invert_image=True)",
        "expected = np.asarray(adjust(image.astype(np.float32))).round(1).ravel().tolist()",
        "got = np.asarray(adjust(image)).round(1).ravel().tolist()",
    ])
    harness.check(all(abs(g - w) <= 0.5 for g, w in zip(got, want)), "AdjustContrast with invert_image=True gives wrong values for an 8-bit image", check="inverted 8-bit image",
                  expected=want, got=got, priority=harness.MID,
                  why="The image is negated in its own data type. An unsigned number has no negative value, so 50 becomes 206 and 0 stays 0. "
                      "The result has another order of brightness and negative values.")


def test_one_input(data):
    p = harness.Params(data)
    globals()[f"mode_{p.pick(MODES)}"](p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
