#!/usr/bin/env python3
"""Fuzz MONAI transforms that change, crop or clean images, on images whose right answer is known.

1. ``masked_stats``: ``IntensityStats`` with a mask and ``channel_wise=True`` gives one value per channel, as documented.
2. ``coordinates``: ``AddCoordinateChannels`` gives coordinates from -0.5 to 0.5 for images of every data type.
3. ``hole_sizes``: ``RandCoarseDropout`` and ``RandCoarseShuffle`` draw the size of each hole between ``spatial_size`` and ``max_spatial_size``.
4. ``inverted``: ``AdjustContrast(invert_image=True)`` gives the same result for 8-bit and floating point images.
5. ``pad_channels``: ``Pad`` adds channels when its widths ask for them, and its inverse gives the image back.
6. ``nested_classes``: ``RemoveSmallObjects`` judges each channel alone, also when classes overlap as in brain tumor labels.
7. ``large_weights``: ``RandWeightedCrop`` reaches both halves of a volume with more than 16.7 million voxels.
8. ``wide_images``: ``RandCropByPosNegLabel`` and ``CropForeground`` find the foreground of an image that is as wide as a pathology slide.
9. ``copies``: ``CopyItemsd`` names each copy after the item that it copies.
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

MODES = ["masked_stats", "coordinates", "hole_sizes", "inverted", "pad_channels", "nested_classes", "large_weights", "wide_images", "copies"]
IMPORTS = ["import numpy as np", "import torch", "from monai import transforms"]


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


def mode_pad_channels(p):
    channels, width = p.int(1, 3), (p.int(0, 2), p.int(1, 2))
    mode = p.pick(["constant", "edge", "reflect"])
    want, got = run([
        f"image = np.ones(({channels}, 4, 4), dtype=np.float32)",
        f"pad = transforms.Pad([{width}, (1, 1), (0, 0)], mode={mode!r})",
        f"expected = {[[channels + sum(width), 6, 4], [channels, 4, 4]]}",
        "padded = pad(image)",
        "got = [list(padded.shape), list(pad.inverse(padded).shape)]",
    ])
    harness.check(got == want, "Pad ignores the padding of the channel axis, and its inverse then removes real channels", check="padding of channels",
                  expected=want, got=got, priority=harness.MID,
                  why="The documentation says that the widths include the channel axis. The PyTorch modes skip the first pair of widths without a warning. "
                      "The inverse believes that the channels were added and cuts them off.")


def mode_nested_classes(p):
    small, limit = p.int(1, 3), p.int(12, 30)
    want, got = run([
        "# Two classes that overlap, as in brain tumor labels: the core lies inside the whole tumor.",
        "label = np.zeros((2, 16, 16), dtype=np.uint8)",
        f"label[0, 3:{3 + small}, 3:{3 + small}] = 1",
        "label[1, 1:10, 1:10] = 1",
        f"remove = transforms.RemoveSmallObjects(min_size={limit}, independent_channels=True)",
        "expected = [int(remove(channel[None]).sum()) for channel in label]",
        "got = [int(channel.sum()) for channel in remove(label)]",
    ])
    harness.check(got == want, "RemoveSmallObjects keeps a small object when another channel has a larger object at the same place", check="small objects in nested classes",
                  expected=want, got=got, priority=harness.HIGH,
                  why="With independent_channels=True each channel should be judged alone. The channel axis is treated as one more direction in space, "
                      "so objects of neighboring channels that overlap count as one large object.")


def mode_large_weights(p):
    depth, size = p.int(150, 180), p.pick([384, 400])
    want, got = run([
        f"weights = np.ones((1, {depth}, {size}, {size}), dtype=np.float32)",
        f"crop = transforms.RandWeightedCrop(spatial_size=(4, 4, 4), num_samples=300).set_random_state({p.int(0, 99)})",
        "crop.randomize(weights)",
        "# All weights are equal, so a quarter of the crops must come from the last quarter of the slices.",
        "expected = 0.25",
        f"got = float(np.mean([center[0] >= {depth} * 0.75 for center in crop.centers]))",
    ])
    harness.check(abs(got - want) <= 0.15, "RandWeightedCrop never chooses the last slices of a volume with more than 16.7 million voxels", check="weighted crops of a large volume",
                  expected=want, got=got, priority=harness.MID,
                  why="The running sum of the weights is computed in float32 for a NumPy array. At 16,777,216 the sum stops growing, because adding 1 no longer changes it. "
                      "All voxels after this point have no chance to be chosen. A CT scan of 512 x 512 x 100 voxels is already larger.")


def mode_wide_images(p):
    crop = p.bool()
    width = p.int(34_000, 60_000) if crop else p.int(66_000, 90_000)
    lines = [f"label = np.zeros((1, 8, {width}), dtype=np.uint8)", f"label[:, 2:6, {width - 300}:{width - 200}] = 1"]
    if crop:
        lines += ["expected = [1, 4, 100]", "try:", "    got = list(transforms.CropForeground()(torch.from_numpy(label)).shape)",
                  "except OverflowError as error:", "    got = f'{type(error).__name__}: {error}'"]
        want, got = run(lines)
        harness.check(got == want, "CropForeground fails when the foreground lies beyond pixel 32,767", check="foreground of a wide image", expected=want, got=got, priority=harness.MID,
                      why="The corners of the box are stored as 16-bit numbers. Pathology slides are often wider than 32,767 pixels.")
        return
    lines += [f"crop = transforms.RandCropByPosNegLabel(spatial_size=(4, 32), pos=1, neg=0, num_samples=10).set_random_state({p.int(0, 99)})",
              "# With neg=0 the center of every crop lies on the foreground.", "expected = 10", "got = sum(int(patch.max() > 0) for patch in crop(label, label))"]
    want, got = run(lines)
    harness.check(got == want, "RandCropByPosNegLabel returns crops without foreground from an image wider than 65,535 pixels", check="foreground crops of a wide image",
                  expected=want, got=got, priority=harness.MID,
                  why="The last allowed center is stored as an unsigned 16-bit number, so it starts again at 0 after 65,535. All centers move to the left part of the image without a warning.")


def mode_copies(p):
    times, keys = p.int(1, 3), ["image", "label", "mask"][:p.int(1, 3)]
    want, got = run([
        f"keys = {keys}",
        "data = {key: np.array([key]) for key in keys}",
        f"copies = transforms.CopyItemsd(keys, times={times})(data)",
        f"expected = {{f'{{key}}_{{i}}': key for key in keys for i in range({times})}}",
        "got = {name: str(copies[name][0]) for name in expected}",
    ])
    harness.check(got == want, "CopyItemsd stores the copy of one item under the name of another item", check="names of copied items",
                  expected=want, got=got, priority=harness.HIGH,
                  why="Without own names, the names are built item by item (image_0, image_1, label_0, label_1), but the copies are made round by round (image, label, image, label). "
                      "A label then replaces an image without a warning.")


def test_one_input(data):
    p = harness.Params(data)
    globals()[f"mode_{p.pick(MODES)}"](p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
