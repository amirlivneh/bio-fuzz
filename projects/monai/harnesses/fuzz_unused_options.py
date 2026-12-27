#!/usr/bin/env python3
"""Fuzz options that MONAI documents: each one has to change what it describes.

1. ``squeeze_blocks``: ``Quicknat`` applies its squeeze-and-excitation layer once in each dense block.
2. ``quicknat_layers``: ``Quicknat`` builds the activation and the normalization that were asked for.
3. ``small_objects``: ``SplitLabeld`` with ``min_area`` leaves small objects out of the other nuclei.
4. ``clicked_object``: ``PostFilterLabeld`` with ``do_reconstruction`` keeps only the object that was clicked.
5. ``dilated_unit``: ``ResidualUnit`` with a stride and a dilation adds two paths of the same size.
"""

import logging
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.apps.nuclick.transforms  # noqa: F401
    import monai.networks.nets  # noqa: F401
    import torch

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)

MODES = ["squeeze_blocks", "quicknat_layers", "small_objects", "clicked_object", "dilated_unit"]
IMPORTS = ["import numpy as np", "import torch", "from monai.apps.nuclick.transforms import PostFilterLabeld, SplitLabeld",
           "from monai.networks.blocks import ResidualUnit", "from monai.networks.nets import Quicknat"]


def run(lines):
    harness.code(*lines, 'print("expected", expected)', 'print("got     ", got)', imports=IMPORTS)
    space = {}
    exec("\n".join([*IMPORTS, *lines]), space)  # noqa: S102 -- source from the lines above
    return space["expected"], space["got"]


def mode_squeeze_blocks(p):
    kind, filters = p.pick(["CSE", "SSE", "CSSE"]), p.pick([4, 8])
    want, got = run([
        f"model = Quicknat(num_classes=2, num_channels=1, num_filters={filters}, se_block={kind!r}).eval()",
        "blocks = [m for m in model.modules() if hasattr(m, 'se_layer')]",
        "calls = []",
        "for layer in {m.se_layer for m in blocks}:",
        "    layer.register_forward_hook(lambda *_: calls.append(1))",
        "with torch.no_grad():",
        "    model(torch.randn(1, 1, 32, 32))",
        "expected, got = len(blocks), len(calls)  # one call for each dense block",
    ])
    harness.check(got == want, "Quicknat applies its squeeze-and-excitation layer twice in each block", check="squeeze layer once per block", expected=want, got=got,
                  priority=harness.MID,
                  why="The block runs all its child layers in a loop, and the squeeze-and-excitation layer is one of them. The block then calls the layer again after the loop. "
                      "The features are scaled twice, which the QuickNAT paper does not do.")


def mode_quicknat_layers(p):
    act, norm = p.pick([("relu", "ReLU"), ("leakyrelu", "LeakyReLU"), ("elu", "ELU")]), p.pick([("batch", "BatchNorm2d"), ("instance", "InstanceNorm2d")])
    want, got = run([
        f"model = Quicknat(num_classes=2, num_channels=1, num_filters=4, act={act[0]!r}, norm={norm[0]!r})",
        "names = {type(m).__name__ for m in model.modules()}",
        f"expected = {sorted([act[1], norm[1]])}",
        "got = sorted(n for n in names if 'Norm' in n or n.endswith('LU'))",
    ])
    harness.check(got == want, "Quicknat ignores the activation and the normalization that the caller selects", check="layers of Quicknat", expected=want, got=got,
                  priority=harness.MID,
                  why="The documentation describes act and norm, but the network only stores them. It always uses PReLU and instance normalization.")


def mode_small_objects(p):
    side, limit = p.int(1, 3), p.pick([16, 25, 40])
    row = p.int(0, 5)
    want, got = run([
        "label = np.zeros((1, 32, 32), dtype=np.int32)",
        "label[0, 2:10, 2:10] = 1  # the nucleus of interest",
        "label[0, 20:28, 20:28] = 2  # another nucleus",
        f"label[0, {row}:{row + side}, 20:{20 + side}] = 3  # a speck of {side * side} pixels",
        f"split = SplitLabeld(keys='label', mask_value='value', min_area={limit})",
        "others = split({'label': label, 'value': 1})['others']",
        "expected, got = 64, int(np.count_nonzero(others))  # pixels of the other nuclei without the speck",
    ])
    harness.check(got == want, "SplitLabeld ignores min_area and keeps objects that are smaller", check="smallest object of SplitLabeld", expected=want, got=got, priority=harness.MID,
                  why="The documentation says that min_area is the smallest allowable object size. The transform only stores the value.")


def mode_clicked_object(p):
    top, far = p.int(2, 6), p.int(18, 22)
    want, got = run([
        "prediction = np.zeros((1, 32, 32), dtype=np.uint8)",
        f"prediction[0, {top}:{top + 8}, 2:10] = 1  # the object that was clicked",
        f"prediction[0, {far}:{far + 8}, 20:28] = 1  # another object in the same patch",
        "clicks = np.zeros((1, 1, 32, 32), dtype=np.uint8)",
        f"clicks[0, 0, {top + 4}, 6] = 1",
        "scan = {'pred': prediction, 'nuc_points': clicks, 'bounding_boxes': np.array([[0, 0, 32, 32]]), 'img_height': 32, 'img_width': 32}",
        "result = PostFilterLabeld(keys='pred', do_reconstruction=True)(scan)['pred']",
        "expected, got = 64, int(np.count_nonzero(result))  # pixels of the object that was clicked",
    ])
    harness.check(got == want, "PostFilterLabeld ignores do_reconstruction and keeps objects without a click", check="reconstruction from the click", expected=want, got=got,
                  priority=harness.MID,
                  why="The documentation says that do_reconstruction performs a morphological reconstruction, which grows the object from its click. "
                      "The transform only stores the option and the name of the clicks.")


def mode_dilated_unit(p):
    dims, dilation, size = p.pick([1, 2, 3]), p.pick([2, 3]), p.pick([16, 24])
    want, got = run([
        f"image = torch.randn(1, 1, *[{size}] * {dims})",
        f"expected = list(ResidualUnit({dims}, 1, 4, strides=2)(image).shape)  # the padding keeps this size for every dilation",
        "try:",
        f"    got = list(ResidualUnit({dims}, 1, 4, strides=2, dilation={dilation})(image).shape)",
        "except RuntimeError as error:",
        "    got = str(error)",
    ])
    harness.check(got == want, "ResidualUnit fails when it has both a stride and a dilation", check="strided and dilated unit", expected=want, got=got, priority=harness.MID,
                  why="The shortcut of the unit pads its input for the dilation, but its convolution has no dilation. The two paths then have different sizes and cannot be added.")


def test_one_input(data):
    p = harness.Params(data)
    globals()[f"mode_{p.pick(MODES)}"](p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
