#!/usr/bin/env python3
"""Fuzz options that MONAI documents: each one has to change what it describes.

1. ``squeeze_blocks``: ``Quicknat`` applies its squeeze-and-excitation layer once in each dense block.
2. ``quicknat_layers``: ``Quicknat`` builds the activation and the normalization that were asked for.
3. ``small_objects``: ``SplitLabeld`` with ``min_area`` leaves small objects out of the other nuclei.
4. ``clicked_object``: ``PostFilterLabeld`` with ``do_reconstruction`` keeps only the object that was clicked.
5. ``dilated_unit``: ``ResidualUnit`` with a stride and a dilation adds two paths of the same size.
6. ``dropout_kind``: ``VNet`` builds the kind of dropout that ``dropout_dim`` selects.
7. ``decoder_layers``: ``HoVerNet`` uses the selected activation and normalization in its decoders too.
8. ``response_norm``: ``MedNeXt`` with ``global_resp_norm`` normalizes in all its blocks.
9. ``spade_attention``: ``SPADEDiffusionModelUNet`` builds the attention layers of both halves with the same options.
10. ``many_nuclei``: ``GenerateWatershedMarkersd`` and ``Watershedd`` number all nuclei of an image with more than 255.
"""

import logging
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.apps.nuclick.transforms  # noqa: F401
    import monai.apps.pathology.transforms  # noqa: F401
    import monai.networks.nets  # noqa: F401
    import torch

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)

MODES = ["squeeze_blocks", "quicknat_layers", "small_objects", "clicked_object", "dilated_unit",
         "dropout_kind", "decoder_layers", "response_norm", "spade_attention", "many_nuclei"]
IMPORTS = ["import numpy as np", "import torch", "from monai.apps.nuclick.transforms import PostFilterLabeld, SplitLabeld",
           "from monai.apps.pathology.transforms import GenerateWatershedMarkersd, Watershedd",
           "from monai.networks.blocks import ResidualUnit", "from monai.networks.nets import HoVerNet, MedNeXt, Quicknat, SPADEDiffusionModelUNet, VNet"]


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


def mode_dropout_kind(p):
    dims, kind = p.pick([2, 3]), p.pick([1, 2])
    want, got = run([
        f"model = VNet(spatial_dims={dims}, dropout_dim={kind})",
        f"expected = [{['Dropout', 'Dropout2d'][kind - 1]!r}]",
        "got = sorted({type(m).__name__ for m in model.modules() if 'Dropout' in type(m).__name__})",
    ])
    harness.check(got == want, "VNet ignores dropout_dim and always uses Dropout3d", check="dropout of VNet", expected=want, got=got, priority=harness.MID,
                  why="The documentation says that dropout_dim=1 drops single elements and larger values drop whole channels. The network does not use the value, so it always drops whole channels.")


def mode_decoder_layers(p):
    act, norm = p.pick([("gelu", "GELU"), ("elu", "ELU")]), p.pick([("instance", "InstanceNorm2d"), ("batch", "BatchNorm2d")])
    want, got = run([
        f"model = HoVerNet(mode='fast', out_classes=3, act={act[0]!r}, norm={norm[0]!r})",
        f"expected = {sorted([act[1], norm[1]])}",
        "names = {type(m).__name__ for m in model.nucleus_prediction.modules()}  # one of the decoders",
        "got = sorted(n for n in names if 'Norm' in n or n.endswith('LU'))",
    ])
    harness.check(got == want, "HoVerNet uses the selected activation, normalization and dropout only in its encoder", check="layers of the HoVerNet decoders", expected=want, got=got,
                  priority=harness.MID,
                  why="The decoders accept these options, but the network does not pass them on. All decoders use ReLU, batch normalization and no dropout.")


def mode_response_norm(p):
    dims, stages = p.pick([2, 3]), p.pick([2, 3])
    want, got = run([
        f"model = MedNeXt(spatial_dims={dims}, init_filters=4, blocks_down={(1,) * stages}, blocks_up={(1,) * stages}, blocks_bottleneck=1,",
        f"                encoder_expansion_ratio={(2,) * stages}, decoder_expansion_ratio={(2,) * stages}, global_resp_norm=True)",
        "def normalized(blocks):  # blocks that have the trainable values of the normalization",
        "    return sum(any('beta' in name for name, _ in block.named_parameters()) for block in blocks)",
        "expected, got = normalized(model.up_blocks), normalized(model.down_blocks)",
    ])
    harness.check(got == want, "MedNeXt with global_resp_norm leaves the normalization out of its downsampling blocks", check="response normalization of MedNeXt", expected=want, got=got,
                  priority=harness.MID,
                  why="The downsampling blocks accept the option, but the network does not pass it on. All other blocks get it.")


def mode_spade_attention(p):
    option = p.pick(["include_fc=False", "use_combined_linear=True"])
    want, got = run([
        "model = SPADEDiffusionModelUNet(spatial_dims=2, in_channels=1, out_channels=1, label_nc=2, num_res_blocks=(1,), channels=(8,),",
        f"                                attention_levels=(True,), norm_num_groups=4, num_head_channels=4, {option})",
        "def layers(blocks):  # names of the layers in the first attention block",
        "    return sorted(name for name, _ in blocks[0].attentions[0].attn.named_children())",
        "expected, got = layers(model.down_blocks), layers(model.up_blocks)",
    ])
    harness.check(got == want, "SPADEDiffusionModelUNet ignores include_fc and use_combined_linear in its upsampling half", check="attention of SPADEDiffusionModelUNet", expected=want, got=got,
                  priority=harness.MID,
                  why="The upsampling blocks accept both options, but the network does not pass them on. The two halves of the network then have different attention layers.")


def mode_many_nuclei(p):
    rows, columns, size = p.int(16, 24), p.int(17, 24), p.pick([6, 7])
    want, got = run([
        f"mask = np.zeros((1, {rows * 10}, {columns * 10}), dtype=np.uint8)",
        f"for row in range({rows}):",
        f"    for column in range({columns}):  # one square nucleus in each cell of a grid",
        f"        mask[0, row * 10:row * 10 + {size}, column * 10:column * 10 + {size}] = 1",
        "data = {'image': -mask.astype(np.float32), 'mask': mask, 'border': np.zeros(mask.shape, dtype=np.float32)}",
        "data = GenerateWatershedMarkersd()(data)",
        "data = Watershedd(keys='image', markers_key='markers')(data)",
        "found = np.asarray(data['image'])",
        f"expected, got = {rows * columns}, len(np.unique(found[found > 0]))  # number of nuclei",
    ])
    harness.check(got == want, "Watershedd and GenerateWatershedMarkersd lose nuclei when an image has more than 255", check="nuclei above number 255", expected=want, got=got,
                  why="Both transforms store the number of each nucleus as uint8 by default. Number 256 becomes 0, which means background, and number 257 becomes 1, so two nuclei share a number. "
                      "The array transforms use int64 by default. A tile of tissue often holds more than 255 nuclei.")


def test_one_input(data):
    p = harness.Params(data)
    globals()[f"mode_{p.pick(MODES)}"](p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
