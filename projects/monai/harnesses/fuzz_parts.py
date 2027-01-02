#!/usr/bin/env python3
"""Fuzz MONAI parts that no other target runs: three network families, test-time augmentation, a legacy
weight loader, the PNG writer and the random transform containers.

The last byte of the input picks the mode:

1. ``mil``: ``MILModel`` (a classifier over a bag of image patches) with a small backbone. Checks: the
   ``mean`` and ``max`` modes equal the mean and the maximum of the outputs per patch; the order of the
   patches does not change the result; a bag gives the same result alone and in a batch.
2. ``localnet``: the LocalNet blocks: output shapes, ``additive_upsampling`` against a direct sum of the two
   channel halves, the documented refusals, and an item alone against the same item in a batch.
3. ``navit``: ``NaViT`` (a vision transformer for images of several sizes): the result for an image does not
   depend on the images that are packed with it, nor on automatic grouping; documented refusals.
4. ``tta``: ``TestTimeAugmentation`` with random flips and rotations and a model that scales its input:
   after the inverse transforms, every sample equals the scaled image, so mode and mean equal it and the
   standard deviation is zero.
5. ``oldkl``: ``AutoencoderKL.load_old_state_dict`` with a state dict under the old key names: every weight
   lands under its new name and the loaded model gives the output of the source model.
6. ``png``: ``PILWriter``: a written PNG reads back as the scaled data; resampling keeps the value range.
7. ``compose``: ``OneOf.flatten`` and ``SomeOf``: weights are normalized, the number of applied transforms is
   in the requested range, a transform with weight zero is never applied, and ``inverse`` restores the input.

The ``pretrained`` mode builds SE networks, EfficientNet, MedicalNet ResNets and AHNet with ``pretrained=True``. A stand-in
serves a weight file in the published key layout (no download), and every weight of the file must reach the network.

The ``embeddings`` mode checks the sine-cosine and Fourier position tables against their formulas, that ``PatchEmbeddingBlock``
adds its table to the patches, and ``get_rel_pos`` and ``add_decomposed_rel_pos`` against the definition of decomposed
relative positions in 2-D and 3-D.
"""

import contextlib
import io
import logging
import os
import re
import shutil
import tempfile
import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("monai"):
    import torch
    from PIL import Image

    from monai.data import MetaTensor, PILWriter, TestTimeAugmentation
    from monai.networks.blocks.localnet_block import (
        LocalNetDownSampleBlock,
        LocalNetFeatureExtractorBlock,
        LocalNetResidualBlock,
        LocalNetUpSampleBlock,
        ResidualBlock,
    )
    from monai.networks.nets import AutoencoderKL, MILModel
    from monai.networks.nets.navit import NaViT
    import monai.networks.nets.efficientnet as efficientnet_module
    import monai.networks.nets.resnet as resnet_module
    import monai.networks.nets.senet as senet_module
    from monai.transforms import Compose, Lambda, OneOf, RandFlipd, RandRotate90d, SomeOf

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

MODES = ["mil", "localnet", "navit", "tta", "oldkl", "png", "compose"]
WHY = "A result must depend on its own input only. A result that changes with the batch, the packing or the order of equal items cannot be trusted."
TMP = tempfile.mkdtemp(prefix="biofuzz-parts-")


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def close(a, b, tol=1e-4):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return a.shape == b.shape and bool(torch.allclose(a, b, atol=tol, rtol=tol, equal_nan=True))


def worst(a, b):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return float("nan") if a.shape != b.shape else float(torch.nan_to_num(a - b).abs().max()) if a.numel() else 0.0


def values(p, shape, seed_offset=0):
    g = torch.Generator().manual_seed(p.int(0, 255) + seed_offset)
    return torch.randn(shape, generator=g)


BAGS = {}


def torchvision_bag(p):
    """``MILModel`` with a named torchvision network, or with its default network and the pyramid of its layers"""
    name = p.pick(["resnet18", "resnet34", "shufflenet_v2_x0_5", None])
    mil_mode = "att_trans_pyramid" if name is None else p.pick(["mean", "max", "att"])
    harness.feature("mil", str(name))
    if (name, mil_mode) not in BAGS:
        torch.manual_seed(5)
        BAGS[name, mil_mode] = MILModel(num_classes=2, mil_mode=mil_mode, backbone=name, pretrained=False, trans_blocks=1).eval()
    model = BAGS[name, mil_mode]
    batch, bag = p.int(1, 2), p.int(1, 3)
    harness.note("settings", dict(mil_mode=mil_mode, backbone=name, input_shape=[batch, bag, 3, 32, 32]))
    x = values(p, (batch, bag, 3, 32, 32))
    with torch.no_grad():
        out = model(x)
        check(tuple(out.shape) == (batch, 2), "MILModel returns another shape than (batch, classes)", "mil: output shape", [batch, 2], list(out.shape))
        order = torch.randperm(bag, generator=torch.Generator().manual_seed(p.int(0, 99)))
        check(close(model(x[:, order]), out, 1e-3), "The result of a bag changes with the order of its patches", "mil: patch order", out.tolist(), None)
        alone = model(x[:1])
        check(close(out[:1], alone, 1e-3), "A bag gives another result alone than in a batch", "mil: bag alone equals bag in a batch", out[:1].tolist(), alone.tolist())
        check(close(model.calc_head(model(x, no_head=True)) if name else out, out, 1e-3), "The head of MILModel gives another result after the features than in one call", "mil: head after features", out.tolist(), None)


def mode_mil(p):
    if p.int(0, 3) == 0:
        return torchvision_bag(p)
    mil_mode = p.pick(["mean", "max", "att", "att_trans"])
    classes, features = p.int(1, 3), p.pick([8, 16])
    channels, size = p.int(1, 3), p.pick([4, 6])
    batch, bag = p.int(1, 3), p.int(1, 4)
    harness.feature("mil", mil_mode)
    harness.note("settings", dict(mil_mode=mil_mode, classes=classes, features=features, input_shape=[batch, bag, channels, size, size]))
    case = p.int(0, 9)
    if case == 0:
        bad = p.pick(["classes", "mode", "features", "pyramid", "backbone"])
        with harness.rejects(ValueError) as r:
            backbone = torch.nn.Flatten()
            if bad == "classes":
                MILModel(num_classes=0, mil_mode=mil_mode, backbone=backbone, backbone_num_features=4)
            elif bad == "mode":
                MILModel(num_classes=1, mil_mode="median", backbone=backbone, backbone_num_features=4)
            elif bad == "features":
                MILModel(num_classes=1, mil_mode=mil_mode, backbone=backbone)
            elif bad == "pyramid":
                MILModel(num_classes=1, mil_mode="att_trans_pyramid", backbone=backbone, backbone_num_features=4)
            else:
                MILModel(num_classes=1, mil_mode=mil_mode, backbone=3)
        check(not r.ok, f"MILModel accepts a wrong setting ({bad})", "mil: wrong settings are refused", "ValueError", "a model")
        return
    torch.manual_seed(p.int(0, 50))
    backbone = torch.nn.Sequential(torch.nn.Conv2d(channels, features, 3, padding=1), torch.nn.Tanh(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    with harness.rejects(strict=True) as r:
        model = MILModel(num_classes=classes, mil_mode=mil_mode, backbone=backbone, backbone_num_features=features, trans_blocks=1).eval()
    if not r.ok:
        return
    x = values(p, (batch, bag, channels, size, size))
    with torch.no_grad(), harness.rejects(strict=True) as r:
        out = model(x)
        feats = model(x, no_head=True)
    if not r.ok:
        return
    check(tuple(out.shape) == (batch, classes) and tuple(feats.shape) == (batch, bag, features), "MILModel returns another shape than (batch, classes)",
          "mil: output shape", [batch, classes], list(out.shape))
    with torch.no_grad():
        per_patch = model.myfc(model.net(x.reshape(batch * bag, channels, size, size))).reshape(batch, bag, classes)
        if mil_mode == "mean":
            check(close(out, per_patch.mean(1)), "The mean mode differs from the mean of the outputs per patch", "mil: mean mode", None, worst(out, per_patch.mean(1)))
        elif mil_mode == "max":
            check(close(out, per_patch.max(1).values), "The max mode differs from the maximum of the outputs per patch", "mil: max mode", None,
                  worst(out, per_patch.max(1).values))
        order = torch.randperm(bag, generator=torch.Generator().manual_seed(p.int(0, 99)))
        shuffled = model(x[:, order])
        check(close(out, shuffled, 1e-3), "The result of a bag changes with the order of its patches", "mil: patch order", None, worst(out, shuffled))
        alone = model(x[:1])
        check(close(out[:1], alone, 1e-3), "A bag gives another result alone than in a batch", "mil: bag alone equals bag in a batch", None, worst(out[:1], alone))


def mode_localnet(p):
    dims = p.pick([2, 3])
    block = p.pick(["down", "up", "extract", "residual", "localnet residual"])
    channels = p.pick([2, 4])
    size = p.pick([4, 6, 8]) if dims == 2 else p.pick([4, 6])
    batch = p.int(1, 2)
    kernel = p.pick([3, 1, 5])
    harness.feature("localnet", block)
    harness.note("settings", dict(spatial_dims=dims, block=block, channels=channels, size=size, batch=batch, kernel_size=kernel))
    torch.manual_seed(p.int(0, 50))
    spatial = (size,) * dims
    if block == "down":
        in_channels = p.int(1, 3)
        odd = p.int(0, 5) == 0
        net = LocalNetDownSampleBlock(dims, in_channels, channels, kernel).eval()
        x = values(p, (batch, in_channels) + ((size + 1,) * dims if odd else spatial))
        with torch.no_grad(), harness.rejects(ValueError) as r:
            out, mid = net(x)
        if odd:
            check(not r.ok, "The down-sampling block accepts an odd size", "localnet: odd size is refused", "ValueError", "an output")
            return
        if not r.ok:
            raise r.error
        check(tuple(mid.shape) == (batch, channels) + spatial and tuple(out.shape) == (batch, channels) + tuple(s // 2 for s in spatial),
              "The down-sampling block returns other shapes than half the size and the full size", "localnet: down-sampling shapes", None, [list(out.shape), list(mid.shape)])
        with torch.no_grad():
            pooled = torch.nn.functional.max_pool2d(mid, 2) if dims == 2 else torch.nn.functional.max_pool3d(mid, 2)
            alone = net(x[:1])[0]
        check(close(out, pooled), "The down-sampled output is not the max pool of the full-size output", "localnet: output is the pooled feature map", None, worst(out, pooled))
        check(close(out[:1], alone), "An item gives another result alone than in a batch", "localnet: item alone equals item in a batch", None, worst(out[:1], alone))
    elif block == "up":
        case = p.pick(["ok", "ok", "ok", "channels", "size"])
        mode = p.pick(["nearest", "bilinear" if dims == 2 else "trilinear"])
        with harness.rejects(ValueError) as r:
            net = LocalNetUpSampleBlock(dims, 2 * channels + (1 if case == "channels" else 0), channels, mode=mode,
                                        align_corners=None if mode == "nearest" else p.bool()).eval()
        if case == "channels":
            check(not r.ok, "The up-sampling block accepts input channels that are not twice the output channels", "localnet: channel ratio is checked", "ValueError", "a block")
            return
        if not r.ok:
            raise r.error
        half = tuple(s // 2 for s in spatial)
        x = values(p, (batch, 2 * channels) + half)
        mid = values(p, (batch, channels) + (tuple(s + 2 for s in spatial) if case == "size" else spatial), 1)
        with torch.no_grad(), harness.rejects(ValueError) as r:
            out = net(x, mid)
        if case == "size":
            check(not r.ok, "The up-sampling block accepts a skip input that is not twice the size", "localnet: skip size is checked", "ValueError", "an output")
            return
        if not r.ok:
            raise r.error
        check(tuple(out.shape) == tuple(mid.shape), "The up-sampling block returns another shape than the skip input", "localnet: up-sampling shape", list(mid.shape), list(out.shape))
        with torch.no_grad():
            added = net.additive_upsampling(x, mid)
            up = torch.nn.functional.interpolate(x, spatial, mode=mode, align_corners=net.align_corners)
            want = up[:, :channels] + up[:, channels:]
            alone = net(x[:1], mid[:1])
        check(close(added, want), "additive_upsampling is not the sum of the two channel halves of the resized input", "localnet: additive up-sampling", None, worst(added, want))
        check(close(out[:1], alone), "An item gives another result alone than in a batch", "localnet: item alone equals item in a batch", None, worst(out[:1], alone))
    elif block == "extract":
        initializer = p.pick(["kaiming_uniform", "zeros", "ones"])
        act = p.pick(["RELU", None, "sigmoid"])
        in_channels = p.int(1, 3)
        with harness.rejects(ValueError) as r:
            net = LocalNetFeatureExtractorBlock(dims, in_channels, channels, act=act, initializer=initializer).eval()
        if initializer == "ones":
            check(not r.ok, "The feature block accepts an unknown initializer", "localnet: unknown initializer is refused", "ValueError", "a block")
            return
        if not r.ok:
            raise r.error
        x = values(p, (batch, in_channels) + spatial)
        with torch.no_grad():
            out = net(x)
        check(tuple(out.shape) == (batch, channels) + spatial, "The feature block changes the spatial size", "localnet: feature block shape", None, list(out.shape))
        if initializer == "zeros":
            flat = out.transpose(0, 1).reshape(channels, -1)
            check(bool((flat == flat[:, :1]).all()), "With zero weights the feature block still depends on the input", "localnet: zero weights give a constant output")
    else:
        mismatch = p.int(0, 5) == 0
        with harness.rejects(ValueError) as r:
            if block == "residual":
                net = ResidualBlock(dims, channels, channels + (1 if mismatch else 0), kernel).eval()
            else:
                net = LocalNetResidualBlock(dims, channels, channels + (1 if mismatch else 0)).eval()
        if mismatch:
            check(not r.ok, "A residual block accepts different input and output channels", "localnet: residual channels are checked", "ValueError", "a block")
            return
        if not r.ok:
            raise r.error
        x = values(p, (batch, channels) + spatial)
        mid = values(p, (batch, channels) + spatial, 1)
        with torch.no_grad():
            out = net(x) if block == "residual" else net(x, mid)
            alone = net(x[:1]) if block == "residual" else net(x[:1], mid[:1])
        check(tuple(out.shape) == tuple(x.shape) and bool((out >= 0).all()), "A residual block changes the shape or returns negative values after ReLU",
              "localnet: residual block output", list(x.shape), list(out.shape))
        check(close(out[:1], alone), "An item gives another result alone than in a batch", "localnet: item alone equals item in a batch", None, worst(out[:1], alone))


NAVIT = {}


def mode_navit(p):
    dims = p.pick([2, 2, 3])
    patch = p.pick([2, 4])
    grid = p.int(2, 4) if dims == 2 else p.int(2, 3)
    channels, classes = p.int(1, 2), p.int(1, 3)
    dropout = p.pick([None, None, 0.5])
    key = (dims, patch, grid, channels, classes, dropout)
    harness.note("settings", dict(spatial_dims=dims, patch_size=patch, image_size=patch * grid, in_channels=channels, num_classes=classes, token_dropout_prob=dropout))
    case = p.int(0, 11)
    if case == 0:
        bad = p.pick(["dims", "heads", "image size", "dropout", "token dropout"])
        with harness.rejects(ValueError) as r:
            NaViT(image_size=patch * grid + (1 if bad == "image size" else 0), patch_size=patch, num_classes=classes, hidden_size=16, mlp_dim=16, num_layers=1,
                  num_heads=3 if bad == "heads" else 2, in_channels=channels, spatial_dims=4 if bad == "dims" else dims,
                  dropout_rate=1.5 if bad == "dropout" else 0.0, token_dropout_prob=1.0 if bad == "token dropout" else None)
        check(not r.ok, f"NaViT accepts a wrong setting ({bad})", "navit: wrong settings are refused", "ValueError", "a model")
        return
    if key not in NAVIT:
        torch.manual_seed(11)
        with harness.rejects(strict=True) as r:
            NAVIT[key] = NaViT(image_size=patch * grid, patch_size=patch, num_classes=classes, hidden_size=16, mlp_dim=32, num_layers=2, num_heads=2,
                               in_channels=channels, spatial_dims=dims, token_dropout_prob=dropout).eval()
        if not r.ok:
            return
    model = NAVIT[key]
    images = []
    for i in range(p.int(1, 4)):
        shape = tuple(patch * p.int(1, grid) for _ in range(dims))
        images.append(values(p, (channels,) + shape, i))
    harness.note("images", [list(i.shape) for i in images])
    if case == 1:
        bad = p.pick(["channels", "dims", "size", "too long"])
        wrong = {"channels": torch.zeros((channels + 1,) + (patch,) * dims), "dims": torch.zeros((patch,) * dims),
                 "size": torch.zeros((channels,) + (patch + 1,) * dims), "too long": images[0]}[bad]
        with torch.no_grad(), harness.rejects(ValueError) as r:
            if bad == "too long":
                model(images, group_images=True, group_max_seq_len=0)
            else:
                model([images + [wrong]])
        check(not r.ok, f"NaViT accepts a wrong image ({bad})", "navit: wrong images are refused", "ValueError", "an output")
        return
    split = p.int(1, len(images))
    with torch.no_grad(), harness.rejects(strict=True) as r:
        packed = model([images[:split]] + ([images[split:]] if images[split:] else []))
        single = torch.cat([model([[image]]) for image in images])
        grouped = model(list(images), group_images=True, group_max_seq_len=p.pick([2048, grid ** dims, 2 * grid ** dims]))
    if not r.ok:
        return
    check(tuple(packed.shape) == (len(images), classes), "NaViT returns another shape than (images, classes)", "navit: output shape", [len(images), classes], list(packed.shape))
    check(close(packed, single, 1e-3), "The result for an image changes with the images that are packed with it", "navit: packing does not change the result", None,
          worst(packed, single))
    check(close(grouped, single, 1e-3), "Automatic grouping changes the result for an image", "navit: grouping does not change the result", None, worst(grouped, single))


def mode_tta(p):
    size = (p.pick([4, 6]), p.pick([4, 6]))
    channels = p.int(1, 2)
    scale = p.pick([2.0, 1.0, -0.5])
    batch = p.int(1, 3)
    examples = batch * p.int(1, 3)
    use_rotate = p.bool() and size[0] == size[1]
    full = p.bool() and p.bool()
    keys = ["image", "label"]
    transforms = [RandFlipd(keys, prob=0.5, spatial_axis=p.pick([0, 1]))]
    if use_rotate:
        transforms.append(RandRotate90d(keys, prob=0.5, max_k=3))
    transform = Compose(transforms)
    transform.set_random_state(p.int(0, 99))
    image = MetaTensor(values(p, (channels,) + size))
    data = {"image": image, "label": MetaTensor(torch.zeros((channels,) + size))}
    harness.note("settings", dict(size=size, channels=channels, scale=scale, batch_size=batch, num_examples=examples, rotate=use_rotate, return_full_data=full))
    if p.int(0, 7) == 0:
        with harness.rejects(ValueError) as r, contextlib.redirect_stderr(io.StringIO()):
            TestTimeAugmentation(transform, batch_size=2, inferrer_fn=lambda x: x, progress=False)(data, num_examples=3)
        check(not r.ok, "Test-time augmentation accepts a number of examples that is no multiple of the batch size", "tta: example count is checked", "ValueError", "a result")
        return
    with harness.rejects(strict=True) as r, contextlib.redirect_stderr(io.StringIO()):
        tta = TestTimeAugmentation(transform, batch_size=batch, inferrer_fn=lambda x: x * scale, return_full_data=full, progress=p.bool(), orig_key="label")
        out = tta(data, num_examples=examples)
    if not r.ok:
        return
    want = image.as_tensor() * scale
    why = "Test-time augmentation undoes each random transform before it averages. A sample that is not undone blurs the prediction and inflates the uncertainty."
    if full:
        out = torch.as_tensor(out)
        check(tuple(out.shape) == (examples,) + tuple(want.shape), "The full output has another shape than (examples, channels, size)", "tta: full output shape",
              [examples] + list(want.shape), list(out.shape), why)
        check(all(close(sample, want) for sample in out), "A sample is not mapped back to the original orientation", "tta: every sample equals the scaled image", None,
              max(worst(sample, want) for sample in out), why)
        return
    mode, mean, std, vvc = out
    # The mode is taken over whole numbers (it is meant for label maps), so it is compared with the truncated values.
    check(close(mean, want) and close(mode, want.long()), "The mean or the mode over the samples differs from the model output on the original image", "tta: mean and mode",
          None, max(worst(mean, want), worst(mode, want.long())), why)
    check(examples == 1 or float(torch.as_tensor(std).abs().max()) < 1e-5, "The standard deviation over equal samples is not zero", "tta: no spread for an equivariant model", 0.0,
          float(torch.as_tensor(std).abs().max()), why)
    if examples > 1 and abs(float(want.mean())) > 1e-3:
        stacked = torch.stack([want] * examples)
        want_vvc = float(stacked.std() / stacked.mean())
        check(abs(vvc - want_vvc) <= 1e-3 * max(1.0, abs(want_vvc)), "The volume variation coefficient differs from std / mean of the samples", "tta: variation coefficient",
              want_vvc, vvc, why)


def old_names(state, drop_proj, drop_bias):
    """The state dict of an AutoencoderKL as MONAI Generative stored it."""
    old = {}
    for key, value in state.items():
        name = key
        for part in ("to_q", "to_k", "to_v"):
            name = name.replace(f".attn.{part}.", f".{part}.")
        if ".attn.out_proj." in name:
            if drop_proj or (drop_bias and name.endswith(".bias")):
                continue
            name = name.replace(".attn.out_proj.", ".proj_attn.")
        name = name.replace("postconv", "conv")
        old[name] = value.clone()
    return old


def mode_oldkl(p):
    dims = p.pick([2, 2, 3])
    channels = (8, 8) if p.bool() else (8, 16)
    attention = (p.bool(), True)
    mid_attention = p.bool()
    include_fc = p.bool()
    case = p.pick(["old", "old", "old", "same", "no proj", "no proj bias"])
    harness.feature("oldkl", case)
    settings = dict(spatial_dims=dims, channels=channels, attention_levels=attention, with_encoder_nonlocal_attn=mid_attention, with_decoder_nonlocal_attn=mid_attention,
                    include_fc=include_fc, state_dict=case)
    harness.note("settings", settings)

    def build(seed):
        torch.manual_seed(seed)
        return AutoencoderKL(spatial_dims=dims, in_channels=1, out_channels=1, channels=channels, attention_levels=attention, latent_channels=2, num_res_blocks=1,
                             norm_num_groups=4, with_encoder_nonlocal_attn=mid_attention, with_decoder_nonlocal_attn=mid_attention, include_fc=include_fc).eval()

    with harness.rejects(strict=True) as r:
        source, target = build(1), build(2)
    if not r.ok:
        return
    state = {k: v.clone() for k, v in source.state_dict().items()}
    old = dict(state) if case == "same" else old_names(state, case == "no proj", case == "no proj bias")
    with harness.rejects(strict=True) as r, contextlib.redirect_stdout(io.StringIO()):
        target.load_old_state_dict(old, verbose=p.bool())
    if not r.ok:
        return
    loaded = target.state_dict()
    why = "A checkpoint trained with MONAI Generative must give the same model after loading. A weight that lands in the wrong place changes every reconstruction."
    different = []
    for key, value in state.items():
        want = value
        if ".attn.out_proj." in key and case == "no proj":
            want = torch.eye(value.shape[0]) if key.endswith(".weight") else torch.zeros_like(value)
        elif ".attn.out_proj.bias" in key and case == "no proj bias":
            want = torch.zeros_like(value)
        if not close(loaded[key], want, 1e-6):
            different.append(key)
    check(not different, "load_old_state_dict puts other values under a key than the old state dict holds", "oldkl: every weight lands under its new name", [],
          different[:6], why)
    if case in ("old", "same"):
        x = values(p, (1, 1) + (8,) * dims)
        with torch.no_grad():
            a, b = source.encode(x)[0], target.encode(x)[0]
            c, d = source.decode(a), target.decode(a)
        check(close(a, b) and close(c, d), "The loaded model gives another output than the source model", "oldkl: loaded model equals the source", None,
              max(worst(a, b), worst(c, d)), why)


def mode_png(p):
    height, width = p.int(2, 8), p.int(2, 8)
    channels = p.pick([None, 1, 3, 4])
    scale = p.pick([255, 255, 65535, None, 100])
    if scale == 65535 and channels in (3, 4):
        channels = 1  # PIL has no 16 bit color mode
    kind = p.pick(["write", "write", "resample"])
    rng = np.random.default_rng(p.int(0, 255))
    harness.feature("png", kind)
    if kind == "resample":
        data = rng.random((height, width) if channels is None else (height, width, channels)).astype(np.float32) * p.pick([1.0, 100.0])
        target = p.pick([None, (height, width), (p.int(2, 9), p.int(2, 9)), p.int(2, 9)])
        mode = p.pick(["bicubic", "nearest", "bilinear", "area"])
        harness.note("settings", dict(shape=list(data.shape), output_spatial_shape=target, mode=mode))
        with harness.rejects(strict=True) as r:
            out = PILWriter.resample_and_clip(data, output_spatial_shape=target, mode=mode)
        if not r.ok:
            return
        want_shape = data.shape if target is None else ((target, target) if isinstance(target, int) else tuple(target)) + data.shape[2:]
        check(out.shape == want_shape, "Resampling returns another shape than requested", "png: resampled shape", list(want_shape), list(out.shape))
        check(out.min() >= data.min() - 1e-4 and out.max() <= data.max() + 1e-4, "Resampling leaves the value range of the image", "png: resampling keeps the value range",
              [float(data.min()), float(data.max())], [float(out.min()), float(out.max())], "Values outside the range wrap around when the image is stored as integers.")
        if target is None or want_shape == data.shape and mode == "nearest":
            check(np.allclose(out, data), "Resampling to the same size with nearest mode changes the image", "png: same size keeps the image")
        return
    shape = (height, width) if channels is None else (channels, height, width)
    data = rng.random(shape).astype(np.float32) * p.pick([1.0, 1.0, 2.0]) - p.pick([0.0, 0.0, 0.5])
    path = os.path.join(TMP, "image.png")
    harness.note("settings", dict(shape=list(shape), scale=scale, value_range=[float(data.min()), float(data.max())]))
    writer_scale = scale
    with harness.rejects(ValueError) as r:
        writer = PILWriter(output_dtype=np.uint16 if scale == 65535 else np.uint8, scale=writer_scale)
        writer.set_data_array(data if scale is not None else (data.clip(0, 1) * 255), channel_dim=None if channels is None else 0)
        writer.set_metadata(None)
        writer.write(path)
    if scale == 100:
        check(not r.ok, "PILWriter accepts a scale that it cannot store", "png: unknown scale is refused", "ValueError", "a file")
        return
    if not r.ok:
        raise r.error
    back = np.asarray(Image.open(path))
    top = 255 if scale is None else scale
    want = np.clip(data, 0, 1) * top
    want = want if channels is None else np.moveaxis(want, 0, -1)
    if want.ndim == 3 and want.shape[-1] == 1:
        want = want[..., 0]
    want = np.moveaxis(want, 0, 1)  # the writer stores the first spatial axis as the width
    if back.shape != want.shape:
        check(False, "The stored PNG has another shape than the data", "png: stored shape", list(want.shape), list(back.shape))
    check(np.abs(back.astype(np.float64) - np.floor(want)).max() <= 1.0, "The stored PNG holds other values than the scaled data", "png: stored values", None,
          float(np.abs(back.astype(np.float64) - np.floor(want)).max()), "A saved prediction must show the values that the model produced.")


def mode_compose(p):
    kind = p.pick(["someof", "someof", "oneof"])
    harness.feature("compose", kind)
    count = p.int(1, 5)
    adders = [Lambda(func=lambda x, i=i: x + 10.0 ** i, inv_func=lambda x, i=i: x - 10.0 ** i) for i in range(count)]
    start = MetaTensor(torch.zeros(1, 2, 2))
    if kind == "oneof":
        inner_count = p.int(1, count)
        raw_inner = [p.int(0, 4) for _ in range(inner_count)]
        raw_outer = [p.int(0, 4) for _ in range(count - inner_count + 1)]
        harness.note("settings", dict(inner_weights=raw_inner, outer_weights=raw_outer))
        with harness.rejects(ValueError) as r:
            inner = OneOf(adders[:inner_count], weights=raw_inner)
            outer = OneOf([inner] + adders[inner_count:], weights=raw_outer)
        if sum(raw_inner) == 0 or sum(raw_outer) == 0:
            check(not r.ok, "OneOf accepts weights that are all zero", "compose: all-zero weights are refused", "ValueError", "a transform")
            return
        if not r.ok:
            raise r.error
        flat = outer.flatten()
        want = [w / sum(raw_inner) * raw_outer[0] / sum(raw_outer) for w in raw_inner] + [w / sum(raw_outer) for w in raw_outer[1:]]
        check(len(flat.transforms) == count and np.allclose(flat.weights, want), "OneOf.flatten gives other weights than the product of the nested weights",
              "compose: flattened weights", want, list(flat.weights))
        flat.set_random_state(p.int(0, 99))
        with harness.rejects(strict=True) as r:
            out = flat(start)
        if r.ok:
            index = round(float(np.log10(float(out.max()))))
            check(want[index] > 0, "OneOf applies a transform whose weight is zero", "compose: zero weight is never applied", None, index)
            back = flat.inverse(out)
            check(close(back, start), "OneOf.inverse does not restore the input", "compose: inverse restores the input", None, worst(back, start))
        return
    low, high = sorted((p.int(0, count), p.int(0, count)))
    form = p.pick(["range", "range", "int", "none", "bad"])
    number = {"range": (low, high), "int": high, "none": None, "bad": p.pick([(0, count + 1), (-1, 1), (1, 2, 3), 1.5, (1.0, 2)])}[form]
    replace = p.bool()
    weights = [p.int(0, 3) for _ in range(count)] if p.bool() else None
    harness.note("settings", dict(transforms=count, num_transforms=number, replace=replace, weights=weights))
    with harness.rejects(ValueError) as r:
        some = SomeOf(adders, num_transforms=number, replace=replace, weights=weights)
    zero = weights is not None and sum(weights) == 0
    if form == "bad" or zero:
        if form == "bad" and number == (1.0, 2) and count < 2:
            return
        check(not r.ok, "SomeOf accepts a number of transforms outside of its range, or weights that are all zero", "compose: wrong settings are refused", "ValueError", "a transform")
        return
    if not r.ok:
        raise r.error
    want_range = {"range": (low, high), "int": (min(high, count),) * 2, "none": (count, count)}[form]
    check((some.min_num_transforms, some.max_num_transforms) == want_range, "SomeOf stores another range for the number of transforms", "compose: number range", want_range,
          (some.min_num_transforms, some.max_num_transforms))
    if weights is not None:
        check(np.allclose(some.weights, np.array(weights) / sum(weights)), "SomeOf does not normalize its weights", "compose: normalized weights")
    some.set_random_state(p.int(0, 99))
    with harness.rejects(ValueError) as r:
        out = some(start)
    if not r.ok:
        # NumPy refuses to draw more distinct transforms than have a weight above zero.
        usable = count if weights is None else sum(1 for w in weights if w > 0)
        check(not replace and want_range[1] > usable, "SomeOf fails for settings that allow a valid draw", "compose: valid settings run", "a result", str(r.error)[:200])
        return
    total = round(float(out.max()))
    digits = [(total // 10 ** i) % 10 for i in range(count)]
    applied = sum(digits)
    check(want_range[0] <= applied <= want_range[1], "SomeOf applies another number of transforms than requested", "compose: number of applied transforms", list(want_range),
          applied)
    if not replace:
        check(max(digits, default=0) <= 1, "SomeOf applies a transform twice without replacement", "compose: no repeats without replacement", None, digits)
    if weights is not None:
        check(all(d == 0 for d, w in zip(digits, weights) if w == 0), "SomeOf applies a transform whose weight is zero", "compose: zero weight is never applied", weights, digits)
    with harness.rejects(strict=True) as r:
        back = some.inverse(out)
    if r.ok:
        check(close(back, start, 1e-3), "SomeOf.inverse does not restore the input", "compose: inverse restores the input", None, worst(back, start),
              "Predictions are mapped back to the original image with the inverse.")


def mode_transchex(p):
    """Transchex (chest X-ray image plus report text) with a small BERT and weights from a local file."""
    import os

    os.environ["HF_HUB_OFFLINE"] = "1"  # the weights come from a local folder: no request leaves the machine
    try:
        import transformers  # noqa: F401
    except ImportError:
        return
    from monai.networks.nets import Transchex

    patch = p.pick([2, 4])
    grid = (p.int(1, 3), p.int(1, 3))
    channels, classes = p.int(1, 3), p.int(1, 4)
    hidden = p.pick([8, 16])
    vocab, positions = p.pick([12, 30]), 16
    layers = (p.int(0, 2), p.int(0, 2), p.int(0, 2))
    kw = dict(in_channels=channels, img_size=(grid[0] * patch, grid[1] * patch), patch_size=(patch, patch), num_classes=classes, num_language_layers=layers[0],
              num_vision_layers=layers[1], num_mixed_layers=layers[2], hidden_size=hidden, intermediate_size=2 * hidden, num_attention_heads=2, vocab_size=vocab,
              max_position_embeddings=positions, num_hidden_layers=1)
    seed = p.int(0, 99)
    names = p.pick(["bert prefix and old names", "bert prefix", "plain"])
    harness.note("transchex", dict(seed=seed, weight_names=names, **kw))
    folder = tempfile.mkdtemp(dir=TMP)
    torch.save({"placeholder": torch.zeros(1)}, os.path.join(folder, "pytorch_model.bin"))
    harness.code(f"net = Transchex(path_or_repo_id='weights', **{kw!r}).eval()  # 'weights' holds pytorch_model.bin with embedding weights named in the layout: {names}",
                 imports=["from monai.networks.nets import Transchex"])
    refusal = p.pick([None, None, None, "drop_out", "img_size"])
    if refusal:
        bad = dict(kw, drop_out=p.pick([1.5, -0.1])) if refusal == "drop_out" else dict(kw, img_size=(grid[0] * patch + 1, grid[1] * patch))
        with harness.rejects(ValueError, strict=True) as r:
            Transchex(path_or_repo_id=folder, **bad)
        check(not r.ok, f"Transchex accepts a wrong {refusal}", "transchex: wrong settings are refused", "ValueError", refusal)
        return
    torch.manual_seed(seed)
    with harness.rejects(strict=True) as r:
        template = Transchex(path_or_repo_id=folder, **kw)
    if not r.ok:
        return
    generator = torch.Generator().manual_seed(seed)
    stored = {}
    for key, value in template.multimodal.state_dict().items():
        if not key.startswith("embeddings.") or not value.dtype.is_floating_point:
            continue
        name = key if names == "plain" else "bert." + key
        if names == "bert prefix and old names":  # checkpoints of the first BERT release call the LayerNorm weights gamma and beta
            name = name.replace("LayerNorm.weight", "LayerNorm.gamma").replace("LayerNorm.bias", "LayerNorm.beta")
        stored[name] = (key, torch.rand(value.shape, generator=generator))
    torch.save({name: value for name, (_, value) in stored.items()}, os.path.join(folder, "pytorch_model.bin"))
    with harness.rejects(strict=True) as r:
        net = Transchex(path_or_repo_id=folder, **kw).eval()
    if not r.ok:
        return
    why = "Transchex starts from published BERT weights. A weight that does not land in its layer leaves that layer random, and the model trains worse without an error."
    loaded = net.multimodal.state_dict()
    wrong = [name for name, (key, value) in stored.items() if not torch.equal(loaded[key], value)]
    check(not wrong, "Transchex does not load a weight of the checkpoint file into the layer of that name", f"transchex: weights land in their layers ({names})", [], wrong, why)
    batch, words = p.int(1, 3), p.int(1, positions)
    ids = torch.randint(0, vocab, (batch, words), generator=generator)
    types = torch.randint(0, 2, (batch, words), generator=generator)
    image = torch.rand(batch, channels, *kw["img_size"], generator=generator)
    with harness.rejects(strict=True) as r, torch.no_grad():
        out = net(ids, types, image)
        again = net(ids, types, image)
        alone = net(ids[:1], types[:1], image[:1])
    if not r.ok:
        return
    check(tuple(out.shape) == (batch, classes) and bool(torch.isfinite(out).all()), "Transchex returns another shape than one score per class, or a value that is not finite",
          "transchex: output shape", (batch, classes), tuple(out.shape))
    check(torch.equal(out, again), "Transchex in evaluation mode gives two results for one input", "transchex: repeats in evaluation mode", out.tolist(), again.tolist())
    check(torch.allclose(alone, out[:1], atol=1e-4), "The Transchex result for one case changes with the other cases of the batch", "transchex: independent of the batch",
          out[:1].tolist(), alone.tolist())
    shutil.rmtree(folder, ignore_errors=True)


MODES.append("transchex")
RUN = {"mil": mode_mil, "localnet": mode_localnet, "navit": mode_navit, "tta": mode_tta, "oldkl": mode_oldkl, "png": mode_png, "compose": mode_compose, "transchex": mode_transchex}


def _published_senet(state):
    """The key layout of the published SE network checkpoints (the names that MONAI's loader translates from)."""
    out = {}
    for key, value in state.items():
        m = re.match(r"^(layer[1-4]\.\d+\.)(.*)$", key)
        if m:
            head, rest = m.groups()
            for pattern, name, widen in ((r"^conv(\d)\.conv\.(\w+)$", "conv{0}.{1}", False), (r"^conv(\d)\.adn\.N\.(\w+)$", "bn{0}.{1}", False),
                                         (r"^se_layer\.fc\.0\.()(\w+)$", "se_module.fc1.{1}", True), (r"^se_layer\.fc\.2\.()(\w+)$", "se_module.fc2.{1}", True),
                                         (r"^project\.conv\.()(\w+)$", "downsample.0.{1}", False), (r"^project\.adn\.N\.()(\w+)$", "downsample.1.{1}", False)):
                r = re.match(pattern, rest)
                if r:
                    rest = name.format(*r.groups())
                    if widen and value.ndim == 2:
                        value = value[..., None, None]  # the published squeeze layers are 1x1 convolutions
                    break
            key = head + rest
        out[key] = value
    return out


def mode_pretrained(p):
    """Networks that load published weights: with a stand-in for the download, every weight of the file must reach the network."""
    family = p.pick(["senet", "senet", "efficientnet", "resnet", "resnet_file", "resnet_refusals", "ahnet", "densenet"])
    harness.feature("pretrained", family)
    why = ("A network that silently keeps random values for some layers still runs, and gives worse results than the published weights "
           "without any sign of the cause.")

    def shifted(state):
        return {k: (v + 1.0 if v.dtype.is_floating_point else v + 3) for k, v in state.items()}

    def compare(name, model, want):
        got = model.state_dict()
        missed = sorted(k for k in want if k not in got or got[k].shape != want[k].shape or not torch.equal(got[k], want[k]))
        blocks = sorted({re.sub(r"^(layer\d\.\d+|_blocks\.\d+\.\d+).*$", r"\1", k) for k in missed})
        check(not missed, f"{name} with pretrained weights keeps the start values of some layers: the loader does not hand them the values of the weight file",
              "pretrained: every weight loaded", "all weights from the file", {"tensors not loaded": len(missed), "of": len(want), "where": blocks[:30]}, why=why)

    if family == "senet":
        arch, cls = p.pick([("se_resnet50", "SEResNet50"), ("se_resnet50", "SEResNet50"), ("se_resnet50", "SEResNet50"), ("se_resnet101", "SEResNet101")])
        harness.note("network", arch)
        harness.code(f"from monai.networks.nets import {cls}", f"model = {cls}(spatial_dims=2, in_channels=3, pretrained=True)  # downloads {arch}; a stand-in serves a file of the same key layout",
                     "# compare model.state_dict() with the downloaded file: are all layers loaded?")
        maker = getattr(senet_module, cls)
        want = shifted(maker(spatial_dims=2, in_channels=3, pretrained=False).state_dict())
        published = _published_senet(want)
        old = senet_module.load_state_dict_from_url
        senet_module.load_state_dict_from_url = lambda url, **kw: {k: v.clone() for k, v in published.items()}
        try:
            with harness.rejects(strict=True) as r:
                model = maker(spatial_dims=2, in_channels=3, pretrained=True, progress=False)
        finally:
            senet_module.load_state_dict_from_url = old
        if r.ok:
            compare(cls, model, want)
    elif family == "densenet":
        import monai.networks.nets.densenet as densenet_module

        cls = p.pick(["DenseNet121", "DenseNet121", "DenseNet169", "DenseNet201"])
        dims = p.pick([2, 2, 2, 3])
        classes = p.pick([2, 5, 1000])
        harness.note("network", dict(kind=cls, spatial_dims=dims, out_channels=classes))
        harness.code(f"from monai.networks.nets import {cls}", f"model = {cls}(spatial_dims={dims}, in_channels=3, out_channels={classes}, pretrained=True)  # downloads the torchvision weights; a stand-in serves a file of the same key layout",
                     "# compare model.state_dict() with the downloaded file: are all layers loaded?")
        maker = getattr(densenet_module, cls)
        torch.manual_seed(p.int(0, 30))
        want = shifted(maker(spatial_dims=2, in_channels=3, out_channels=1000, pretrained=False).state_dict())
        want = {k: v for k, v in want.items() if not k.endswith("num_batches_tracked")}  # the weight files are older than this counter
        published = {}
        for key, value in want.items():  # torchvision: `denselayer1.norm.1.weight`, `classifier.weight`
            name = re.sub(r"\.layers\.(norm|relu|conv)([12])\.", r".\1.\2.", key).replace("class_layers.out.", "classifier.")
            published[name] = value.clone()
        old = densenet_module.load_state_dict_from_url
        densenet_module.load_state_dict_from_url = lambda url, **kw: {k: v.clone() for k, v in published.items()}
        try:
            with harness.rejects(NotImplementedError, strict=True) as r:
                model = maker(spatial_dims=dims, in_channels=3, out_channels=classes, pretrained=True, progress=False)
        finally:
            densenet_module.load_state_dict_from_url = old
        check(r.ok == (dims == 2), "A DenseNet with pretrained weights does not refuse exactly three dimensions", "pretrained: densenet dimensions", dims == 2, r.ok, why=why)
        if r.ok:
            compare(cls, model, {k: v for k, v in want.items() if not k.startswith("class_layers.out.")})
            if classes == 1000:  # a known finding, so it has its own check after the others
                got = model.state_dict()
                head = [k for k in want if k.startswith("class_layers.out.") and not torch.equal(got[k], want[k])]
                check(not head, f"{cls} with pretrained weights and the 1000 classes of the weight file keeps start values in its classifier", "pretrained: densenet classifier", [], head,
                      why=why + " The weight file names the classifier `classifier`, the network names it `class_layers.out`, and the loader does not rename it.")
    elif family == "ahnet":
        import monai.networks.nets.ahnet as ahnet_module

        channels, tail = p.int(1, 2), p.int(0, 3) == 0
        harness.note("network", {"in_channels": channels, "layers": (3, 4, 6, 3)})
        harness.code("from monai.networks.nets import AHNet", f"model = AHNet(spatial_dims=3, in_channels={channels}, out_channels=2, pretrained=True)",
                     "# pretrained=True copies a 2-D ResNet-50 FCN; a stand-in gives one with known values, so nothing is downloaded")
        torch.manual_seed(p.int(0, 30))
        source = ahnet_module.FCN(pretrained=False)
        with torch.no_grad():
            for value in source.parameters():
                value.add_(torch.randn_like(value) * 0.1)
            for name, value in source.named_buffers():
                if "running" in name:
                    value.add_(0.5)
        real = ahnet_module.FCN
        ahnet_module.FCN = lambda pretrained=True, progress=True: source
        try:
            model = ahnet_module.AHNet(spatial_dims=3, in_channels=channels, out_channels=2, pretrained=True, progress=False)
        finally:
            ahnet_module.FCN = real
        flat, deep = source.state_dict(), model.state_dict()
        first = all(torch.equal(deep["conv1.weight"][:, c].permute(0, 3, 1, 2), flat["conv1.weight"]) for c in range(channels))
        check(first, "AHNet with pretrained weights does not turn the first 2-D kernel into its 3-D kernel for every input channel", "pretrained: ahnet first kernel", "the 2-D kernel",
              "other values", why=why)
        missed = []
        for key, value in flat.items():
            if not key.startswith(("layer", "bn0")) or "running" in key or "num_batches" in key:
                continue
            twin = re.sub(r"downsample\.1\.", "downsample.2.", key)  # the 3-D shortcut holds a pooling layer before its norm
            got = deep.get(twin)
            if got is None or not torch.equal(got, value.unsqueeze(-1).expand_as(got) if value.ndim == 4 else value):
                missed.append(key)
        check(not missed, "AHNet with pretrained weights keeps the start values of some layers", "pretrained: ahnet layers", "every kernel and norm weight of the 2-D network",
              {"not copied": len(missed), "first": missed[:6]}, why=why)
        if tail:  # a known finding that fires for every network, so only some inputs ask for it
            stale = sorted(k for k in flat if "running" in k and k.startswith(("layer", "bn0")) and not torch.equal(deep[re.sub(r"downsample\.1\.", "downsample.2.", k)], flat[k]))
            harness.check(not stale, "AHNet with pretrained weights does not take over the running mean and variance of the batch norm layers", check="pretrained: ahnet norm statistics",
                          expected="the statistics of the 2-D network", got={"not copied": len(stale), "first": stale[:4]},
                          why=why + " `copy_bn_param` copies parameters only, so every norm layer keeps mean 0 and variance 1 until the network is trained again.")
    elif family == "efficientnet":
        adv = p.bool()
        name = p.pick(["efficientnet-b0", "efficientnet-b0", "efficientnet-b1"])
        harness.note("network", {"name": name, "adv_prop": adv})
        harness.code("from monai.networks.nets import EfficientNetBN", f"model = EfficientNetBN({name!r}, pretrained=True, adv_prop={adv}, spatial_dims=2, in_channels=3)")
        want = shifted(efficientnet_module.EfficientNetBN(name, pretrained=False, spatial_dims=2, in_channels=3).state_dict())
        pattern = re.compile(r"(.+)\.\d+(\.\d+\..+)")
        published = {re.sub(pattern, r"\1\2", k): v for k, v in want.items()}  # the published files number the blocks with one index
        asked = []
        old = efficientnet_module.model_zoo.load_url

        def serve(url, **kw):
            asked.append(url)
            return {k: v.clone() for k, v in published.items()}

        efficientnet_module.model_zoo.load_url = serve
        try:
            with harness.rejects(strict=True) as r:
                model = efficientnet_module.EfficientNetBN(name, pretrained=True, adv_prop=adv, spatial_dims=2, in_channels=3, progress=False)
        finally:
            efficientnet_module.model_zoo.load_url = old
        if r.ok:
            check(len(asked) == 1 and name.split("efficientnet-")[-1] in asked[0] and (("-ap" in asked[0] or "adv" in asked[0].lower()) == adv or not adv),
                  "EfficientNetBN asks for the weight file of another network", "pretrained: file asked for", name, asked, why=why)
            compare("EfficientNetBN", model, want)
    else:
        depth = p.pick([10, 18])
        maker = getattr(resnet_module, f"resnet{depth}")
        bias, shortcut = resnet_module.get_medicalnet_pretrained_resnet_args(depth)
        kw = dict(spatial_dims=3, n_input_channels=1, feed_forward=False, shortcut_type=shortcut, bias_downsample=bias)
        harness.note("network", {"depth": depth, **kw})
        if family == "resnet_refusals":
            bad = p.pick([{"spatial_dims": 2}, {"n_input_channels": 3}, {"feed_forward": True}, {"shortcut_type": "A" if shortcut == "B" else "B"}, {"bias_downsample": not bias}])
            harness.code(f"from monai.networks.nets import resnet{depth}", f"resnet{depth}(pretrained=True, **{ {**kw, **bad}!r})")
            with harness.rejects(NotImplementedError) as refusal:
                maker(pretrained=True, **{**kw, **bad})
            check(not refusal.ok, "A ResNet accepts pretrained=True for a layout that the MedicalNet weights do not fit", "pretrained: wrong layout refused", "NotImplementedError", bad, why=why)
            with harness.rejects(FileNotFoundError) as missing:
                maker(pretrained=os.path.join(TMP, "no-such-file.pth"), **kw)
            check(not missing.ok, "A ResNet accepts a weight file that does not exist", "pretrained: missing file refused", why=why)
            return
        want = shifted(maker(pretrained=False, **kw).state_dict())
        prefix = "module." if p.bool() else ""
        path = os.path.join(TMP, f"resnet_{depth}.pth")
        asked = []
        harness.code(f"from monai.networks.nets import resnet{depth}", f"model = resnet{depth}(pretrained=True, **{kw!r})  # a stand-in serves a file with the same keys")
        with harness.rejects(strict=True) as r:
            if family == "resnet":
                torch.save({"state_dict": {prefix + k: v for k, v in want.items()}}, path)
                old = resnet_module.hf_hub_download

                def serve(repo_id, filename, **more):
                    asked.append((repo_id, filename))
                    return path

                resnet_module.hf_hub_download = serve
                try:
                    model = maker(pretrained=True, progress=False, **kw)
                finally:
                    resnet_module.hf_hub_download = old
            else:
                torch.save({prefix + k: v for k, v in want.items()}, path)
                model = maker(pretrained=path, **kw)
        if not r.ok:
            return
        if family == "resnet":
            check(len(asked) == 1 and asked[0][0].endswith(f"Resnet{depth}") and asked[0][1].startswith(f"resnet_{depth}"), "A ResNet asks for the MedicalNet file of another depth",
                  "pretrained: file asked for", f"resnet_{depth}", asked, why=why)
        compare(f"resnet{depth}", model, want)


MODES.append("pretrained")
RUN["pretrained"] = mode_pretrained


def mode_embeddings(p):
    """Position embeddings: the sine-cosine and Fourier tables, the patch embedding block that adds them, and decomposed relative positions in attention."""
    from monai.networks.blocks.attention_utils import add_decomposed_rel_pos, get_rel_pos
    from monai.networks.blocks.patchembedding import PatchEmbeddingBlock
    from monai.networks.blocks.pos_embed_utils import build_fourier_position_embedding, build_sincos_position_embedding
    from monai.networks.blocks.selfattention import SABlock

    why = "A transformer knows where a patch lies only through these tables. A wrong table gives every patch the position of another patch, and no error shows it."
    part = p.pick(["sincos", "fourier", "block", "relative"])
    harness.feature("embedding part", part)
    dims = p.pick([2, 3])
    grid = [p.int(1, 4) for _ in range(dims)]
    if part == "sincos":
        embed = p.pick([4, 8, 12, 24, 6, 10])
        temperature = p.pick([10000.0, 100.0, 2.0])
        harness.note("settings", dict(grid_size=grid, embed_dim=embed, spatial_dims=dims, temperature=temperature))
        harness.code(f"build_sincos_position_embedding({grid}, {embed}, {dims}, {temperature})", imports=["from monai.networks.blocks.pos_embed_utils import build_sincos_position_embedding"])
        with harness.rejects(AssertionError, strict=True) as r:
            table = build_sincos_position_embedding(grid, embed, dims, temperature)
        check(r.ok == (embed % (2 * dims) == 0), "build_sincos_position_embedding does not refuse exactly an embedding size that is no multiple of twice the dimensions",
              "embeddings: sincos refusal", embed % (2 * dims) == 0, r.ok, why)
        if not r.ok:
            return
        per = embed // (2 * dims)
        omega = 1.0 / temperature ** (torch.arange(per, dtype=torch.float64) / per)
        rows = []
        for index in np.ndindex(*grid):
            coords = [index[1], index[0]] + list(index[2:])  # the table lists the second axis first
            rows.append(torch.cat([f(c * omega) for c in coords for f in (torch.sin, torch.cos)]))
        want = torch.stack(rows)[None]
        check(close(table, want) and not table.requires_grad, "build_sincos_position_embedding differs from sines and cosines of the grid coordinates, or can be trained",
              "embeddings: sincos table", want[0, -1].tolist(), table[0, -1].tolist() if table.shape == want.shape else list(table.shape), why)
        return
    if part == "fourier":
        embed = p.pick([4, 8, 6, 2, 5])
        scales = p.pick([1.0, 0.5, [1.0, 2.0, 0.25][:dims], [1.0], 3.0])
        seed = p.int(0, 50)
        harness.note("settings", dict(grid_size=grid, embed_dim=embed, spatial_dims=dims, scales=scales, torch_seed=seed))
        harness.code(f"torch.manual_seed({seed})", f"build_fourier_position_embedding({grid}, {embed}, {dims}, {scales})",
                     imports=["from monai.networks.blocks.pos_embed_utils import build_fourier_position_embedding"])
        refused = embed % 2 == 1 or (isinstance(scales, list) and len(scales) != dims)
        torch.manual_seed(seed)
        with harness.rejects(ValueError, strict=True) as r:
            table = build_fourier_position_embedding(grid, embed, dims, scales)
        check(r.ok != refused, "build_fourier_position_embedding does not refuse exactly an odd embedding size or a scale list of another length", "embeddings: fourier refusal",
              not refused, r.ok, why)
        if not r.ok:
            return
        torch.manual_seed(seed)
        directions = torch.randn(embed // 2, dims) * torch.tensor(scales if isinstance(scales, list) else [scales] * dims)
        positions = torch.tensor([[i / (g - 1) if g > 1 else 0.0 for i, g in zip(index, grid)] for index in np.ndindex(*grid)], dtype=torch.float32)
        angle = (2 * torch.pi * positions) @ directions.T
        want = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)[None]
        check(close(table, want, tol=1e-3) and not table.requires_grad, "build_fourier_position_embedding differs from sines and cosines of scaled random directions, or can be trained",
              "embeddings: fourier table", want[0, -1].tolist(), table[0, -1].tolist() if table.shape == want.shape else list(table.shape), why)
        return
    if part == "block":
        patch = p.pick([1, 2])
        img = [g * patch for g in grid]
        kind = p.pick(["sincos", "fourier", "learnable"])
        heads = 2
        hidden = 2 * dims * heads * p.pick([1, 2])
        channels = p.int(1, 2)
        proj = p.pick(["conv", "perceptron"])
        kwargs = {"temperature": p.pick([10000.0, 50.0])} if kind == "sincos" and p.bool() else {"scales": p.pick([0.5, [1.0] * dims])} if kind == "fourier" and p.bool() else {}
        harness.note("settings", dict(img_size=img, patch_size=patch, hidden_size=hidden, pos_embed_type=kind, proj_type=proj, pos_embed_kwargs=kwargs))
        harness.code(f"PatchEmbeddingBlock({channels}, {img}, {patch}, {hidden}, {heads}, proj_type={proj!r}, pos_embed_type={kind!r}, spatial_dims={dims}, pos_embed_kwargs={kwargs})",
                     imports=["from monai.networks.blocks.patchembedding import PatchEmbeddingBlock"])
        torch.manual_seed(p.int(0, 50))
        block = PatchEmbeddingBlock(channels, img, patch, hidden, heads, proj_type=proj, pos_embed_type=kind, spatial_dims=dims, pos_embed_kwargs=kwargs).eval()
        bare = PatchEmbeddingBlock(channels, img, patch, hidden, heads, proj_type=proj, pos_embed_type="none", spatial_dims=dims).eval()
        bare.load_state_dict({k: v for k, v in block.state_dict().items() if k != "position_embeddings"}, strict=False)
        if kind == "learnable":
            with torch.no_grad():
                block.position_embeddings.copy_(values(p, block.position_embeddings.shape))
        x = values(p, [2, channels, *img], 3)
        with torch.no_grad():
            got, plain = block(x), bare(x)
        n = int(np.prod(grid))
        check(tuple(block.position_embeddings.shape) == (1, n, hidden) and block.position_embeddings.requires_grad == (kind == "learnable"),
              "PatchEmbeddingBlock builds a position table of another shape, or trains a fixed table", "embeddings: block table", (1, n, hidden), tuple(block.position_embeddings.shape), why)
        check(close(got, plain + block.position_embeddings, tol=1e-4), "PatchEmbeddingBlock does not add its position table to the patch embeddings", "embeddings: block sum",
              "patches + table", f"largest difference {worst(got, plain + block.position_embeddings):.3g}", why)
        if kind == "sincos" and not kwargs:
            want = build_sincos_position_embedding(grid, hidden, dims)
            check(close(block.position_embeddings, want), "PatchEmbeddingBlock builds another sine-cosine table than build_sincos_position_embedding for its grid", "embeddings: block sincos",
                  "the table of the grid", f"largest difference {worst(block.position_embeddings, want):.3g}", why)
        return
    channels, batch = p.pick([2, 4]), p.int(1, 2)
    n = int(np.prod(grid))
    q = values(p, [batch, n, channels])
    attention = values(p, [batch, n, n], 5)
    stored = [p.pick([2 * g - 1, 2 * g - 1, 2 * g + 1, 3]) for g in grid]  # another length is resized by interpolation
    tables = torch.nn.ParameterList([torch.nn.Parameter(values(p, [s, channels], 7 + i)) for i, s in enumerate(stored)])
    harness.note("settings", dict(input_size=grid, channels=channels, batch=batch, stored_lengths=stored))
    harness.code(f"add_decomposed_rel_pos(attention, q, tables, {tuple(grid)}, {tuple(grid)})  # attention: {list(attention.shape)}, q: {list(q.shape)}",
                 imports=["from monai.networks.blocks.attention_utils import add_decomposed_rel_pos"])
    per_axis = []
    for g, table in zip(grid, tables):
        resized = get_rel_pos(g, g, table)
        check(tuple(resized.shape) == (g, g, channels), "get_rel_pos does not return one vector for each pair of positions", "embeddings: relative table shape", (g, g, channels),
              tuple(resized.shape), why)
        if table.shape[0] == 2 * g - 1:
            want = torch.stack([torch.stack([table[i - j + g - 1] for j in range(g)]) for i in range(g)])
            check(close(resized, want), "get_rel_pos does not look the stored vectors up by the distance between two positions", "embeddings: relative lookup", "table[i - j + size - 1]",
                  f"largest difference {worst(resized, want):.3g}", why)
        per_axis.append(resized)
    # Definition: the score of query position a and key position b grows by q[a] . table_axis[a_axis, b_axis], summed over the axes.
    positions = list(np.ndindex(*grid))
    want = attention.clone()
    for a, pa in enumerate(positions):
        for b, pb in enumerate(positions):
            for axis in range(dims):
                want[:, a, b] += q[:, a] @ per_axis[axis][pa[axis], pb[axis]]
    with torch.no_grad():
        want = want.detach()
        if dims == 2:
            got = add_decomposed_rel_pos(attention, q, tables, tuple(grid), tuple(grid))
            check(close(got, want, tol=1e-3), "add_decomposed_rel_pos in 2-D differs from the definition of decomposed relative positions", "embeddings: relative 2-D", "the definition",
                  f"largest difference {worst(got, want):.3g}", why)
            heads = 2
            block = SABlock(hidden_size=channels * heads, num_heads=heads, rel_pos_embedding="decomposed", input_size=tuple(grid)).eval()
            plain = SABlock(hidden_size=channels * heads, num_heads=heads).eval()
            plain.load_state_dict(block.state_dict(), strict=False)
            x = values(p, [batch, n, channels * heads], 11)
            check(close(block(x), plain(x), tol=1e-4), "SABlock with relative positions that are all zero differs from the block without them", "embeddings: zero relative positions",
                  "equal outputs", f"largest difference {worst(block(x), plain(x)):.3g}", why)
            return
        try:
            got = add_decomposed_rel_pos(attention, q, tables, tuple(grid), tuple(grid))
            result = f"largest difference {worst(got, want):.3g}"
            ok = close(got, want, tol=1e-3)
        except RuntimeError as exc:
            ok, result = False, f"RuntimeError: {str(exc)[:160]}"
    harness.check(ok, "add_decomposed_rel_pos in 3-D fails or differs from the definition of decomposed relative positions", check="embeddings: relative 3-D", expected="the definition",
                  got=result,
                  why=why + " The 3-D branch looks the depth table up with the width index, and it adds the width and depth terms on other axes than the key width and key depth.")


MODES.append("embeddings")
RUN["embeddings"] = mode_embeddings


def mode_pyramid(p):
    """The feature pyramid of the detection networks: every level against the definition, the extra levels, and the wrapper around a ResNet."""
    import torch.nn.functional as F

    from monai.networks.blocks.backbone_fpn_utils import BackboneWithFPN, _resnet_fpn_extractor
    from monai.networks.blocks.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool, LastLevelP6P7

    why = ("A feature pyramid gives every level its own features plus the features of the coarser level above it, enlarged to the same size. "
           "A detector reads boxes of every size from these levels, so a level with wrong values hides objects of that size.")
    dims = p.pick([2, 3, 1])
    part = p.pick(["levels", "resnet"])
    harness.feature("pyramid", part, dims)
    conv = [F.conv1d, F.conv2d, F.conv3d][dims - 1]
    if part == "levels":
        count = p.int(1, 4)
        channels = [p.int(1, 5) for _ in range(count)]
        out_channels = p.int(1, 5)
        extra = p.pick(["none", "pool", "p6p7"])
        if p.int(0, 15) == 0:
            channels[p.int(0, count - 1)] = 0
        side = p.int(1, 3)
        sizes = [[max(1, (side + p.int(0, 2)) * 2 ** (count - 1 - level)) for _ in range(dims)] for level in range(count)]
        p6_in = out_channels if extra == "p6p7" and p.bool() else channels[-1]
        block = {"none": "None", "pool": f"LastLevelMaxPool({dims})", "p6p7": f"LastLevelP6P7({dims}, {p6_in}, {out_channels})"}[extra]
        harness.note("pyramid", dict(spatial_dims=dims, in_channels_list=channels, out_channels=out_channels, extra_blocks=block, sizes=sizes))
        harness.code(
            f"fpn = FeaturePyramidNetwork({dims}, {channels}, {out_channels}, extra_blocks={block})",
            f"x = {{f'feat{{i}}': torch.rand(1, c, *size) for i, (c, size) in enumerate(zip({channels}, {sizes}))}}",
            "print({k: v.shape for k, v in fpn(x).items()})",
            imports=["import torch", "from monai.networks.blocks.feature_pyramid_network import *"],
        )
        with harness.rejects(ValueError, strict=True) as r:
            torch.manual_seed(p.int(0, 99))
            blocks = None if extra == "none" else LastLevelMaxPool(dims) if extra == "pool" else LastLevelP6P7(dims, p6_in, out_channels)
            fpn = FeaturePyramidNetwork(dims, channels, out_channels, extra_blocks=blocks)
        check(r.ok == (0 not in channels), "FeaturePyramidNetwork does not refuse exactly a level with zero channels", "pyramid: zero channels", 0 not in channels, r.ok, why)
        if not r.ok:
            return
        fpn.eval()
        feats = {f"feat{i}": values(p, (2, c, *size), i) for i, (c, size) in enumerate(zip(channels, sizes))}
        with torch.no_grad():
            got = fpn(dict(feats))
            x = list(feats.values())
            inner = [conv(x[i], fpn.inner_blocks[i].weight, fpn.inner_blocks[i].bias) for i in range(count)]
            merged = [None] * count
            merged[-1] = inner[-1]
            for i in range(count - 2, -1, -1):
                merged[i] = inner[i] + F.interpolate(merged[i + 1], size=inner[i].shape[2:], mode="nearest")
            want = {f"feat{i}": conv(merged[i], fpn.layer_blocks[i].weight, fpn.layer_blocks[i].bias, padding=1) for i in range(count)}
            last = want[f"feat{count - 1}"]
            if extra == "pool":
                want["pool"] = last[(slice(None), slice(None)) + (slice(None, None, 2),) * dims]
            elif extra == "p6p7":
                start = last if p6_in == out_channels else x[-1]
                want["p6"] = conv(start, blocks.p6.weight, blocks.p6.bias, stride=2, padding=1)
                want["p7"] = conv(F.relu(want["p6"]), blocks.p7.weight, blocks.p7.bias, stride=2, padding=1)
        check(list(got) == list(want), "FeaturePyramidNetwork returns other level names than its inputs plus the extra levels", "pyramid: names", list(want), list(got), why)
        for name in want:
            check(close(got[name], want[name], 1e-4), f"FeaturePyramidNetwork level differs from the definition ({'an extra level' if name in ('pool', 'p6', 'p7') else 'an input level'})",
                  "pyramid: extra level" if name in ("pool", "p6", "p7") else "pyramid: level", f"worst difference 0 at {name}", worst(got[name], want[name]), why)
        if count > 1:  # a change of the coarsest input reaches every level; a change of the finest input reaches only its own level
            changed = dict(feats)
            changed["feat0"] = feats["feat0"] + 1.0
            with torch.no_grad():
                again = fpn(changed)
            same = [name for name in list(want)[1:] if close(again[name], got[name], 1e-6)]
            check(same == list(want)[1:], "A change of the finest input changes a coarser level of the pyramid", "pyramid: top down only", list(want)[1:], same, why)
        return
    base = p.pick([8, 16])
    planes = [base * 2 ** i for i in range(4)]
    trainable = p.pick([5, 0, 1, 2, 3, 4, 6, -1])
    returned = p.pick([None, [1, 2, 3, 4], [2, 3, 4], [1, 2], [3], [4], [0, 1], [3, 5]])
    direct = p.bool()
    harness.note("backbone", dict(spatial_dims=dims, block_inplanes=planes, trainable_layers=trainable, returned_layers=returned, built="BackboneWithFPN" if direct else "_resnet_fpn_extractor"))
    harness.code(
        f"backbone = ResNet('basic', [1, 1, 1, 1], {planes}, spatial_dims={dims}, n_input_channels=1)",
        f"model = _resnet_fpn_extractor(backbone, {dims}, trainable_layers={trainable}, returned_layers={returned})",
        f"print({{k: v.shape for k, v in model(torch.rand(1, 1, {', '.join(['32'] * dims)})).items()}})",
        imports=["import torch", "from monai.networks.nets.resnet import ResNet", "from monai.networks.blocks.backbone_fpn_utils import _resnet_fpn_extractor"],
    )
    torch.manual_seed(p.int(0, 99))
    backbone = resnet_module.ResNet("basic", [1, 1, 1, 1], planes, spatial_dims=dims, n_input_channels=1)
    layers = returned or [1, 2, 3, 4]
    valid = 0 <= trainable <= 5 and min(layers) >= 1 and max(layers) <= 4
    if direct and valid:
        given = dims if p.bool() else None
        with harness.rejects(ValueError, strict=True) as r:  # without the argument, the wrapper reads 2-D or 3-D from the first convolution
            model = BackboneWithFPN(backbone, {f"layer{k}": str(v) for v, k in enumerate(layers)}, [planes[k - 1] for k in layers], 256, spatial_dims=given)
        check(r.ok == (given is not None or dims > 1), "BackboneWithFPN does not find the number of dimensions of a 2-D or 3-D ResNet by itself", "pyramid: dimensions found",
              given is not None or dims > 1, r.ok, why)
        if not r.ok:
            return
    else:
        with harness.rejects(ValueError, strict=True) as r:
            model = _resnet_fpn_extractor(backbone, dims, trainable_layers=trainable, returned_layers=returned)
        check(r.ok == valid, "_resnet_fpn_extractor does not refuse exactly a count of trainable layers outside 0 to 5 or a layer outside 1 to 4", "pyramid: refusal", valid, r.ok, why)
        if not r.ok:
            return
        free = ["layer4", "layer3", "layer2", "layer1", "conv1"][:trainable] + (["bn1"] if trainable == 5 else [])
        wrong = [name for name, parameter in backbone.named_parameters() if parameter.requires_grad != any(name.startswith(layer) for layer in free)]
        check(not wrong, "_resnet_fpn_extractor leaves other backbone layers trainable than the count asks for", "pyramid: trainable layers", [], wrong[:6], why)
    model.eval()
    side = p.pick([32, 16, 48])
    with torch.no_grad():
        out = model(values(p, (1, 1) + (side,) * dims))
    names = [str(i) for i in range(len(layers))] + ["pool"]
    check(list(out) == names, "The pyramid over a ResNet returns other level names than one per returned layer plus the pooled level", "pyramid: backbone names", names, list(out), why)
    strides = [2 ** k for k in layers]
    sides = [-(-side // stride) for stride in strides]
    sides.append(-(-sides[-1] // 2))
    shapes = [tuple(v.shape) for v in out.values()]
    check(shapes == [(1, 256) + (s,) * dims for s in sides], "A level of the pyramid over a ResNet has another size than its stride gives", "pyramid: backbone sizes",
          [(1, 256) + (s,) * dims for s in sides], shapes, why)


MODES.append("pyramid")
RUN["pyramid"] = mode_pyramid


def _old_unet_names(state):
    """The state dict of a diffusion UNet or ControlNet as MONAI Generative stored it."""
    old = {}
    for key, value in state.items():
        name = key
        if ".transformer_blocks." in name:
            name = name.replace(".out_proj.", ".to_out.0.")
        else:
            for part in ("to_q", "to_k", "to_v"):
                name = name.replace(f".attn.{part}.", f".{part}.")
            name = name.replace(".attn.out_proj.", ".proj_attn.")
        old[name.replace("postconv", "conv")] = value.clone()
    return old


def _old_transformer_names(state, cross):
    """MONAI Generative named the norm before the cross attention ``norm2`` and the norm before the MLP ``norm3``."""
    old = {}
    for key, value in state.items():
        if "norm_cross_attn" in key:
            if cross:
                old[key.replace("norm_cross_attn", "norm2")] = value.clone()
        else:
            old[key.replace("norm2", "norm3")] = value.clone()
    return old


def mode_oldnets(p):
    """``load_old_state_dict`` of the other networks that came from MONAI Generative, and of the ViT networks."""
    from monai.networks.nets import ControlNet, DecoderOnlyTransformer, DiffusionModelUNet, MaskedAutoEncoderViT, ViT, ViTAutoEnc

    why = ("A checkpoint that an older version trained must give the same model after loading. "
           "A weight that is lost or lands in the wrong place changes every output, and nothing reports it.")
    kind = p.pick(["unet", "controlnet", "transformer", "vit", "vitautoenc", "mae"])
    harness.feature("oldnets", kind)
    same = p.int(0, 5) == 0  # a state dict that already has the current names
    verbose = p.bool()
    known = None
    if kind in ("unet", "controlnet"):
        dims = p.pick([2, 2, 3])
        conditioned = p.int(0, 2) != 0 if kind == "controlnet" else p.bool()
        settings = dict(spatial_dims=dims, in_channels=1, channels=(8, 8), attention_levels=(p.bool(), True), num_res_blocks=1, norm_num_groups=4, num_head_channels=4,
                        with_conditioning=conditioned, cross_attention_dim=6 if conditioned else None, resblock_updown=p.bool())
        if kind == "unet":
            settings.update(out_channels=1, include_fc=p.bool())
        cls, rename = (DiffusionModelUNet if kind == "unet" else ControlNet), _old_unet_names
        if kind == "controlnet" and not conditioned and not same:
            known = "ControlNet.load_old_state_dict raises KeyError for a ControlNet without conditioning"
    elif kind == "transformer":
        cross = p.int(0, 2) == 0
        settings = dict(num_tokens=7, max_seq_len=6, attn_layers_dim=8, attn_layers_depth=p.int(1, 2), attn_layers_heads=2, with_cross_attention=cross)
        cls, rename = DecoderOnlyTransformer, (lambda state: _old_transformer_names(state, cross))
        if cross and not same:
            known = "DecoderOnlyTransformer.load_old_state_dict loses the norm before the cross attention"
    else:
        dims = p.pick([2, 3])
        settings = dict(in_channels=1, img_size=(8,) * dims, patch_size=(4,) * dims, hidden_size=12, mlp_dim=8, num_layers=p.int(1, 2), num_heads=2, spatial_dims=dims)
        if kind == "mae":
            settings.update(decoder_hidden_size=12, decoder_mlp_dim=8, decoder_num_layers=1, decoder_num_heads=2)
        cls = {"vit": ViT, "vitautoenc": ViTAutoEnc, "mae": MaskedAutoEncoderViT}[kind]

        def rename(state):  # older versions always built the cross attention, so their files hold its weights
            old = {key: value.clone() for key, value in state.items()}
            for key in [k for k in state if ".attn.out_proj.weight" in k]:
                stem = key.replace(".attn.out_proj.weight", ".cross_attn.")
                for part in ("to_q.weight", "to_k.weight", "to_v.weight", "out_proj.weight", "out_proj.bias"):
                    old[stem + part] = torch.rand_like(state[key]) if part.endswith("weight") else torch.rand(state[key].shape[0])
            return old

    harness.note("network", dict(kind=cls.__name__, state_dict="current names" if same else "old names", verbose=verbose, **settings))
    harness.code(f"source, target = {cls.__name__}(**settings), {cls.__name__}(**settings)  # settings: see the network above",
                 "old = rename_to_the_old_layout(source.state_dict())  # the names that the older version used",
                 "target.load_old_state_dict(old)", "print([k for k, v in source.state_dict().items() if not torch.equal(v, target.state_dict()[k])])",
                 imports=["import torch", f"from monai.networks.nets import {cls.__name__}"])

    def build(seed):
        torch.manual_seed(seed)
        net = cls(**settings).eval()
        with torch.no_grad():
            for value in net.parameters():  # no weight keeps a start value that two networks share
                value.copy_(torch.rand_like(value) - 0.5)
        return net

    source, target = build(1), build(2)
    state = {k: v.clone() for k, v in source.state_dict().items()}
    old = dict(state) if same else rename(state)
    loads = True
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            target.load_old_state_dict(old, verbose=verbose)
    except KeyError as error:
        loads = False
        harness.note("error", f"KeyError: {error}")
    if known and "KeyError" in known:
        check(loads, known, "oldnets: controlnet without conditioning", "the old state dict loads", "KeyError", why + " The function renames the cross attention weights only.")
        return
    check(loads, "load_old_state_dict refuses a state dict in the old layout", "oldnets: loads", "the old state dict loads", "KeyError", why)
    loaded = target.state_dict()
    different = [key for key, value in state.items() if not torch.equal(loaded[key], value)]
    lost = [key for key in different if "norm_cross_attn" in key]
    others = [key for key in different if key not in lost]
    check(not others, "load_old_state_dict puts other values under a key than the old state dict holds", "oldnets: every weight lands under its new name", [], others[:6], why)
    if known:
        check(not lost, known, "oldnets: transformer cross attention norm", [], lost[:4],
              why + " The old name of that norm is `norm2`, which is also a current name, so the function copies it there and then overwrites it.")
    elif kind == "transformer" and not cross and not same:
        pass  # without cross attention the old file has no such norm, and the current network does not use it
    else:
        check(not lost, "load_old_state_dict puts other values under a key than the old state dict holds", "oldnets: every weight lands under its new name", [], lost[:6], why)


MODES.append("oldnets")
RUN["oldnets"] = mode_oldnets


def _downsample_part(p):
    """``DownSample`` in every mode, ``SubpixelDownsample`` and ``MaxAvgPool`` against the plain PyTorch operations."""
    import torch.nn.functional as F

    from monai.networks.blocks.downsample import DownSample, MaxAvgPool, SubpixelDownsample
    from monai.networks.utils import pixelshuffle

    why = ("A down-sampling block halves an image by a convolution, a pooling or a reordering of its voxels. "
           "Each mode must give the size and the values of the plain operation, or the network after it reads other features.")
    dims = p.pick([2, 3, 1])
    mode = p.pick(["conv", "convgroup", "maxpool", "avgpool", "pixelunshuffle", "maxavg", "subpixel"])
    harness.feature("downsample", mode, dims)
    conv = [F.conv1d, F.conv2d, F.conv3d][dims - 1]
    pool = {"maxpool": [F.max_pool1d, F.max_pool2d, F.max_pool3d], "avgpool": [F.avg_pool1d, F.avg_pool2d, F.avg_pool3d]}
    channels = p.int(1, 4)
    out_channels = p.pick([None, channels, 2 * channels, p.int(1, 5)])
    scale = p.pick([2, 2, 3, 1])
    kernel = p.pick([None, None, 3, 2, 5])
    side = [scale * p.int(1, 4) + (p.int(0, scale - 1) if mode not in ("pixelunshuffle", "subpixel") or p.int(0, 7) == 0 else 0) for _ in range(dims)]
    x = values(p, (2, channels, *side))
    torch.manual_seed(p.int(0, 99))
    if mode == "maxavg":
        padding = (kernel - 1) // 2 if kernel else 0
        harness.code(f"block = MaxAvgPool({dims}, kernel_size={kernel or scale}, stride={scale}, padding={padding})", f"print(block(torch.rand(2, {channels}, *{side})).shape)",
                     imports=["import torch", "from monai.networks.blocks.downsample import MaxAvgPool"])
        with harness.rejects(RuntimeError) as r:  # PyTorch refuses a padding over half the kernel, and an image under the kernel
            got = MaxAvgPool(dims, kernel_size=kernel or scale, stride=scale, padding=padding)(x)
        if r.ok:
            want = torch.cat([pool[k][dims - 1](x, kernel or scale, scale, padding) for k in ("maxpool", "avgpool")], dim=1)
            check(close(got, want), "MaxAvgPool is not the maximum pooling followed by the average pooling", "downsample: max and average", list(want.shape), list(got.shape), why)
        return
    if mode == "subpixel":
        own = p.pick(["default", "none", "missing channels", "bad scale"])
        harness.note("subpixel", dict(spatial_dims=dims, in_channels=channels, out_channels=out_channels, scale_factor=scale, conv_block=own, image=side))
        harness.code(f"block = SubpixelDownsample({dims}, {channels}, {out_channels}, scale_factor={scale})", f"print(block(torch.rand(2, {channels}, *{side})).shape)",
                     imports=["import torch", "from monai.networks.blocks.downsample import SubpixelDownsample"])
        fits = all(n % scale == 0 for n in side)
        with harness.rejects(ValueError, strict=True) as r:
            block = SubpixelDownsample(dims, None if own == "missing channels" else channels, out_channels, scale_factor=0 if own == "bad scale" else scale,
                                       conv_block=None if own == "none" else "default")
            got = block(x)
        valid = own in ("default", "none") and fits
        check(r.ok == valid, "SubpixelDownsample does not refuse exactly a size that the factor does not divide, a missing channel count, or a factor of zero",
              "downsample: subpixel refusal", valid, r.ok, why)
        if r.ok:
            inner = x if own == "none" else conv(x, block.conv_block.weight, block.conv_block.bias, padding=1)
            shape = [2, inner.shape[1] * scale ** dims] + [n // scale for n in side]
            check(list(got.shape) == shape, "SubpixelDownsample returns another shape than channels times factor^dims and size over factor", "downsample: subpixel shape", shape, list(got.shape), why)
            back = pixelshuffle(got, dims, scale)
            check(close(back, inner, 1e-6), "pixelshuffle does not undo SubpixelDownsample", "downsample: subpixel round trip", "the values before the reordering", worst(back, inner), why)
        return
    pre = p.pick(["default", "default", None])
    bias = p.bool()
    no_channels = p.int(0, 11) == 0
    harness.note("block", dict(spatial_dims=dims, in_channels=None if no_channels else channels, out_channels=out_channels, scale_factor=scale, kernel_size=kernel, mode=mode,
                               pre_conv=pre, bias=bias, image=side))
    harness.code(f"block = DownSample({dims}, {None if no_channels else channels}, {out_channels}, scale_factor={scale}, kernel_size={kernel}, mode={mode!r}, pre_conv={pre!r}, bias={bias})",
                 f"print(block(torch.rand(2, {channels}, *{side})).shape)", imports=["import torch", "from monai.networks.blocks.downsample import DownSample"])
    needs_channels = mode in ("conv", "convgroup") or (mode == "pixelunshuffle" and pre == "default") or (mode in ("maxpool", "avgpool") and pre == "default" and out_channels is not None)
    fits = mode != "pixelunshuffle" or all(n % scale == 0 for n in side)
    with harness.rejects(ValueError, RuntimeError) as r:
        block = DownSample(dims, None if no_channels else channels, out_channels, scale_factor=scale, kernel_size=kernel, mode=mode, pre_conv=pre, bias=bias)
        got = block(x)
    k = kernel or scale
    pad = (kernel - 1) // 2 if kernel else 0
    sized = all(n + 2 * pad >= k for n in side) and (mode not in ("maxpool", "avgpool") or 2 * pad <= k)
    sized = sized and all((n + 2 * pad - k) // scale + 1 >= 1 for n in side)
    if not sized or (mode in ("maxpool", "avgpool") and pre is None and out_channels not in (None, channels)):
        return  # an image under the kernel; or pooling without the 1x1 convolution, where the channel count is not checked
    if no_channels and needs_channels:
        check(not r.ok or (mode == "convgroup" and False), "DownSample builds a convolution without the number of input channels", "downsample: channels refusal", "ValueError", "a result", why)
        return
    if no_channels and mode == "convgroup":
        return
    if not r.ok and isinstance(r.error, RuntimeError):
        return  # PyTorch refuses the size of the image for this kernel
    check(r.ok == fits, "DownSample refuses a valid setting, or accepts a size that the factor does not divide", "downsample: refusal", fits, r.ok, why)
    if not r.ok:
        return
    if mode == "conv":
        want = conv(x, block.conv.weight, block.conv.bias, stride=scale, padding=pad)
        want_channels = out_channels or channels
    elif mode == "convgroup":
        want_channels = out_channels or channels
        want = conv(x, block.convgroup.weight, block.convgroup.bias, stride=scale, padding=pad, groups=channels if want_channels % channels == 0 else 1)
    elif mode in ("maxpool", "avgpool"):
        inner = conv(x, block.preconv.weight, block.preconv.bias) if hasattr(block, "preconv") else x
        check(hasattr(block, "preconv") == (pre == "default" and out_channels != channels and not no_channels), "DownSample adds the 1x1 convolution in other cases than a change of channels",
              "downsample: pooling convolution", pre == "default" and out_channels != channels, hasattr(block, "preconv"), why)
        want = pool[mode][dims - 1](inner, k, scale, pad)
        want_channels = inner.shape[1]
    else:
        inner = x if pre is None else conv(x, block.pixelunshuffle.conv_block.weight, block.pixelunshuffle.conv_block.bias, padding=1)
        want = None
        want_channels = inner.shape[1] * scale ** dims
        back = pixelshuffle(got, dims, scale)
        check(close(back, inner, 1e-6), "pixelshuffle does not undo the pixelunshuffle mode of DownSample", "downsample: unshuffle round trip", "the values before the reordering",
              worst(back, inner), why)
    check(got.shape[1] == want_channels, "DownSample returns another number of channels than its settings give", "downsample: channels", want_channels, got.shape[1], why)
    if want is not None:
        check(close(got, want, 1e-5), "DownSample differs from the plain PyTorch operation of its mode", "downsample: values", list(want.shape), [list(got.shape), worst(got, want)], why)
    if mode in ("conv", "convgroup"):
        has_bias = getattr(block, mode).bias is not None
        check(has_bias == bias, "DownSample ignores the bias setting", "downsample: bias", bias, has_bias, why)


class _LazyStandIn:
    """Stands in for ``nvsubquadratic.lazy_config.LazyConfig``: it records the class and the settings."""

    def __init__(self, cls):
        self.cls, self.kw = cls, None

    def __call__(self, **kw):
        self.kw = kw
        return self


def _hyena_part(p):
    """``HyenaMixer`` and ``HyenaTransformerBlock`` around a stand-in for the HyenaND operator of the ``nvsubquadratic`` package."""
    import monai.networks.blocks.hyena as hyena

    why = ("The Hyena blocks hand their settings to the HyenaND operator and wrap it like a transformer block. "
           "A setting that lands in the wrong field trains another network than the configuration describes, and nothing reports it.")
    dims = p.pick([2, 3, 3, 2, 3, 1])
    dim = p.pick([4, 6, 8])
    block = p.bool()
    installed = p.int(0, 11) != 0
    opts = dict(use_rope=p.bool(), apply_qk_norm=p.bool(), kernel_size=p.pick([3, 5, 1]), mlp_dim=p.pick([32, 8]), layers=p.int(1, 4), omega=float(p.pick([10, 30])),
                l_cache=p.pick([32, 16]), attenuation=p.pick([0.95, 0.5]), padding=p.pick(["zero", "circular", "zero", "zero", "zero", "reflect"]), grid=p.pick(["single", "single", "single", "double", "triple"]),
                chunked=p.int(0, 3) == 0, fft_short=p.bool(), chunks=p.pick([0, 0, 2]))
    names = dict(kernel_size=("hyena_kernel_size", "short_conv_kernel_size"), mlp_dim=("hyena_kernel_mlp_dim", "kernel_mlp_hidden_dim"), layers=("hyena_kernel_layers", "kernel_num_layers"),
                 omega=("hyena_omega_0", "kernel_omega_0"), l_cache=("hyena_l_cache", "kernel_l_cache"), attenuation=("hyena_mask_max_attenuation", "mask_max_attenuation"),
                 padding=("hyena_fft_padding", "fft_padding"), grid=("hyena_grid_type", "grid_type"), chunked=("hyena_use_chunked_fft", "use_chunked_fftconv"),
                 fft_short=("hyena_use_fft_short_conv", "use_fft_short_conv"), chunks=("hyena_short_conv_fft_chunks", "short_conv_fft_chunk_size"),
                 use_rope=("use_rope", "use_rope"), apply_qk_norm=("apply_qk_norm", "apply_qk_norm"))
    kwargs = {names[k][0 if block else 1]: v for k, v in opts.items()}
    extra = dict(mlp_ratio=p.pick([4.0, 2.0]), use_checkpoint=p.bool(), drop_path=p.pick([0.0, 0.3])) if block else {}
    cls = hyena.HyenaTransformerBlock if block else hyena.HyenaMixer
    harness.note("block", dict(kind=cls.__name__, dim=dim, spatial_dims=dims, nvsubquadratic_installed=installed, **kwargs, **extra))
    harness.code(f"block = {cls.__name__}(dim={dim}, spatial_dims={dims}, **settings)  # settings: see the block above; needs the nvsubquadratic package",
                 f"print(block(torch.rand(1, {', '.join(['4'] * dims)}, {dim})).shape)", imports=["import torch", f"from monai.networks.blocks.hyena import {cls.__name__}"])
    made = []
    nn = torch.nn

    class Operator(nn.Module):  # the real operator mixes q, k and v with long convolutions; this one keeps the shape and is easy to predict
        def forward(self, q, k, v):
            made.append((q.dtype, tuple(q.shape)))
            return q * k + v

    def instantiate(config):
        made.append(config)
        return Operator()

    saved = {name: getattr(hyena, name) for name in ("_LazyConfig", "_instantiate", "_Hyena", "_CKConvND", "_SIRENKernelND", "_GaussianModulationND", "_has_nvsubq")}
    hyena._LazyConfig, hyena._instantiate, hyena._has_nvsubq = _LazyStandIn, instantiate, installed
    hyena._Hyena, hyena._CKConvND, hyena._SIRENKernelND, hyena._GaussianModulationND = "Hyena", "CKConvND", "SIRENKernelND", "GaussianModulationND"
    try:
        valid = (opts["padding"] in ("circular", "zero") and opts["grid"] in ("single", "double") and not (opts["padding"] == "circular" and opts["grid"] != "single")
                 and not (opts["chunked"] and opts["padding"] != "zero") and dims in (2, 3))
        torch.manual_seed(p.int(0, 99))
        with harness.rejects(ValueError, ImportError, strict=True) as r:
            net = cls(dim=dim, spatial_dims=dims, **kwargs, **extra)
        check(r.ok == (valid and installed), "The Hyena block does not refuse exactly a missing package, a wrong padding or grid, or another number of dimensions than 2 or 3",
              "hyena: refusal", valid and installed, r.ok, why)
        if not r.ok:
            check(installed or isinstance(r.error, ImportError), "The Hyena block without the nvsubquadratic package does not raise ImportError", "hyena: missing package", "ImportError",
                  type(r.error).__name__, why)
            return
        config = made[0].kw
        conv_cfg, short = config["global_conv_cfg"].kw, config["short_conv_cfg"]
        short_cls = {(False, 2): nn.Conv2d, (False, 3): nn.Conv3d, (True, 2): hyena.DepthwiseFFTConv2d, (True, 3): hyena.DepthwiseFFTConv3d}[(opts["fft_short"], dims)]
        want_short = dict(in_channels=3 * dim, out_channels=3 * dim, kernel_size=opts["kernel_size"], groups=3 * dim, padding=opts["kernel_size"] // 2, bias=False)
        if opts["fft_short"] and opts["chunks"] > 0:
            want_short["fft_chunk_size"] = opts["chunks"]
        got = dict(data_dim=conv_cfg["data_dim"], hidden_dim=conv_cfg["hidden_dim"], grid_type=conv_cfg["grid_type"], fft_padding=conv_cfg["fft_padding"],
                   chunked=conv_cfg["use_chunked_fftconv"], kernel=[conv_cfg["kernel_cfg"].kw[k] for k in ("data_dim", "out_dim", "mlp_hidden_dim", "num_layers", "omega_0", "L_cache")],
                   mask=[conv_cfg["mask_cfg"].kw[k] for k in ("data_dim", "num_channels", "max_attenuation_at_limit")], short_class=short.cls.__name__, short=short.kw,
                   qk_norm=config["qk_norm_cfg"] is not None, norm=config["pixelhyena_norm_cfg"].kw)
        want = dict(data_dim=dims, hidden_dim=dim, grid_type=opts["grid"], fft_padding=opts["padding"], chunked=opts["chunked"],
                    kernel=[dims, dim, opts["mlp_dim"], opts["layers"], opts["omega"], opts["l_cache"]], mask=[dims, dim, opts["attenuation"]], short_class=short_cls.__name__,
                    short=want_short, qk_norm=opts["apply_qk_norm"], norm=dict(num_groups=1, num_channels=dim))
        check(got == want, "The Hyena block hands other settings to the HyenaND operator than it was given", "hyena: settings", want, got, why)
        net.eval()
        mixer = net.mixer if block else net
        x = values(p, (2, *[p.int(1, 4) for _ in range(dims)], dim))
        with torch.no_grad():
            out = net(x, torch.zeros(1)) if block and p.bool() else net(x)

            def mixed(t):
                q, k, v = torch.chunk(mixer.qkv_proj(t), 3, dim=-1)
                return mixer.out_proj(q * k + v)

            if block:
                first = x + mixed(net.norm1(x))
                expect = first + net.mlp(net.norm2(first))
            else:
                expect = mixed(x)
        check(close(out, expect, 1e-5), "The Hyena block is not the projections around the operator" + (" inside the two residual steps of a transformer block" if block else ""),
              "hyena: block values" if block else "hyena: mixer values", "worst difference 0", worst(out, expect), why)
        seen = [m for m in made if isinstance(m, tuple)]
        check(all(dtype == torch.float32 and shape == tuple(x.shape) for dtype, shape in seen), "The Hyena mixer gives the operator another shape or precision than 32-bit values of the input shape",
              "hyena: operator input", [("float32", tuple(x.shape))], [(str(d), s) for d, s in seen], why)
    finally:
        for name, value in saved.items():
            setattr(hyena, name, value)


def _vae_loss_part(p):
    """``SegResNetVAE`` in training: the loss is the regularization of the latent code plus the error of the rebuilt image."""
    import torch.nn.functional as F

    from monai.networks.nets import SegResNetVAE

    why = ("SegResNetVAE adds a small autoencoder that rebuilds the input image, as a regularizer. "
           "Its loss is the error of the rebuilt image plus a term that keeps the latent code near a standard normal distribution.")
    dims = p.pick([2, 3])
    estimate = p.bool()
    std = p.pick([0.3, 1.0, 0.0])
    side = [16 * p.int(1, 2) for _ in range(dims)]
    wrong = p.int(0, 7) == 0
    given = [n * 2 if i == 0 and wrong else n for i, n in enumerate(side)]
    batch = p.int(1, 2)
    settings = dict(input_image_size=given, vae_estimate_std=estimate, vae_default_std=std, vae_nz=p.pick([8, 16]), spatial_dims=dims, init_filters=8, in_channels=p.int(1, 2), out_channels=2,
                    blocks_down=(1, 1, 1), blocks_up=(1, 1), upsample_mode=p.pick(["nontrainable", "deconv"]))
    harness.note("network", dict(image=[batch, settings["in_channels"], *side], **settings))
    harness.code(f"net = SegResNetVAE(**{settings}).train()", f"seg, loss = net(torch.rand({batch}, {settings['in_channels']}, *{side}))", "print(seg.shape, loss)",
                 imports=["import torch", "from monai.networks.nets import SegResNetVAE"])
    torch.manual_seed(p.int(0, 99))
    net = SegResNetVAE(**settings)
    x = values(p, (batch, settings["in_channels"], *side))
    seed = p.int(0, 99)
    net.train()
    with harness.rejects(RuntimeError) as r, torch.no_grad(), warnings.catch_warnings():  # the refusal of a wrong size comes from a reshape, not from a message
        warnings.simplefilter("ignore")
        torch.manual_seed(seed)
        seg, loss = net(x)
    check(r.ok == (not wrong), "SegResNetVAE in training does not refuse exactly an image of another size than input_image_size", "vae loss: size refusal", not wrong, r.ok, why)
    if not r.ok:
        return
    with torch.no_grad():
        net.eval()
        seg_eval, none = net(x)
        code, _ = net.encode(x)
        flat = net.vae_down(code).reshape(batch, -1)
        mean = net.vae_fc1(flat)
        torch.manual_seed(seed)
        noise = torch.randn_like(mean)
        if estimate:
            sigma = F.softplus(net.vae_fc2(flat))
            reg = 0.5 * (mean ** 2 + sigma ** 2 - torch.log(1e-8 + sigma ** 2) - 1).mean()
        else:
            sigma, reg = std, (mean ** 2).mean()
        y = net.act_mod(net.vae_fc3(mean + sigma * noise)).reshape([batch, 16] + [n // 8 for n in side])
        y = net.vae_fc_up_sample(y)
        for up, layer in zip(net.up_samples, net.up_layers):
            y = layer(up(y))
        y = net.vae_conv_final(y)
        want = reg + ((y - x) ** 2).mean()
    check(none is None, "SegResNetVAE in evaluation returns a loss", "vae loss: none in evaluation", None, none, why)
    check(close(seg, seg_eval, 1e-5), "The segmentation of SegResNetVAE differs between training and evaluation", "vae loss: segmentation", "worst difference 0", worst(seg, seg_eval), why)
    check(tuple(y.shape) == tuple(x.shape), "The rebuilt image of SegResNetVAE has another shape than the input", "vae loss: rebuilt shape", tuple(x.shape), tuple(y.shape), why)
    check(loss.ndim == 0 and close(loss, want, 1e-4), "The loss of SegResNetVAE is not the regularization plus the mean squared error of the rebuilt image", "vae loss: value",
          float(want), float(loss), why)


def mode_blocks(p):
    """Blocks that no other mode builds: the down-sampling blocks, the Hyena blocks and the loss of SegResNetVAE."""
    part = p.pick(["downsample", "hyena", "vae loss"])
    harness.feature("blocks", part)
    {"downsample": _downsample_part, "hyena": _hyena_part, "vae loss": _vae_loss_part}[part](p)


MODES.append("blocks")
RUN["blocks"] = mode_blocks


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    RUN[mode](p)


def seeds():
    """Per mode, inputs of several lengths: the last byte picks the mode."""
    fills = [bytes(40)] + [bytes((19 * j + 41 * k + j * k) % 256 for j in range(60 + 20 * (k % 5))) for k in range(14)]
    return [fill + bytes([m]) for m in range(len(MODES)) for fill in fills]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
    shutil.rmtree(TMP, ignore_errors=True)
