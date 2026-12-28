#!/usr/bin/env python3
"""Fuzz options of MONAI functions that no other target sets.

The last byte of the input picks the mode:

1. ``flash``: attention blocks with ``use_flash_attention=True`` give the output of the ordinary computation, in
   evaluation mode for every dropout rate; attention masks hide exactly the masked tokens.
2. ``attention``: ``dim_head``, ``hidden_input_size``, ``context_input_size``, ``attention_dtype`` and separate linear layers against
   attention written out.
3. ``morphology``: ``erode`` and ``dilate`` of a mask with several channels equal the result for each channel alone.
4. ``merge``: ``keep_merge_components_with_points`` for several masks equals the result for each mask alone.
5. ``checkpoint``: ``CheckpointLoader(strict_shape=False)`` loads every layer whose shape fits and keeps the others.
6. ``slides``: ``WSIReader`` takes a list of slides with a level or with a resolution (``mpp``).
7. ``rflow``: ``RFlowScheduler`` with a timestep transform and ``transform_scale`` against the documented formula.
8. ``deform``: ``RandSmoothDeform`` with almost no deformation keeps the image.
9. ``calibration``: the L1-ACE losses with their options against the definition.
10. ``adversarial``: ``PatchAdversarialLoss`` against the formulas, with and without the activation.
11. ``layers``: residual squeeze-and-excitation, ControlNet conditioning scale, posterior mean at inference, ``DropPath``,
    deep supervision as a list.
12. ``folds``: ``create_cross_validation_datalist`` with its key names and its file.
13. ``handlers``: ``LrScheduleHandler(step_transform=)`` and ``EarlyStopHandler`` with a smallest improvement.
14. ``synthetic``: instance numbers of ``create_test_image_2d`` and ``create_test_image_3d`` name one object each.
15. ``window``: sliding windows with a weight map, a function for each window and the window coordinates.
16. ``collapse``: ``compute_embedding_collapse(include_indicators=)`` gives the values of the full call.
17. ``median``: passes of ``MedianFilter`` equal repeated calls, and one pass is the median of the neighborhood.
18. ``rotation``: ``rotate_order`` against SciPy's Euler angles.
"""

import json
import logging
import os
import shutil
import tempfile
import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("monai"):
    from ignite.engine import Engine, Events
    from scipy.ndimage import median_filter
    from scipy.spatial.transform import Rotation
    import tifffile
    import torch

    from monai.data import WSIReader, create_cross_validation_datalist
    from monai.data.synthetic import create_test_image_2d, create_test_image_3d
    from monai.handlers import CheckpointLoader, EarlyStopHandler, LrScheduleHandler
    from monai.inferers import sliding_window_inference
    from monai.losses.adversarial_loss import PatchAdversarialLoss
    from monai.losses.calibration import HardL1ACELoss, SoftL1ACELoss
    from monai.metrics.embedding_collapse import compute_embedding_collapse
    from monai.networks.blocks.crossattention import CrossAttentionBlock
    from monai.networks.blocks.selfattention import SABlock
    from monai.networks.blocks.squeeze_and_excitation import ChannelSELayer
    from monai.networks.blocks.transformerblock import TransformerBlock
    from monai.networks.layers.drop_path import DropPath
    from monai.networks.layers.simplelayers import MedianFilter
    from monai.networks.nets import ControlNet, DynUNet, VarAutoEncoder, VarFullyConnectedNet
    from monai.networks.schedulers import RFlowScheduler
    from monai.transforms import RandSmoothDeform
    from monai.transforms.utils import create_rotate, keep_merge_components_with_points
    from monai.transforms.utils_morphological_ops import dilate, erode

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

TMP = tempfile.mkdtemp(prefix="biofuzz-options-")


def generator(p):
    return torch.Generator().manual_seed(p.int(0, 2**16 - 1))


def gap(a, b):
    a, b = torch.as_tensor(a).detach().double(), torch.as_tensor(b).detach().double()
    return float("inf") if a.shape != b.shape else float((a - b).abs().max()) if a.numel() else 0.0


def same(a, b, tol=1e-4):
    return gap(a, b) <= tol


def mode_flash(p, g):
    kind = p.pick(["self", "cross", "transformer"])
    heads, width = p.int(1, 3), p.pick([4, 8])
    batch, tokens, size = p.int(1, 3), p.int(2, 7), heads * width
    rate = p.pick([0.0, 0.1, 0.5])
    masked = kind == "self" and p.bool()
    harness.feature("flash", kind, rate, masked)
    torch.manual_seed(p.int(0, 255))
    make = {
        "self": lambda flash: SABlock(size, heads, rate, use_flash_attention=flash),
        "cross": lambda flash: CrossAttentionBlock(size, heads, rate, use_flash_attention=flash),
        "transformer": lambda flash: TransformerBlock(size, 2 * size, heads, rate, use_flash_attention=flash),
    }[kind]
    plain, flash = make(False).eval(), make(True).eval()
    flash.load_state_dict(plain.state_dict())
    x = torch.randn(batch, tokens, size, generator=g)
    name = {"self": "SABlock", "cross": "CrossAttentionBlock", "transformer": "TransformerBlock"}[kind]
    args = f"{size}, {2 * size}, {heads}, {rate}" if kind == "transformer" else f"{size}, {heads}, {rate}"
    module = {"self": "selfattention", "cross": "crossattention", "transformer": "transformerblock"}[kind]
    harness.code(f"""
import torch
from monai.networks.blocks.{module} import {name}

torch.manual_seed(0)
plain = {name}({args}).eval()
flash = {name}({args}, use_flash_attention=True).eval()
flash.load_state_dict(plain.state_dict())
x = torch.randn({batch}, {tokens}, {size})
""")
    if masked:
        keep = torch.ones(batch, tokens)
        keep[:, p.int(1, tokens - 1):] = 0
        harness.code(f"mask = torch.tensor({keep.int().tolist()}).float()  # 0 hides a token\nchange = float((plain(x, attn_mask=mask) - flash(x, attn_mask=mask)).abs().max())\nprint(change)")
        want = plain(x, attn_mask=keep)
        changed = torch.where(keep[..., None] == 0, x + 3, x)
        seen = keep[0].bool()
        harness.check(same(want[:, seen], plain(changed, attn_mask=keep)[:, seen]), "SABlock: a token that the mask hides changes the output of the other tokens",
                      check="attention mask hides tokens", why="The mask exists so that padding has no influence.")
        try:
            got = flash(x, attn_mask=keep)
        except RuntimeError as error:
            got = f"{type(error).__name__}: {str(error)[:120]}"
        harness.check(not isinstance(got, str) and same(want, got), "SABlock(use_flash_attention=True) does not apply the documented attention mask: it fails, or it adds the mask to the scores",
                      check="flash attention mask", expected="the output of the ordinary attention", got=got if isinstance(got, str) else gap(want, got), priority=harness.MID,
                      why="Both settings take the same mask of shape (batch, tokens). With flash attention, a mask of ones and zeros fails or changes the output silently.")
        return
    harness.code("change = float((plain(x) - flash(x)).abs().max())\nprint(change)")
    with torch.no_grad():
        want, got = plain(x), flash(x)
    harness.check(same(want, got), "Attention with use_flash_attention=True applies dropout in evaluation mode, so predictions are random",
                  check="flash attention in evaluation", expected=0.0, got=gap(want, got), priority=harness.HIGH,
                  why="Dropout belongs to training only. A trained network gives another prediction on each call, and a less accurate one, without a warning.")


def written_out(q, k, v, heads):
    split = lambda t: t.reshape(t.shape[0], t.shape[1], heads, -1).transpose(1, 2)
    q, k, v = split(q), split(k), split(v)
    out = ((q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5).softmax(-1) @ v
    return out.transpose(1, 2).flatten(2)


def mode_attention(p, g):
    heads = p.int(1, 3)
    size, dim_head = heads * p.pick([2, 4]), p.pick([None, 3, 5])
    batch, tokens = p.int(1, 2), p.int(2, 6)
    cross, separate, bias = p.bool(), p.bool(), p.bool()
    width = p.pick([None, 6])
    dtype = p.pick([None, None, torch.float32, torch.float64])
    harness.feature("attention", cross, separate, dim_head is None, width, str(dtype))
    torch.manual_seed(p.int(0, 255))
    x = torch.randn(batch, tokens, width or size, generator=g)
    if cross:
        other = p.pick([None, 7])
        block = CrossAttentionBlock(size, heads, qkv_bias=bias, dim_head=dim_head, hidden_input_size=width, context_input_size=other, attention_dtype=dtype).eval()
        context = torch.randn(batch, p.int(1, 5), other or size, generator=g)
        run, q, k, v = (lambda: block(x, context=context)), block.to_q(x), block.to_k(context), block.to_v(context)
        harness.code(f"import torch\nfrom monai.networks.blocks.crossattention import CrossAttentionBlock\n\nblock = CrossAttentionBlock({size}, {heads}, qkv_bias={bias}, dim_head={dim_head}, hidden_input_size={width}, "
                     f"context_input_size={other}, attention_dtype={dtype})\nout = block(torch.randn{tuple(x.shape)}, context=torch.randn{tuple(context.shape)})")
    else:
        block = SABlock(size, heads, qkv_bias=bias, dim_head=dim_head, hidden_input_size=width, use_combined_linear=not separate, attention_dtype=dtype).eval()
        run = lambda: block(x)
        q, k, v = (block.to_q(x), block.to_k(x), block.to_v(x)) if separate else block.qkv(x).chunk(3, -1)
        harness.code(f"import torch\nfrom monai.networks.blocks.selfattention import SABlock\n\nblock = SABlock({size}, {heads}, qkv_bias={bias}, dim_head={dim_head}, hidden_input_size={width}, "
                     f"use_combined_linear={not separate}, attention_dtype={dtype})\nout = block(torch.randn{tuple(x.shape)})")
    if dtype is torch.float64:
        try:
            got = run()
        except RuntimeError as error:
            harness.check(False, "Attention with attention_dtype fails for every type but that of the input: the values keep their type", check="attention_dtype", expected="an output", got=f"RuntimeError: {error}",
                          priority=harness.MID, why="The option exists to compute the attention in another precision, but it casts the queries and the keys only.")
            return
    else:
        got = run()
    want = block.out_proj(written_out(q, k, v, heads))
    harness.check(same(want, got), "An attention block with these options differs from attention written out", check="attention written out", expected=0.0, got=gap(want, got), why="The output must follow the definition of attention.")


def mode_morphology(p, g):
    dims, channels, batch = p.pick([2, 2, 3]), p.int(1, 3), p.int(1, 2)
    shape = tuple(p.int(5, 9) for _ in range(dims))
    size = [p.pick([1, 3, 5]) for _ in range(dims)] if p.bool() else p.pick([3, 5])
    name = p.pick(["erode", "dilate"])
    fn = {"erode": erode, "dilate": dilate}[name]
    pad = p.pick([None, 0.0, 1.0])
    options = {} if pad is None else {"pad_value": pad}
    mask = torch.zeros(batch, channels, *shape)
    for b in range(batch):
        for c in range(channels):
            low = [p.int(0, s // 2) for s in shape]
            mask[(b, c, *(slice(a, a + p.int(2, s - a)) for a, s in zip(low, shape)))] = 1
    harness.feature("morphology", name, dims, channels, pad)
    harness.code(f"""
import numpy as np
from monai.transforms.utils_morphological_ops import {name}

mask = np.array({mask.int().tolist()}, dtype="float32")  # {batch} image(s), {channels} channel(s)
together = {name}(mask, filter_size={size}, **{options})
alone = np.concatenate([{name}(mask[:, c : c + 1], filter_size={size}, **{options}) for c in range({channels})], axis=1)
wrong = int((together != alone).sum())
print(wrong)
""")
    together = fn(mask, filter_size=size, **options)
    alone = torch.cat([fn(mask[:, c:c + 1], filter_size=size, **options) for c in range(channels)], 1)
    wrong = int((together != alone).sum())
    harness.check(wrong == 0, f"{name} of a mask with several channels mixes the channels: each class depends on the others", check="erode and dilate per channel", expected=0, got=wrong, priority=harness.HIGH,
                  why="The documentation allows (N, C, H, W) and shows two channels. With one channel per class, erosion removes every class and dilation gives every class the shape of all of them.")


def mode_merge(p, g):
    masks = p.int(1, 3)
    positive = np.zeros((masks, 1, 12, 7, 6), bool)
    for b in range(masks):
        for _ in range(p.int(1, 2)):
            x, long = p.pick([0, 1, 7, 8]), p.int(2, 4) if p.bool() else 11
            y = p.pick([0, 1, 4])
            positive[b, 0, x:x + long, y:y + 2, 1:4] = True
    negative = np.zeros_like(positive)
    points = np.array([[[p.int(0, 11), p.int(0, 6), p.int(0, 5)] for _ in range(2)] for _ in range(masks)], float)
    labels = np.array([[1, p.pick([1, -1])] for _ in range(masks)])
    together = keep_merge_components_with_points(positive, negative, points, labels)
    alone = np.concatenate([keep_merge_components_with_points(positive[b:b + 1], negative[b:b + 1], points[b:b + 1], labels[b:b + 1]) for b in range(masks)])
    wrong = int((together != alone).sum())
    harness.feature("merge", masks, int(alone.any()))
    boxes = [[int(v) for v in row] for row in np.argwhere(positive)]
    harness.code(f"""
import numpy as np
from monai.transforms.utils import keep_merge_components_with_points

positive = np.zeros({positive.shape}, bool)
positive[tuple(np.array({boxes}).T)] = True
negative = np.zeros_like(positive)
points, labels = np.array({points.tolist()}), np.array({labels.tolist()})
together = keep_merge_components_with_points(positive, negative, points, labels)
alone = np.concatenate([keep_merge_components_with_points(positive[b:b+1], negative[b:b+1], points[b:b+1], labels[b:b+1]) for b in range({masks})])
wrong = int((together != alone).sum())
print(wrong)
""")
    harness.check(wrong == 0, "keep_merge_components_with_points joins components of one mask through the masks of other classes", check="components per mask", expected=0, got=wrong, priority=harness.MID,
                  why="VISTA3D passes one mask per class. A region without a click is kept because the mask of the next class touches both regions.")


def mode_checkpoint(p, g):
    torch.manual_seed(p.int(0, 255))
    wide = p.pick([3, 5])
    build = lambda out: torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.ReLU(), torch.nn.Linear(6, out))
    source, target = build(3), build(wide)
    before = {k: v.clone() for k, v in target.state_dict().items()}
    form = p.pick(["named", "plain", "with optimizer"])
    saved = source.state_dict() if form == "plain" else {"net": source.state_dict()}
    if form == "with optimizer":
        saved["opt"] = torch.optim.SGD(source.parameters(), 0.1).state_dict()
    path = os.path.join(TMP, "checkpoint.pt")
    torch.save(saved, path)
    strict_shape = wide == 3 and p.bool()
    harness.feature("checkpoint", form, wide, strict_shape)
    harness.code(f"""
import torch
from ignite.engine import Engine
from monai.handlers import CheckpointLoader

source, target = torch.nn.Linear(4, 6), torch.nn.Linear(4, 6)
torch.save({{"net": source.state_dict()}}, "checkpoint.pt")
engine = Engine(lambda engine, batch: None)
CheckpointLoader("checkpoint.pt", {{"net": target}}, strict=False, strict_shape={strict_shape}).attach(engine)
engine.run([0], max_epochs=1)
loaded = torch.equal(source.weight, target.weight)
print(loaded)
""")
    engine = Engine(lambda engine, batch: None)
    CheckpointLoader(path, {"net": target}, strict=False, strict_shape=strict_shape).attach(engine)
    engine.run([0], max_epochs=1)
    after = target.state_dict()
    fits = [k for k, v in source.state_dict().items() if v.shape == before[k].shape]
    harness.check(all(torch.equal(after[k], source.state_dict()[k]) for k in fits), "CheckpointLoader(strict_shape=False) loads no weights: the network keeps its random start values",
                  check="checkpoint with strict_shape", expected=True, got=False, priority=harness.HIGH,
                  why="The option exists for transfer learning and should skip only the layers with another shape. Training starts from scratch, and evaluation gives results of an untrained network, without an error.")
    harness.check(all(torch.equal(after[k], before[k]) for k in before if k not in fits), "CheckpointLoader(strict_shape=False) changes a layer whose shape does not fit", check="checkpoint: other layers", why="Layers with another shape are documented to be skipped.")


def mode_slides(p, g):
    count, levels = p.int(1, 3), p.int(1, 3)
    files, full = [], []
    for i in range(count):
        image = np.full((256, 256, 3), 40 * (i + 1), np.uint8)
        image[: p.int(8, 100), :, i] = 200
        path = os.path.join(TMP, f"slide{i}.tif")
        with tifffile.TiffWriter(path) as out:
            for level in range(levels):
                step = 2**level
                out.write(image[::step, ::step], photometric="rgb", tile=(64, 64), resolution=(20000 / step, 20000 / step), resolutionunit="CENTIMETER", subfiletype=int(level > 0))
        files.append(path)
        full.append(image)
    level = p.int(0, levels - 1)
    by = p.pick(["level", "mpp"])
    mpp = 0.5 * 2**level
    options = {"level": level} if by == "level" else {"mpp": mpp * p.pick([1.0, 1.03])}
    top, left, size = p.int(0, 60), p.int(0, 60), p.pick([(16, 16), (9, 20)])
    harness.feature("slides", by, count, levels, level)
    reader = WSIReader("tifffile")
    harness.code(f"""
import numpy as np
import tifffile
from monai.data import WSIReader

for name in ("one.tif", "two.tif"):
    tifffile.imwrite(name, np.zeros((256, 256, 3), "uint8"), photometric="rgb", tile=(64, 64), resolution=(20000, 20000), resolutionunit="CENTIMETER")
reader = WSIReader("tifffile")
patches, meta = reader.get_data(reader.read(["one.tif", "two.tif"]), size=(16, 16), mpp=0.5)
""")
    slides = reader.read(files)
    slides = slides if isinstance(slides, (list, tuple)) else [slides]
    alone = [reader.get_data(s, location=(top, left), size=size, **options)[0] for s in slides]
    step = 2**level
    for image, patch in zip(full, alone):
        want = image[::step, ::step][round(top / step):, round(left / step):][: size[0], : size[1]].transpose(2, 0, 1)
        harness.check(np.array_equal(patch, want), "WSIReader gives another patch than the pixels of the slide at this level", check="slide patch", why="A patch must hold the pixels of its place.")
    if count == 1:
        return
    try:
        patches = reader.get_data(slides, location=(top, left), size=size, **options)[0]
    except ValueError as error:
        harness.check("Only one of" not in str(error), "WSIReader.get_data cannot read several slides by resolution: from the second slide on it says that a level was given too", check="several slides by resolution",
                      expected="one patch for each slide", got=f"ValueError: {error}", priority=harness.MID, why="A list of slides is documented, and so is the resolution. The level found for the first slide is passed on to the next.")
        raise
    harness.check(np.array_equal(np.concatenate(alone), np.asarray(patches).reshape(-1, *size)), "WSIReader gives other patches for a list of slides than for each slide", check="several slides", why="Slides do not depend on each other.")


def mode_rflow(p, g):
    train, steps = p.pick([1000, 500]), p.int(2, 20)
    dims = p.pick([2, 3])
    base, voxels = 32**dims, p.pick([16, 32, 64, 96]) ** dims
    scale = p.pick([1.0, 1.5, 3.0])
    scheduler = RFlowScheduler(train, use_discrete_timesteps=False, use_timestep_transform=True, transform_scale=scale, base_img_size_numel=base, spatial_dim=dims)
    scheduler.set_timesteps(steps, input_img_size_numel=voxels)
    t = 1 - np.arange(steps) / steps
    ratio = (voxels / base) ** (1 / dims) * scale
    want = ratio * t / (1 + (ratio - 1) * t) * train
    error = float(np.abs(scheduler.timesteps.double().numpy() - want).max())
    harness.feature("rflow", dims, scale, voxels > base)
    harness.code(f"""
import numpy as np
from monai.networks.schedulers import RFlowScheduler

scheduler = RFlowScheduler({train}, use_discrete_timesteps=False, use_timestep_transform=True, transform_scale={scale}, base_img_size_numel={base}, spatial_dim={dims})
scheduler.set_timesteps({steps}, input_img_size_numel={voxels})
t = 1 - np.arange({steps}) / {steps}
ratio = ({voxels} / {base}) ** (1 / {dims}) * {scale}
error = float(np.abs(scheduler.timesteps.double().numpy() - ratio * t / (1 + (ratio - 1) * t) * {train}).max())
print(error)
""")
    harness.check(error < 1, "RFlowScheduler ignores transform_scale: every value gives the same timesteps", check="timestep transform", expected="an error below 1 (rounding)", got=error, priority=harness.MID,
                  why="The option is documented as the scaling factor of the timestep transformation, but the scheduler stores it and never uses it.")


def mode_deform(p, g):
    dims = p.pick([2, 3])
    shape = tuple(p.int(6, 12) for _ in range(dims))
    options = {"grid_mode": p.pick(["bilinear", "nearest"]), "grid_padding_mode": p.pick(["border", "reflection"])}
    if p.bool():
        options["grid_align_corners"] = p.bool()
    image = torch.randn(p.int(1, 2), *shape, generator=g)
    transform = RandSmoothDeform(shape, (3,) * dims, prob=1.0, def_range=1e-6, **options)
    change = gap(transform(image), image)
    harness.feature("deform", dims, options["grid_mode"], options.get("grid_align_corners"))
    harness.code(f"""
import torch
from monai.transforms import RandSmoothDeform

torch.manual_seed(0)
image = torch.randn{(1, *shape)}
transform = RandSmoothDeform({shape}, {(3,) * dims}, prob=1.0, def_range=1e-6, **{options})  # moves voxels by a millionth of the image
change = float((transform(image) - image).abs().max())
print(change)
""")
    harness.check(change < 1e-2, "RandSmoothDeform stretches the image by one voxel with its default grid_align_corners=False, also without a deformation", check="deformation of size zero", expected="a change below 0.01", got=change,
                  priority=harness.MID, why="The grid is made for align_corners=True. Every image and label is blurred or loses border voxels, before any deformation.")


def ace(prediction, truth, bins, soft, empty):
    """Average calibration error of one class of one image."""
    if soft:
        centers = (np.arange(bins) + 0.5) / bins
        spots = np.clip(prediction, centers[0], centers[-1])
        weight = np.clip(1 - np.abs(spots[:, None] - centers) * bins, 0, None)
    else:
        weight = np.floor(prediction * bins)[:, None] == np.arange(bins)
    count = weight.sum(0)
    used = (count > 0) & (count >= empty)
    return np.mean([abs(np.sum(weight[:, b] * (prediction - truth))) / count[b] for b in np.flatnonzero(used)]) if used.any() else 0.0


def mode_calibration(p, g):
    batch, classes, bins = p.int(1, 2), p.int(2, 4), p.int(2, 10)
    logits = 2 * torch.randn(batch, classes, p.int(4, 8), p.int(4, 8), dtype=torch.float64, generator=g)
    present = p.int(1, classes)
    label = torch.randint(0, present, (batch, 1, *logits.shape[2:]), generator=g)
    soft, background, ignore = p.bool(), p.bool(), p.bool()
    empty = p.pick([0.01, 0.5, 2.0]) if soft else 0.0
    options = {"num_bins": bins, "include_background": background, "ignore_empty_classes": ignore, "reduction": "none", "to_onehot_y": True, "softmax": True}
    if soft:
        options["empty_weight"] = empty
    got = (SoftL1ACELoss if soft else HardL1ACELoss)(**options)(logits, label)
    probability = logits.softmax(1).numpy()
    if not soft and np.abs(probability * bins - np.round(probability * bins)).min() < 1e-5:
        return  # MONAI's edges are up to 1.2e-7 higher, so a value on an edge can belong to either bin
    want = np.zeros((batch, classes))
    for b in range(batch):
        for c in range(classes):
            truth = (label[b, 0].numpy().ravel() == c).astype(float)
            want[b, c] = 0 if ignore and not truth.any() else ace(probability[b, c].ravel(), truth, bins, soft, empty)
    want = want if background else want[:, 1:]
    harness.feature("calibration", soft, background, ignore, empty)
    harness.check(same(got.reshape(want.shape), want, 1e-5), "An L1-ACE loss differs from the definition with these options", check="calibration loss", expected=want.tolist(), got=got.flatten(1).tolist(), why="The loss is defined by its bins.")


def mode_adversarial(p, g):
    criterion = p.pick(["least_squares", "bce", "hinge"])
    reduction = p.pick(["mean", "sum"]) if criterion != "hinge" else "mean"
    plain, real, disc = p.bool(), p.bool(), p.bool()
    outputs = [torch.randn(2, 1, p.int(2, 6), p.int(2, 6), dtype=torch.float64, generator=g) for _ in range(p.int(1, 3))]
    loss = PatchAdversarialLoss(reduction=reduction, criterion=criterion, no_activation_leastsq=plain)
    got = loss(outputs if len(outputs) > 1 else outputs[0], target_is_real=real, for_discriminator=disc)
    goal = float(real or not disc)
    parts = []
    for out in outputs:
        if criterion == "least_squares":
            value = (out if plain else torch.nn.functional.leaky_relu(out, 0.05)) - goal
            each = value**2
        elif criterion == "bce":
            s = out.sigmoid()
            each = -(goal * s.log() + (1 - goal) * (1 - s).log())
        else:
            s = out.tanh() * (1 if goal else -1)
            each = torch.relu(1 - s)
        parts.append(each.mean() if reduction == "mean" else each.sum())
    want = torch.stack(parts)
    want = want.mean() if reduction == "mean" else want.sum()
    harness.feature("adversarial", criterion, reduction, plain, goal)
    harness.check(same(got, want, 1e-6), "PatchAdversarialLoss differs from its formula", check="adversarial loss", expected=float(want), got=float(got), why="The three criteria have standard formulas.")


def mode_layers(p, g):
    part = p.pick(["squeeze", "control", "mean", "drop", "deep"])
    harness.feature("layers", part)
    torch.manual_seed(p.int(0, 255))
    why = "The option is documented to do exactly this."
    if part == "squeeze":
        layer = ChannelSELayer(2, 4, r=2, acti_type_2=p.pick(["sigmoid", "relu"]), add_residual=True)
        x = torch.randn(2, 4, 5, 6, generator=g)
        want = x + x * layer.fc(x.mean((2, 3)))[..., None, None]
        harness.check(same(layer(x.clone()), want), "ChannelSELayer(add_residual=True) is not the scaled input plus the input", check="squeeze residual", why=why)
    elif part == "control":
        net = ControlNet(2, 1, num_res_blocks=(1, 1), channels=(4, 8), attention_levels=(False, True), norm_num_groups=2, num_head_channels=4, conditioning_embedding_num_channels=(4,), conditioning_embedding_in_channels=1).eval()
        for weight in net.parameters():
            torch.nn.init.normal_(weight, std=0.1)
        x, cond, t = torch.randn(1, 1, 8, 8, generator=g), torch.randn(1, 1, 8, 8, generator=g), torch.tensor([p.int(0, 999)])
        scale = p.pick([0.0, 0.5, 2.0])
        with torch.no_grad():
            (down, middle), (down1, middle1) = net(x, t, cond, conditioning_scale=scale), net(x, t, cond)
        harness.check(same(middle, middle1 * scale) and all(same(a, b * scale) for a, b in zip(down, down1)), "ControlNet(conditioning_scale=) does not scale its outputs", check="conditioning scale", why=why)
    elif part == "mean":
        if p.bool():
            net = VarAutoEncoder(2, (1, 8, 8), 1, 3, (2, 4), (2, 2), use_mean_at_inference=True)
            x = torch.randn(2, 1, 8, 8, generator=g)
        else:
            net = VarFullyConnectedNet(6, 5, 3, (4,), (4,), use_mean_at_inference=True)
            x = torch.randn(3, 6, generator=g)
        with torch.no_grad():
            out, mu, logvar, z = net.eval()(x)
            again = net.decode_forward(mu)
        harness.check(same(z, mu) and same(out, again), "use_mean_at_inference=True does not decode the posterior mean", check="posterior mean", why=why)
    elif part == "drop":
        rate, scale = p.pick([0.0, 0.25, 0.5]), p.bool()
        layer, x = DropPath(rate, scale), torch.rand(64, 3, 2, generator=g) + 1
        out = layer(x)
        factor = 1 / (1 - rate) if scale else 1
        kept = (out != 0).flatten(1).any(1)
        harness.check(same(out[kept], x[kept] * factor) and (rate > 0 or bool(kept.all())), "DropPath changes the kept items by another factor", check="drop path", why=why)
        harness.check(same(layer.eval()(x), x), "DropPath changes the input in evaluation mode", check="drop path in evaluation", why=why)
    else:
        setting = dict(spatial_dims=2, in_channels=1, out_channels=2, kernel_size=(3, 3, 3, 3), strides=(1, 2, 2, 2), upsample_kernel_size=(2, 2, 2), filters=(4, 4, 4, 4), deep_supervision=True, deep_supr_num=p.int(1, 2))
        stacked = DynUNet(**setting)
        listed = DynUNet(**setting, deep_supr_output="list")
        listed.load_state_dict(stacked.state_dict())
        x = torch.randn(1, 1, 16, 16, generator=g)
        a, b = stacked(x), listed(x)
        full = [torch.nn.functional.interpolate(t, a.shape[3:]) for t in b]
        harness.check(len(b) == a.shape[1] and all(same(a[:, i], t) for i, t in enumerate(full)), "DynUNet(deep_supr_output='list') gives other outputs than the stacked form", check="deep supervision list", why=why)


def mode_folds(p, g):
    items = [{"image": f"image{i}.nii", "label": i} for i in range(p.int(6, 24))]
    folds = p.int(2, 5)
    held = p.int(0, folds - 1)
    train = [f for f in range(folds) if f != held]
    names = {"train_key": p.pick(["training", "fit"]), "val_key": p.pick(["validation", "held out"])}
    path = os.path.join(TMP, "folds.json")
    shuffle = p.bool()
    out = create_cross_validation_datalist(items, folds, train, held, filename=path, shuffle=shuffle, seed=p.int(0, 9), check_missing=p.bool(), keys=None, **names)
    fit, val = out[names["train_key"]], out[names["val_key"]]
    harness.feature("folds", folds, shuffle)
    why = "Cross-validation needs every item once, and none on both sides."
    harness.check(sorted(d["label"] for d in fit + val) == list(range(len(items))), "The two sides of a cross-validation split do not hold every item once", check="folds: items", why=why)
    harness.check(abs(len(val) - len(items) / folds) < 1, "A fold is larger or smaller than its share", check="folds: size", expected=len(items) / folds, got=len(val), why=why)
    with open(path) as handle:
        harness.check(json.load(handle) == out, "The file of a cross-validation split differs from the returned lists", check="folds: file", why=why)


def mode_handlers(p, g):
    scores = [round(p.int(0, 40) / 20, 2) for _ in range(p.int(3, 12))]
    engine = Engine(lambda engine, batch: None)
    if p.bool():
        patience = p.int(1, 3)
        weight = torch.nn.Parameter(torch.zeros(1))
        optimizer, twin = torch.optim.SGD([weight], 1.0), torch.optim.SGD([weight], 1.0)
        make = lambda o: torch.optim.lr_scheduler.ReduceLROnPlateau(o, patience=patience, factor=0.5)
        plan, rates = make(twin), []
        LrScheduleHandler(make(optimizer), print_lr=p.bool(), step_transform=lambda e: scores[e.state.epoch - 1]).attach(engine)
        engine.add_event_handler(Events.EPOCH_COMPLETED, lambda e: rates.append(optimizer.param_groups[0]["lr"]))
        engine.run([0], max_epochs=len(scores))
        want = []
        for score in scores:
            plan.step(score)
            want.append(twin.param_groups[0]["lr"])
        harness.feature("handlers", "rate", len(set(want)))
        harness.check(rates == want, "LrScheduleHandler gives other learning rates than the scheduler alone", check="learning rates", expected=want, got=rates, why="The handler passes the value of step_transform to the scheduler.")
        return
    patience, least, cumulative = p.int(1, 3), p.pick([0.0, 0.1, 0.5]), p.bool()
    EarlyStopHandler(patience, lambda e: scores[e.state.epoch - 1], engine, min_delta=least, cumulative_delta=cumulative).attach(engine)
    engine.run([0], max_epochs=len(scores))
    best, waited, end = scores[0], 0, len(scores)
    for epoch, score in enumerate(scores[1:], 2):
        if score <= best + least:
            waited += 1
            if score > best and not cumulative:
                best = score
            if waited >= patience:
                end = epoch
                break
        else:
            best, waited = score, 0
    harness.feature("handlers", "stop", least, cumulative, end < len(scores))
    harness.check(engine.state.epoch == end, "EarlyStopHandler stops after another epoch than its rule", check="early stop", expected=end, got=engine.state.epoch, why="Training stops after `patience` epochs without an improvement above min_delta.")


def mode_synthetic(p, g):
    dims, classes, objects = p.pick([2, 3]), p.pick([1, 3, 5]), p.int(1, 12)
    channel = p.pick([None, 0, -1])
    make = create_test_image_2d if dims == 2 else create_test_image_3d
    options = dict(num_objs=objects, rad_max=p.int(4, 7), rad_min=2, num_seg_classes=classes, channel_dim=channel)
    seed = p.int(0, 255)
    image, label, ids = make(*(p.int(17, 28) for _ in range(dims)), random_state=np.random.RandomState(seed), return_instance_id=True, **options)
    harness.feature("synthetic", dims, classes, channel)
    why = "Instance numbers are the ground truth for instance segmentation."
    harness.check(ids.shape == label.shape == image.shape and np.array_equal(ids > 0, label > 0), "The instance numbers cover other voxels than the labels", check="instances cover labels", why=why)
    harness.check(all(len(np.unique(label[ids == i])) == 1 for i in np.unique(ids) if i) and ids.max() <= objects, "One instance number covers voxels of several classes", check="one class per instance", why=why)


def mode_window(p, g):
    dims = p.pick([2, 3])
    roi = tuple(p.int(3, 5) for _ in range(dims))
    size = tuple(r + p.int(0, 6) for r in roi)
    x = torch.randn(p.int(1, 2), 2, *size, dtype=torch.float64, generator=g)
    overlap, batch = p.pick([0.25, 0.5, 0.0]), p.int(1, 4)
    weight = 0.2 + torch.rand(roi, dtype=torch.float64, generator=g) if p.bool() else None
    process, coordinates = p.bool(), p.bool()
    where = []

    def predict(window, *spots):
        if coordinates:
            where.extend(bool(torch.equal(x[tuple(spot)][0], w)) for spot, w in zip(spots[0], window))
        return 2 * window

    options = {"overlap": overlap, "roi_weight_map": weight, "with_coord": coordinates, "mode": p.pick(["constant", "gaussian"])}
    if process:
        options["process_fn"] = lambda outputs, window, importance: (tuple(o + 1 for o in outputs), importance)
    out = sliding_window_inference(x, roi, batch, predict, **options)
    harness.feature("window", dims, weight is not None, process, coordinates)
    harness.check(all(where), "The coordinates that sliding_window_inference passes do not name the window", check="window coordinates", why="A network with position input needs the place of its window.")
    harness.check(same(out, 2 * x + process, 1e-9), "Merged windows of a network that doubles its input are not twice the image", check="weighted windows", expected=0.0, got=gap(out, 2 * x + process), why="A weighted mean of equal values is that value for every weight map.")


def mode_collapse(p, g):
    count, width = p.int(12, 30), p.int(3, 6)
    labels = torch.arange(count) % p.int(2, 3)
    x = torch.randn(count, width, generator=g) + labels[:, None]
    target = torch.randn(count + 3, width, generator=g) if p.bool() else None
    names = ["centroid_similarity", "per_class_rank", "separation", "effective_rank", "domain_shift"]
    chosen = [n for n in names if p.bool()] or names[:1]
    options = dict(labels=labels, target_embeddings=target, reduction="none")
    full = compute_embedding_collapse(x, **options)
    part = compute_embedding_collapse(x, include_indicators=chosen, **options)
    harness.feature("collapse", *chosen)
    why = "Leaving out indicators must not change the others."
    harness.check(all(k in full and (v is full[k] or same(v, full[k])) for k, v in part.items()), "compute_embedding_collapse gives other values when only some indicators are asked for", check="chosen indicators", why=why)
    keys = {"effective_rank": "effective_rank_score"}
    want = {keys.get(n, n) for n in chosen if n != "per_class_rank"}
    have = {k for k in part if not (k not in full or "class" in k)}
    harness.check(want <= set(part) and have <= want, "compute_embedding_collapse gives another set of indicators than asked for", check="indicator names", expected=sorted(want), got=sorted(part), why=why)


def mode_median(p, g):
    dims, radius = p.pick([1, 2, 3]), None
    radius = [p.int(1, 2) for _ in range(dims)]
    shape = tuple(p.int(6, 10) for _ in range(dims))
    x = torch.randn(1, 2, *shape, generator=g)
    layer, passes = MedianFilter(radius, spatial_dims=dims), p.int(1, 3)
    want = x.numpy()
    for _ in range(passes):
        want = np.stack([[median_filter(c, size=[2 * r + 1 for r in radius], mode="nearest") for c in b] for b in want])
    harness.feature("median", dims, passes)
    harness.check(same(layer(x, number_of_passes=passes), want), "MedianFilter differs from the median of the neighborhood", check="median filter", why="SciPy computes the same filter with repeated border values.")


def mode_rotation(p, g):
    order = p.pick(["XYZ", "ZYX", "xyz", "zyx", "YXZ", "zxz", "XZX", "yz", "Z"])
    angles = [round(p.int(-314, 314) / 100, 2) for _ in order]
    backend = p.pick(["numpy", "torch"])
    got = np.asarray(create_rotate(3, angles, backend=backend, rotate_order=order))[:3, :3]
    want = Rotation.from_euler(order, angles if len(order) > 1 else angles[0]).as_matrix().reshape(3, 3)
    harness.feature("rotation", order, backend)
    harness.check(same(got, want, 1e-5), "create_rotate(rotate_order=) differs from SciPy's Euler angles", check="rotation order", expected=want.tolist(), got=got.tolist(), why="The option is documented to follow the convention of SciPy.")


MODES = ["flash", "attention", "morphology", "merge", "checkpoint", "slides", "rflow", "deform", "calibration", "adversarial", "layers", "folds",
         "handlers", "synthetic", "window", "collapse", "median", "rotation"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p, generator(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
    shutil.rmtree(TMP, ignore_errors=True)
