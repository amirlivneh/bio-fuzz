#!/usr/bin/env python3
"""Fuzz settings of MONAI functions that no other target changes.

1. ``likelihood``: ``DiffusionInferer.get_likelihood`` follows its formula with the clip range of the scheduler.
2. ``latent``: ``LatentDiffusionInferer.get_likelihood`` equals the likelihood of the latents with the same intensity ranges.
3. ``registration``: ``VoxelMorph`` leaves the image alone for a zero field, in 2D and 3D, at full and half resolution.
4. ``csv``: ``CSVIterableDataset`` with arguments for ``read_csv`` gives the rows of the file.
5. ``filters``: random smoothing and sharpening with one possible value per axis equal the fixed transforms.
6. ``select``: ``MaskIntensity``, ``BoundingRect`` and ``CropForeground`` with another selection rule.
7. ``centers``: ``RandCropByPosNegLabel`` takes its centers from the indices that the caller gives.
8. ``restormer``: flash attention gives the output of the ordinary computation.
9. ``panoptic``: the confusion values of ``PanopticQualityMetric`` give the quality that it reports.
10. ``schedule``: a warmup schedule that resumes at a step has the learning rate of that step.
11. ``cldice``: the activation, one-hot, background and reduction settings of ``SoftclDiceLoss`` equal the same steps done first.
12. ``named_roi``: ``SpatialCropd`` with regions named by keys of the data crops what the fixed region crops.
13. ``kspace``: ``EquispacedKspaceMask`` keeps the center and whole columns, and the image is the one of the masked k-space.
14. ``arrays``: normalization and scaling with one value per channel, per pixel or per channel range vs the formula.
15. ``labelled``: ``DiceMetric`` with labels gives the mean Dice of each class under its name.
16. ``montage``: ``matshow3d`` puts every frame at its place in the grid.
17. ``weights``: ``copy_model_state`` with a prefix, a mapping, excluded names and a filter copies exactly those weights.
18. ``dropped``: ``drop_connect`` drops whole items and rescales the others.
19. ``swin``: flash attention of ``SwinUNETR`` gives the output of the ordinary computation.
20. ``box_list``: ``BoxCoder.decode`` of boxes from several images gives the boxes that were encoded.
21. ``overrides``: the overrides of a lazy ``Compose`` win over the settings of its transforms.
"""

import logging
import os
import re
import shutil
import tempfile
import warnings

import numpy as np

from biofuzz import harness

os.environ.setdefault("OMP_NUM_THREADS", "1")
with harness.instrumented_imports("monai"):
    import torch
    from monai.data import CSVIterableDataset
    from monai.apps.detection.utils.box_coder import BoxCoder
    from monai.apps.reconstruction.transforms.array import EquispacedKspaceMask
    from monai.inferers import DiffusionInferer, LatentDiffusionInferer
    from monai.losses import SoftclDiceLoss
    from monai.metrics import DiceMetric, PanopticQualityMetric
    from monai.networks.nets import SwinUNETR, VoxelMorph
    from monai.networks.nets.efficientnet import drop_connect
    from monai.networks.nets.restormer import Restormer
    from monai.networks.schedulers import DDPMScheduler
    from monai.networks.utils import copy_model_state
    from monai.optimizers import WarmupCosineSchedule
    from monai.transforms import (
        BoundingRect,
        Compose,
        CropForeground,
        Flip,
        GaussianSharpen,
        GaussianSmooth,
        MaskIntensity,
        NormalizeIntensity,
        RandCropByPosNegLabel,
        RandGaussianSharpen,
        RandGaussianSmooth,
        RandScaleIntensityFixedMean,
        ScaleIntensityFixedMean,
        SpatialCrop,
        SpatialCropd,
        Zoom,
    )
    from monai.visualize import matshow3d

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

TMP = tempfile.mkdtemp(prefix="biofuzz-settings-")
WHY = "The caller chose this setting, so the result must follow it."
NET = """class Net(torch.nn.Module):  # stands for a trained network
    def forward(self, x, timesteps=None, context=None):
        return 0.3 * x
"""


class Net(torch.nn.Module):
    def forward(self, x, timesteps=None, context=None):
        return 0.3 * x


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def image(gen, *shape):
    return np.round(gen.random(shape), 3).astype(np.float32)


def close(a, b, tol=1e-4) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True))


def mode_likelihood(p, gen):
    steps, seed = p.int(5, 30), p.int(0, 1000)
    low, high = p.pick([(-1.0, 1.0), (0.0, 1.0), (-3.0, 3.0), (-0.5, 0.5)])
    kind = p.pick(["epsilon", "sample", "v_prediction"])
    harness.code(NET, f"scheduler = DDPMScheduler({steps}, prediction_type={kind!r}, clip_sample_min={low}, clip_sample_max={high})", f"torch.manual_seed({seed})", "image = 2 * torch.rand(1, 1, 8, 8) - 1", "_, parts = DiffusionInferer(scheduler).get_likelihood(image, Net(), scheduler, save_intermediates=True, verbose=False)", "found = float(parts[0].mean())  # the first and noisiest step", "print(found)", imports=["import torch", "from monai.inferers import DiffusionInferer", "from monai.networks.schedulers import DDPMScheduler"])
    scheduler = DDPMScheduler(steps, prediction_type=kind, clip_sample_min=low, clip_sample_max=high)
    torch.manual_seed(seed)
    x = 2 * torch.rand(1, 1, 8, 8) - 1
    state = torch.get_rng_state()
    _, parts = DiffusionInferer(scheduler).get_likelihood(x, Net(), scheduler, save_intermediates=True, verbose=False)
    torch.set_rng_state(state)
    noise = torch.randn_like(x)
    t = steps - 1
    beta, total = scheduler.betas[t], scheduler.alphas_cumprod[t]
    before = scheduler.alphas_cumprod[t - 1]
    noisy = total.sqrt() * x + (1 - total).sqrt() * noise
    out = 0.3 * noisy
    start = {"epsilon": (noisy - (1 - total).sqrt() * out) / total.sqrt(), "sample": out, "v_prediction": total.sqrt() * noisy - (1 - total).sqrt() * out}[kind].clamp(low, high)
    shift = before.sqrt() * beta / (1 - total) * (x - start)  # the noisy image has the same share in both means
    want = float((0.5 * shift**2 / (beta * (1 - before) / (1 - total))).mean())
    found = float(parts[0].mean())
    harness.check(close(found, want, 1e-3 * max(1.0, abs(want))), "get_likelihood does not use the clip range of the scheduler", check="likelihood: clip range", expected=want, got=found, why="Sampling clips to the range of the scheduler. The likelihood clips to -1 and 1 for every scheduler, so it describes another model.")


class Latents(torch.nn.Module):
    def encode_stage_2_inputs(self, x):
        return x


def mode_latent(p, gen):
    seed, original, scaled = p.int(0, 1000), p.pick([(0, 255), (0, 1), (-1000, 1000)]), p.pick([(0, 1), (-1, 1)])
    harness.code(NET, "class Encoder(torch.nn.Module):  # stands for a trained autoencoder", "    def encode_stage_2_inputs(self, x):", "        return x", "", "scheduler = DDPMScheduler(10)", f"ranges = dict(original_input_range={original}, scaled_input_range={scaled})", f"torch.manual_seed({seed})", "image = torch.rand(1, 1, 8, 8)", "found = float(LatentDiffusionInferer(scheduler).get_likelihood(image, Encoder(), Net(), scheduler, verbose=False, **ranges))", "print(found)", imports=["import torch", "from monai.inferers import LatentDiffusionInferer", "from monai.networks.schedulers import DDPMScheduler"])
    scheduler = DDPMScheduler(10)
    ranges = dict(original_input_range=original, scaled_input_range=scaled)
    torch.manual_seed(seed)
    x = torch.rand(1, 1, 8, 8)
    state = torch.get_rng_state()
    found = float(LatentDiffusionInferer(scheduler).get_likelihood(x, Latents(), Net(), scheduler, verbose=False, **ranges))
    torch.set_rng_state(state)
    want = float(DiffusionInferer(scheduler).get_likelihood(x, Net(), scheduler, verbose=False, **ranges))
    harness.check(close(found, want), "LatentDiffusionInferer.get_likelihood ignores the intensity ranges", check="likelihood: latent ranges", expected=want, got=found, why="The two arguments are accepted and documented, but the result stays the same for every range.")


class Still(torch.nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.dims = dims

    def forward(self, x):
        return torch.zeros(x.shape[0], self.dims, *x.shape[2:])


def mode_registration(p, gen):
    dims, half, steps = p.pick([2, 3]), p.bool(), p.pick([0, 3, 7])
    shape = [2 * p.int(4, 8) for _ in range(dims)]
    x = torch.from_numpy(image(gen, 1, 1, *shape))
    harness.code("class Still(torch.nn.Module):  # a network that finds no motion", "    def forward(self, x):", f"        return torch.zeros(1, {dims}, *x.shape[2:])", "", f"image = torch.rand(1, 1, {', '.join(map(str, shape))})", f"warped, field = VoxelMorph(Still(), integration_steps={steps}, half_res={half}, spatial_dims={dims})(image, image)", "error = float((warped - image).abs().max())", "print(error)", imports=["import torch", "from monai.networks.nets import VoxelMorph"])
    warped, field = VoxelMorph(Still(dims), integration_steps=steps, half_res=half, spatial_dims=dims)(x, x)
    harness.check(close(warped, x) and tuple(field.shape) == (1, dims, *shape), "VoxelMorph changes an image that has no motion", check="voxelmorph: no motion", expected=0.0, got=float((warped - x).abs().max()), why=WHY)


def mode_csv(p, gen):
    sep, chunk, n = p.pick([";", "|", "\t", ","]), p.int(1, 5), p.int(2, 9)
    rows = [{"name": f"s{i}", "age": int(gen.integers(1, 90)), "score": round(float(gen.random()), 3)} for i in range(n)]
    text = sep.join(rows[0]) + "\n" + "".join(sep.join(map(str, r.values())) + "\n" for r in rows)
    path = os.path.join(TMP, "table.csv")
    with open(path, "w") as f:
        f.write(text)
    harness.code("with open('table.csv', 'w') as f:", f"    f.write({text!r})", f"found = list(CSVIterableDataset('table.csv', chunksize={chunk}, kwargs_read_csv={{'sep': {sep!r}}}))", "print(found)", imports=["from monai.data import CSVIterableDataset"])
    found = list(CSVIterableDataset(path, chunksize=chunk, kwargs_read_csv={"sep": sep}))
    harness.check(found == rows, "CSVIterableDataset gives other rows than the file holds", check="csv: arguments for read_csv", expected=rows, got=found, why=WHY)


def mode_filters(p, gen):
    x = image(gen, 1, p.int(8, 20), p.int(8, 20))
    a, b, c, d = (p.pick([0.5, 0.8, 1.2, 2.0]) for _ in range(4))
    alpha = p.pick([1.0, 5.0, 20.0])
    if p.bool():
        found = RandGaussianSmooth(sigma_x=(a, a), sigma_y=(b, b), prob=1.0)(x)
        want, name = GaussianSmooth(sigma=(a, b))(x), "RandGaussianSmooth"
    else:
        found = RandGaussianSharpen(sigma1_x=(a, a), sigma1_y=(b, b), sigma2_x=(c, c), sigma2_y=(d, d), alpha=(alpha, alpha), prob=1.0)(x)
        want, name = GaussianSharpen(sigma1=(a, b), sigma2=(c, d), alpha=alpha)(x), "RandGaussianSharpen"
    harness.note("sigmas", (a, b, c, d, alpha))
    harness.check(close(found, want), f"{name} with one possible value differs from the fixed transform", check=f"random filter: {name}", expected=np.asarray(want).tolist(), got=np.asarray(found).tolist(), why=WHY)


def mode_select(p, gen):
    shape = p.int(5, 14), p.int(5, 14)
    labels = gen.choice(4, (1, *shape), p=[0.85, 0.05, 0.05, 0.05]).astype(np.float32)
    value = p.pick([1, 2, 3])
    chosen = labels == value
    if not chosen.any():
        return
    x = image(gen, 1, *shape)
    where = np.argwhere(chosen[0])
    low, high = where.min(0), where.max(0) + 1
    masked = MaskIntensity(labels, select_fn=lambda m: m == value)(x)
    harness.note("labels", labels[0].astype(int).tolist())
    harness.check(close(masked, x * chosen), "MaskIntensity keeps other pixels than the rule selects", check="select_fn: MaskIntensity", expected=(x * chosen).tolist(), got=np.asarray(masked).tolist(), why=WHY)
    box = BoundingRect(select_fn=lambda m: m == value)(labels)
    want = [[int(low[0]), int(high[0]), int(low[1]), int(high[1])]]
    harness.check(np.asarray(box).tolist() == want, "BoundingRect surrounds other pixels than the rule selects", check="select_fn: BoundingRect", expected=want, got=np.asarray(box).tolist(), why=WHY)
    margin = p.pick([0, 0, 1])
    cropped = np.asarray(CropForeground(select_fn=lambda m: m == value, margin=margin, allow_smaller=True)(labels))
    a, b = np.maximum(low - margin, 0), np.minimum(high + margin, shape)
    harness.check(close(cropped, labels[:, a[0]:b[0], a[1]:b[1]]), "CropForeground crops another part than the rule selects", check="select_fn: CropForeground", expected=labels[:, a[0]:b[0], a[1]:b[1]].tolist(), got=cropped.tolist(), why=WHY)


def mode_centers(p, gen):
    h, w = p.int(7, 14), p.int(7, 14)
    x = torch.arange(h * w, dtype=torch.float32).reshape(1, h, w)
    inner = [r * w + c for r in range(1, h - 1) for c in range(1, w - 1)]
    fg, bg = (np.sort(gen.choice(inner, p.int(1, 4), replace=False)) for _ in range(2))
    pos, neg = p.pick([(1, 1), (1, 0), (0, 1), (3, 1)])
    crop = RandCropByPosNegLabel((3, 3), pos=pos, neg=neg, num_samples=8, fg_indices=fg, bg_indices=bg)
    crop.set_random_state(p.int(0, 1000))
    found = {int(c[0, 1, 1]) for c in crop(x, label=torch.zeros(1, h, w))}
    allowed = {int(i) for i in [*(fg if pos else []), *(bg if neg else [])]}
    harness.note("indices", (fg.tolist(), bg.tolist(), pos, neg))
    harness.check(found <= allowed, "RandCropByPosNegLabel crops around a pixel that is not in the given indices", check="crop: given indices", expected=sorted(allowed), got=sorted(found), why=WHY)


def mode_restormer(p, gen):
    options = dict(spatial_dims=2, in_channels=1, out_channels=1, dim=8, num_blocks=(1, 1), heads=(1, p.pick([1, 2])), num_refinement_blocks=1, bias=p.bool(), dual_pixel_task=False)
    torch.manual_seed(p.int(0, 1000))
    plain, flash = (Restormer(**options, flash_attention=f).eval() for f in (False, True))
    flash.load_state_dict(plain.state_dict())
    x = torch.from_numpy(image(gen, 1, 1, 16, 16))
    with torch.no_grad():
        a, b = plain(x), flash(x)
    harness.note("options", options)
    harness.check(close(a, b), "Restormer gives another output with flash attention", check="restormer: flash attention", expected=a.tolist(), got=b.tolist(), why="Flash attention is another way to compute the same result.")


def mode_panoptic(p, gen):
    size = 20
    truth, guess = np.zeros((2, 2, size, size), dtype=int)
    for target, moves in ((truth, 0), (guess, 2)):
        for number, (r, c) in enumerate([(2, 2), (2, 12), (12, 2), (12, 12)], 1):
            if target is guess and gen.random() < 0.3:
                continue
            r, c = r + int(gen.integers(0, moves + 1)), c + int(gen.integers(0, moves + 1))
            target[0, r:r + 5, c:c + 5] = number
            target[1, r:r + 5, c:c + 5] = 1 + number % 2
    maps = [torch.from_numpy(x[None].copy()) for x in (guess, truth)]
    values, table = (PanopticQualityMetric(num_classes=2, metric_name=["pq", "sq", "rq"], reduction="mean_batch", match_iou_threshold=0.5, return_confusion_matrix=c) for c in (False, True))
    values(*maps)
    table(*maps)
    tp, fp, fn, iou = np.asarray(table.aggregate(), dtype=float).T
    rq = tp / (tp + fp / 2 + fn / 2 + 1e-6)
    sq = iou / (tp + 1e-6)
    harness.note("maps", {"guess": guess.tolist(), "truth": truth.tolist()}, limit=2000)
    found = np.stack([np.asarray(v, dtype=float) for v in values.aggregate()])
    harness.check(close(found, np.stack([rq * sq, sq, rq]), 1e-3), "The panoptic quality does not follow from the confusion values", check="panoptic: confusion values", expected=np.stack([rq * sq, sq, rq]).tolist(), got=found.tolist(), why=WHY)


def mode_schedule(p, gen):
    warm, total = p.int(1, 6), p.int(10, 30)
    step, cycles, end = p.int(1, total - 1), p.pick([0.5, 1.5]), p.pick([0.0, 1e-3])
    rate = 0.1
    weight = [torch.nn.Parameter(torch.zeros(1))]
    options = dict(warmup_steps=warm, t_total=total, end_lr=end, cycles=cycles)
    first = torch.optim.SGD(weight, rate)
    schedule = WarmupCosineSchedule(first, **options)
    for _ in range(step):
        first.step()
        schedule.step()
    second = torch.optim.SGD([{"params": weight, "initial_lr": rate}], rate)
    again = WarmupCosineSchedule(second, last_epoch=step - 1, **options)
    harness.note("options", {**options, "step": step})
    harness.check(close(again.get_last_lr(), schedule.get_last_lr(), 1e-6), "A resumed warmup schedule has another learning rate", check="warmup: resumed", expected=schedule.get_last_lr(), got=again.get_last_lr(), why=WHY)


def mode_cldice(p, gen):
    dims = p.pick([2, 3])
    n, classes = p.int(1, 3), p.int(2, 3)
    shape = [p.int(6, 9) for _ in range(dims)]
    raw = torch.from_numpy(np.round(gen.normal(0, 2, (n, classes, *shape)), 3).astype(np.float32))
    labels = torch.from_numpy(gen.integers(0, classes, (n, 1, *shape)))
    hot = torch.nn.functional.one_hot(labels[:, 0], classes).movedim(-1, 1).float()
    act, onehot, background, reduction = p.pick(["sigmoid", "softmax", "other"]), p.bool(), p.bool(), p.pick(["mean", "sum", "none"])
    options = dict(iter_=p.int(1, 3), to_onehot_y=onehot, include_background=background, reduction=reduction)
    options |= {"sigmoid": dict(sigmoid=True), "softmax": dict(softmax=True), "other": dict(other_act=torch.sigmoid)}[act]
    found = SoftclDiceLoss(**options)(raw, labels if onehot else hot)
    first = raw.softmax(1) if act == "softmax" else raw.sigmoid()
    skip = 0 if background else 1
    plain = SoftclDiceLoss(iter_=options["iter_"], reduction="none")
    each = torch.stack([plain(first[i:i + 1, skip:], hot[i:i + 1, skip:]).reshape(()) for i in range(n)])
    want = {"mean": each.mean(), "sum": each.sum(), "none": each}[reduction]
    harness.note("options", {k: str(v) for k, v in options.items()})
    harness.check(close(found.reshape(want.shape), want), "SoftclDiceLoss with a setting differs from the same step done first", check=f"SoftclDiceLoss: settings ({act}, {reduction})", expected=want.tolist(), got=found.tolist(), why=WHY)


def mode_named_roi(p, gen):
    dims = p.pick([2, 3])
    shape = [p.int(5, 10) for _ in range(dims)]
    x = torch.from_numpy(image(gen, p.int(1, 2), *shape))
    low = [p.int(0, s - 2) for s in shape]
    high = [p.int(a + 1, s) for a, s in zip(low, shape)]
    wrap = p.pick([list, tuple, np.array, torch.tensor])
    data = {"image": x, "seg": x + 1}
    if p.bool():
        fixed, named = dict(roi_start=low, roi_end=high), dict(roi_start="low", roi_end="high")
        data |= {"low": wrap(low), "high": wrap(high)}
    else:
        centre, size = [(a + b) // 2 for a, b in zip(low, high)], [b - a for a, b in zip(low, high)]
        fixed, named = dict(roi_center=centre, roi_size=size), dict(roi_center="centre", roi_size="size")
        data |= {"centre": wrap(centre), "size": wrap(size)}
        if p.bool():
            named["roi_size"] = size
    found = SpatialCropd(["image", "seg"], **named)(data)
    want = SpatialCrop(**fixed)(x)
    harness.note("region", fixed)
    harness.check(close(found["image"], want) and close(found["seg"], want + 1), "SpatialCropd with a named region crops another part than the fixed region", check="SpatialCropd: region by key", expected=list(want.shape), got=list(found["image"].shape), why=WHY)


def mode_kspace(p, gen):
    coils, h, w = p.int(1, 3), 2 * p.int(4, 8), 2 * p.int(8, 20)
    parts = gen.normal(0, 1, (coils, h, w, 2)).astype(np.float32)
    k = parts[..., 0] + 1j * parts[..., 1]
    fraction, speed = p.pick([(0.1, 4), (0.2, 3), (0.08, 8), (0.25, 2)])
    low = int(round(w * fraction))
    if low * speed >= w:
        return  # the center alone holds more columns than the acceleration allows
    seed = p.int(0, 1000)
    mask = EquispacedKspaceMask(center_fractions=[fraction], accelerations=[speed], spatial_dims=2, is_complex=True)
    mask.set_random_state(seed)
    harness.code(f"k = np.random.default_rng(0).normal(0, 1, ({coils}, {h}, {w}, 2)) @ [1, 1j]", f"mask = EquispacedKspaceMask(center_fractions=[{fraction}], accelerations=[{speed}], spatial_dims=2, is_complex=True)", f"mask.set_random_state({seed})", "masked, image = mask(k)", "print(mask.mask.ravel())", imports=["import numpy as np", "from monai.apps.reconstruction.transforms.array import EquispacedKspaceMask"])
    masked, found = mask(k)
    columns = np.asarray(mask.mask).ravel()
    pad = (w - low + 1) // 2
    harness.check(columns.size == w and set(columns) <= {0.0, 1.0} and bool(columns[pad:pad + low].all()), "EquispacedKspaceMask drops a column of the center", check="EquispacedKspaceMask: center", expected=low, got=columns.tolist(), why=WHY)
    harness.check(close(masked, parts * columns[None, None, :, None]), "EquispacedKspaceMask changes the samples that it keeps", check="EquispacedKspaceMask: samples", expected=None, got=None, why=WHY)
    kept = k * columns
    coil = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kept, (1, 2)), norm="ortho"), (1, 2))
    want = np.sqrt((np.abs(coil) ** 2).sum(0))
    harness.check(close(np.asarray(found).reshape(want.shape), want, 1e-3), "the image of EquispacedKspaceMask is not that of the masked k-space", check="EquispacedKspaceMask: image", expected=want.tolist(), got=np.asarray(found).tolist(), why=WHY)


def mode_arrays(p, gen):
    channels, shape = p.int(1, 3), (p.int(3, 6), p.int(3, 6))
    x = image(gen, channels, *shape) * 10 + 1
    x[:, 0] = 0
    given = x.copy()  # the transform may write into its input, which another target checks
    kind = p.pick(["per channel", "per pixel", "fixed mean", "random"])
    if kind in ("per channel", "per pixel"):
        nonzero = p.bool()
        size = (channels,) if kind == "per channel" else (channels, *shape)
        sub, div = np.round(gen.uniform(0, 5, size), 2).astype(np.float32), np.round(gen.uniform(0.5, 4, size), 2).astype(np.float32)
        if kind == "per channel":
            found = NormalizeIntensity(subtrahend=sub, divisor=div, nonzero=nonzero, channel_wise=True)(given)
            sub, div = sub[:, None, None], div[:, None, None]
        else:
            found = NormalizeIntensity(subtrahend=sub, divisor=div, nonzero=nonzero, channel_wise=p.bool())(given)
        want = np.where(x != 0, (x - sub) / div, x) if nonzero else (x - sub) / div
        harness.note("settings", dict(nonzero=nonzero, kind=kind))
        name = "NormalizeIntensity"
    else:
        keep, clip, apart = p.bool(), p.bool(), p.bool()
        factor = p.pick([0.5, -0.3, 1.0])
        axes = (1, 2) if apart else None
        mean = x.mean(axis=axes, keepdims=True) if keep else 0.0
        want = (x - mean) * (1 + factor)
        if clip:
            want = np.clip(want, x.min(axis=axes, keepdims=True), x.max(axis=axes, keepdims=True))
        want = want + mean if not clip else None
        settings = dict(fixed_mean=keep, preserve_range=clip, channel_wise=apart)
        plain = ScaleIntensityFixedMean(factor=factor, **settings)(given)
        found = RandScaleIntensityFixedMean(prob=1.0, factors=(factor, factor), **settings)(x.copy()) if kind == "random" else plain
        if want is None:  # the documentation leaves the order of clipping and adding the mean open
            want = plain
        harness.note("settings", {**settings, "factor": factor, "kind": kind})
        name = "RandScaleIntensityFixedMean" if kind == "random" else "ScaleIntensityFixedMean"
    harness.check(close(found, want, 1e-3), f"{name} differs from its formula", check=f"{name}: settings", expected=np.asarray(want).tolist(), got=np.asarray(found).tolist(), why=WHY)


def mode_labelled(p, gen):
    n, classes = p.int(1, 3), p.int(2, 4)
    shape = (p.int(4, 8), p.int(4, 8))
    guess, truth = (gen.integers(0, classes, (n, *shape)) for _ in range(2))
    background = p.bool()
    first = 0 if background else 1
    names = [f"organ {c}" for c in range(first, classes)]
    given = p.pick([True, names])
    counts = p.bool()
    scores = np.array([[2 * ((g == c) & (t == c)).sum() / max((g == c).sum() + (t == c).sum(), 1) if (t == c).any() else np.nan for c in range(first, classes)] for g, t in zip(guess, truth)])
    metric = DiceMetric(include_background=background, reduction="mean_batch", get_not_nans=counts, num_classes=classes, return_with_label=given)
    metric(torch.from_numpy(guess[:, None]), torch.from_numpy(truth[:, None]))
    got = metric.aggregate()
    got = got[0] if counts else got
    keys = names if given is not True else [f"label_{c}" for c in range(first, classes)]
    want = {k: round(float(np.nanmean(s)) if not np.isnan(s).all() else 0.0, 4) for k, s in zip(keys, scores.T)}
    harness.note("maps", {"guess": guess.tolist(), "truth": truth.tolist()}, limit=2000)
    harness.check(list(got) == list(want) and close(list(got.values()), list(want.values()), 2e-4), "DiceMetric gives another score under the name of a class", check="DiceMetric: return_with_label", expected=want, got=got, why=WHY)


def mode_montage(p, gen):
    from matplotlib import pyplot as plt

    color, n = p.bool(), p.int(1, 7)
    h, w, margin, every, fill = p.int(2, 4), p.int(2, 4), p.int(0, 2), p.int(1, 3), p.pick([0.0, 9.0])
    per_row = p.pick([None, 1, 2, 3])
    frames = image(gen, n, h, w, 3) if color else image(gen, n, h, w)
    volume = np.moveaxis(frames, -1, 0) if color else frames
    fig = plt.figure() if p.bool() else plt.figure().add_subplot(111) if p.bool() else None
    options = dict(every_n=every, frames_per_row=per_row, margin=margin, fill_value=fill)
    if color:
        options |= dict(channel_dim=0)
    _, grid = matshow3d(volume, fig=fig, title=p.pick([None, "frames"]), figsize=p.pick([None, (2, 2)]), **options)
    plt.close("all")
    harness.note("settings", {**options, "shape": list(volume.shape)})
    shown = frames[::every]
    cols = min(len(shown), per_row or int(np.ceil(np.sqrt(len(shown)))))
    for i, frame in enumerate(shown):
        top, left = i // cols * (h + 2 * margin) + margin, i % cols * (w + 2 * margin) + margin
        part = grid[top:top + h, left:left + w]
        harness.check(close(part, frame), "matshow3d shows a frame at another place", check="matshow3d: frames", expected=frame.tolist(), got=np.asarray(part).tolist(), why=WHY)


def mode_weights(p, gen):
    names = ["conv.weight", "conv.bias", "norm.weight", "head.weight"]
    shapes = {k: (p.int(1, 3),) for k in names}
    prefix = p.pick(["", "", "module."])
    target = {prefix + k: torch.zeros(s) for k, s in shapes.items()} | {"extra.weight": torch.zeros(2)}
    source = {k: torch.full(s, float(i + 1)) for i, (k, s) in enumerate(shapes.items())} | {"old.weight": torch.full((2,), 9.0)}
    if p.int(0, 2) == 0:
        source["head.weight"] = torch.full((7,), 5.0)  # another shape is not copied
    skip = p.pick([None, "conv", r"\.bias$", "head"]) if not prefix else None  # net_utils excludes names behind a prefix
    mapping = {"old.weight": "extra.weight"} if not prefix and p.bool() else None
    rename = (lambda k, v: ("extra.weight", v + 1) if k == "old.weight" else None) if not mapping and p.bool() else None
    want = {k: v.clone() for k, v in target.items()}
    for k, v in source.items():
        if prefix + k in want and want[prefix + k].shape == v.shape and not (skip and re.search(skip, prefix + k)):
            want[prefix + k] = v
    if mapping or rename:
        want["extra.weight"] = source["old.weight"] + (1 if rename else 0)
    harness.code(f"target = {{{', '.join(f'{k!r}: torch.zeros({tuple(v.shape)})' for k, v in target.items())}}}",
                 f"source = {{{', '.join(f'{k!r}: torch.full({tuple(v.shape)}, {float(v[0])})' for k, v in source.items())}}}",
                 f"state, changed, unchanged = copy_model_state(target, source, dst_prefix={prefix!r}, exclude_vars={skip!r}, mapping={mapping}{', filter_func=lambda k, v: (' + repr('extra.weight') + ', v + 1) if k == ' + repr('old.weight') + ' else None' if rename else ''})",
                 "print(state, changed, unchanged)", imports=["import torch", "from monai.networks.utils import copy_model_state"])
    state, changed, unchanged = copy_model_state(target, source, dst_prefix=prefix, exclude_vars=skip, mapping=mapping, filter_func=rename)
    want_changed = sorted(k for k in want if not torch.equal(want[k], target[k]))
    harness.check(sorted(changed) == want_changed and sorted(unchanged) == sorted(set(want) - set(want_changed)), "copy_model_state reports other weights as changed", check="copy_model_state: changed weights", expected=want_changed, got=changed, why="Loading pretrained weights must touch exactly the layers that the caller chose.")
    harness.check(all(torch.equal(state[k], v) for k, v in want.items()) and len(state) == len(want), "copy_model_state gives a weight another value", check="copy_model_state: values", expected={k: v.tolist() for k, v in want.items()}, got={k: v.tolist() for k, v in state.items()}, why=WHY)


def mode_dropped(p, gen):
    x = torch.from_numpy(image(gen, p.int(1, 6), 2, 3, *([3] if p.bool() else []))) + 1
    rate = p.pick([0.0, 0.2, 0.5, 0.9])
    torch.manual_seed(p.int(0, 1000))
    found = drop_connect(x, rate, True)
    harness.note("rate", rate)
    fine = all(bool((f == 0).all()) or close(f, i / (1 - rate)) for f, i in zip(found, x))
    harness.check(fine and (rate > 0 or close(found, x)), "drop_connect does not drop whole items or rescale the others", check="drop_connect: items", expected=(x / (1 - rate)).tolist(), got=found.tolist(), why=WHY)
    harness.check(close(drop_connect(x, rate, False), x), "drop_connect changes the input in evaluation mode", check="drop_connect: evaluation", expected=x.tolist(), got=None, why=WHY)


NETS = {}


def mode_swin(p, gen):
    dims, second = p.pick([2, 3]), p.bool()
    key = (dims, second)
    if key not in NETS:
        torch.manual_seed(3)
        pair = [SwinUNETR(in_channels=1, out_channels=2, spatial_dims=dims, feature_size=12, depths=(2, 1, 1, 1), num_heads=(2, 2, 2, 2), window_size=p.pick([4]), use_v2=second, use_flash_attention=f).eval() for f in (False, True)]
        pair[1].load_state_dict(pair[0].state_dict())
        NETS[key] = pair
    plain, flash = NETS[key]
    x = torch.from_numpy(image(gen, p.int(1, 2), 1, *([64, 32] if dims == 2 else [64, 32, 32])))
    with torch.no_grad():
        a, b = plain(x), flash(x)
    harness.note("options", dict(spatial_dims=dims, use_v2=second, shape=list(x.shape)))
    harness.check(close(a, b, 1e-3), "SwinUNETR gives another output with flash attention", check="SwinUNETR: flash attention", expected=0.0, got=float((a - b).abs().max()), why="Flash attention is another way to compute the same result.")


def mode_box_list(p, gen):
    dims = p.pick([2, 3])
    counts = [p.int(0, 3) for _ in range(p.int(1, 3))]
    if not sum(counts):
        return

    def boxes(n):
        low = np.round(gen.uniform(0, 50, (n, dims)), 1)
        return torch.from_numpy(np.concatenate([low, low + np.round(gen.uniform(2, 30, (n, dims)), 1)], axis=1).astype(np.float32))

    truth, anchors = [boxes(n) for n in counts], [boxes(n) for n in counts]
    coder = BoxCoder(weights=p.pick([(1.0,) * 2 * dims, (10.0,) * dims + (5.0,) * dims]))
    codes = torch.cat(coder.encode(truth, anchors))
    found = coder.decode(codes, anchors)
    harness.note("boxes", {"truth": [t.tolist() for t in truth], "anchors": [a.tolist() for a in anchors]})
    want = torch.cat(truth)[:, None]
    harness.check(close(found, want, 1e-2), "BoxCoder.decode gives other boxes than those that were encoded", check="BoxCoder: decode of several images", expected=want.tolist(), got=found.tolist(), why=WHY)


def mode_overrides(p, gen):
    x = torch.from_numpy(image(gen, 1, p.int(5, 9), p.int(5, 9)))
    mode, padding = p.pick(["nearest", "bilinear"]), p.pick(["zeros", "border"])
    factor, axis = p.pick([1.5, 2.0, 0.5]), p.pick([0, 1])
    other = "nearest" if mode == "bilinear" else "bilinear"

    def chain(m, pad):
        return [Zoom(factor, mode=m, padding_mode=pad, keep_size=False), Flip(axis)]

    overrides = {"mode": mode, "padding_mode": padding, "dtype": torch.float64}
    want = Compose(chain(mode, padding), lazy=True, overrides=overrides)(x)
    if p.bool():
        overrides["device"] = torch.device("cpu")
    found = Compose(chain(other, "border" if padding == "zeros" else "zeros"), lazy=True, overrides=overrides)(x)
    harness.note("overrides", {k: str(v) for k, v in overrides.items()} | {"zoom": factor, "flip": axis, "shape": list(x.shape)})
    harness.check(close(found, want), "the overrides of a lazy Compose do not win over the settings of its transforms", check="Compose: overrides", expected=want.tolist(), got=found.tolist(), why=WHY)


MODES = ["likelihood", "latent", "registration", "csv", "filters", "select", "centers", "restormer", "panoptic", "schedule"]
MODES += ["cldice", "named_roi", "kspace", "arrays", "labelled", "montage", "weights", "dropped", "swin", "box_list", "overrides"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
    shutil.rmtree(TMP, ignore_errors=True)
