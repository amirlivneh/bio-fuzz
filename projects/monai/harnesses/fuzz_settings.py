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
"""

import logging
import os
import shutil
import tempfile
import warnings

import numpy as np

from biofuzz import harness

os.environ.setdefault("OMP_NUM_THREADS", "1")
with harness.instrumented_imports("monai"):
    import torch
    from monai.data import CSVIterableDataset
    from monai.inferers import DiffusionInferer, LatentDiffusionInferer
    from monai.metrics import PanopticQualityMetric
    from monai.networks.nets import VoxelMorph
    from monai.networks.nets.restormer import Restormer
    from monai.networks.schedulers import DDPMScheduler
    from monai.optimizers import WarmupCosineSchedule
    from monai.transforms import (
        BoundingRect,
        CropForeground,
        GaussianSharpen,
        GaussianSmooth,
        MaskIntensity,
        RandCropByPosNegLabel,
        RandGaussianSharpen,
        RandGaussianSmooth,
    )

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
    harness.check(close(found, want, 1e-3 * max(1.0, abs(want))), "get_likelihood does not use the clip range of the scheduler", check="likelihood: clip range", expected=want, got=found, why="Sampling clips to the range of the scheduler. The likelihood clips to -1 and 1 for every scheduler, so it describes another model.", priority=harness.HIGH)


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


MODES = ["likelihood", "latent", "registration", "csv", "filters", "select", "centers", "restormer", "panoptic", "schedule"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
    shutil.rmtree(TMP, ignore_errors=True)
