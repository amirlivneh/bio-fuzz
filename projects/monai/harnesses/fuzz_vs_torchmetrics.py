#!/usr/bin/env python3
"""Fuzz MONAI's metrics against TorchMetrics.

``metrics`` compares Dice, IoU, distances and binary ROC AUC with their definitions. This target
covers the metrics and the averaging that it leaves out. Both libraries get the same tensors and
settings. TorchMetrics returns 0 where a ratio is 0/0 and MONAI returns NaN, so those are left out.

1. ``ConfusionMatrixMetric`` and ``FBetaScore`` per class, and with counts pooled over the batch, vs
   the ``binary_*`` functions (sensitivity, specificity, precision, F-score, Matthews...).
2. ``GeneralizedDiceScore`` (weight types, per class or summed) vs ``generalized_dice_score``, and
   ``DiceMetric`` on label maps (``num_classes``) vs ``dice_score(input_format="index")``.
3. ``MSEMetric``, ``MAEMetric``, ``RMSEMetric``, ``MAPEMetric`` and ``PSNRMetric`` per image.
4. ``SSIMMetric`` (Gaussian and uniform windows, 2-D and 3-D) vs the SSIM map of TorchMetrics without
   its padded border, and ``MultiScaleSSIMMetric`` vs the same maps combined over the scales.
5. ``ROCAUCMetric`` and ``AveragePrecisionMetric`` with every kind of averaging over the classes.
6. ``CalibrationErrorMetric`` (expected and maximum) vs ``binary_calibration_error``. Probabilities on
   a bin edge have their own check, because the libraries document the side that they fall on.
7. ``PanopticQualityMetric`` on instance maps vs the "thing" class of ``PanopticQuality``.
8. ``FIDMetric`` on feature vectors vs the Frechet distance of TorchMetrics.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    from monai import metrics as M

import warnings  # noqa: E402

import torchmetrics.functional.classification as C  # noqa: E402
import torchmetrics.functional.image as I  # noqa: E402,E741
import torchmetrics.functional.regression as R  # noqa: E402
import torchmetrics.functional.segmentation as S  # noqa: E402
from torchmetrics.detection import PanopticQuality  # noqa: E402
from torchmetrics.image.fid import _compute_fid  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

IMPORTS = ["import numpy as np", "import torch", "from monai import metrics as M"]
WHY = "Papers and model selection rest on these numbers, and readers compare them with numbers from other tools."


def equal(got, want, tol=1e-4):
    g, w = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    return g.shape == w.shape and bool(np.allclose(g, w, rtol=tol, atol=tol, equal_nan=True))


def confusion(p):
    b, c, side = p.int(1, 3), p.int(1, 3), p.int(1, 6)
    seed, on = p.int(0, 2**31 - 1), p.pick([0.5, 0.1, 0.9])
    make = f"rng = np.random.default_rng({seed}); y_pred, y = (torch.from_numpy((rng.random(({b}, {c}, {side}, {side})) < {on}).astype(np.float32)) for _ in range(2))"
    rng = np.random.default_rng(seed)
    pred, y = (torch.from_numpy((rng.random((b, c, side, side)) < on).astype(np.float32)) for _ in range(2))
    names = {"sensitivity": C.binary_recall, "specificity": C.binary_specificity, "precision": C.binary_precision, "negative predictive value": C.binary_negative_predictive_value,
             "accuracy": C.binary_accuracy, "f1 score": C.binary_f1_score, "threat score": C.binary_jaccard_index, "matthews correlation coefficient": C.binary_matthews_corrcoef, "f-beta": None}
    name = p.pick(list(names))
    background = p.bool() or c == 1
    pooled = p.bool()
    first = 0 if background else 1
    reduction = "sum_batch" if pooled else "none"
    if name == "f-beta":
        beta = p.pick([0.5, 1.0, 2.0])
        text = f"M.FBetaScore(beta={beta}, include_background={background}, reduction={reduction!r})"
        metric = M.FBetaScore(beta=beta, include_background=background, reduction=reduction)
        ref = lambda a, t: C.binary_fbeta_score(a, t, beta=beta)  # noqa: E731
    else:
        text = f"M.ConfusionMatrixMetric(metric_name={name!r}, include_background={background}, compute_sample={not pooled}, reduction={reduction!r})"
        metric = M.ConfusionMatrixMetric(metric_name=name, include_background=background, compute_sample=not pooled, reduction=reduction)
        ref = names[name]
    harness.note("metric", text)
    harness.note("data", f"{b} images, {c} classes, {side} x {side}, {on:.0%} of the pixels on")
    harness.code(make, f"m = {text}; m(y_pred, y); print(m.aggregate())", f"# TorchMetrics: {getattr(ref, '__name__', 'binary_fbeta_score')} of each class", imports=IMPORTS)
    metric(pred, y)
    got = metric.aggregate()
    got = (got[0] if isinstance(got, (list, tuple)) else got).numpy()
    a, t = pred[:, first:].int(), y[:, first:].int()
    if pooled:
        a, t = a.transpose(0, 1).flatten(1)[None], t.transpose(0, 1).flatten(1)[None]
        got = got.reshape(1, -1)
    want = np.array([[float(ref(a[i, j].flatten(), t[i, j].flatten())) for j in range(a.shape[1])] for i in range(a.shape[0])])
    harness.check(got.shape == want.shape and equal(np.where(np.isnan(got), want, got), want), f"{name} differs from TorchMetrics",
                  check=f"{name} vs TorchMetrics{' (pooled)' if pooled else ''}", expected=want, got=got, why=WHY)


def overlap(p):
    b, c, side, seed = p.int(1, 3), p.int(2, 4), p.int(2, 6), p.int(0, 2**31 - 1)
    rng = np.random.default_rng(seed)
    lp, lt = (torch.from_numpy(rng.integers(0, c, (b, side, side))) for _ in range(2))
    make = f"rng = np.random.default_rng({seed}); lp, lt = (torch.from_numpy(rng.integers(0, {c}, ({b}, {side}, {side}))) for _ in range(2))"
    one = lambda x: torch.nn.functional.one_hot(x, c).movedim(-1, 1).float()  # noqa: E731
    pred, y = one(lp), one(lt)
    background = p.bool()
    first = 0 if background else 1
    present = y[:, first:].flatten(2).any(-1)
    if not present.all():
        return  # the libraries weight or skip a class that is not in the ground truth differently
    harness.note("data", f"{b} label maps, {c} classes, {side} x {side}")
    harness.code(make, f"y_pred, y = (torch.nn.functional.one_hot(x, {c}).movedim(-1, 1).float() for x in (lp, lt))", imports=IMPORTS + ["import torchmetrics.functional.segmentation as S"])
    if p.bool():
        weight, total = p.pick(["square", "simple", "uniform"]), p.bool()
        text = f"M.compute_generalized_dice(y_pred, y, include_background={background}, weight_type={weight!r}, sum_over_classes={total})"
        other = f"S.generalized_dice_score(y_pred.int(), y.int(), {c}, include_background={background}, per_class={not total}, weight_type={weight.replace('uniform', 'linear')!r})"
        got = M.compute_generalized_dice(pred, y, include_background=background, weight_type=weight, sum_over_classes=total)
        want = S.generalized_dice_score(pred.int(), y.int(), c, include_background=background, per_class=not total, weight_type=weight.replace("uniform", "linear"))
        got, want, name = got.reshape(b, -1), want.reshape(b, -1), "generalized Dice"
    else:
        text = f"M.DiceMetric(include_background={background}, reduction='none', num_classes={c})(lp[:, None], lt[:, None])"
        other = f"S.dice_score(lp, lt, {c}, include_background={background}, average='none', input_format='index')"
        got = M.DiceMetric(include_background=background, reduction="none", num_classes=c)(lp[:, None], lt[:, None])
        want = S.dice_score(lp, lt, c, include_background=background, average="none", input_format="index")
        name = "Dice of label maps"
    harness.note("metric", text)
    harness.code(f"print({text})", f"print({other})")
    harness.check(equal(got, want), f"{name} differs from TorchMetrics", check=f"{name} vs TorchMetrics", expected=want, got=got, why=WHY)


def regression(p):
    b, ch, nd, seed = p.int(1, 3), p.int(1, 2), p.pick([2, 3]), p.int(0, 2**31 - 1)
    shape = [b, ch, *[p.int(1, 6) for _ in range(nd)]]
    rng = np.random.default_rng(seed)
    pred, y = (torch.from_numpy(rng.uniform(1, 5, shape).astype(np.float32)) for _ in range(2))
    top = p.pick([1.0, 5.0, 255.0])
    refs = {"MSEMetric()": ("mean_squared_error", R.mean_squared_error), "MAEMetric()": ("mean_absolute_error", R.mean_absolute_error),
            "RMSEMetric()": ("mean_squared_error(squared=False)", lambda a, t: R.mean_squared_error(a, t, squared=False)),
            "MAPEMetric()": ("100 * mean_absolute_percentage_error", lambda a, t: 100 * R.mean_absolute_percentage_error(a, t)),
            f"PSNRMetric(max_val={top})": ("peak_signal_noise_ratio", lambda a, t: I.peak_signal_noise_ratio(a, t, data_range=top))}
    text = p.pick(list(refs))
    name, fn = refs[text]
    harness.note("metric", f"{text} on images of shape {shape}")
    harness.code(f"rng = np.random.default_rng({seed}); y_pred, y = (torch.from_numpy(rng.uniform(1, 5, {shape}).astype(np.float32)) for _ in range(2))",
                 f"print(M.{text}(y_pred, y))  # TorchMetrics, per image: {name}", imports=IMPORTS)
    got = eval("M." + text)(pred, y)
    want = [[float(fn(pred[i].flatten(), y[i].flatten()))] for i in range(b)]
    harness.check(equal(got, want), f"{text.split('(')[0]} differs from TorchMetrics", check=f"{text.split('(')[0]} vs TorchMetrics", expected=want, got=got, why=WHY)


def ssim(p):
    nd, b, ch, seed = p.pick([2, 3]), p.int(1, 2), p.int(1, 2), p.int(0, 2**31 - 1)
    # TorchMetrics derives the size of a Gaussian window from sigma; these pairs agree.
    kernel = p.pick(["gaussian", "uniform"])
    sigma, win = p.pick([(0.4, 3), (0.5, 5), (1.0, 7 + 2)]) if kernel == "gaussian" else (1.5, p.pick([3, 5, 7]))
    scales = p.pick([1, 1, 2, 3])
    low = win * 2 ** (scales - 1)  # the window still fits at the coarsest scale
    if nd == 3 and low > 20:
        return
    shape = [b, ch, *[low + p.int(0, 6) for _ in range(nd)]]
    top, k1, k2 = p.pick([1.0, 255.0]), p.pick([0.01, 0.05]), p.pick([0.03, 0.1])
    rng = np.random.default_rng(seed)
    y = rng.random(shape)
    pred = (y + p.pick([0.05, 0.3]) * rng.random(shape)) * top
    pred, y = torch.from_numpy(pred.astype(np.float32)), torch.from_numpy((y * top).astype(np.float32))
    common = f"spatial_dims={nd}, data_range={top}, kernel_type={kernel!r}, k1={k1}, k2={k2}, kernel_sigma={sigma}"
    weights = {1: None, 2: (0.4, 0.6), 3: (0.2, 0.3, 0.5)}[scales]
    text = f"SSIMMetric({common}, win_size={win})" if scales == 1 else f"MultiScaleSSIMMetric({common}, kernel_size={win}, weights={weights})"
    harness.note("metric", f"{text} on images of shape {shape}")
    harness.code(f"y_pred = torch.tensor({np.round(pred.numpy(), 4).tolist() if pred.numel() <= 200 else '...'})" if pred.numel() <= 200 else f"# random images of shape {shape}, seed {seed}",
                 f"m = M.{text}", f"# TorchMetrics: structural_similarity_index_measure(gaussian_kernel={kernel == 'gaussian'}, sigma={sigma}, kernel_size={win}, return_full_image=True), border removed", imports=IMPORTS)
    got = eval("M." + text)(pred, y).reshape(-1)
    pad = (win - 1) // 2
    inner = (slice(None), slice(None), *[slice(pad, -pad)] * nd)
    kw = dict(gaussian_kernel=kernel == "gaussian", sigma=sigma, kernel_size=win, data_range=top, reduction="none", k1=k1, k2=k2)
    pool = torch.nn.functional.avg_pool2d if nd == 2 else torch.nn.functional.avg_pool3d
    want, a, t = torch.ones(b), pred, y
    for s in range(scales):
        value = I.structural_similarity_index_measure(a, t, return_full_image=True, **kw)[1][inner].flatten(1).mean(1)
        if s < scales - 1:
            value = I.structural_similarity_index_measure(a, t, return_contrast_sensitivity=True, **kw)[1]
            a, t = pool(a, 2), pool(t, 2)
        want = want * (torch.relu(value) ** weights[s] if weights else value)
    name = "SSIMMetric" if scales == 1 else "MultiScaleSSIMMetric"
    harness.check(equal(got, want, 2e-3), f"{name} differs from TorchMetrics on the part of the image where the window fits",
                  check=f"{name} vs TorchMetrics ({nd}-D, {kernel})", expected=want, got=got, why=WHY)


def ranking(p):
    n, c, seed = p.int(3, 30), p.int(2, 4), p.int(0, 2**31 - 1)
    ties = p.bool()
    make = f"rng = np.random.default_rng({seed}); y_pred = torch.from_numpy(rng.integers(0, {5 if ties else 10**6}, ({n}, {c})) / {5 if ties else 10**6}); y = torch.from_numpy(rng.integers(0, 2, ({n}, {c})))"
    ns = {"np": np, "torch": torch}
    exec(make, ns)
    pred, y = ns["y_pred"], ns["y"]
    average = harness.setting("average", p.pick(["macro", "weighted", "micro", "none"]), "macro")
    if any(y[:, j].min() == y[:, j].max() for j in range(c)):
        return  # undefined for a class with one kind of label
    which = p.pick(["roc_auc", "average_precision"])
    ref = C.multilabel_auroc if which == "roc_auc" else C.multilabel_average_precision
    cls = "ROCAUCMetric" if which == "roc_auc" else "AveragePrecisionMetric"
    harness.note("metric", f"compute_{which}(average={average!r}), {n} samples, {c} classes{', tied scores' if ties else ''}")
    harness.code(make, f"print(M.compute_{which}(y_pred, y, average={average!r}))", f"print(C.{ref.__name__}(y_pred, y, num_labels={c}, average={average!r}))",
                 imports=IMPORTS + ["import torchmetrics.functional.classification as C"])
    got = getattr(M, f"compute_{which}")(pred, y, average=average)
    want = ref(pred, y, num_labels=c, average=average)
    harness.check(equal(got, want), f"compute_{which} (average={average!r}) differs from TorchMetrics", check=f"{which} {average} vs TorchMetrics", expected=want, got=got, why=WHY)
    m = getattr(M, cls)(average=average)
    cut = p.int(1, n - 1)
    m([*pred[:cut]], [*y[:cut]])
    m([*pred[cut:]], [*y[cut:]])
    harness.check(equal(m.aggregate(), want), f"{cls} fed in two batches differs from TorchMetrics", check=f"{cls} {average} vs TorchMetrics", expected=want, got=m.aggregate(), why=WHY)


def calibration(p):
    n, seed, bins = p.int(1, 40), p.int(0, 2**31 - 1), harness.setting("num_bins", p.pick([20, 2, 4, 5, 10]), 20)
    edges = p.bool()
    draw = f"rng.integers(0, {bins} + 1, {n}) / {bins}" if edges else f"rng.random({n})"
    make = f"rng = np.random.default_rng({seed}); y_pred = torch.from_numpy(({draw}).astype(np.float32))[None, None]; y = torch.from_numpy(rng.integers(0, 2, {n}))[None, None]"
    ns = {"np": np, "torch": torch}
    exec(make, ns)
    pred, y = ns["y_pred"], ns["y"]
    if not edges and (np.abs(pred.numpy() * bins - np.round(pred.numpy() * bins)) < 1e-4).any():
        return
    kind = harness.setting("calibration_reduction", p.pick(["expected", "maximum"]), "expected")
    norm = {"expected": "l1", "maximum": "max"}[kind]
    harness.note("metric", f"CalibrationErrorMetric(num_bins={bins}, calibration_reduction={kind!r}), {n} voxels{', probabilities on the bin edges' if edges else ''}")
    harness.note("y_pred", np.round(pred.numpy().ravel(), 4).tolist())
    harness.code(make, f"print(M.CalibrationErrorMetric(num_bins={bins}, calibration_reduction={kind!r})(y_pred, y))", f"print(C.binary_calibration_error(y_pred.flatten(), y.flatten(), n_bins={bins}, norm={norm!r}))",
                 imports=IMPORTS + ["import torchmetrics.functional.classification as C"])
    got = M.CalibrationErrorMetric(num_bins=bins, calibration_reduction=kind)(pred, y).reshape(-1)
    want = C.binary_calibration_error(pred.flatten(), y.flatten(), n_bins=bins, norm=norm).reshape(-1)
    if edges:
        # Documented by MONAI for right=False: a bin includes its left edge and excludes its right one.
        x, t = pred.numpy().ravel().astype(float), y.numpy().ravel()
        cell = np.minimum(np.round(x * bins).astype(int), bins - 1)
        gaps = [(abs(x[cell == k].mean() - t[cell == k].mean()), (cell == k).mean()) for k in np.unique(cell)]
        want = np.array([sum(g * w for g, w in gaps) if kind == "expected" else max(g for g, _ in gaps)])
        harness.check(equal(got, want), "CalibrationErrorMetric puts a probability on a bin edge into the bin below, although the documentation says that bins include their left edge",
                      check="calibration bin edges", expected=want, got=got, priority=harness.LOW,
                      why="Probabilities such as 0.5 or 0.1 lie on an edge, so the reported calibration error changes.")
        return
    harness.check(equal(got, want), f"CalibrationErrorMetric ({kind}) differs from TorchMetrics", check=f"calibration {kind} vs TorchMetrics", expected=want, got=got, why=WHY)


def panoptic(p):
    side, seed, k = p.int(2, 9), p.int(0, 2**31 - 1), p.int(1, 4)
    drop = p.pick([0.0, 0.1, 0.4])
    make = (f"rng = np.random.default_rng({seed}); ids = np.array([0, 1, 2, 5, 9]); y = ids[rng.integers(0, {k} + 1, (2, 2))].repeat({side}, 0).repeat({side}, 1); "
            f"y_pred = np.where(rng.random(y.shape) < {drop}, ids[rng.integers(0, {k} + 1, y.shape)], y)")
    ns = {"np": np}
    exec(make, ns)
    gt, pred = torch.from_numpy(ns["y"]), torch.from_numpy(ns["y_pred"])
    if not (gt.any() or pred.any()):
        return
    harness.note("data", f"instance ids {gt.unique().tolist()} in the ground truth, {pred.unique().tolist()} predicted, {tuple(gt.shape)} pixels")
    harness.code(make, "for name in ('pq', 'sq', 'rq'): print(name, M.compute_panoptic_quality(torch.from_numpy(y_pred), torch.from_numpy(y), metric_name=name))",
                 "pair = lambda a: torch.from_numpy(np.stack([a > 0, a], -1).astype(int))[None]",
                 "print(PanopticQuality(things={1}, stuffs={0}, return_sq_and_rq=True, return_per_class=True)(pair(y_pred), pair(y))[0])",
                 imports=IMPORTS + ["from torchmetrics.detection import PanopticQuality"])
    pair = lambda a: torch.stack([(a > 0).long(), a.long()], -1)[None]  # noqa: E731
    want = PanopticQuality(things={1}, stuffs={0}, return_sq_and_rq=True, return_per_class=True)(pair(pred), pair(gt))[0].numpy()
    got = [float(M.compute_panoptic_quality(pred, gt, metric_name=m, smooth_numerator=1e-9)) for m in ("pq", "sq", "rq")]
    harness.check(equal(got, want), "Panoptic, segmentation or recognition quality differs from TorchMetrics", check="panoptic quality vs TorchMetrics", expected=want, got=got, why=WHY)


def frechet(p):
    n, d, seed, scale = p.int(3, 40), p.int(2, 8), p.int(0, 2**31 - 1), p.pick([1.0, 0.01, 10.0])
    if n <= d + 1:
        return  # a singular covariance has no exact square root
    rng = np.random.default_rng(seed)
    a, b = (torch.from_numpy(rng.normal(p.pick([0.0, 1.0]), scale, (n, d))) for _ in range(2))
    harness.note("metric", f"FIDMetric on {n} feature vectors of length {d}, standard deviation {scale}")
    harness.code(f"# {n} x {d} normal features, seed {seed}: M.FIDMetric()(a, b) vs torchmetrics.image.fid._compute_fid of their means and covariances", imports=IMPORTS)
    got = float(M.FIDMetric()(a, b))
    want = float(_compute_fid(a.mean(0), a.T.cov(), b.mean(0), b.T.cov()))
    size = float(a.T.cov().trace() + b.T.cov().trace())
    harness.check(abs(got - want) <= 1e-3 * (size + abs(want)), "FIDMetric differs from TorchMetrics", check="FID vs TorchMetrics", expected=want, got=got, why=WHY)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick([confusion, overlap, regression, ssim, ranking, calibration, panoptic, frechet])
    harness.feature("function", fn.__name__)
    fn(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(8))
