#!/usr/bin/env python3
"""Fuzz every loss and metric MONAI ships, with small random predictions and targets.

``losses`` and ``metrics`` check a few functions against independent references. This target goes
wide: about 30 losses and 25 metrics, each built from fuzzed settings. A setting MONAI refuses with
an error of its own is skipped; an error on one of MONAI's own lines is a crash. For a call that
works:

1. Same call, same result.
2. A loss is finite for a finite prediction, and so is its gradient.
3. Order of the batch does not matter: a loss with mean reduction, and a metric's aggregate, give
   the same value when the samples are shuffled.
4. A metric fed the batch in two calls aggregates to the same value as when fed in one call.

``MetricsReloaded`` is one more name: the wrappers ``MetricsReloadedBinary`` and
``MetricsReloadedCategorical`` hand the data to the MetricsReloaded package. That package is not
installed, so two small classes with its interface stand in for it. The target checks what the
wrappers pass on, the shape and the values that come back, the reductions, and the refusals.

``confusion names`` is the last name: every documented name of the twenty confusion matrix metrics
(also the short forms and the three ratios) on drawn counts, against the textbook formula.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    from monai import losses as L
    from monai import metrics as M

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

RED = ["mean", "sum", "none"]


def seg(p, c):
    """Common settings of the segmentation losses."""
    sig = p.bool()
    return dict(include_background=p.bool() or c["ch"] == 1, to_onehot_y=c["labels"], sigmoid=sig, softmax=(not sig) and c["ch"] > 1 and p.bool())


def probabilities(kw):
    """For a loss that is defined on probabilities only: turn the logits into probabilities."""
    if not kw["sigmoid"] and not kw["softmax"]:
        kw["sigmoid"] = True
    return kw


def dice_extra(p):
    return dict(squared_pred=p.bool(), jaccard=p.bool(), reduction=p.pick(RED), smooth_nr=p.pick([1e-5, 0.0, 1.0]), smooth_dr=p.pick([1e-5, 1.0]), batch=p.bool())


# name -> (kind of data, settings builder). Kinds: seg (logits + mask), image (two images), pred (one field), vec (two feature batches).
LOSSES = {
    "DiceLoss": ("seg", lambda p, c: dict(**seg(p, c), **dice_extra(p), soft_label=p.bool())),
    "MaskedDiceLoss": ("seg", lambda p, c: dict(**seg(p, c), reduction=p.pick(RED))),
    "GeneralizedDiceLoss": ("seg", lambda p, c: dict(**seg(p, c), w_type=p.pick(["square", "simple", "uniform"]), reduction=p.pick(RED), batch=p.bool())),
    "GeneralizedWassersteinDiceLoss": ("segw", lambda p, c: dict(dist_matrix=1.0 - np.eye(c["ch"]), weighting_mode=p.pick(["default", "GDL"]), reduction=p.pick(RED))),
    "DiceCELoss": ("seg", lambda p, c: dict(**seg(p, c), squared_pred=p.bool(), jaccard=p.bool(), lambda_dice=p.pick([1.0, 0.3]), lambda_ce=p.pick([1.0, 0.0]),
                                            label_smoothing=p.pick([0.0, 0.1]))),
    "DiceFocalLoss": ("seg", lambda p, c: dict(**seg(p, c), gamma=p.pick([2.0, 0.5]), lambda_focal=p.pick([1.0, 0.5]), alpha=p.pick([None, 0.25]))),
    "GeneralizedDiceFocalLoss": ("seg", lambda p, c: dict(**seg(p, c), w_type=p.pick(["square", "simple", "uniform"]), gamma=p.pick([2.0, 0.5]))),
    "FocalLoss": ("seg", lambda p, c: dict(include_background=p.bool(), to_onehot_y=c["labels"], gamma=p.pick([2.0, 0.0, 0.5]), alpha=p.pick([None, 0.25]),
                                           weight=p.pick([None, 2.0]), reduction=p.pick(RED), use_softmax=c["ch"] > 1 and p.bool())),
    "TverskyLoss": ("seg", lambda p, c: dict(**seg(p, c), alpha=p.float(0, 1), beta=p.float(0, 1), reduction=p.pick(RED), batch=p.bool(), soft_label=p.bool())),
    "MCCLoss": ("seg", lambda p, c: dict(**probabilities(seg(p, c)), reduction=p.pick(RED), batch=p.bool())),
    "HausdorffDTLoss": ("seg", lambda p, c: dict(**seg(p, c), alpha=p.pick([2.0, 1.0]), reduction=p.pick(RED), batch=p.bool())),
    "LogHausdorffDTLoss": ("seg", lambda p, c: dict(**seg(p, c), reduction=p.pick(RED))),
    "SoftclDiceLoss": ("seg1", lambda p, c: dict(iter_=p.int(1, 3), smooth=p.pick([1.0, 1e-5]))),
    "SoftDiceclDiceLoss": ("seg1", lambda p, c: dict(iter_=p.int(1, 3), alpha=p.pick([0.5, 0.0, 1.0]), smooth=1.0)),
    "NACLLoss": ("labels", lambda p, c: dict(classes=c["ch"], dim=c["nd"], kernel_size=p.pick([3, 5]), kernel_ops=p.pick(["mean", "gaussian"]),
                                             distance_type=p.pick(["l1", "l2"]), alpha=0.1, sigma=1.0)),
    "AsymmetricUnifiedFocalLoss": ("seg2", lambda p, c: dict(to_onehot_y=c["labels"], num_classes=2, weight=p.pick([0.5, 0.2]), gamma=p.pick([0.5, 0.75]),
                                                              delta=p.pick([0.7, 0.5]), reduction=p.pick(RED))),
    "SoftL1ACELoss": ("seg", lambda p, c: dict(include_background=p.bool(), to_onehot_y=c["labels"], sigmoid=p.bool(), reduction=p.pick(RED))),
    "HardL1ACELoss": ("seg", lambda p, c: dict(include_background=p.bool(), to_onehot_y=c["labels"], sigmoid=p.bool(), reduction=p.pick(RED))),
    "SSIMLoss": ("image", lambda p, c: dict(spatial_dims=c["nd"], data_range=p.pick([1.0, 8.0]), kernel_type=p.pick(["gaussian", "uniform"]),
                                            win_size=p.pick([3, 5, 7]), reduction=p.pick(RED))),
    "LocalNormalizedCrossCorrelationLoss": ("image", lambda p, c: dict(spatial_dims=c["nd"], kernel_size=p.pick([3, 5]),
                                                                       kernel_type=p.pick(["rectangular", "triangular", "gaussian"]), reduction=p.pick(RED))),
    "GlobalMutualInformationLoss": ("image", lambda p, c: dict(kernel_type=p.pick(["gaussian", "b-spline"]), num_bins=p.pick([23, 8]), reduction=p.pick(RED))),
    "BendingEnergyLoss": ("pred", lambda p, c: dict(normalize=p.bool(), reduction=p.pick(RED))),
    "DiffusionLoss": ("pred", lambda p, c: dict(normalize=p.bool(), reduction=p.pick(RED))),
    "JukeboxLoss": ("image", lambda p, c: dict(spatial_dims=c["nd"], fft_norm=p.pick(["ortho", "backward", "forward"]), reduction=p.pick(RED))),
    "ContrastiveLoss": ("vec", lambda p, c: dict(temperature=p.pick([0.5, 0.1]))),
    "BarlowTwinsLoss": ("vec", lambda p, c: dict(lambd=p.pick([5e-3, 1.0]))),
    "AUCMLoss": ("auc", lambda p, c: dict(margin=p.pick([1.0, 0.5]), imratio=p.pick([None, 0.3]), version=p.pick(["v1", "v2"]))),
    "PatchAdversarialLoss": ("adv", lambda p, c: dict(criterion=p.pick(["least_squares", "bce", "hinge"]), reduction=p.pick(["mean", "sum"]))),
    "BoxGIoULoss": ("box", lambda p, c: dict(reduction=p.pick(RED))),
    "MultiScaleLoss": ("image", lambda p, c: dict(loss=L.LocalNormalizedCrossCorrelationLoss(spatial_dims=c["nd"], kernel_size=3), scales=p.pick([None, [0, 1]]),
                                                  kernel=p.pick(["gaussian", "cauchy"]))),
    "DeepSupervisionLoss": ("seg", lambda p, c: dict(loss=L.DiceLoss(to_onehot_y=c["labels"]), weight_mode=p.pick(["exp", "same", "two"]))),
}
BATCH_STATS = {"ContrastiveLoss", "BarlowTwinsLoss", "AUCMLoss"}  # computed over the batch as a whole

CM = ["sensitivity", "specificity", "precision", "negative predictive value", "miss rate", "fall out", "false discovery rate", "false omission rate",
      "prevalence threshold", "threat score", "accuracy", "balanced accuracy", "f1 score", "matthews correlation coefficient", "fowlkes mallows index",
      "informedness", "markedness"]
MRED = ["mean", "sum", "mean_batch", "sum_batch", "mean_channel", "sum_channel", "none"]

METRICS = {
    "DiceMetric": ("seg", lambda p, c: dict(include_background=p.bool(), reduction=p.pick(MRED), get_not_nans=p.bool(), ignore_empty=p.bool(),
                                            num_classes=None, return_with_label=False)),
    "MeanIoU": ("seg", lambda p, c: dict(include_background=p.bool(), reduction=p.pick(MRED), get_not_nans=p.bool(), ignore_empty=p.bool())),
    "GeneralizedDiceScore": ("seg", lambda p, c: dict(include_background=p.bool(), reduction=p.pick(["mean", "sum", "mean_batch", "sum_batch", "none"]),
                                                      weight_type=p.pick(["square", "simple", "uniform"]))),
    "ConfusionMatrixMetric": ("seg", lambda p, c: dict(include_background=p.bool(), metric_name=p.pick([p.pick(CM), [p.pick(CM), p.pick(CM)]]),
                                                       compute_sample=p.bool(), reduction=p.pick(MRED), get_not_nans=p.bool())),
    "FBetaScore": ("seg", lambda p, c: dict(beta=p.pick([1.0, 0.5, 2.0]), include_background=p.bool(), reduction=p.pick(MRED), get_not_nans=p.bool())),
    "HausdorffDistanceMetric": ("seg", lambda p, c: dict(include_background=p.bool(), distance_metric=p.pick(["euclidean", "chessboard", "taxicab"]),
                                                         percentile=p.pick([None, 95.0, 50.0]), directed=p.bool(), reduction=p.pick(MRED), get_not_nans=p.bool())),
    "SurfaceDistanceMetric": ("seg", lambda p, c: dict(include_background=p.bool(), symmetric=p.bool(), distance_metric=p.pick(["euclidean", "chessboard", "taxicab"]),
                                                       reduction=p.pick(MRED), get_not_nans=p.bool())),
    "SurfaceDiceMetric": ("seg", lambda p, c: dict(class_thresholds=[p.pick([1.0, 0.0, 2.5])] * c["ch"], include_background=True,
                                                   distance_metric=p.pick(["euclidean", "chessboard", "taxicab"]), reduction=p.pick(MRED), use_subvoxels=p.bool())),
    "MSEMetric": ("image", lambda p, c: dict(reduction=p.pick(MRED), get_not_nans=p.bool())),
    "MAEMetric": ("image", lambda p, c: dict(reduction=p.pick(MRED), get_not_nans=p.bool())),
    "RMSEMetric": ("image", lambda p, c: dict(reduction=p.pick(MRED), get_not_nans=p.bool())),
    "PSNRMetric": ("image", lambda p, c: dict(max_val=p.pick([1.0, 8.0]), reduction=p.pick(MRED), get_not_nans=p.bool())),
    "SSIMMetric": ("image", lambda p, c: dict(spatial_dims=c["nd"], data_range=p.pick([1.0, 8.0]), kernel_type=p.pick(["gaussian", "uniform"]), win_size=p.pick([3, 5]),
                                              reduction=p.pick(MRED), get_not_nans=p.bool())),
    "ROCAUCMetric": ("prob", lambda p, c: dict(average=p.pick(["macro", "weighted", "micro", "none"]))),
    "AveragePrecisionMetric": ("prob", lambda p, c: dict(average=p.pick(["macro", "weighted", "micro", "none"]))),
    "CalibrationErrorMetric": ("segprob", lambda p, c: dict(num_bins=p.pick([15, 3]), include_background=p.bool(), calibration_reduction=p.pick(["expected", "average", "maximum"]),
                                                            metric_reduction=p.pick(MRED), get_not_nans=p.bool())),
    "PanopticQualityMetric": ("pq", lambda p, c: dict(num_classes=2, metric_name=p.pick(["pq", "sq", "rq"]), reduction=p.pick(["mean_batch", "mean", "sum", "none"]),
                                                      match_iou_threshold=p.pick([0.5, 0.3]))),
    "VarianceMetric": ("stack", lambda p, c: dict(include_background=p.bool(), spatial_map=p.bool(), scalar_reduction=p.pick(["sum", "mean"]), threshold=0.0005)),
    "LabelQualityScore": ("seg", lambda p, c: dict(include_background=p.bool(), scalar_reduction=p.pick(["sum", "mean", "none"]))),
    "MMDMetric": ("vec", lambda p, c: dict(y_mapping=None)),
    "FIDMetric": ("vec", lambda p, c: dict()),
    "LossMetric": ("seg", lambda p, c: dict(loss_fn=L.DiceLoss(reduction="none"), reduction=p.pick(MRED), get_not_nans=p.bool())),
}
NAMES = list(LOSSES) + list(METRICS) + ["MetricsReloaded", "confusion names"]
WHOLE = {"ROCAUCMetric", "AveragePrecisionMetric", "MMDMetric", "FIDMetric"}  # one value from all samples


def data(p, kind, name, metric=False):
    """Draw (context, prediction, target) for one kind of loss or metric."""
    nd = p.pick([2, 3]) if kind not in ("pq",) else 2
    b = p.int(2, 4)
    ch = 2 if kind in ("seg2",) else 1 if kind == "seg1" else p.int(1, 3)
    side = p.pick([8, 6, 9]) if name not in ("SSIMLoss", "SSIMMetric", "MultiScaleLoss") else 8
    shape = [side] * nd
    n = int(np.prod(shape))
    labels = not metric and kind in ("seg", "seg2", "segw") and ch > 1 and p.bool()
    c = dict(nd=nd, ch=ch, b=b, labels=labels)

    def floats(count, lo, hi):
        return torch.as_tensor(p.floats(count, lo, hi).astype(np.float32))

    def mask(channels):
        cls = torch.as_tensor(np.array([p.int(0, max(channels - 1, 1)) for _ in range(b * n)])).reshape(b, 1, *shape)
        if channels == 1:
            return cls.float()
        return torch.nn.functional.one_hot(cls[:, 0], channels).movedim(-1, 1).float()

    if kind in ("seg", "seg1", "seg2", "segw", "labels", "segprob"):
        pred = floats(b * ch * n, -4, 4).reshape(b, ch, *shape)
        if name in ("SoftclDiceLoss", "SoftDiceclDiceLoss"):  # these take probabilities; raw scores can make the ratio 0/0
            return c, torch.sigmoid(pred), mask(ch)
        if kind == "segprob":
            return c, torch.softmax(pred, 1) if ch > 1 else torch.sigmoid(pred), mask(ch)
        if kind == "labels" or kind == "segw":
            c["ch"] = ch = max(ch, 2)
            pred = floats(b * ch * n, -4, 4).reshape(b, ch, *shape)
            cls = torch.as_tensor(np.array([p.int(0, ch - 1) for _ in range(b * n)])).reshape(b, *shape)
            return c, pred, cls
        target = mask(ch)
        if labels:
            target = target.argmax(1, keepdim=True).float()
        return c, pred, target
    if kind == "image":
        return c, floats(b * ch * n, 0, 1).reshape(b, ch, *shape), floats(b * ch * n, 0, 1).reshape(b, ch, *shape)
    if kind == "pred":
        return c, floats(b * nd * n, -2, 2).reshape(b, nd, *shape), None
    if kind == "vec":
        d = p.int(2, 5)
        b = c["b"] = max(b, d + 1) if name == "FIDMetric" else b
        return c, floats(b * d, -3, 3).reshape(b, d), floats(b * d, -3, 3).reshape(b, d)
    if kind == "auc":
        return c, floats(b, -3, 3).reshape(b, 1), torch.as_tensor(np.array([float(p.int(0, 1)) for _ in range(b)], dtype=np.float32)).reshape(b, 1)
    if kind == "adv":
        return c, floats(b * n, -3, 3).reshape(b, 1, *shape), None
    if kind == "box":
        lo = floats(b * 2 * nd, 0, 5).reshape(b, 2, nd)
        size = floats(b * 2 * nd, 0.5, 5).reshape(b, 2, nd)
        boxes = torch.cat([lo, lo + size], -1)
        return c, boxes[:, 0], boxes[:, 1]
    if kind == "prob":
        c["ch"] = ch = max(ch, 2)
        cls = torch.as_tensor(np.array([p.int(0, ch - 1) for _ in range(b)]))
        return c, torch.softmax(floats(b * ch, -3, 3).reshape(b, ch), 1), torch.nn.functional.one_hot(cls, ch).float()
    if kind == "pq":
        inst = lambda: torch.as_tensor(np.array([p.int(0, 2) for _ in range(b * n)])).reshape(b, 1, *shape)
        typ = lambda i: (i > 0).long()
        a, g = inst(), inst()
        return c, torch.cat([a, typ(a)], 1), torch.cat([g, typ(g)], 1)
    if kind == "stack":
        return c, torch.softmax(floats(b * ch * n, -3, 3).reshape(b, ch, *shape), 1), None
    raise AssertionError(kind)


def binarize(pred, ch):
    if ch == 1:
        return (pred > 0).float()
    return torch.nn.functional.one_hot(pred.argmax(1), ch).movedim(-1, 1).float()


def num(value):
    """A loss or metric result as a list of float64 arrays."""
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in num(v)]
    if isinstance(value, torch.Tensor):
        return [value.detach().numpy().astype(np.float64)]
    return [np.asarray(value, dtype=np.float64)]


def close(a, b, tol=1e-4):
    return len(a) == len(b) and all(x.shape == y.shape and np.allclose(x, y, rtol=tol, atol=tol, equal_nan=True) for x, y in zip(a, b))


def shown(kw):
    return ", ".join(f"{k}={v.__class__.__name__ + '(...)' if isinstance(v, (torch.nn.Module, np.ndarray)) else repr(v)}" for k, v in kw.items())


def loss_case(p, name):
    kind, build = LOSSES[name]
    c, pred, target = data(p, kind, name)
    kw = build(p, c)
    harness.note("loss", f"{name}({shown(kw)})")
    harness.note("prediction", f"shape {tuple(pred.shape)}")
    perm = list(range(c["b"]))[::-1]

    def call(fn, x, y):
        if kind == "pred":
            return fn(x)
        if kind == "adv":
            return fn(x, target_is_real=True, for_discriminator=False)
        if name == "MaskedDiceLoss":
            return fn(x, y, mask=torch.ones_like(y[:, :1]))
        if name == "DeepSupervisionLoss":
            return fn([x, x[..., ::2, ::2] if c["nd"] == 2 else x[..., ::2, ::2, ::2]], y)
        return fn(x, y)

    with harness.rejects(strict=True) as r:
        fn = getattr(L, name)(**kw)
        x = pred.clone().requires_grad_(True)
        out = call(fn, x, target)
        out.sum().backward()
    if not r.ok:
        return
    harness.feature("loss", name, kind)
    harness.check(bool(torch.isfinite(out).all()), f"{name} is not finite for a finite prediction", check=f"finite loss ({name})", got=out,
                  why="One NaN loss value poisons every weight of the model in the next optimizer step.")
    # A constant image or a perfect pattern has frequencies of amplitude 0, where the square root in JukeboxLoss has no slope.
    silent = name == "JukeboxLoss" and bool((torch.fft.fftn(pred.double(), dim=tuple(range(2, pred.ndim))).abs() < 1e-6).any())
    harness.check(silent or x.grad is None or bool(torch.isfinite(x.grad).all()), f"{name} has a gradient that is not finite", check=f"finite gradient ({name})", got=x.grad,
                  why="A NaN gradient poisons every weight of the model in the next optimizer step.")
    again = call(fn, pred.clone(), target)
    harness.check(close(num(out), num(again), 1e-6), f"{name} gives different values for the same input", check=f"same call, same result ({name})", expected=out, got=again)
    if name in BATCH_STATS or kw.get("reduction", "mean") == "none" or kind == "adv":
        return
    shuffled = call(fn, pred[perm].clone(), None if target is None else target[perm])
    harness.check(close(num(out), num(shuffled), 2e-4), f"{name} changes when the samples of the batch are put in another order", check=f"batch order ({name})",
                  expected=out, got=shuffled, why="The loss of a batch must not depend on the order of its samples.")


def metric_case(p, name):
    kind, build = METRICS[name]
    c, pred, target = data(p, kind, name, metric=True)
    kw = build(p, c)
    harness.note("metric", f"{name}({shown(kw)})")
    harness.note("prediction", f"shape {tuple(pred.shape)}")
    if kind == "seg":
        pred = binarize(pred, c["ch"])
    b = c["b"]
    perm = list(range(b))[::-1]
    cut = p.int(1, b - 1)

    def run(parts):
        m = getattr(M, name)(**kw)
        if name in ("MMDMetric", "FIDMetric"):
            return m(pred[parts[0]], target[parts[0]])
        for idx in parts:
            last = m(pred[idx]) if kind == "stack" else m(pred[idx], target[idx]) if name == "LabelQualityScore" else m(y_pred=pred[idx], y=target[idx])
        return m.aggregate() if hasattr(m, "aggregate") else last

    with harness.rejects(strict=True) as r:
        whole = num(run([list(range(b))]))
    if not r.ok:
        return
    harness.feature("metric", name, kind)
    harness.check(close(whole, num(run([list(range(b))])), 1e-6), f"{name} gives different values for the same input", check=f"same call, same result ({name})",
                  expected=whole[0], got=num(run([list(range(b))]))[0])
    reduction = str(kw.get("reduction", "")) + str(kw.get("metric_reduction", "")) + str(kw.get("scalar_reduction", ""))
    per_item = "none" in reduction or "channel" in reduction or kw.get("spatial_map")  # one value per sample: the order shows
    if name not in ("MMDMetric", "FIDMetric", "VarianceMetric", "LabelQualityScore") and not per_item:
        with harness.rejects(strict=True) as rs:
            split = num(run([list(range(cut)), list(range(cut, b))]))
        if rs.ok:
            harness.check(close(whole, split), f"{name} aggregates to another value when the same samples arrive in two calls instead of one",
                          check=f"one call equals two calls ({name})", expected=whole[0], got=split[0],
                          why="Validation loops feed a metric batch by batch; the batch size must not change the score.")
        with harness.rejects(strict=True) as rp:
            shuffled = num(run([perm]))
        if rp.ok:
            harness.check(close(whole, shuffled), f"{name} changes when the samples are put in another order", check=f"batch order ({name})", expected=whole[0], got=shuffled[0])


class BinaryStandIn:
    """The interface of ``MetricsReloaded.metrics.pairwise_measures.BinaryPairwiseMeasures`` that MONAI uses."""

    calls: list = []

    def __init__(self, pred, ref, axis=None, smooth_dr=0, **more):
        type(self).calls.append({"pred": np.array(pred), "ref": np.array(ref), "axis": axis, "smooth_dr": smooth_dr, "more": more})
        self.pred, self.ref, self.axis, self.smooth_dr = np.asarray(pred), np.asarray(ref), axis, smooth_dr
        self.metrics = {"Dice Score": self.dsc, "Accuracy": self.accuracy}

    def dsc(self):
        both = (self.pred * self.ref).sum(axis=self.axis)
        total = self.pred.sum(axis=self.axis) + self.ref.sum(axis=self.axis)
        return np.where(total > 0, 2 * both / np.maximum(total, self.smooth_dr), np.nan)

    def accuracy(self):
        return (self.pred == self.ref).mean(axis=self.axis)


class CategoricalStandIn:
    """The interface of ``MultiClassPairwiseMeasures`` that MONAI uses: ``[batch, positions, classes]`` data."""

    calls: list = []

    def __init__(self, pred, ref, list_values, axis=None, smooth_dr=0, is_onehot=False, **more):
        type(self).calls.append({"pred": np.array(pred), "ref": np.array(ref), "axis": axis, "smooth_dr": smooth_dr,
                                 "list_values": list(list_values), "is_onehot": is_onehot, "more": more})
        self.pred, self.ref = np.asarray(pred), np.asarray(ref)
        self.metrics = {"Balanced Accuracy": self.balanced_accuracy, "Accuracy": self.accuracy}

    def accuracy(self):
        return (self.pred.argmax(-1) == self.ref.argmax(-1)).mean(axis=1)

    def balanced_accuracy(self):
        hit = (self.pred * self.ref).sum(axis=1)
        have = self.ref.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.nanmean(np.where(have > 0, hit / have, np.nan), axis=1)


def reloaded_case(p):
    """``MetricsReloadedBinary`` and ``MetricsReloadedCategorical`` over stand-ins for the package."""
    from monai.metrics import wrapper

    binary = p.bool()
    batch, spatial = p.int(1, 4), [p.int(1, 5) for _ in range(p.int(1, 3))]
    classes = 1 if binary else p.int(2, 4)
    labels_pred = np.array([p.int(0, max(classes - 1, 1)) for _ in range(batch * int(np.prod(spatial)))]).reshape(batch, *spatial)
    labels_ref = np.array([p.int(0, max(classes - 1, 1)) for _ in range(batch * int(np.prod(spatial)))]).reshape(batch, *spatial)
    if binary:
        pred, ref = torch.tensor(labels_pred)[:, None].float(), torch.tensor(labels_ref)[:, None].float()
    else:
        pred = torch.nn.functional.one_hot(torch.tensor(labels_pred), classes).movedim(-1, 1).float()
        ref = torch.nn.functional.one_hot(torch.tensor(labels_ref), classes).movedim(-1, 1).float()
    metric_name = p.pick(["Dice Score", "Accuracy"] if binary else ["Balanced Accuracy", "Accuracy"])
    reduction = p.pick(["none", "mean", "sum", "mean_batch", "sum_batch", "mean_channel", "sum_channel"])
    background = p.int(0, 3) != 0
    not_nans = p.bool()
    odd = p.pick([None, None, None, None, "name", "dims", "channels"])
    kw = dict(metric_name="No Such Score" if odd == "name" else metric_name, include_background=background, reduction=reduction, get_not_nans=not_nans)
    if not binary:
        kw["smooth_dr"] = p.pick([1e-5, 1e-3])
    if odd == "dims":
        pred, ref = pred.reshape(pred.shape[0], -1)[:, :1], ref.reshape(ref.shape[0], -1)[:, :1]
    elif odd == "channels" and binary:
        pred, ref = torch.cat([pred, 1 - pred], 1), torch.cat([ref, 1 - ref], 1)
    cls = "MetricsReloadedBinary" if binary else "MetricsReloadedCategorical"
    harness.note("metric", f"{cls}({shown(kw)})")
    harness.note("prediction", f"shape {tuple(pred.shape)}, odd case {odd}")
    harness.feature("metric", cls, metric_name)
    harness.code(f"pred = torch.tensor({pred.tolist()!r})", f"ref = torch.tensor({ref.tolist()!r})",
                 f"metric = monai.metrics.{cls}({shown(kw)})", "metric(y_pred=pred, y=ref)", "print(metric.aggregate())",
                 imports=["import torch", "import monai.metrics"])
    kept = (wrapper.BinaryPairwiseMeasures, wrapper.MultiClassPairwiseMeasures)
    wrapper.BinaryPairwiseMeasures, wrapper.MultiClassPairwiseMeasures = BinaryStandIn, CategoricalStandIn
    stand_in = BinaryStandIn if binary else CategoricalStandIn
    stand_in.calls = []
    # Without the background, a prediction of two channels keeps one: the binary wrapper takes that.
    refused = odd in ("name", "dims") or (binary and odd == "channels" and background)
    if binary and odd == "channels" and not background:
        pred, ref = pred[:, 1:], ref[:, 1:]
    try:
        metric = getattr(M, cls)(**kw)
        with harness.rejects(ValueError, strict=True) as r:
            each = metric(y_pred=pred, y=ref)
            out = metric.aggregate()
    finally:
        wrapper.BinaryPairwiseMeasures, wrapper.MultiClassPairwiseMeasures = kept
    harness.check(r.ok != refused, f"{cls} {'accepts input that it documents as refused' if refused else 'refuses valid input'}",
                  check=f"reloaded refusal ({cls})", expected="refused" if refused else "accepted",
                  got=r.error if not r.ok else "accepted", priority=harness.LOW if refused else harness.HIGH)
    if not r.ok or refused:
        return
    call = stand_in.calls[0]
    used = classes if background or binary else classes - 1
    harness.check(len(stand_in.calls) == 1 and call["smooth_dr"] == kw.get("smooth_dr", 1e-5) and not call["more"],
                  f"{cls} does not pass its settings to the package once", check="reloaded settings", expected=(1, kw.get("smooth_dr", 1e-5)),
                  got=(len(stand_in.calls), call["smooth_dr"], call["more"]))
    if binary:
        want = np.array(BinaryStandIn(pred.numpy(), ref.numpy(), axis=tuple(range(2, pred.ndim))).metrics[metric_name]())
        harness.check(call["axis"] == tuple(range(2, pred.ndim)) and np.array_equal(call["pred"], pred.numpy()) and np.array_equal(call["ref"], ref.numpy()),
                      "MetricsReloadedBinary hands other data or other axes to the package", check="reloaded binary data",
                      expected=(tuple(range(2, pred.ndim)), tuple(pred.shape)), got=(call["axis"], call["pred"].shape))
    else:
        flat_pred = pred[:, classes - used:].reshape(batch, used, -1).permute(0, 2, 1).numpy()
        flat_ref = ref[:, classes - used:].reshape(batch, used, -1).permute(0, 2, 1).numpy()
        harness.check(call["axis"] == (1, 2) and call["is_onehot"] is True and call["list_values"] == list(range(used))
                      and np.array_equal(call["pred"], flat_pred) and np.array_equal(call["ref"], flat_ref),
                      "MetricsReloadedCategorical hands other data, classes or axes to the package", check="reloaded categorical data",
                      expected=((1, 2), list(range(used)), flat_pred.shape), got=(call["axis"], call["list_values"], call["pred"].shape))
        want = np.array(CategoricalStandIn(flat_pred, flat_ref, list(range(used))).metrics[metric_name]())[:, None]
    harness.check(tuple(each.shape) == (batch, 1) and np.allclose(each.numpy(), want, equal_nan=True, atol=1e-6),
                  f"{cls} returns other values than the package computes", check="reloaded values", expected=want, got=each.numpy())
    value, count = out if not_nans else (out, None)
    known = ~np.isnan(want)
    zeroed = np.where(known, want, 0.0)
    if reduction == "none":
        model, model_count = zeroed, known.astype(float)
    elif reduction in ("mean", "sum"):
        per = np.where(known.sum(1) > 0, zeroed.sum(1) / np.maximum(known.sum(1), 1), 0.0) if reduction == "mean" else zeroed.sum(1)
        ok = known.sum(1) > 0
        model = (per[ok].mean() if ok.any() else 0.0) if reduction == "mean" else per.sum()
        model_count = float(ok.sum())
    elif reduction in ("mean_batch", "sum_batch"):
        model_count = known.sum(0).astype(float)
        model = np.where(model_count > 0, zeroed.sum(0) / np.maximum(model_count, 1), 0.0) if reduction == "mean_batch" else zeroed.sum(0)
    else:
        model_count = known.sum(1).astype(float)
        model = np.where(model_count > 0, zeroed.sum(1) / np.maximum(model_count, 1), 0.0) if reduction == "mean_channel" else zeroed.sum(1)
    got = np.nan_to_num(np.asarray(value.numpy(), dtype=float), nan=0.0) if reduction == "none" else np.asarray(value.numpy(), dtype=float)
    if reduction == "mean":
        got = got.reshape(())  # the mean comes back with one axis of length one
    harness.check(np.shape(got) == np.shape(model) and np.allclose(got, model, atol=1e-5),
                  f"{cls} with reduction {reduction!r} does not reduce the values of the package as documented",
                  check=f"reloaded reduction ({reduction})", expected=model, got=value.numpy())
    if count is not None:
        harness.check(np.allclose(np.asarray(count.numpy(), dtype=float), model_count),
                      f"{cls} counts other values as not NaN than the package returned", check=f"reloaded not_nans ({reduction})",
                      expected=model_count, got=count.numpy(), priority=harness.MID)


CM_ALIASES = {
    "tpr": ["sensitivity", "recall", "hit rate", "true positive rate", "tpr"], "tnr": ["specificity", "selectivity", "true negative rate", "tnr"],
    "ppv": ["precision", "positive predictive value", "ppv"], "npv": ["negative predictive value", "npv"], "fnr": ["miss rate", "false negative rate", "fnr"],
    "fpr": ["fall out", "false positive rate", "fpr"], "fdr": ["false discovery rate", "fdr"], "for": ["false omission rate", "for"], "pt": ["prevalence threshold", "pt"],
    "ts": ["threat score", "critical success index", "ts", "csi"], "acc": ["accuracy", "acc"], "ba": ["balanced accuracy", "ba"], "f1": ["f1 score", "f1"],
    "mcc": ["matthews correlation coefficient", "mcc"], "fm": ["fowlkes mallows index", "fm"], "bm": ["informedness", "bookmaker informedness", "bm", "youden index", "youden"],
    "mk": ["markedness", "deltap", "mk"], "plr": ["positive likelihood ratio", "plr", "lr+"], "nlr": ["negative likelihood ratio", "nlr", "lr-"],
    "dor": ["diagnostic odds ratio", "dor"],
}


def confusion_names_case(p):
    """Every documented name of the twenty confusion matrix metrics, on drawn counts, against the textbook formula."""
    from monai.metrics.confusion_matrix import check_confusion_matrix_metric_name, compute_confusion_matrix_metric

    short = p.pick(list(CM_ALIASES))
    name = p.pick(CM_ALIASES[short])
    name = p.pick([name, name.upper(), name.replace(" ", "_")])
    counts = np.array([[p.int(0, 9) for _ in range(4)] for _ in range(p.int(1, 3))], dtype=np.float64)
    harness.feature("confusion name", short)
    harness.code(f"compute_confusion_matrix_metric({name!r}, torch.tensor({counts.tolist()!r}))  # columns: tp, fp, tn, fn",
                 imports=["import torch", "from monai.metrics.confusion_matrix import compute_confusion_matrix_metric"])
    why = "Each documented name must give the metric of that name. Another formula under a familiar name gives a wrong model score."
    with harness.rejects(strict=True) as r:
        got_short = check_confusion_matrix_metric_name(name)
        got = compute_confusion_matrix_metric(name, torch.tensor(counts))
    if not r.ok:
        harness.check(False, f"The documented metric name {name!r} is refused", check="confusion names: documented names are accepted", expected=short, got=repr(r.error), why=why)
        return
    harness.check(got_short == short, f"The metric name {name!r} is read as {got_short!r}", check="confusion names: short name", expected=short, got=got_short, why=why)
    tp, fp, tn, fn = counts.T
    pos, neg = tp + fn, fp + tn
    with np.errstate(all="ignore"):
        tpr, tnr, ppv, npv = tp / pos, tn / neg, tp / (tp + fp), tn / (tn + fn)
        fnr, fpr = fn / pos, fp / neg
        want = {
            "tpr": tpr, "tnr": tnr, "ppv": ppv, "npv": npv, "fnr": fnr, "fpr": fpr, "fdr": fp / (fp + tp), "for": fn / (fn + tn),
            "pt": (np.sqrt(tpr * (1 - tnr)) + tnr - 1) / (tpr + tnr - 1), "ts": tp / (tp + fn + fp), "acc": (tp + tn) / (pos + neg), "ba": (tpr + tnr) / 2,
            "f1": 2 * tp / (2 * tp + fn + fp), "mcc": (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)), "fm": np.sqrt(ppv * tpr),
            "bm": tpr + tnr - 1, "mk": ppv + npv - 1, "plr": tpr / fpr, "nlr": fnr / tnr, "dor": (tpr / fpr) / (fnr / tnr),
        }[short]
    got = np.asarray(got, dtype=np.float64).reshape(-1)
    known = np.isfinite(want)  # a zero denominator has no agreed value
    harness.check(got.shape == want.shape and bool(np.allclose(got[known], want[known], rtol=1e-4, atol=1e-6)), f"The confusion matrix metric {name!r} differs from its textbook formula",
                  check=f"confusion names: {short} formula", expected=want.tolist(), got=got.tolist(), why=why)


def test_one_input(data_: bytes) -> None:
    p = harness.Params(data_)
    name = p.pick(NAMES)
    if name == "confusion names":
        confusion_names_case(p)
    elif name == "MetricsReloaded":
        reloaded_case(p)
    elif name in LOSSES:
        loss_case(p, name)
    else:
        metric_case(p, name)


def seeds():
    out = []
    for i in range(len(NAMES)):
        out.append(bytes(48) + bytes([i]))
        for k in range(3):
            out.append(bytes([(7 * i + 13 * j + 31 * k) % 256 for j in range(96)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
