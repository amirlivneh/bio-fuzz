#!/usr/bin/env python3
"""Fuzz the ``ignore_index`` option of MONAI's segmentation losses and metrics.

A label map often has voxels without a label: padding, a region that nobody outlined, or a border.
``ignore_index`` names the label of these voxels: a number that is no class (255 or -1), or a class.
The documentation says that such voxels "are excluded" from the loss or the score. Two facts follow,
and this target checks them on small images with two to four classes:

1. What the network predicts at an ignored voxel changes nothing.
2. For a loss or a score that counts voxels, the value equals the one for an image that has only the
   other voxels, without ``ignore_index``. Losses: Dice, Tversky, focal, and the three asymmetric
   focal losses. Metrics: Dice, IoU, generalized Dice and the confusion matrix.
3. For the distances between surfaces (Hausdorff, average surface distance, surface Dice) and for the
   metrics of point 2: the average over classes does not change when the prediction names the ignored
   class at some other voxel.

Every image has voxels to ignore and voxels of at least two classes to keep.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    from monai import losses as L
    from monai import metrics as M
    from monai.losses import unified_focal_loss

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

WHY = "Voxels without a label are common in medical images. If they count, a loss trains the network on them and a score reports errors that nobody made."
IMPORTS = ["import torch", "from monai import losses, metrics"]
ASYMMETRIC_IMPORTS = ["import torch", "from monai.losses import unified_focal_loss as losses"]
COUNTING = ["DiceMetric", "MeanIoU", "GeneralizedDiceScore", "ConfusionMatrixMetric"]
SURFACE = ["HausdorffDistanceMetric", "SurfaceDistanceMetric", "SurfaceDiceMetric"]
LOSSES = ["DiceLoss", "TverskyLoss", "FocalLoss", "AsymmetricFocalTverskyLoss", "AsymmetricFocalLoss", "AsymmetricUnifiedFocalLoss"]


def one_hot(labels, classes):
    """(B, 1, ...) labels as (B, classes, ...); a voxel whose label is no class is zero in every channel."""
    return torch.stack([(labels[:, 0] == c).float() for c in range(classes)], dim=1)


def label_maps(p, classes, ignored):
    """Label maps (B, 1, H, W) with some ignored voxels, and at least two other classes in each image."""
    batch, h, w = p.int(1, 2), p.int(4, 8), p.int(4, 8)
    out = np.zeros((batch, 1, h, w), dtype=np.int64)
    kept = [c for c in range(classes) if c != ignored]
    for b in range(batch):
        image = out[b, 0]
        image[:] = kept[0]
        for c in kept[1:]:
            top, left = p.int(0, h - 3), p.int(0, w - 3)
            image[top:top + p.int(2, 3), left:left + p.int(2, 3)] = c
        if p.bool():  # padding: whole rows or columns at one side
            if p.bool():
                image[h - p.int(1, 2):] = ignored
            else:
                image[:, w - p.int(1, 2):] = ignored
        else:
            for _ in range(p.int(1, 6)):
                image[p.int(0, h - 1), p.int(0, w - 1)] = ignored
    return out


def flat(x, keep):
    """The voxels to keep of one image (C, H, W), as an image (1, C, N, 1)."""
    return x[:, keep][None, :, :, None]


def text(t):
    return f"torch.tensor({t.tolist()})"


def close(a, b):
    return torch.allclose(torch.nan_to_num(a.double(), nan=-7.0, posinf=1e9), torch.nan_to_num(b.double(), nan=-7.0, posinf=1e9), rtol=1e-3, atol=1e-4)


def loss_case(p):
    name = p.pick(LOSSES)
    asymmetric = name.startswith("Asymmetric")
    classes = 2 if asymmetric else p.int(2, 4)
    ignored = p.pick([255, -1, 255, p.int(0, classes - 1) if classes > 2 else 255])
    labels = label_maps(p, classes, ignored)
    encoded = p.bool()  # label maps, or one channel per class
    y = torch.as_tensor(labels)
    logits = torch.as_tensor(np.array([p.int(-20, 20) / 8 for _ in range(labels.shape[0] * classes * labels.shape[2] * labels.shape[3])], dtype=np.float32)
                             .reshape(labels.shape[0], classes, *labels.shape[2:]))
    reduction = p.pick(["mean", "sum"])
    kw = dict(to_onehot_y=encoded, reduction=reduction)
    if asymmetric:
        logits = torch.softmax(logits, 1)
        kw.update(gamma=p.pick([0.5, 0.75]), delta=p.pick([0.6, 0.7]))
    elif name == "FocalLoss":
        kw.update(gamma=p.pick([2.0, 1.0, 0.0]), use_softmax=p.bool(), include_background=p.int(0, 3) != 0)
    else:
        kw.update(softmax=p.bool(), include_background=p.int(0, 3) != 0, batch=p.bool())
        kw["sigmoid"] = not kw["softmax"]
        if name == "DiceLoss":
            kw.update(squared_pred=p.bool(), jaccard=p.bool())
        else:
            kw.update(alpha=p.pick([0.5, 0.3]), beta=p.pick([0.5, 0.7]))
    target = y if encoded else one_hot(y, classes)
    harness.note("loss", (name, kw, "ignore_index", ignored))
    harness.feature("loss", name, encoded, ignored in range(classes), reduction)
    settings = ", ".join(f"{k}={v!r}" for k, v in kw.items())
    harness.code(f"loss = losses.{name}({settings}, ignore_index={ignored})", f"y = {text(target)}", f"y_pred = {text(logits)}", "value = loss(y_pred, y)", imports=ASYMMETRIC_IMPORTS if asymmetric else IMPORTS)
    kind = getattr(unified_focal_loss if asymmetric else L, name)
    loss = kind(**kw, ignore_index=ignored)
    value = loss(logits, target)
    keep = torch.as_tensor(labels[:, 0] != ignored)
    # 1. the prediction at ignored voxels
    other = torch.where(keep[:, None], logits, logits.flip(1) * (1 if asymmetric else -2))
    harness.check(close(loss(other, target), value), f"{name} changes with the prediction at voxels that ignore_index excludes", check=f"{name}: ignored prediction",
                  expected=float(value), got=float(loss(other, target)), why=WHY)
    # 2. an image that has only the other voxels
    plain = kind(**{**kw, "reduction": "mean"})
    parts = [(flat(logits[b], keep[b]), flat(target[b], keep[b])) for b in range(len(labels))]
    joined = [torch.cat([part[i] for part in parts], dim=2) for i in (0, 1)]
    if name == "AsymmetricFocalLoss" and reduction == "mean" or name == "FocalLoss" and reduction == "mean" or kw.get("batch"):
        want = plain(*joined)
        if kw.get("batch") and reduction == "sum":
            want = want * (classes - (not kw["include_background"]))
        pairs = [joined]
    else:
        pairs = parts
        each = [kind(**kw)(*part) for part in parts]
        want = sum(each) if reduction == "sum" else sum(each) / len(each)
        if name == "AsymmetricUnifiedFocalLoss" and len(parts) > 1:  # it averages voxels of all images: only one image has a plain reference
            return
    harness.code("# the same loss for the voxels with a label only, without ignore_index", f"plain = losses.{name}({settings})",
                 *([f"images = [{', '.join(f'({text(a)}, {text(b)})' for a, b in pairs)}]", "expected = sum(plain(a, b) for a, b in images)" + ("" if reduction == "sum" else " / len(images)")]),
                 "print(float(value), float(expected))")
    harness.check(close(value, want), f"{name} with ignore_index differs from the loss of an image without the ignored voxels", check=f"{name}: loss of the other voxels",
                  expected=float(want), got=float(value), why=WHY)


def build_metric(name, classes, background, ignored, reduction):
    kw = dict(include_background=background, reduction=reduction)
    if name == "SurfaceDiceMetric":
        kw["class_thresholds"] = [1.0] * (classes if background else classes - 1)
    if name == "ConfusionMatrixMetric":
        kw["metric_name"] = "sensitivity"
    if ignored is not None:
        kw["ignore_index"] = ignored
    return getattr(M, name)(**kw), kw


def score(metric, y_pred, y):
    metric.reset()
    metric(y_pred, y)
    got = metric.aggregate()
    return got[0] if isinstance(got, (list, tuple)) else got


def metric_case(p):
    name = p.pick(COUNTING + SURFACE)
    classes = p.int(3, 4)
    ignored = p.pick([255, -1, p.int(0, classes - 1), p.int(1, classes - 1)])
    is_class = ignored in range(classes)
    labels = label_maps(p, classes, ignored)
    pred = labels.copy()
    pred[(pred < 0) | (pred >= classes)] = 0
    for b in range(len(labels)):
        for _ in range(p.int(1, 8)):
            pred[b, 0, p.int(0, labels.shape[2] - 1), p.int(0, labels.shape[3] - 1)] = p.int(0, classes - 1)
    y, y_pred = one_hot(torch.as_tensor(labels), classes), one_hot(torch.as_tensor(pred), classes)
    background = p.bool()
    harness.note("metric", (name, "include_background", background, "ignore_index", ignored))
    harness.note("labels", labels.tolist())
    harness.note("prediction", pred.tolist())
    harness.feature("metric", name, background, is_class)
    metric, kw = build_metric(name, classes, background, ignored, "mean")
    settings = ", ".join(f"{k}={v!r}" for k, v in kw.items())
    harness.code(f"y = torch.nn.functional.one_hot(torch.tensor({np.where(labels[:, 0] == ignored, 0, labels[:, 0]).tolist() if not is_class else labels[:, 0].tolist()}), {classes}).movedim(-1, 1).float()",
                 *([] if is_class else [f"y = y * (torch.tensor({(labels[:, 0] != ignored).astype(int).tolist()})[:, None])  # 0: a voxel without a label"]),
                 f"y_pred = torch.nn.functional.one_hot(torch.tensor({pred[:, 0].tolist()}), {classes}).movedim(-1, 1).float()",
                 f"metric = metrics.{name}({settings})", "metric(y_pred, y)", "value = metric.aggregate()", "print(value)", imports=IMPORTS)
    value = score(metric, y_pred, y)
    keep = torch.as_tensor(labels[:, 0] != ignored)
    other = torch.where(keep[:, None], y_pred, y_pred.roll(1, dims=1))
    got = score(metric, other, y)
    harness.check(close(got, value), f"{name} changes with the prediction at voxels that ignore_index excludes", check=f"{name}: ignored prediction", expected=value.tolist(),
                  got=got.tolist(), why=WHY)
    channels = [c for c in range(classes) if c != ignored and (background or c)]
    if name in COUNTING:
        # per image and class: the score of an image that has only the other voxels
        per_class, _ = build_metric(name, classes, background, ignored, "none")
        table = score(per_class, y_pred, y)
        rows = []
        for b in range(len(labels)):
            plain, _ = build_metric(name, classes, background, None, "none")
            if name == "GeneralizedDiceScore":  # its class weights depend on the classes that take part
                plain = M.GeneralizedDiceScore(include_background=True, reduction="none")
                rows.append(score(plain, flat(y_pred[b][channels], keep[b]), flat(y[b][channels], keep[b])))
            else:
                rows.append(score(plain, flat(y_pred[b], keep[b]), flat(y[b], keep[b])))
        want = torch.cat(rows)
        if name != "GeneralizedDiceScore":
            columns = [c if background else c - 1 for c in channels]
            want, table = want[:, columns], table[:, columns]
        harness.check(close(table, want), f"{name} with ignore_index differs from the score of an image without the ignored voxels", check=f"{name}: score of the other voxels",
                      expected=want.tolist(), got=table.tolist(), why=WHY)
    if is_class and (background or ignored):
        # the average is over the classes that are not ignored
        per_class, _ = build_metric(name, classes, background, ignored, "none")
        table = score(per_class, y_pred, y)
        if table.shape[1] == classes - (not background):
            column = ignored if background else ignored - 1
            kept = torch.cat([table[:, :column], table[:, column + 1:]], dim=1)
            counted = table[:, column]
            harness.note("score per image and class", table.tolist())
            harness.code(f"per_class = metrics.{name}({settings.replace(repr('mean'), repr('none'))})", "per_class(y_pred, y)", "table = per_class.aggregate()", "table = table[0] if isinstance(table, list) else table",
                         f"ignored = table[:, {column}]", "print(ignored)")
            if bool(torch.isfinite(kept).all()):
                harness.check(bool(torch.isnan(counted).all()), f"The average of {name} includes the class that ignore_index excludes", check=f"{name}: ignored class is not averaged",
                              expected=[float("nan")] * len(counted), got=counted.tolist(), why=WHY)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    if p.bool():
        loss_case(p)
    else:
        metric_case(p)


def seeds():
    """Inputs of several lengths with varied bytes; the last bytes pick the loss or the metric."""
    return [bytes((37 * i + 11 * k * i + k) % 256 for i in range(200 + 40 * (k % 8))) + bytes([k // 2, k % 2]) for k in range(56)]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
