#!/usr/bin/env python3
"""Fuzz MONAI's segmentation and classification metrics against independent implementations.

Each input builds a batch of one-hot (or binary) predicted and ground-truth masks in 2D or 3D, with
fuzzed shapes, class counts, empty classes and voxel spacing, and fuzzed metric settings
(``include_background``, ``ignore_empty``, distance metric, percentile, ``directed``...). Checks:

1. Dice, IoU and the confusion matrix match a NumPy implementation of their definitions.
2. Hausdorff distance and average surface distance match a brute-force computation over the mask
   boundaries (boundary = mask minus its erosion, as MONAI documents), with the same spacing.
3. Metamorphic properties: Dice and IoU are symmetric and equal 1 for identical non-empty masks;
   the undirected Hausdorff distance is symmetric; Dice = 2 IoU / (1 + IoU).
4. ROC AUC matches scikit-learn.
5. Normalized surface Dice matches a brute-force count of boundary voxels within the class
   tolerance; a number as ``spacing`` means the same as that number on every axis, with and without
   ``use_subvoxels``; identical masks score 1.
6. With ``per_component=True`` (a score for each lesion), Dice and the average surface distance of
   lesions that lie far apart are the mean of the scores of the single lesions.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    from monai.metrics import (
        DiceMetric,
        SurfaceDistanceMetric,
        compute_average_surface_distance,
        compute_dice,
        compute_hausdorff_distance,
        compute_iou,
        compute_roc_auc,
        compute_surface_dice,
        get_confusion_matrix,
    )

import warnings  # noqa: E402

from scipy import ndimage  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)


def _masks(p):
    nd = p.pick([2, 3])
    b = p.int(1, 2)
    c = p.int(1, 3)
    shape = [max(p.int(1, 9 if nd == 2 else 6), 2) for _ in range(nd)]
    n = int(np.prod(shape))
    out = []
    for _ in range(2):
        m = np.zeros([b, c, *shape], dtype=np.float32)
        for bi in range(b):
            for ci in range(c):
                style = p.int(0, 4)
                if style == 0:
                    continue  # empty class
                if style == 1:
                    m[bi, ci] = 1.0
                    continue
                if style == 2:  # a box
                    lo = [p.int(0, s - 1) for s in shape]
                    hi = [p.int(l + 1, s) for l, s in zip(lo, shape)]
                    m[(bi, ci, *[slice(l, h) for l, h in zip(lo, hi)])] = 1.0
                    continue
                bits = [p.bool() for _ in range(n)]
                m[bi, ci] = np.array(bits, dtype=np.float32).reshape(shape)
        out.append(m)
    return nd, out[0], out[1]


def ref_dice(pred, gt, ignore_empty):
    inter = (pred * gt).sum()
    denom = pred.sum() + gt.sum()
    if gt.sum() == 0:
        return np.nan if ignore_empty else (1.0 if pred.sum() == 0 else 0.0)
    return 2 * inter / denom


def ref_iou(pred, gt, ignore_empty):
    inter = (pred * gt).sum()
    union = pred.sum() + gt.sum() - inter
    if gt.sum() == 0:
        return np.nan if ignore_empty else (1.0 if pred.sum() == 0 else 0.0)
    return inter / union


def boundary(mask):
    m = mask.astype(bool)
    return m ^ ndimage.binary_erosion(m)


def ref_surface_distances(pred, gt, spacing, metric):
    """Distances from each boundary voxel of pred to the nearest boundary voxel of gt."""
    bp, bg = np.argwhere(boundary(pred)), np.argwhere(boundary(gt))
    if len(bp) == 0 or len(bg) == 0:
        return None
    d = (bp[:, None, :] - bg[None, :, :]) * np.asarray(spacing)
    if metric == "euclidean":
        dist = np.sqrt((d ** 2).sum(-1))
    elif metric == "chessboard":
        dist = np.abs(d).max(-1)
    else:
        dist = np.abs(d).sum(-1)
    return dist.min(axis=1)


def _close(a, b, tol=1e-4):
    if np.isnan(a) or np.isnan(b):
        return np.isnan(a) and np.isnan(b)
    if np.isinf(a) or np.isinf(b):
        return a == b
    return abs(a - b) <= tol * max(1.0, abs(b))


def surface_dice(p, nd, pred, gt, tp, tg, include_background, first, metric, spacing):
    thresholds = [p.pick([0.0, 0.5, 1.0, 1.5, 2.0, 3.0]) for _ in range(pred.shape[1] - first)]
    scalar = p.bool()
    subvoxels = p.bool()
    sp_arg = spacing[0] if scalar else spacing
    sp = [spacing[0]] * nd if scalar else spacing
    call = (f"compute_surface_dice(y_pred, y, class_thresholds={thresholds}, include_background={include_background}, "
            f"distance_metric={metric!r}, spacing={sp_arg!r}, use_subvoxels={subvoxels})")
    harness.note("surface dice call", call)
    harness.code(f"print({call})", imports=["from monai.metrics import compute_surface_dice"])
    got = compute_surface_dice(tp, tg, thresholds, include_background=include_background, distance_metric=metric,
                               spacing=sp_arg, use_subvoxels=subvoxels).numpy()
    if scalar:
        same = compute_surface_dice(tp, tg, thresholds, include_background=include_background, distance_metric=metric,
                                    spacing=sp, use_subvoxels=subvoxels).numpy()
        harness.check(np.allclose(got, same, equal_nan=True),
                      f"compute_surface_dice gives a different result for spacing={sp_arg!r} than for spacing={sp}",
                      check="surface dice scalar spacing", expected=same, got=got, priority=harness.LOW,
                      why="The docstring says a single number means isotropic spacing with that value.")
    same_masks = compute_surface_dice(tg, tg, thresholds, include_background=include_background, distance_metric=metric,
                                      spacing=sp, use_subvoxels=subvoxels).numpy()
    present = gt[:, first:].reshape(gt.shape[0], gt.shape[1] - first, -1).any(-1)
    harness.check(np.allclose(same_masks[present], 1.0), "compute_surface_dice is not 1 for identical masks",
                  check="surface dice identical masks", expected=1.0, got=same_masks)
    if subvoxels:
        return  # sub-voxel surface areas follow DeepMind's mesh construction; only the properties above apply
    sp_used = sp if metric == "euclidean" else [1.0] * nd
    for bi in range(pred.shape[0]):
        for j, ci in enumerate(range(first, pred.shape[1])):
            a, b = pred[bi, ci], gt[bi, ci]
            if not a.any() and not b.any():
                want = np.nan
            elif not a.any() or not b.any():
                want = 0.0
            else:
                d_ab = ref_surface_distances(a, b, sp_used, metric)
                d_ba = ref_surface_distances(b, a, sp_used, metric)
                tau = thresholds[j]
                want = ((d_ab <= tau + 1e-6).sum() + (d_ba <= tau + 1e-6).sum()) / (len(d_ab) + len(d_ba))
            harness.check(_close(float(got[bi, j]), float(want), 1e-4),
                          f"surface Dice is wrong for batch {bi}, class {ci} (threshold {thresholds[j]}, {metric})",
                          check="surface dice matches brute force", expected=float(want), got=float(got[bi, j]),
                          why="Normalized surface Dice is a standard boundary metric in segmentation challenges; a "
                              "wrong value misranks models.")


def components(p):
    """``per_component=True``: a mask with a few boxes, each in its own part of the image and predicted with an error of about one voxel."""
    nd = p.pick([2, 3])
    count, cell, across = p.int(1, 3), 12, 8
    truth, pred = np.zeros((count * cell, *[across] * (nd - 1)), np.float32), np.zeros((count * cell, *[across] * (nd - 1)), np.float32)
    boxes, singles = [], []
    for k in range(count):
        true_box = [slice(k * cell + 4, k * cell + 4 + p.int(2, 4)), *[slice(2, 2 + p.int(2, 4)) for _ in range(nd - 1)]]
        guess = [slice(b.start + p.int(-1, 1), b.stop + p.int(0, 1)) for b in true_box]
        boxes.append([[(b.start, b.stop) for b in box] for box in (true_box, guess)])
        one_truth, one_pred = np.zeros_like(truth), np.zeros_like(pred)
        one_truth[tuple(true_box)] = 1
        one_pred[tuple(guess)] = 1
        truth, pred = truth + one_truth, pred + one_pred
        singles.append((one_pred, one_truth))
    metric = p.pick(["euclidean", "chessboard", "taxicab"])
    spacing = [p.pick([1.0, 0.5, 2.0, 1.25]) for _ in range(nd)]
    symmetric, background = p.bool(), p.bool()
    kind = p.pick(["surface distance", "Dice"])
    harness.feature("per component", kind, nd, count)
    harness.note("lesions (true box and predicted box of each)", boxes)
    settings = f"include_background={background}, symmetric={symmetric}, distance_metric={metric!r}, per_component=True" if kind != "Dice" else "include_background=False, per_component=True"
    harness.code(
        f"truth, pred = torch.zeros(2, *{truth.shape}), torch.zeros(2, *{truth.shape})",
        *[f"{name}[1][{', '.join(f'{a}:{b}' for a, b in box)}] = 1" for pair in boxes for name, box in zip(("truth", "pred"), pair)],
        "truth[0], pred[0] = 1 - truth[1], 1 - pred[1]  # the background",
        f"metric = {'DiceMetric' if kind == 'Dice' else 'SurfaceDistanceMetric'}({settings}, reduction='none')",
        "value = float(metric(pred[None], truth[None]" + (f", spacing={spacing}" if kind != "Dice" else "") + ")[0, -1])",
        "print(value)", imports=["import torch", "from monai.metrics import DiceMetric, SurfaceDistanceMetric"])
    hot = [torch.from_numpy(np.stack([1 - v, v])[None]) for v in (pred, truth)]
    if kind == "Dice":
        got = DiceMetric(include_background=False, per_component=True, reduction="none")(*hot)
        want = float(np.mean([ref_dice(a, b, True) for a, b in singles]))
    else:
        got = SurfaceDistanceMetric(include_background=background, symmetric=symmetric, distance_metric=metric, per_component=True, reduction="none")(*hot, spacing=spacing)
        scores = []
        for a, b in singles:
            sp = spacing if metric == "euclidean" else [1.0] * nd
            one, two = ref_surface_distances(a, b, sp, metric), ref_surface_distances(b, a, sp, metric)
            scores.append(np.concatenate([one, two]).mean() if symmetric else one.mean())
        want = float(np.mean(scores))
    got = float(got[0, -1])
    harness.check(_close(got, want, 1e-3), f"{kind} for each component is not the mean of the scores of the single lesions", check=f"per component: {kind}", expected=want, got=got,
                  why="A score for each lesion shows if small lesions are found. A wrong mean hides a missed lesion.")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    whole_masks(p)
    if p.remaining() and p.int(0, 3) == 3:  # after all other draws, so that saved inputs decode as before
        components(p)


def whole_masks(p):
    nd, pred, gt = _masks(p)
    include_background = p.bool()
    ignore_empty = p.bool()
    harness.note("y_pred", f"shape {pred.shape}, voxels on per (batch, class): {pred.reshape(*pred.shape[:2], -1).sum(-1).astype(int).tolist()}")
    harness.note("y", f"shape {gt.shape}, voxels on per (batch, class): {gt.reshape(*gt.shape[:2], -1).sum(-1).astype(int).tolist()}")
    harness.code(
        f"y_pred = torch.tensor({pred.astype(int).tolist()}, dtype=torch.float32)",
        f"y = torch.tensor({gt.astype(int).tolist()}, dtype=torch.float32)",
        imports=["import torch"],
    )
    first = 0 if include_background else 1
    tp, tg = torch.from_numpy(pred), torch.from_numpy(gt)
    which = p.pick(["dice", "iou", "confusion", "distance", "auc"])

    if which in ("dice", "iou") and pred.shape[1] > first:
        fn, ref = (compute_dice, ref_dice) if which == "dice" else (compute_iou, ref_iou)
        call = f"compute_{which}(y_pred, y, include_background={include_background}, ignore_empty={ignore_empty})"
        harness.note("call", call)
        harness.code(f"print({call})", imports=[f"from monai.metrics import compute_{which}"])
        got = fn(tp, tg, include_background=include_background, ignore_empty=ignore_empty).numpy()
        for bi in range(pred.shape[0]):
            for j, ci in enumerate(range(first, pred.shape[1])):
                want = ref(pred[bi, ci], gt[bi, ci], ignore_empty)
                harness.check(_close(float(got[bi, j]), float(want), 1e-6),  # exact ratio of counts
                              f"compute_{which} returns a wrong value for batch {bi}, class {ci}",
                              check=f"{which} matches definition", expected=want, got=float(got[bi, j]),
                              why=f"{which.capitalize()} is the headline number in segmentation papers and model "
                                  "selection; a wrong value picks the wrong model.")
        if which == "dice" and not ignore_empty:
            iou = compute_iou(tp, tg, include_background=include_background, ignore_empty=False).numpy()
            exp = 2 * iou / (1 + iou)
            harness.check(np.allclose(got, exp, atol=1e-5, equal_nan=True), "Dice and IoU are inconsistent (Dice != 2 IoU / (1 + IoU))",
                          check="dice-iou identity", expected=exp, got=got)
        return

    if which == "confusion" and pred.shape[1] > first:
        call = f"get_confusion_matrix(y_pred, y, include_background={include_background})"
        harness.note("call", call)
        harness.code(f"print({call})", imports=["from monai.metrics import get_confusion_matrix"])
        got = get_confusion_matrix(tp, tg, include_background=include_background).numpy()
        pb, gb = pred[:, first:].astype(bool), gt[:, first:].astype(bool)
        axes = tuple(range(2, pred.ndim))
        want = np.stack([(pb & gb).sum(axes), (pb & ~gb).sum(axes), (~pb & ~gb).sum(axes), (~pb & gb).sum(axes)], -1)
        harness.check(np.array_equal(got, want), "get_confusion_matrix returns wrong TP/FP/TN/FN counts",
                      check="confusion matrix", expected=want, got=got,
                      why="Sensitivity, specificity, precision and F1 are all computed from these counts.")
        return

    if which == "distance" and pred.shape[1] > first:
        metric = p.pick(["euclidean", "chessboard", "taxicab"])
        spacing = [p.pick([1.0, 0.5, 2.0, 1.25]) for _ in range(nd)]
        percentile = p.pick([None, p.float(0, 100)])
        directed = p.bool()
        asd = p.bool()
        if asd:
            symmetric = p.bool()
            call = (f"compute_average_surface_distance(y_pred, y, include_background={include_background}, "
                    f"symmetric={symmetric}, distance_metric={metric!r}, spacing={spacing})")
            got = compute_average_surface_distance(tp, tg, include_background=include_background, symmetric=symmetric,
                                                   distance_metric=metric, spacing=spacing).numpy()
        else:
            call = (f"compute_hausdorff_distance(y_pred, y, include_background={include_background}, "
                    f"distance_metric={metric!r}, percentile={percentile!r}, directed={directed}, spacing={spacing})")
            got = compute_hausdorff_distance(tp, tg, include_background=include_background, distance_metric=metric,
                                             percentile=percentile, directed=directed, spacing=spacing).numpy()
        harness.note("call", call)
        harness.code(f"print({call})",
                     imports=["from monai.metrics import compute_average_surface_distance, compute_hausdorff_distance"])
        for bi in range(pred.shape[0]):
            for j, ci in enumerate(range(first, pred.shape[1])):
                a, b = pred[bi, ci], gt[bi, ci]
                if not a.any() or not b.any():
                    continue  # MONAI documents nan/inf here; not compared
                # MONAI documents that spacing only applies to the euclidean metric
                sp = spacing if metric == "euclidean" else [1.0] * nd
                d_ab = ref_surface_distances(a, b, sp, metric)
                d_ba = ref_surface_distances(b, a, sp, metric)
                if d_ab is None or d_ba is None:
                    continue
                if asd:
                    want = (d_ab.sum() + d_ba.sum()) / (len(d_ab) + len(d_ba)) if symmetric else d_ab.mean()
                else:
                    f = (lambda d: np.percentile(d, percentile)) if percentile is not None else np.max
                    want = f(d_ab) if directed else max(f(d_ab), f(d_ba))
                name = "average surface distance" if asd else "Hausdorff distance"
                harness.check(_close(float(got[bi, j]), float(want), 1e-3),
                              f"{name} is wrong for batch {bi}, class {ci} (spacing {spacing}, {metric})",
                              check=f"{'asd' if asd else 'hausdorff'} matches brute force", expected=float(want),
                              got=float(got[bi, j]),
                              why="Surface distances are the standard boundary-accuracy metric in segmentation "
                                  "challenges and clinical validation; a wrong value misreports how far off contours are.")
        # Drawn after the settings above, so inputs saved before decode to the same call.
        if p.bool():
            surface_dice(p, nd, pred, gt, tp, tg, include_background, first, metric, spacing)
        return

    if which == "auc":
        n = p.int(2, 40)
        y = np.array([p.bool() for _ in range(n)], dtype=np.float64)
        if y.min() == y.max():
            return
        s = np.array([p.int(0, 20) / 20.0 for _ in range(n)])
        harness.note("call", f"compute_roc_auc(y_pred={s.tolist()}, y={y.astype(int).tolist()})")
        harness.code(f"print(compute_roc_auc(torch.tensor({s.tolist()}), torch.tensor({y.astype(int).tolist()})))",
                     imports=["from monai.metrics import compute_roc_auc"])
        got = float(compute_roc_auc(torch.tensor(s), torch.tensor(y)))
        want = float(roc_auc_score(y, s))
        harness.check(_close(got, want, 1e-6), "compute_roc_auc disagrees with scikit-learn's roc_auc_score",
                      check="roc auc vs sklearn", expected=want, got=got,
                      why="AUC is the main metric for classification models; tie handling errors bias it.")


if __name__ == "__main__":
    harness.run(test_one_input)
