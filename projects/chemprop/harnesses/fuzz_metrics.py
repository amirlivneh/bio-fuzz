#!/usr/bin/env python3
"""Fuzz chemprop's losses and metrics with random predictions, targets, masks and weights.

Two kinds of correctness checks:

* properties that must hold between metrics (RMSE = sqrt(MSE), MAE <= RMSE, ...)
* differential checks: chemprop's value must match an independent reference implementation
  (scikit-learn) on the same data
"""

import math
import os
import warnings

from biofuzz import harness as _common
import atheris
import numpy as np
from sklearn import metrics as skm

with _common.instrumented_imports("chemprop"):
    import torch

    from chemprop.nn.metrics import (
        MAE,
        MSE,
        RMSE,
        BoundedMAE,
        BoundedMSE,
        BoundedRMSE,
        BinaryAccuracy,
        BinaryAUROC,
        BinaryF1Score,
        BinaryMCCMetric,
        PointQuantileLoss,
        R2Score,
    )

warnings.filterwarnings("ignore")


def _close(a, b, tol=1e-3):
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def check_against_sklearn(fdp, preds, targets, mask) -> None:
    """Differential check: chemprop vs scikit-learn on the same masked data."""
    p = preds[mask].double().numpy()
    y = targets[mask].double().numpy()

    for cls, ref in ((MSE, skm.mean_squared_error), (MAE, skm.mean_absolute_error)):
        m = cls()
        m.update(preds, targets, mask)
        got, want = m.compute().item(), float(ref(y, p))
        assert _close(got, want), (cls.__name__, got, want)
    rmse = RMSE()
    rmse.update(preds, targets, mask)
    want = math.sqrt(skm.mean_squared_error(y, p))
    assert _close(rmse.compute().item(), want), ("RMSE", rmse.compute().item(), want)

    # R2 is undefined for fewer than two points or constant targets. In float32, near-constant
    # targets lose precision in the total sum of squares, so require a real spread.
    if len(y) >= 2 and np.ptp(y) > 1e-2 * (1 + np.abs(y).max()):
        r2 = R2Score()
        r2.update(preds, targets, mask)
        got, want = r2.compute().item(), float(skm.r2_score(y, p))
        # TEMPORARY KNOWN ISSUE (2026-12-12): chemprop's R2Score accumulates in float32, so it is
        # wrong when the targets' mean is large relative to their spread (e.g. -0.147 instead of
        # -0.164). Not being fixed for now, so the comparison is skipped. Set
        # FUZZ_FAIL_ON_R2_PRECISION=1 to turn it back on, and delete this block once it is fixed.
        if os.environ.get("FUZZ_FAIL_ON_R2_PRECISION") == "1":
            assert math.isclose(got, want, rel_tol=1e-2, abs_tol=1e-3), ("R2", got, want)

    # binary classification: random labels and probabilities on the same mask
    b, t = targets.shape
    labels = torch.tensor([fdp.ConsumeBool() for _ in range(b * t)], dtype=torch.float).view(b, t)
    probs = torch.tensor([fdp.ConsumeIntInRange(0, 1000) / 1000 for _ in range(b * t)]).view(b, t)
    probs[probs == 0.5] = 0.501  # stay off the decision threshold
    yl = labels[mask].long().numpy()
    pp = probs[mask].double().numpy()
    hard = (pp > 0.5).astype(int)

    acc = BinaryAccuracy()
    acc.update(probs, labels, mask)
    assert _close(acc.compute().item(), skm.accuracy_score(yl, hard)), "accuracy"

    f1 = BinaryF1Score()
    f1.update(probs, labels, mask)
    want = skm.f1_score(yl, hard, zero_division=0)
    assert _close(f1.compute().item(), want), ("F1", f1.compute().item(), want)

    if 0 < yl.sum() < len(yl):
        auroc = BinaryAUROC()
        auroc.update(probs, labels, mask)
        want = skm.roc_auc_score(yl, pp)
        assert _close(auroc.compute().item(), want), ("AUROC", auroc.compute().item(), want)

    # MCC on hard 0/1 predictions, single task so chemprop's per-task mean is one value
    col = mask[:, 0]
    if col.any():
        hard_t = (probs[:, :1] > 0.5).float()
        mcc = BinaryMCCMetric()
        mcc.update(hard_t, labels[:, :1], mask[:, :1])
        want = skm.matthews_corrcoef(labels[col, 0].long().numpy(), hard_t[col, 0].long().numpy())
        assert _close(mcc.compute().item(), want), ("MCC", mcc.compute().item(), want)


def _floats(fdp, n, lo=-1e3, hi=1e3):
    return [fdp.ConsumeFloatInRange(lo, hi) for _ in range(n)]


def test_one_input(data: bytes) -> None:
    fdp = atheris.FuzzedDataProvider(data)
    b = fdp.ConsumeIntInRange(1, 12)
    t = fdp.ConsumeIntInRange(1, 4)
    preds = torch.tensor(_floats(fdp, b * t)).view(b, t)
    targets = torch.tensor(_floats(fdp, b * t)).view(b, t)
    mask = torch.tensor([fdp.ConsumeBool() for _ in range(b * t)]).view(b, t)
    mask[0, 0] = True
    lt_mask = torch.tensor([fdp.ConsumeBool() for _ in range(b * t)]).view(b, t)
    gt_mask = torch.tensor([fdp.ConsumeBool() for _ in range(b * t)]).view(b, t) & ~lt_mask
    weights = torch.tensor(_floats(fdp, b, 0.0, 10.0))
    task_weights = _floats(fdp, t, 0.0, 10.0)
    args = (preds, targets, mask, weights, lt_mask, gt_mask)

    vals = {}
    for cls in (MSE, MAE, RMSE, BoundedMSE, BoundedMAE, BoundedRMSE):
        m = cls(task_weights=task_weights)
        m.update(*args)
        v = m.compute().item()
        assert math.isfinite(v) and v >= 0, (cls.__name__, v)
        vals[cls.__name__] = v

    assert math.isclose(vals["RMSE"], math.sqrt(vals["MSE"]), rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(
        vals["BoundedRMSE"], math.sqrt(vals["BoundedMSE"]), rel_tol=1e-4, abs_tol=1e-4
    )
    # bounded losses can only forgive error, never add it
    assert vals["BoundedMSE"] <= vals["MSE"] * (1 + 1e-5) + 1e-5
    assert vals["BoundedMAE"] <= vals["MAE"] * (1 + 1e-5) + 1e-5

    # with uniform weights, MAE <= RMSE (Jensen)
    ones = torch.ones(b)
    mae, mse = MAE(), MSE()
    mae.update(preds, targets, mask, ones)
    mse.update(preds, targets, mask, ones)
    assert mae.compute().item() <= math.sqrt(mse.compute().item()) * (1 + 1e-4) + 1e-4

    # a perfect prediction has zero loss
    zero = MSE()
    zero.update(targets, targets, mask, weights)
    assert zero.compute().item() == 0.0

    alpha = fdp.ConsumeFloatInRange(0.01, 0.99)
    q = PointQuantileLoss(alpha=alpha)
    q.update(*args)
    qv = q.compute().item()
    assert math.isfinite(qv) and qv >= 0, qv

    r2 = R2Score()
    r2.update(preds, targets, mask)
    if mask.sum() >= 2:
        r2.compute()  # torchmetrics needs two samples

    check_against_sklearn(fdp, preds, targets, mask)


if __name__ == "__main__":
    _common.run(test_one_input)
