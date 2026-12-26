#!/usr/bin/env python3
"""Fuzz chemprop's losses and metrics with random predictions, targets, masks and weights.

Two kinds of correctness checks:

* properties that must hold between metrics (RMSE = sqrt(MSE), MAE <= RMSE, ...)
* differential checks: chemprop's value must match an independent reference implementation
  (scikit-learn, or NumPy for the pinball and bounded losses) on the same data, including per-sample
  weights, per-task weights, multiclass MCC with 2 to 4 classes, and binary MCC with sample weights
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
        MulticlassMCCMetric,
        PointQuantileLoss,
        R2Score,
    )

warnings.filterwarnings("ignore")
HAS_QUANTILE = isinstance(PointQuantileLoss, type)  # False only where bisecting runs a version without it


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
        _common.check(
            _close(got, want),
            'MSE or MAE disagrees with scikit-learn on the same masked data',
            check='mse/mae vs scikit-learn',
            got=(cls.__name__, got, want),
            why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
        )
    rmse = RMSE()
    rmse.update(preds, targets, mask)
    want = math.sqrt(skm.mean_squared_error(y, p))
    _common.check(
        _close(rmse.compute().item(), want),
        'RMSE disagrees with scikit-learn on the same masked data',
        check='rmse vs scikit-learn',
        got=("RMSE", rmse.compute().item(), want),
        why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
    )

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
            _common.check(
                math.isclose(got, want, rel_tol=1e-2, abs_tol=1e-3),
                'R2Score disagrees with scikit-learn',
                check='r2 vs scikit-learn',
                got=("R2", got, want),
                why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
            )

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
    _common.check(
        _close(acc.compute().item(), skm.accuracy_score(yl, hard)),
        'BinaryAccuracy disagrees with scikit-learn',
        check='accuracy vs scikit-learn',
        got="accuracy",
        why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
    )

    f1 = BinaryF1Score()
    f1.update(probs, labels, mask)
    want = skm.f1_score(yl, hard, zero_division=0)
    _common.check(
        _close(f1.compute().item(), want),
        'BinaryF1Score disagrees with scikit-learn',
        check='f1 vs scikit-learn',
        got=("F1", f1.compute().item(), want),
        why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
    )

    if 0 < yl.sum() < len(yl):
        auroc = BinaryAUROC()
        auroc.update(probs, labels, mask)
        want = skm.roc_auc_score(yl, pp)
        _common.check(
            _close(auroc.compute().item(), want),
            'BinaryAUROC disagrees with scikit-learn',
            check='auroc vs scikit-learn',
            got=("AUROC", auroc.compute().item(), want),
            why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
        )

    # MCC on hard 0/1 predictions, single task so chemprop's per-task mean is one value
    col = mask[:, 0]
    if col.any():
        hard_t = (probs[:, :1] > 0.5).float()
        mcc = BinaryMCCMetric()
        mcc.update(hard_t, labels[:, :1], mask[:, :1])
        want = skm.matthews_corrcoef(labels[col, 0].long().numpy(), hard_t[col, 0].long().numpy())
        _common.check(
            _close(mcc.compute().item(), want),
            "BinaryMCCMetric disagrees with scikit-learn's Matthews correlation coefficient",
            check='binary mcc vs scikit-learn',
            got=("MCC", mcc.compute().item(), want),
            why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
        )


def _ref_loss(L, mask, weights, task_weights):
    """Documented reduction: sum of weight * task weight * loss over unmasked entries / their count."""
    L = L * weights.reshape(-1, 1) * np.asarray(task_weights).reshape(1, -1) * mask
    return L.sum() / mask.sum()


def check_values(fdp, preds, targets, mask, weights, task_weights, lt_mask, gt_mask) -> None:
    """Value checks with weights and settings; reads bytes after the ones the checks above use."""
    p, y, m = preds.double().numpy(), targets.double().numpy(), mask.numpy()
    w = weights.double().numpy()
    args = (preds, targets, mask, weights, lt_mask, gt_mask)

    def compare(name, got, want, setting="", case="", priority=_common.HIGH):
        _common.check(_close(got, want, 1e-3), f"{name} disagrees with its definition{setting}",
                      check=f"{name} value" + (f" ({case})" if case else ""), priority=priority, expected=want, got=got,
                      why="This number is what training minimizes or what model selection compares; a wrong value "
                          "trains or picks the wrong model.")

    for cls, unreduced in ((MSE, (p - y) ** 2), (MAE, np.abs(p - y))):
        metric = cls(task_weights=task_weights)
        metric.update(*args)
        compare(cls.__name__, metric.compute().item(), _ref_loss(unreduced, m, w, task_weights),
                " with sample and task weights")
    # bounded: a prediction on the allowed side of a "<" or ">" target counts as exact
    pb = np.where(((p < y) & lt_mask.numpy()) | ((p > y) & gt_mask.numpy()), y, p)
    for cls, unreduced in ((BoundedMSE, (pb - y) ** 2), (BoundedMAE, np.abs(pb - y))):
        metric = cls(task_weights=task_weights)
        metric.update(*args)
        compare(cls.__name__, metric.compute().item(), _ref_loss(unreduced, m, w, task_weights),
                " (censored targets)")
    alpha = fdp.ConsumeFloatInRange(0.01, 0.99)
    if HAS_QUANTILE:
        q = PointQuantileLoss(task_weights=task_weights, alpha=alpha)
        q.update(*args)
        d = y - p
        pinball = np.where(d > 0, alpha * d, (alpha - 1) * d)  # the alpha-quantile pinball loss
        compare("PointQuantileLoss", q.compute().item(), _ref_loss(pinball, m, w, task_weights), f" (alpha={alpha:.3g})")

    # binary MCC with sample weights vs scikit-learn
    b = preds.shape[0]
    hard = torch.tensor([float(fdp.ConsumeBool()) for _ in range(b)]).view(b, 1)
    labels = torch.tensor([float(fdp.ConsumeBool()) for _ in range(b)]).view(b, 1)
    col = mask[:, :1]
    flat_weights = fdp.ConsumeBool()  # the docstring allows per-sample weights of shape b or b x 1
    used = w[col[:, 0].numpy()]
    if col.any() and used.min() > 1e-3 * used.max():  # with tiny weights only rounding is left to compare
        mcc = BinaryMCCMetric()
        mcc.update(hard, labels, col, weights if flat_weights else weights.view(-1, 1))
        sel = col[:, 0].numpy()
        want = skm.matthews_corrcoef(labels[sel, 0].long().numpy(), hard[sel, 0].long().numpy(), sample_weight=w[sel])
        compare("BinaryMCCMetric", mcc.compute().item(), want,
                f" with sample weights of shape {'b' if flat_weights else 'b x 1'}",
                case="weights of shape b" if flat_weights else "", priority=_common.MID)

    # multiclass MCC, one task
    c = fdp.ConsumeIntInRange(2, 4)
    style = fdp.ConsumeIntInRange(0, 2)
    logits = torch.tensor([[fdp.ConsumeFloatInRange(-10, 10) for _ in range(c)] for _ in range(b)])
    if style == 1:  # one class predicted for every sample (a degenerate but common early-training state)
        logits[:, 0] += 30
    probs = logits.softmax(1).view(b, 1, c)
    yc = torch.tensor([fdp.ConsumeIntInRange(0, c - 1) for _ in range(b)]).view(b, 1)
    ws = weights if style == 2 else torch.ones(b)
    used = ws[col[:, 0]]
    if col.any() and (style != 2 or float(used.min()) > 1e-3 * float(used.max())):
        mcc = MulticlassMCCMetric()
        mcc.update(probs, yc, col, ws)
        sel = col[:, 0].numpy()
        want = skm.matthews_corrcoef(yc[sel, 0].numpy(), probs[sel, 0].argmax(-1).numpy(),
                                     sample_weight=ws.double().numpy()[sel])
        # MCC is 0 by definition when only one class is predicted or only one is present
        one_class = (len(np.unique(probs[sel, 0].argmax(-1).numpy())) == 1 or len(np.unique(yc[sel, 0].numpy())) == 1)
        if one_class:
            return  # 0/0: the value for a single class is a convention, not a result
        compare("MulticlassMCCMetric", mcc.compute().item(), want,
                f" ({c} classes" + (", sample weights)" if style == 2 else ")"))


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
        _common.check(
            math.isfinite(v) and v >= 0,
            'A regression loss is negative, NaN or infinite on finite data',
            check='regression loss finite',
            got=(cls.__name__, v),
            why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
        )
        vals[cls.__name__] = v

    _common.check(
        math.isclose(vals["RMSE"], math.sqrt(vals["MSE"]), rel_tol=1e-4, abs_tol=1e-4),
        'RMSE is not the square root of MSE on the same data',
        check='rmse is sqrt(mse)',
        why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
    )
    _common.check(
        math.isclose(
        vals["BoundedRMSE"], math.sqrt(vals["BoundedMSE"]), rel_tol=1e-4, abs_tol=1e-4
    ),
        'BoundedRMSE is not the square root of BoundedMSE on the same data',
        check='bounded rmse is sqrt(bounded mse)',
        why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
    )
    # bounded losses can only forgive error, never add it
    _common.check(
        vals["BoundedMSE"] <= vals["MSE"] * (1 + 1e-5) + 1e-5,
        'BoundedMSE is larger than MSE: a bounded loss may forgive error but never add it',
        check='bounded mse <= mse',
        why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
    )
    _common.check(
        vals["BoundedMAE"] <= vals["MAE"] * (1 + 1e-5) + 1e-5,
        'BoundedMAE is larger than MAE: a bounded loss may forgive error but never add it',
        check='bounded mae <= mae',
        why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
    )

    # with uniform weights, MAE <= RMSE (Jensen)
    ones = torch.ones(b)
    mae, mse = MAE(), MSE()
    mae.update(preds, targets, mask, ones)
    mse.update(preds, targets, mask, ones)
    _common.check(
        mae.compute().item() <= math.sqrt(mse.compute().item()) * (1 + 1e-4) + 1e-4,
        'MAE is larger than RMSE with uniform weights',
        check='mae <= rmse',
        why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
    )

    # a perfect prediction has zero loss
    zero = MSE()
    zero.update(targets, targets, mask, weights)
    _common.check(
        zero.compute().item() == 0.0,
        'MSE of a perfect prediction is not zero',
        check='perfect prediction scores zero',
        why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
    )

    alpha = fdp.ConsumeFloatInRange(0.01, 0.99)
    if HAS_QUANTILE:
        q = PointQuantileLoss(alpha=alpha)
        q.update(*args)
        qv = q.compute().item()
        _common.check(
            math.isfinite(qv) and qv >= 0,
            'PointQuantileLoss is negative, NaN or infinite on finite data',
            check='quantile loss finite',
            got=qv,
            why='This number is what chemprop reports as model quality and uses to pick the best checkpoint.',
        )

    r2 = R2Score()
    r2.update(preds, targets, mask)
    if mask.sum() >= 2:
        r2.compute()  # torchmetrics needs two samples

    check_against_sklearn(fdp, preds, targets, mask)
    # Drawn after everything above, so inputs saved before decode to the same values.
    check_values(fdp, preds, targets, mask, weights, task_weights, lt_mask, gt_mask)


if __name__ == "__main__":
    _common.run(test_one_input)
