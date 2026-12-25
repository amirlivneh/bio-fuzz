#!/usr/bin/env python3
"""Fuzz the chemprop calibrators that the ``uncertainty`` target does not reach.

* MVE weighting (an ensemble of models that each predict a variance): the fitted weights are a
  probability vector per task, ``apply`` returns the weighted average of the variances, and the
  fit is never worse than the equal weights it starts from.
* Platt scaling, with and without the training targets that switch on Platt's correction of the
  calibration targets: the fit is never worse than the identity it starts from, ``apply`` is the
  documented formula, calibrated probabilities stay inside (0, 1), and the caller's targets are
  left unchanged.
* Multilabel conformal sets: the thresholds are the documented quantiles of the documented scores
  (NumPy reference), ``apply`` returns an in-set and an out-set flag per task, and the evaluator
  reports the fraction of rows whose true labels lie between the two sets.
* Adaptive multiclass conformal sets: the scores are the cumulative probability down to the true
  class, the label sets cover at least ``1 - alpha`` of the calibration data, and a set that
  contains a class also contains every more probable class.
"""

import logging
import math
import warnings

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import numpy as np
    import torch

    from chemprop.uncertainty import (
        AdaptiveMulticlassConformalCalibrator,
        MulticlassConformalEvaluator,
        MultilabelConformalCalibrator,
        MultilabelConformalEvaluator,
        MVEWeightingCalibrator,
        PlattCalibrator,
    )

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
IMPORTS = ["import torch", "from chemprop import uncertainty"]
WHY = ("Calibrated uncertainties are what a chemist acts on. A calibrator that fits worse than doing nothing, or "
       "reports numbers its documentation does not describe, makes every confidence statement wrong.")


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def _mask(p, n, t, keep=1):
    mask = np.ones((n, t), dtype=bool)
    if p.bool():
        for _ in range(p.int(0, n)):
            mask[p.int(0, n - 1), p.int(0, t - 1)] = False
    for j in range(t):  # every task keeps some targets
        for i in range(n):
            if mask[:, j].sum() >= min(keep, n):
                break
            mask[i, j] = True
    return mask


def _alpha(p):
    return harness.setting("alpha", p.pick([0.1, 0.05, 0.2, 0.5, 0.01, 0.9, 0.25, 0.3333]), 0.1)


def gaussian_nll(errors, variances):
    return float(np.sum(np.log(2 * np.pi * variances) / 2 + errors ** 2 / (2 * variances)))


def mve_weighting(p) -> None:
    m, n, t = p.int(1, 4), p.int(2, 16), p.int(1, 3)
    preds = np.round(p.floats(n * t, -10.0, 10.0), 2).reshape(n, t).astype(np.float32)
    targets = (preds + np.round(p.floats(n * t, -3.0, 3.0), 2).reshape(n, t)).astype(np.float32)
    uncs = (0.05 + np.abs(np.round(p.floats(m * n * t, 0.0, 4.0), 2))).reshape(m, n, t).astype(np.float32)
    mask = _mask(p, n, t, keep=2)
    harness.note("data", {"models": m, "preds": preds.tolist(), "variances": uncs.tolist(),
                          "targets": targets.tolist(), "mask": mask.tolist()}, limit=3000)
    harness.code(
        f"preds, targets = torch.tensor({preds.tolist()}), torch.tensor({targets.tolist()})",
        f"variances = torch.tensor({uncs.tolist()})  # models x molecules x tasks",
        f"mask = torch.tensor({mask.tolist()})",
        "cal = uncertainty.MVEWeightingCalibrator().fit(preds, variances, targets, mask)",
        "print('weights per model and task:', cal.scalings.squeeze(1))",
        "print('calibrated variances:', cal.apply(variances))",
        imports=IMPORTS)
    tp, tu, tt, tm = map(torch.from_numpy, (preds, uncs, targets, mask))
    cal = MVEWeightingCalibrator().fit(tp, tu, tt, tm)
    w = cal.scalings.numpy().astype(np.float64)
    check(w.shape == (m, 1, t), "MVEWeightingCalibrator does not fit one weight per model and task",
          "mve weights shape", (m, 1, t), w.shape)
    w = w[:, 0, :]
    check((w >= 0).all() and np.allclose(w.sum(0), 1, atol=1e-6),
          "MVEWeightingCalibrator's weights are not a probability vector per task", "mve weights sum to one",
          "weights >= 0 that sum to 1 per task", w)
    applied = cal.apply(tu).numpy().astype(np.float64)
    want = (uncs.astype(np.float64) * w[:, None, :]).sum(0)
    check(applied.shape == (n, t) and np.allclose(applied, want, rtol=1e-5),
          "MVEWeightingCalibrator.apply is not the weighted average of the models' variances", "mve apply",
          want, applied)
    for j in range(t):
        rows = mask[:, j]
        errors = (preds[rows, j] - targets[rows, j]).astype(np.float64)
        v = uncs[:, rows, j].astype(np.float64)
        fitted, start = gaussian_nll(errors, (v * w[:, j:j + 1]).sum(0)), gaussian_nll(errors, v.mean(0))
        check(fitted <= start + 1e-6 * (1 + abs(start)),
              "MVEWeightingCalibrator returns weights with a higher negative log-likelihood than the equal weights "
              "it starts from", "mve fit not worse than equal weights", f"at most {start:.6g}", fitted)


def bernoulli_nll(probs, targets):
    probs = np.clip(probs, 1e-300, 1 - 1e-16)
    return float(-np.sum(targets * np.log(probs) + (1 - targets) * np.log(1 - probs)))


def platt(p) -> None:
    n, t = p.int(2, 20), p.int(1, 3)
    uncs = np.array([[p.int(1, 19) / 20 for _ in range(t)] for _ in range(n)], dtype=np.float32)
    dtype = harness.setting("targets dtype", p.pick(["float32", "int64", "bool"]), "float32")
    targets = np.array([[p.int(0, 1) for _ in range(t)] for _ in range(n)]).astype(dtype)
    mask = _mask(p, n, t, keep=2)
    training = None
    if p.bool():
        n_train = p.int(1, 30)
        training = np.array([[p.int(0, 1) for _ in range(t)] for _ in range(n_train)], dtype=np.float32)
        if p.bool():
            training[p.int(0, n_train - 1), p.int(0, t - 1)] = np.nan  # a missing training target
    harness.setting("training targets", training is not None, False)
    harness.note("data", {"probabilities": uncs.tolist(), "targets": targets.tolist(), "mask": mask.tolist(),
                          "training targets": None if training is None else training.tolist()}, limit=3000)
    harness.code(
        f"probs = torch.tensor({uncs.tolist()})",
        f"targets = torch.tensor({targets.tolist()}, dtype=torch.{dtype})",
        f"mask = torch.tensor({mask.tolist()})",
        "training = None" if training is None else
        f"training = torch.tensor({[[None if math.isnan(v) else v for v in row] for row in training.tolist()]!r}"
        .replace("None", "float('nan')") + ")",
        "before = targets.clone()",
        "cal = uncertainty.PlattCalibrator().fit(probs, targets, mask, training)",
        "print('a, b:', cal.a, cal.b)",
        "print('calibrated:', cal.apply(probs))",
        "print('targets unchanged:', torch.equal(before, targets))",
        imports=IMPORTS)
    tu, tt, tm = torch.from_numpy(uncs), torch.from_numpy(targets), torch.from_numpy(mask)
    ttrain = None if training is None else torch.from_numpy(training)
    before = tt.clone()
    cal = PlattCalibrator().fit(tu, tt, tm, ttrain)
    a, b = cal.a.numpy().astype(np.float64), cal.b.numpy().astype(np.float64)
    check(a.shape == (t,) and b.shape == (t,), "PlattCalibrator does not fit one (a, b) pair per task",
          "platt parameter shape", (t,), (a.shape, b.shape))
    check(torch.equal(before, tt), "PlattCalibrator.fit changes the calibration targets the caller passed in",
          "platt leaves targets unchanged", before.tolist(), tt.tolist(), priority=harness.MID)

    u64 = uncs.astype(np.float64)
    logit = np.log(u64 / (1 - u64))
    y = before.numpy().astype(np.float64)
    for j in range(t):
        rows = mask[:, j]
        yj = y[rows, j].copy()
        if training is not None:
            # Platt (1999): use (N+ + 1) / (N+ + 2) for positives and 1 / (N- + 2) for negatives
            n_pos, n_neg = float((training[:, j] == 1).sum()), float((training[:, j] == 0).sum())
            yj = np.where(yj == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
        fitted = bernoulli_nll(1 / (1 + np.exp(-(a[j] * logit[rows, j] + b[j]))), yj)
        start = bernoulli_nll(u64[rows, j], yj)
        check(fitted <= start + 1e-6 * (1 + abs(start)),
              "PlattCalibrator returns parameters with a higher negative log-likelihood than the identity it starts "
              "from" + (" (with Platt's corrected targets)" if training is not None else ""),
              "platt fit not worse than identity", f"at most {start:.6g}", fitted)
    applied = cal.apply(tu).numpy().astype(np.float64)
    want = 1 / (1 + np.exp(-(a * logit + b)))
    check(applied.shape == (n, t) and np.allclose(applied, want, rtol=1e-4, atol=1e-6),
          "PlattCalibrator.apply is not sigmoid(a * logit(p) + b)", "platt apply", want, applied)
    check(np.isfinite(applied).all() and (applied >= 0).all() and (applied <= 1).all(),
          "PlattCalibrator.apply returns values outside [0, 1]", "platt probabilities in range", "0 <= p <= 1",
          applied)


def multilabel_conformal(p) -> None:
    n, t = p.int(1, 16), p.int(2, 4)
    alpha = _alpha(p)
    # distinct probabilities per row: no ties between labels
    probs = np.array([[p.int(1, 99) / 100 for _ in range(t)] for _ in range(n)], dtype=np.float32)
    targets = np.array([[p.int(0, 1) for _ in range(t)] for _ in range(n)], dtype=np.float32)
    if not harness.setting("rows with one kind of label", p.int(0, 7) == 7, False):
        for row in targets:  # most inputs: every row has a negative and a positive label
            if not (row == 0).any():
                row[p.int(0, t - 1)] = 0
            if not (row == 1).any():
                row[[j for j in range(t) if row[j] == 0][p.int(0, t - 2)]] = 1
    masked = harness.setting("missing targets", p.int(0, 3) == 3, False)
    mask = _mask(p, n, t) if masked else np.ones((n, t), dtype=bool)
    harness.note("calibration data", {"probabilities": probs.tolist(), "targets": targets.tolist(),
                                      "mask": mask.tolist()}, limit=3000)
    harness.code(
        f"probs, targets = torch.tensor({probs.tolist()}), torch.tensor({targets.tolist()})",
        f"mask = torch.tensor({mask.tolist()})",
        f"cal = uncertainty.MultilabelConformalCalibrator(alpha={alpha}).fit(probs, targets, mask)",
        "print('thresholds (in, out):', cal.tin, cal.tout)",
        "sets = cal.apply(probs)  # molecules x tasks x (in-set, out-set)",
        "print(sets)",
        "print('coverage:', uncertainty.MultilabelConformalEvaluator().evaluate(sets, targets, mask))",
        imports=IMPORTS)
    known0, known1 = (targets == 0) & mask, (targets == 1) & mask
    if not known0.any() or not known1.any():
        return  # no negative or no positive label: a threshold has no data
    tp, tt, tm = torch.from_numpy(probs), torch.from_numpy(targets), torch.from_numpy(mask)
    cal = MultilabelConformalCalibrator(alpha=alpha).fit(tp, tt, tm)

    def rank(scores, q):  # torch.quantile(..., interpolation="higher")
        return np.sort(scores)[math.ceil(q * (len(scores) - 1) - 1e-9)]

    scores = -probs.astype(np.float64)
    # in-set score of a row: the smallest score among its negative labels; out-set score: the largest
    # among its positive labels. Rows with no such label do not take part.
    s_in = np.array([scores[i][known0[i]].min() for i in range(n) if known0[i].any()])
    s_out = np.array([scores[i][known1[i]].max() for i in range(n) if known1[i].any()])
    want_in, want_out = rank(s_in, alpha / 2), rank(s_out, 1 - alpha / 2)
    check(np.isclose(float(cal.tin), want_in, atol=1e-6) and np.isclose(float(cal.tout), want_out, atol=1e-6),
          "MultilabelConformalCalibrator's thresholds are not the documented quantiles (alpha / 2 and "
          "1 - alpha / 2) of the per-row scores" + (" when some targets are missing" if masked else ""),
          "multilabel conformal thresholds" + (" with missing targets" if masked else ""),
          (want_in, want_out), (float(cal.tin), float(cal.tout)), priority=harness.MID)
    sets = cal.apply(tp)
    check(tuple(sets.shape) == (n, t, 2) and set(np.unique(sets.numpy())) <= {0, 1},
          "MultilabelConformalCalibrator.apply does not return an in-set and an out-set flag per task",
          "multilabel conformal sets", (n, t, 2), tuple(sets.shape))
    s = sets.numpy()
    want_sets = np.stack([scores <= float(cal.tin), scores <= float(cal.tout)], axis=2)
    near = np.minimum(np.abs(scores - float(cal.tin)), np.abs(scores - float(cal.tout))) < 1e-6
    check((s.astype(bool) == want_sets)[~near].all(),
          "MultilabelConformalCalibrator.apply does not put the labels that score at or below each threshold in "
          "the sets", "multilabel conformal membership", want_sets.astype(int), s)
    coverage = MultilabelConformalEvaluator().evaluate(sets, tt, tm).numpy()
    inside = (s[..., 0] <= targets) & (targets <= s[..., 1])
    want_cov = np.array([inside[mask[:, j], j].mean() for j in range(t)])
    check(coverage.shape == (t,) and np.allclose(coverage, want_cov, atol=1e-6),
          "MultilabelConformalEvaluator does not report, per task, the fraction of targets that lie between the "
          "in-set and the out-set that MultilabelConformalCalibrator.apply returns",
          "multilabel conformal evaluator", want_cov, coverage)


def adaptive_conformal(p) -> None:
    n, t, k = p.int(1, 20), p.int(1, 2), p.int(2, 5)
    alpha = _alpha(p)
    # distinct probabilities per row and task, so the order of the classes is not ambiguous
    raw = np.array([[sorted_distinct(p, k) for _ in range(t)] for _ in range(n)], dtype=np.float64)
    probs = (raw / raw.sum(-1, keepdims=True)).astype(np.float32)
    targets = np.array([[p.int(0, k - 1) for _ in range(t)] for _ in range(n)])
    mask = _mask(p, n, t)
    harness.note("calibration data", {"class weights": raw.tolist(), "targets": targets.tolist(),
                                      "mask": mask.tolist()}, limit=3000)
    harness.code(
        f"probs = torch.tensor({raw.tolist()}); probs = (probs / probs.sum(-1, keepdim=True)).float()",
        f"targets, mask = torch.tensor({targets.tolist()}), torch.tensor({mask.tolist()})",
        f"cal = uncertainty.AdaptiveMulticlassConformalCalibrator(alpha={alpha}).fit(probs, targets, mask)",
        "sets = cal.apply(probs)",
        "print('thresholds:', cal.qhats)",
        "print(sets)",
        "print('coverage on the calibration data:', uncertainty.MulticlassConformalEvaluator().evaluate(sets, targets, mask))",
        imports=IMPORTS)
    tp, tt, tm = torch.from_numpy(probs), torch.from_numpy(targets), torch.from_numpy(mask)
    scores = AdaptiveMulticlassConformalCalibrator.nonconformity_scores(tp).numpy().astype(np.float64)
    p64 = probs.astype(np.float64)
    want_scores = np.array([[[p64[i, j][p64[i, j] >= p64[i, j, c]].sum() for c in range(k)] for j in range(t)]
                            for i in range(n)])
    check(np.allclose(scores, want_scores, atol=1e-5),
          "AdaptiveMulticlassConformalCalibrator's score of a class is not the total probability of the classes at "
          "least as probable as it", "adaptive conformal scores", want_scores, scores)
    cal = AdaptiveMulticlassConformalCalibrator(alpha=alpha).fit(tp, tt, tm)
    sets = cal.apply(tp).numpy()
    check(sets.shape == (n, t, k) and set(np.unique(sets)) <= {0, 1},
          "AdaptiveMulticlassConformalCalibrator.apply does not return one 0/1 flag per class",
          "adaptive conformal sets", (n, t, k), sets.shape)
    order = np.argsort(-p64, axis=-1)
    ranked = np.take_along_axis(sets, order, axis=-1)
    check((np.diff(ranked, axis=-1) <= 0).all(),
          "An adaptive conformal label set contains a class but leaves out a more probable class",
          "adaptive conformal sets are prefixes", "a set made of the most probable classes", sets)
    member = np.take_along_axis(sets, targets[..., None], axis=-1)[..., 0].astype(bool)
    want_cov = np.array([member[mask[:, j], j].mean() for j in range(t)])
    coverage = MulticlassConformalEvaluator().evaluate(torch.from_numpy(sets), tt, tm).numpy()
    check(np.allclose(coverage, want_cov, atol=1e-6),
          "MulticlassConformalEvaluator disagrees with the fraction of true labels inside the adaptive label sets",
          "adaptive conformal evaluator", want_cov, coverage)
    check((want_cov >= 1 - alpha - 1e-9).all(),
          "After AdaptiveMulticlassConformalCalibrator, the label sets contain the true label for "
          "less than 1 - alpha of the calibration data itself", "adaptive conformal coverage",
          f"at least {1 - alpha:.4g} per task", want_cov)


def sorted_distinct(p, k):
    """k different small weights in a fuzzed order."""
    pool = list(range(1, 2 * k + 2))
    return [pool.pop(p.int(0, len(pool) - 1)) for _ in range(k)]


KINDS = {"mve weighting": mve_weighting, "platt": platt, "multilabel conformal": multilabel_conformal,
         "adaptive conformal": adaptive_conformal}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    kind = p.pick(list(KINDS))
    harness.note("method", kind)
    KINDS[kind](p)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=lambda: harness.mode_seeds(len(KINDS)))
