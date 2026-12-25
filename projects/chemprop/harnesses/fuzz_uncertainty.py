#!/usr/bin/env python3
"""Fuzz chemprop's uncertainty calibrators and evaluators.

Calibration turns a model's raw uncertainty into numbers a chemist can act on ("the true value is
inside this interval 90% of the time"). The checks here are the guarantees those methods promise:

* conformal calibrators (regression and multiclass): the calibrated intervals or label sets cover at
  least ``1 - alpha`` of the calibration data they were fitted on, and the threshold is the rank the
  cited formula names (differential against a NumPy implementation);
* z-scaling: the fitted scale minimizes the Gaussian negative log-likelihood (closed form);
* evaluators: NLL (regression and multiclass) and conformal coverage against NumPy.

Values are small integers stored as floats where exact comparisons matter, so rounding cannot blur a
boundary case.
"""

import math
import warnings

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import numpy as np
    import torch

    from chemprop.uncertainty import (
        MulticlassConformalCalibrator,
        MulticlassConformalEvaluator,
        NLLMulticlassEvaluator,
        NLLRegressionEvaluator,
        RegressionConformalCalibrator,
        RegressionConformalEvaluator,
        ZScalingCalibrator,
    )

warnings.filterwarnings("ignore")
IMPORTS = ["import torch", "from chemprop import uncertainty"]
WHY_COVERAGE = ("Conformal prediction is used because of this guarantee. Intervals that cover less than 1 - alpha "
                "of the data they were calibrated on make every reported confidence level too optimistic.")


def _mask(p, n, t):
    mask = np.ones((n, t), dtype=bool)
    if p.bool():
        for _ in range(p.int(0, n)):
            mask[p.int(0, n - 1), p.int(0, t - 1)] = False
    for j in range(t):  # every task keeps at least one target
        if not mask[:, j].any():
            mask[p.int(0, n - 1), j] = True
    return mask


def _alpha(p):
    return harness.setting("alpha", p.pick([0.1, 0.05, 0.2, 0.5, 0.01, 0.9, 0.25, 0.3333]), 0.1)


def regression_conformal(p) -> None:
    n, t = p.int(1, 24), p.int(1, 3)
    alpha = _alpha(p)
    preds = np.array([[p.int(-50, 50) for _ in range(t)] for _ in range(n)], dtype=np.float32)
    targets = np.array([[p.int(-50, 50) for _ in range(t)] for _ in range(n)], dtype=np.float32)
    uncs = np.array([[p.int(0, 20) for _ in range(t)] for _ in range(n)], dtype=np.float32)
    mask = _mask(p, n, t)
    harness.profile("targets", targets - preds)
    harness.note("calibration data", {"preds": preds.tolist(), "half intervals": uncs.tolist(),
                                      "targets": targets.tolist(), "mask": mask.tolist()})
    harness.code(
        f"preds, uncs = torch.tensor({preds.tolist()}), torch.tensor({uncs.tolist()})",
        f"targets, mask = torch.tensor({targets.tolist()}), torch.tensor({mask.tolist()})",
        f"cal = uncertainty.RegressionConformalCalibrator(alpha={alpha}).fit(preds, uncs, targets, mask)",
        "print('qhat per task:', cal.qhats)",
        "print('coverage on the calibration data:', uncertainty.RegressionConformalEvaluator().evaluate(preds, cal.apply(uncs), targets, mask))",
        imports=IMPORTS)
    tp, tu, tt, tm = map(torch.from_numpy, (preds, uncs, targets, mask))
    cal = RegressionConformalCalibrator(alpha=alpha).fit(tp, tu, tt, tm)
    out = cal.apply(tu)
    harness.check(tuple(out.shape) == (n, t), "RegressionConformalCalibrator.apply changes the shape of the intervals",
                  check="regression conformal shape", expected=(n, t), got=tuple(out.shape))
    coverage = RegressionConformalEvaluator().evaluate(tp, out, tt, tm).numpy()
    want_cov = np.array([(np.abs(targets[:, j] - preds[:, j]) <= out.numpy()[:, j])[mask[:, j]].mean() for j in range(t)])
    harness.check(np.allclose(coverage, want_cov, atol=1e-6),
                  "RegressionConformalEvaluator disagrees with the fraction of targets inside their intervals",
                  check="regression conformal evaluator", expected=want_cov, got=coverage,
                  why="This number is the reported coverage of the model's prediction intervals.")
    harness.check((want_cov >= 1 - alpha - 1e-9).all(),
                  f"After RegressionConformalCalibrator(alpha={alpha}), the intervals cover less than 1 - alpha of "
                  "the calibration data itself",
                  check="regression conformal coverage", expected=f"at least {1 - alpha:.4g} per task", got=want_cov,
                  why=WHY_COVERAGE)
    # The cited formula: qhat is the ceil((n + 1)(1 - alpha))-th smallest score (the largest when
    # that rank exceeds n).
    want_q = []
    for j in range(t):
        m = mask[:, j]
        scores = np.sort(np.maximum(preds[m, j] - uncs[m, j] - targets[m, j], targets[m, j] - preds[m, j] - uncs[m, j]))
        k = min(len(scores), math.ceil((len(scores) + 1) * (1 - alpha)))
        want_q.append(scores[max(k, 1) - 1])
    got_q = cal.qhats.numpy()
    harness.check(np.allclose(got_q, want_q),
                  f"RegressionConformalCalibrator(alpha={alpha}) does not use the ceil((n+1)(1-alpha))-th smallest "
                  "score as its threshold, the rank its documentation gives",
                  check="regression conformal threshold rank", expected=np.array(want_q), got=got_q,
                  priority=harness.MID,
                  why="A threshold one rank too high makes every interval wider than the guarantee needs, so the "
                      "model looks less certain than it is; one rank too low breaks the coverage guarantee.")


def multiclass_conformal(p) -> None:
    n, t, k = p.int(1, 20), p.int(1, 2), p.int(2, 5)
    alpha = _alpha(p)
    raw = np.array([[[p.int(1, 9) for _ in range(k)] for _ in range(t)] for _ in range(n)], dtype=np.float64)
    probs = (raw / raw.sum(-1, keepdims=True)).astype(np.float32)
    targets = np.array([[p.int(0, k - 1) for _ in range(t)] for _ in range(n)])
    mask = _mask(p, n, t)
    harness.note("calibration data", {"probabilities": probs.round(4).tolist(), "targets": targets.tolist(),
                                      "mask": mask.tolist()})
    harness.code(
        f"probs = torch.tensor({raw.tolist()}); probs = (probs / probs.sum(-1, keepdim=True)).float()",
        f"targets, mask = torch.tensor({targets.tolist()}), torch.tensor({mask.tolist()})",
        f"cal = uncertainty.MulticlassConformalCalibrator(alpha={alpha}).fit(probs, targets, mask)",
        "sets = cal.apply(probs)",
        "print('coverage on the calibration data:', uncertainty.MulticlassConformalEvaluator().evaluate(sets, targets, mask))",
        imports=IMPORTS)
    tp, tt, tm = torch.from_numpy(probs), torch.from_numpy(targets), torch.from_numpy(mask)
    cal = MulticlassConformalCalibrator(alpha=alpha).fit(tp, tt, tm)
    sets = cal.apply(tp)
    harness.check(tuple(sets.shape) == (n, t, k) and set(np.unique(sets.numpy())) <= {0, 1},
                  "MulticlassConformalCalibrator.apply does not return one 0/1 flag per class",
                  check="multiclass conformal sets", expected=(n, t, k), got=tuple(sets.shape))
    member = np.take_along_axis(sets.numpy(), targets[..., None], axis=-1)[..., 0].astype(bool)
    want_cov = np.array([member[mask[:, j], j].mean() for j in range(t)])
    coverage = MulticlassConformalEvaluator().evaluate(sets, tt, tm).numpy()
    harness.check(np.allclose(coverage, want_cov, atol=1e-6),
                  "MulticlassConformalEvaluator disagrees with the fraction of true labels inside their label sets",
                  check="multiclass conformal evaluator", expected=want_cov, got=coverage,
                  why="This number is the reported coverage of the model's label sets.")
    harness.check((want_cov >= 1 - alpha - 1e-9).all(),
                  f"After MulticlassConformalCalibrator(alpha={alpha}), the label sets contain the true label for "
                  "less than 1 - alpha of the calibration data itself",
                  check="multiclass conformal coverage", expected=f"at least {1 - alpha:.4g} per task", got=want_cov,
                  why=WHY_COVERAGE)

    nll = NLLMulticlassEvaluator().evaluate(tp, tt, tm).numpy()
    want = np.array([-np.log(np.take_along_axis(probs[:, j].astype(np.float64), targets[:, j, None], axis=-1)[mask[:, j], 0]).mean()
                     for j in range(t)])
    harness.check(np.allclose(nll, want, rtol=1e-4, atol=1e-5),
                  "NLLMulticlassEvaluator disagrees with the mean of -log(probability of the true class)",
                  check="multiclass nll", expected=want, got=nll,
                  why="This is the score chemprop reports for how well calibrated class probabilities are.")


def regression_nll_and_zscaling(p) -> None:
    n, t = p.int(2, 24), p.int(1, 3)
    preds = p.floats(n * t, -10.0, 10.0).reshape(n, t).astype(np.float32)
    targets = (preds + p.floats(n * t, -3.0, 3.0).reshape(n, t)).astype(np.float32)
    variances = (0.05 + np.abs(p.floats(n * t, 0.0, 4.0))).reshape(n, t).astype(np.float32)
    mask = _mask(p, n, t)
    harness.note("data", {"preds": preds.tolist(), "variances": variances.tolist(), "targets": targets.tolist(),
                          "mask": mask.tolist()})
    harness.code(
        f"preds, variances = torch.tensor({preds.tolist()}), torch.tensor({variances.tolist()})",
        f"targets, mask = torch.tensor({targets.tolist()}), torch.tensor({mask.tolist()})",
        "print('NLL:', uncertainty.NLLRegressionEvaluator().evaluate(preds, variances, targets, mask))",
        "cal = uncertainty.ZScalingCalibrator().fit(preds, variances, targets, mask)",
        "print('scale:', cal.scalings, 'expected sqrt(mean(err**2 / var)) per task')",
        imports=IMPORTS)
    tp, tv, tt, tm = map(torch.from_numpy, (preds, variances, targets, mask))
    p64, v64, t64 = preds.astype(np.float64), variances.astype(np.float64), targets.astype(np.float64)
    nll = NLLRegressionEvaluator().evaluate(tp, tv, tt, tm).numpy()
    per = np.log(2 * np.pi * v64) / 2 + (p64 - t64) ** 2 / (2 * v64)
    want = np.array([per[mask[:, j], j].mean() for j in range(t)])
    harness.check(np.allclose(nll, want, rtol=1e-4, atol=1e-4),
                  "NLLRegressionEvaluator disagrees with the Gaussian negative log-likelihood it documents",
                  check="regression nll", expected=want, got=nll,
                  why="This is the score chemprop reports for how well calibrated predicted variances are.")

    z2 = (p64 - t64) ** 2 / v64
    usable = all(mask[:, j].sum() >= 2 and np.std(((p64 - t64) / np.sqrt(v64))[mask[:, j], j]) > 1e-3
                 and z2[mask[:, j], j].mean() > 1e-4 for j in range(t))
    if not usable:  # the fit starts from the spread of the z-scores; a degenerate task has no optimum to find
        return
    cal = ZScalingCalibrator().fit(tp, tv, tt, tm)
    want_scale = np.array([math.sqrt(z2[mask[:, j], j].mean()) for j in range(t)])
    got_scale = np.abs(cal.scalings.numpy())
    harness.check(np.allclose(got_scale, want_scale, rtol=2e-2),
                  "ZScalingCalibrator's scale is not the one that minimizes the Gaussian negative log-likelihood",
                  check="z-scaling optimum", expected=want_scale, got=got_scale,
                  why="A wrong scale makes every calibrated variance too large or too small by the same factor.")
    applied = cal.apply(tv).numpy()
    harness.check(np.allclose(applied, v64 * cal.scalings.numpy() ** 2, rtol=1e-5),
                  "ZScalingCalibrator.apply does not multiply variances by the square of the fitted scale",
                  check="z-scaling apply", expected=v64 * cal.scalings.numpy() ** 2, got=applied)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    kind = p.pick(["regression conformal", "multiclass conformal", "regression nll and z-scaling"])
    harness.note("method", kind)
    {"regression conformal": regression_conformal, "multiclass conformal": multiclass_conformal,
     "regression nll and z-scaling": regression_nll_and_zscaling}[kind](p)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=lambda: harness.mode_seeds(3))
