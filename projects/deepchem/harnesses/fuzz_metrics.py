#!/usr/bin/env python3
"""Fuzz DeepChem's ``Metric`` wrapper and score functions against scikit-learn, SciPy and NumPy.

``dc.metrics.Metric`` is how DeepChem models are evaluated: it reshapes labels and predictions,
thresholds class probabilities and averages over tasks. Each input builds a multitask dataset (labels
given as class indices or one-hot, predictions as per-class probabilities, ties and constant columns
included), picks a metric, threshold, task averaging and
whether sample weights are used, and checks:

1. ``Metric.compute_metric`` equals the per-task scikit-learn/NumPy value, averaged over tasks.
2. Equivalent label formats (class indices vs one-hot) give the same score.
3. ``concordance_index`` equals a brute-force count over pairs, and ``bedroc_score`` does not depend
   on the order of the samples.
"""

import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("deepchem"):
    import deepchem as dc

from sklearn import metrics as skm  # noqa: E402
from scipy import stats  # noqa: E402

CLASSIFICATION = {
    "roc_auc_score": lambda y, p, c: skm.roc_auc_score(y, p),
    "accuracy_score": lambda y, p, c: skm.accuracy_score(y, c),
    "precision_score": lambda y, p, c: skm.precision_score(y, c, zero_division=0),
    "recall_score": lambda y, p, c: skm.recall_score(y, c, zero_division=0),
    "f1_score": lambda y, p, c: skm.f1_score(y, c, zero_division=0),
    "matthews_corrcoef": lambda y, p, c: skm.matthews_corrcoef(y, c),
    "balanced_accuracy_score": lambda y, p, c: skm.balanced_accuracy_score(y, c),
    "cohen_kappa_score": lambda y, p, c: skm.cohen_kappa_score(y, c),
    "prc_auc_score": lambda y, p, c: skm.auc(*skm.precision_recall_curve(y, p)[1::-1]),
}
REGRESSION = {
    "r2_score": lambda y, p, w: skm.r2_score(y, p, sample_weight=w),
    "mae_score": lambda y, p, w: float(np.mean(np.abs(y - p))),
    "rms_score": lambda y, p, w: float(np.sqrt(np.mean((y - p) ** 2))),
    "pearson_r2_score": lambda y, p, w: stats.pearsonr(y, p)[0] ** 2,
}


def concordance_reference(y, p):
    pairs, good = 0, 0.0
    for i in range(len(y)):
        for j in range(i + 1, len(y)):
            if y[i] != y[j]:
                pairs += 1
                if p[i] == p[j]:
                    good += 0.5
                elif (p[i] < p[j]) == (y[i] < y[j]):
                    good += 1
    return good / pairs if pairs else None


def values(p, n, lo, hi):
    v = np.array(p.floats(n, lo, hi))
    if p.int(0, 3) == 0:
        v = np.round(v, 1)  # ties
    return v


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    n, tasks = p.int(2, 24), p.int(1, 3)
    kind = p.pick(["classification", "classification", "regression", "concordance", "bedroc"])

    if kind == "concordance":
        y, pr = values(p, n, -5, 5), values(p, n, -5, 5)
        harness.code(f"print(concordance_index(np.array({y.tolist()}), np.array({pr.tolist()})))",
                     imports=["import numpy as np", "from deepchem.metrics import concordance_index"])
        want = concordance_reference(y, pr)
        if want is not None:
            got = dc.metrics.concordance_index(y.copy(), pr.copy())
            harness.check(abs(got - want) < 1e-9, "concordance_index miscounts concordant pairs",
                          check="concordance index", expected=want, got=got)
        return

    if kind == "bedroc":
        y = np.array([p.int(0, 1) for _ in range(n)])
        y[0], y[-1] = 0, 1
        prob = values(p, n, 0, 1)
        alpha = p.pick([20.0, 1.0, 0.5, p.float(0.1, 100)])
        perm = np.array(p.floats(n, 0, 1)).argsort(kind="stable")
        two = np.stack([1 - prob, prob], 1)
        harness.code(f"y = np.array({y.tolist()}); p = np.array({prob.tolist()})",
                     "pp = np.stack([1 - p, p], 1)",
                     f"perm = np.array({perm.tolist()})",
                     f"print(bedroc_score(y, pp, alpha={alpha}), bedroc_score(y[perm], pp[perm], alpha={alpha}))",
                     imports=["import numpy as np", "from deepchem.metrics import bedroc_score"])
        a = dc.metrics.bedroc_score(y, two, alpha=alpha)
        b = dc.metrics.bedroc_score(y[perm], two[perm], alpha=alpha)
        harness.check(abs(a - b) < 1e-9,
                      "bedroc_score changes when the same samples are listed in a different order (tied scores are "
                      "ranked by input position)", check="BEDROC order invariance", expected=a, got=b,
                      priority=harness.LOW,
                      why="Virtual-screening results are reported with BEDROC; the same predictions can get a "
                          "better or worse score depending on how the file happens to be sorted.")
        return

    if kind == "regression":
        name = p.pick(sorted(REGRESSION))
        y = values(p, n * tasks, -10, 10).reshape(n, tasks)
        pr = values(p, n * tasks, -10, 10).reshape(n, tasks)
        metric = dc.metrics.Metric(getattr(dc.metrics, name), n_tasks=tasks)
        harness.note("call", f"Metric(dc.metrics.{name}).compute_metric(y, y_pred) with {n} samples, {tasks} tasks")
        harness.code(f"y = np.array({y.tolist()}); y_pred = np.array({pr.tolist()})",
                     f"print(dc.metrics.Metric(dc.metrics.{name}, n_tasks={tasks}).compute_metric(y, y_pred))",
                     imports=["import numpy as np", "import deepchem as dc"])
        per = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for t in range(tasks):
                try:
                    per.append(REGRESSION[name](y[:, t], pr[:, t], None))
                except Exception:
                    return
            got = metric.compute_metric(y, pr)
        want = float(np.mean(per))
        if np.isfinite(want):
            harness.check(abs(got - want) <= 1e-6 * max(1, abs(want)),
                          f"Metric({name}) returns a different value from the reference computation",
                          check=f"{name} matches reference", expected=want, got=got)
        return

    name = p.pick(sorted(CLASSIFICATION))
    labels = np.array([p.int(0, 1) for _ in range(n * tasks)]).reshape(n, tasks)
    prob = values(p, n * tasks, 0, 1).reshape(n, tasks)
    threshold = p.pick([None, 0.5, p.float(0.01, 1)])
    onehot_y = p.bool()
    y_in = np.eye(2)[labels] if onehot_y else labels
    p_in = np.round(np.stack([1 - prob, prob], -1), 6)  # documented shape (N, n_tasks, n_classes)
    harness.note("call", f"Metric(dc.metrics.{name}).compute_metric(y, y_pred, threshold={threshold}) with {n} "
                         f"samples, {tasks} tasks; y as {'one-hot' if onehot_y else 'class labels'}, y_pred as (N, T, 2) "
                         "class probabilities")
    harness.code(f"y = np.array({y_in.tolist()})",
                 f"y_pred = np.array({p_in.tolist()})",
                 f"metric = dc.metrics.Metric(dc.metrics.{name}, n_tasks={tasks}, threshold_value={threshold})",
                 "print(metric.compute_metric(y, y_pred))",
                 imports=["import numpy as np", "import deepchem as dc"])
    prob = p_in[..., 1]
    # DeepChem: argmax over the two columns unless a threshold is given.
    cls = (prob >= threshold).astype(int) if threshold is not None else p_in.argmax(-1)
    per = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in range(tasks):
            try:
                per.append(CLASSIFICATION[name](labels[:, t], prob[:, t], cls[:, t]))
            except ValueError:
                return  # undefined, e.g. AUC with a single class
        metric = dc.metrics.Metric(getattr(dc.metrics, name), n_tasks=tasks, threshold_value=threshold)
        got = metric.compute_metric(y_in, p_in)
        other = metric.compute_metric(labels if onehot_y else np.eye(2)[labels], p_in)
    want = float(np.mean(per))
    if not np.isfinite(want):
        return
    harness.check(
        abs(got - want) <= 1e-6, f"Metric({name}) returns a different score from scikit-learn on the same labels "
                                 "and predictions",
        check=f"{name} matches scikit-learn", expected=want, got=got,
        why="Model selection and published benchmark numbers come from this wrapper; a wrong score ranks models "
            "incorrectly.")
    harness.check(abs(got - other) <= 1e-9, f"Metric({name}) gives different scores for equivalent label/prediction "
                                           "formats", check="input format invariance", expected=got, got=other,
                  priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input)
