#!/usr/bin/env python3
"""Fuzz DeepChem's dataset transformers: normalization, min-max, log, clipping, power and balancing.

Transformers rescale labels and features before training and must be undone on predictions. Each
input builds a ``NumpyDataset`` (features and multitask labels with fuzzed values: constant columns,
outliers, ties, a single sample, missing labels with weight 0), picks a transformer and its
settings, and checks:

1. ``untransform(transform(y))`` returns the original labels, so predictions are reported in the
   original units.
2. The transformed values have the documented property: normalized columns have mean 0 and std 1,
   min-max columns lie in [0, 1], clipped values lie within the limits.
3. ``BalancingTransformer`` gives each class the same total weight in every task, and leaves
   weight-0 (missing) labels at 0.
4. Transforming never modifies the input dataset.
"""

import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("deepchem"):
    import deepchem as dc

warnings.filterwarnings("ignore")


def column(p, n, lo, hi):
    style = p.pick(["random", "random", "constant", "outlier", "ties"])
    v = np.array(p.floats(n, lo, hi))
    if style == "constant":
        v[:] = v[0]
    elif style == "outlier" and n > 1:
        v[p.int(0, n - 1)] = p.pick([1e6, -1e6, 1e3])
    elif style == "ties":
        v = np.round(v)
    return v


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    n, f, t = p.int(1, 20), p.int(1, 4), p.int(1, 3)
    X = np.stack([column(p, n, -100, 100) for _ in range(f)], 1)
    kind = p.pick(["normalization", "minmax", "log", "clipping", "power", "balancing"])
    if kind == "power":
        t = 1  # documented as single-task only
    if kind == "balancing":
        y = np.array([[p.int(0, 1) for _ in range(t)] for _ in range(n)], dtype=float)
        w = np.array([[p.pick([1.0, 1.0, 1.0, 0.0]) for _ in range(t)] for _ in range(n)])
    else:
        lo = -0.99 if kind == "log" else -100
        y = np.stack([column(p, n, lo, 100) for _ in range(t)], 1)
        w = np.ones((n, t))
    ds = dc.data.NumpyDataset(X.copy(), y.copy(), w.copy())
    target = p.pick(["y", "X"]) if kind in ("normalization", "minmax", "log") else "y"
    harness.note("dataset", dict(X=X.tolist(), y=y.tolist(), w=w.tolist()))
    harness.note("transformer", f"{kind} on {target}")

    if kind == "balancing":
        harness.code(f"ds = dc.data.NumpyDataset(np.array({X.tolist()}), np.array({y.tolist()}), np.array({w.tolist()}))",
                     "out = dc.trans.BalancingTransformer(dataset=ds).transform(ds)",
                     "print(out.w)", imports=["import numpy as np", "import deepchem as dc"])
        out = dc.trans.BalancingTransformer(dataset=ds).transform(ds)
        for k in range(t):
            pos = out.w[(y[:, k] == 1) & (w[:, k] != 0), k].sum()
            neg = out.w[(y[:, k] == 0) & (w[:, k] != 0), k].sum()
            if pos > 0 and neg > 0:
                harness.check(abs(pos - neg) <= 1e-9 * max(pos, neg),
                              "BalancingTransformer does not give both classes the same total weight",
                              check="balanced class weights", expected="equal totals", got=dict(pos=pos, neg=neg),
                              why="Balancing exists so that the rare class counts as much as the common one; "
                                  "unequal totals keep the model biased toward the majority class.")
            harness.check(np.all(out.w[w[:, k] == 0, k] == 0),
                          "BalancingTransformer gives weight to missing labels (weight 0)", check="missing stay 0",
                          got=out.w[:, k].tolist())
        return

    harness.code(f"ds = dc.data.NumpyDataset(np.array({X.tolist()}), np.array({y.tolist()}))",
                 "# see the issue for the transformer and its settings",
                 imports=["import numpy as np", "import deepchem as dc"])
    flag = {"transform_y": True} if target == "y" else {"transform_X": True}
    if kind == "normalization":
        tr = dc.trans.NormalizationTransformer(dataset=ds, **flag)
    elif kind == "minmax":
        tr = dc.trans.MinMaxTransformer(dataset=ds, **flag)
    elif kind == "log":
        tr = dc.trans.LogTransformer(dataset=ds, **flag)
    elif kind == "clipping":
        ymax = p.pick([5.0, 500.0, p.float(0.1, 50)])
        tr = dc.trans.ClippingTransformer(transform_y=True, dataset=ds, y_max=ymax)
    else:
        powers = sorted({p.pick([1, 2, 3, 0.5]) for _ in range(p.int(1, 3))})
        tr = dc.trans.PowerTransformer(transform_y=True, dataset=ds, powers=powers)
    out = tr.transform(ds)
    harness.check(np.array_equal(ds.X, X) and np.array_equal(ds.y, y),
                  f"{type(tr).__name__}.transform modifies the original dataset", check="input unchanged",
                  priority=harness.MID)
    orig = y if target == "y" else X
    z = out.y if target == "y" else out.X
    if kind == "clipping":
        harness.check(np.all(np.abs(z) <= ymax + 1e-9) and np.allclose(z, np.clip(y, -ymax, ymax)),
                      "ClippingTransformer does not clip labels to [-y_max, y_max]", check="clipping",
                      expected=np.clip(y, -ymax, ymax), got=z)
        return
    if kind == "power":
        want = np.concatenate([y ** pw for pw in powers], 1) if powers else y
        if np.all(np.isfinite(want)):
            harness.check(z.shape == want.shape and np.allclose(z, want, rtol=1e-9, atol=1e-9, equal_nan=True),
                          "PowerTransformer output is not the documented powers of the labels",
                          check="power features", expected=want, got=z, priority=harness.MID)
        return
    scale = max(1.0, float(np.abs(orig).max()))
    if kind == "normalization" and n > 1:
        sd = orig.std(0)
        for k in range(orig.shape[1]):
            if sd[k] > 1e-6 * scale:
                harness.check(abs(z[:, k].mean()) <= 1e-6 and abs(z[:, k].std() - 1) <= 1e-6,
                              "NormalizationTransformer output does not have mean 0 and standard deviation 1",
                              check="normalized mean 0 std 1", expected="mean 0, std 1",
                              got=dict(mean=float(z[:, k].mean()), std=float(z[:, k].std())))
    if kind == "minmax":
        harness.check(np.all(z >= -1e-9) and np.all(z <= 1 + 1e-9), "MinMaxTransformer output is outside [0, 1]",
                      check="min-max range", got=z)
    if target == "y":
        back = tr.untransform(z)
        harness.check(
            back.shape == orig.shape and np.allclose(back, orig, rtol=1e-6, atol=1e-6 * scale),
            f"{type(tr).__name__}.untransform does not recover the original labels",
            check="untransform round trip", expected=orig, got=back,
            why="Model predictions are untransformed back to real units (e.g. solubility, binding energy); a "
                "wrong inverse reports every prediction in the wrong units.")


if __name__ == "__main__":
    harness.run(test_one_input)
