#!/usr/bin/env python3
"""Fuzz scikit-bio's analysis of compositions: log ratios, their inverses and bases, and tests for changed features.

Each input is a table of 4 to 12 samples and 3 to 9 features with positive proportions, or counts with zeros. The
references are the formulas of the documentation in plain NumPy and SciPy. Checks:

1. ``clr``, ``rclr``, ``alr``, ``ilr`` and the operations of Aitchison geometry equal their formulas, along both axes, and the inverse
   functions give the composition back.
2. The bases from a tree or a partition are orthonormal, and each one balances the two groups of its node.
3. ``ancom`` counts the ratios that differ by SciPy's test. ``dirmult_ttest`` equals Welch's t-test on the same draws.
4. The order of the samples and features does not change the result of a test.
"""

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from skgen import closed, counts, equal, exact, ids, rng, text, tree

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import pandas as pd
    from skbio import TreeNode
    from skbio.stats.composition import (
        alr, alr_inv, ancom, ancombc, centralize, closure, clr, clr_inv, dirmult_ttest, ilr, ilr_inv, inner, multi_replace, pairwise_vlr, perturb, perturb_inv,
        power, rclr, sbp_basis, struc_zero, tree_basis, vlr,
    )

IMPORTS = ["import numpy as np", "import pandas as pd", "from skbio import TreeNode", "from skbio.stats.composition import *"]
WHY = "Microbiome and geochemical data are analyzed as log ratios. A wrong ratio or test points to the wrong feature."


def proportions(p, gen, n=None):
    out = gen.dirichlet(np.full(p.int(3, 9), p.pick([1.0, 5.0])), n or p.int(4, 12))
    return np.round(out + 1e-3, 6)


def centered(x, axis=-1):
    logs = np.log(x)
    return logs - logs.mean(axis, keepdims=True)


def transforms(p, gen):
    x = proportions(p, gen)
    axis = harness.setting("axis", p.pick([-1, -1, 0]), -1)
    name = p.pick(["closure", "clr", "rclr", "alr", "ilr", "multi_replace", "alr", "ilr"])
    harness.note("function", name)
    k = x.shape[axis]
    options, inverse = "", None
    if name in ("rclr", "multi_replace"):
        x = np.where(gen.random(x.shape) < 0.25, 0.0, x)
        x[(x == 0).all(1)] = 0.1
        x[:, (x == 0).all(0)] = 0.1
    harness.code(f"x = np.array({text(x)})", imports=IMPORTS)
    if name == "closure":
        want, got = closed(x, axis), closure(x, axis=axis)
    elif name == "clr":
        want, got, inverse = centered(x, axis), clr(x, axis=axis), clr_inv
    elif name == "rclr":
        logs = np.where(x > 0, np.log(np.where(x > 0, x, 1)), np.nan)
        want, got = logs - np.nanmean(logs, axis, keepdims=True), rclr(x, axis=axis)
    elif name == "alr":
        ref = harness.setting("ref_idx", p.pick([0, k - 1, p.int(0, k - 1), -1]), 0)
        options = f", ref_idx={ref}"
        logs = np.log(x)
        want = np.delete(logs - np.take(logs, [ref % k], axis), ref % k, axis)
        got = alr(x, ref_idx=ref, axis=axis)
        inverse = lambda y, axis: alr_inv(y, ref_idx=ref, axis=axis)  # noqa: E731
    elif name == "ilr":
        logs = np.moveaxis(np.log(x), axis, -1)
        # Coordinate i compares the mean of the first i parts with the part after them.
        want = np.stack([np.sqrt(i / (i + 1)) * (logs[:, :i].mean(1) - logs[:, i]) for i in range(1, k)], -1)
        want, got, inverse = np.moveaxis(want, -1, axis), ilr(x, axis=axis), ilr_inv
    else:
        shares, delta = closed(x, axis), harness.setting("delta", p.pick([None, 0.01]), None)
        options = f", delta={delta}"
        delta = delta or (1 / k) ** 2
        want = np.where(shares == 0, delta, shares * (1 - delta * (shares == 0).sum(axis, keepdims=True)))
        got = multi_replace(x, axis=axis, **({"delta": delta} if "None" not in options else {}))
    harness.code(f"y = {name}(x, axis={axis}{options})", "print(y.tolist())")
    equal(got, want, f"{name} differs from its formula", f"composition: {name}", WHY)
    if inverse is not None:
        harness.code(f"print({name}_inv(y, axis={axis}{options}).tolist())")
        equal(inverse(got, axis=axis), closed(x, axis), f"{name}_inv does not give the composition back", f"composition: {name}_inv", WHY)


def geometry(p, gen):
    x = proportions(p, gen)
    y = np.round(gen.dirichlet(np.full(x.shape[1], 3.0), len(x)) + 1e-3, 6)
    a = p.pick([2.0, 0.5, -1.0])
    harness.code(f"x = np.array({text(x)})", f"y = np.array({text(y)})", "print(perturb(x, y).tolist(), perturb_inv(x, y).tolist())", f"print(power(x, {a}).tolist())", "print(inner(x, y).tolist())",
                 "print(centralize(x).tolist())", "print(vlr(x[:, 0], x[:, 1]), pairwise_vlr(x).data.tolist())", imports=IMPORTS)
    equal(perturb(x, y), closed(x * y), "perturb differs from its formula", "composition: perturb", WHY)
    equal(perturb_inv(x, y), closed(x / y), "perturb_inv differs from its formula", "composition: perturb_inv", WHY)
    equal(power(x, a), closed(x**a), "power differs from its formula", "composition: power", WHY)
    equal(inner(x, y), centered(x) @ centered(y).T, "inner differs from the sum over the centered log ratios", "composition: inner", WHY)
    equal(centralize(x), closed(closed(x) / np.exp(np.log(closed(x)).mean(0))), "centralize differs from its formula", "composition: centralize", WHY)
    equal(float(vlr(x[:, 0], x[:, 1])), float(np.var(np.log(x[:, 0] / x[:, 1]), ddof=1)), "vlr differs from the variance of the log ratios", "composition: vlr", WHY)
    logs = np.log(x)
    want = np.array([[np.var(logs[:, i] - logs[:, j], ddof=1) for j in range(x.shape[1])] for i in range(x.shape[1])])
    equal(pairwise_vlr(x).data, want, "pairwise_vlr differs from the variance of the log ratios", "composition: pairwise_vlr", WHY)


def bases(p, gen):
    x = proportions(p, gen)
    k = x.shape[1]
    model = tree(gen, ids(k, "t"), inner_names=True)
    order = [t.name for t in model.tips()]
    nodes = [n for n in model.walk() if n.children]
    source = model.newick() + ";"
    if p.bool():
        harness.code(f"basis, nodes = tree_basis(TreeNode.read([{source!r}]))", "basis = np.asarray(basis.todense() if hasattr(basis, 'todense') else basis)", "print(nodes, basis.tolist())", imports=IMPORTS)
        basis, names = tree_basis(TreeNode.read([source]))
        basis = np.asarray(basis.todense() if hasattr(basis, "todense") else basis)
        exact(sorted(names), sorted(n.name for n in nodes), "tree_basis names other nodes", "tree_basis: nodes", WHY)
        nodes = [next(n for n in nodes if n.name == name) for name in names]
        # The documentation gives the sign: the second child is the numerator of the balance.
        sides = [(n.children[1], n.children[0]) for n in nodes]
        how = "tree_basis"
    else:
        sides = [(n.children[0], n.children[1]) for n in nodes]
        partition = np.zeros((k - 1, k), dtype=int)
        for row, pair in enumerate(sides):
            for sign, side in zip((1, -1), pair):
                for t in side.tips():
                    partition[row, order.index(t.name)] = sign
        harness.code(f"basis = sbp_basis(np.array({text(partition)}))", "print(basis.tolist())", imports=IMPORTS)
        basis, how = sbp_basis(partition), "sbp_basis"
    want = np.zeros((k - 1, k))
    for row, (up, down) in enumerate(sides):
        r, s = len(up.tips()), len(down.tips())
        for t in up.tips():
            want[row, order.index(t.name)] = np.sqrt(s / (r * (r + s)))
        for t in down.tips():
            want[row, order.index(t.name)] = -np.sqrt(r / (s * (r + s)))
    equal(np.abs(basis), np.abs(want), f"{how} gives other weights than the balances of the nodes", f"{how}: weights", WHY)
    equal(basis, want, f"{how} swaps the two sides of a balance", f"{how}: signs", WHY)
    harness.code(f"x = np.array({text(x)})", "y = ilr(x, basis=basis)", "print(y.tolist())", "print(ilr_inv(y, basis=basis).tolist())")
    got = ilr(x, basis=basis)
    equal(got, np.log(x) @ want.T, "ilr differs from the balances of the basis", "composition: ilr with a basis", WHY)
    equal(ilr_inv(got, basis=basis), closed(x), "ilr_inv with a basis does not give the composition back", "composition: ilr_inv with a basis", WHY)


def adjusted(values, method):
    """Holm's or Benjamini and Hochberg's correction of p-values, or none"""
    if method is None:
        return values
    n, order = len(values), np.argsort(values)
    if method == "bonferroni":
        return np.minimum(values * n, 1)
    if method == "fdr_tsbh":
        return multipletests(values, method=method)[1]
    if method == "holm":
        steps = np.maximum.accumulate(values[order] * (n - np.arange(n)))
    else:
        steps = np.minimum.accumulate((values[order] * n / (np.arange(n) + 1))[::-1])[::-1]
    if method == "by":
        steps = steps * (1 / (np.arange(n) + 1)).sum()
    out = np.empty(n)
    out[order] = np.minimum(steps, 1)
    return out


def groups_table(p, gen, groups=2):
    n = p.int(3, 6) * groups
    x = counts(gen, n, p.int(4, 9), depth=p.pick([300, 3000]), sparsity=0.0)
    labels = np.arange(n) % groups
    x[labels == 1, 0] *= p.pick([1, 5])
    return x, [f"g{i}" for i in labels], labels


def ancom_test(p, gen):
    x, names, labels = groups_table(p, gen, p.pick([2, 2, 3]))
    x = x + 1
    method = harness.setting("p_adjust", p.pick(["holm", "holm", "bh", "by", "bonferroni", "fdr_tsbh", None]), "holm")
    test = harness.setting("sig_test", p.pick(["f_oneway", "kruskal"]), "f_oneway")
    alpha = harness.setting("alpha", p.pick([0.05, 0.1]), 0.05)
    shares = p.pick([None, None, [50.0], [10.0, 90.0, 33.0], []])
    chosen = harness.setting("percentiles", shares, None)
    harness.code(f"table = np.array({text(x)})", f"result, percentiles = ancom(table, {names!r}, alpha={alpha}, p_adjust={method!r}, sig_test={test!r}, percentiles={chosen})", "print(result['W'].tolist())", imports=IMPORTS)
    result, percentiles = ancom(x, names, alpha=alpha, p_adjust=method, sig_test=test, percentiles=chosen)
    shares = [0.0, 25.0, 50.0, 75.0, 100.0] if chosen is None else sorted(chosen)
    logs, k = np.log(x), x.shape[1]
    want, close = [], False
    for i in range(k):
        values = np.array([getattr(stats, test)(*[(logs[:, i] - logs[:, j])[labels == g] for g in sorted(set(labels.tolist()))])[1] for j in range(k) if j != i])
        if np.isnan(values).any():
            return
        values = adjusted(values, method)
        close |= bool((np.abs(values - alpha) < 1e-9).any())
        want.append(int((values < alpha).sum()))
    if not close:
        exact(result["W"].tolist(), want, "ancom counts another number of ratios that differ between the groups", f"ancom: W ({'corrected' if method else 'not corrected'})", WHY)
    if not shares:
        exact(percentiles.shape, (0, 0), "ancom gives percentiles that were not asked for", "ancom: no percentiles", WHY)
        return
    got = np.array([[percentiles[(q, g)].iloc[i] for q in shares for g in sorted(set(names))] for i in range(k)], dtype=float)
    want = np.array([[np.percentile(x[labels == g, i], q) for q in shares for g in sorted(set(labels.tolist()))] for i in range(k)])
    equal(got, want, "ancom gives other percentiles than NumPy", "ancom: percentiles", WHY)


def dirichlet_test(p, gen):
    x, names, labels = groups_table(p, gen, p.pick([2, 2, 3]))
    seed, draws = p.int(0, 99), p.pick([1, 4, 16])
    method = harness.setting("p_adjust", p.pick(["holm", "bh", None]), "holm")
    pseudo = harness.setting("pseudocount", p.pick([0.5, 1]), 0.5)
    flip = p.bool()
    treatment, reference = ("g1", "g0") if flip else ("g0", "g1")
    harness.code(f"table = np.array({text(x)})", f"result = dirmult_ttest(table, {names!r}, {treatment!r}, {reference!r}, draws={draws}, p_adjust={method!r}, pseudocount={pseudo}, seed={seed})",
                 "print(result.drop(columns='Signif').values.tolist())", imports=IMPORTS)
    result = dirmult_ttest(x, names, treatment, reference, draws=draws, p_adjust=method, pseudocount=pseudo, seed=seed)
    generator, rows = np.random.default_rng(seed), []
    for _ in range(draws):
        y = centered(generator.standard_gamma(x + pseudo))  # a Dirichlet sample, up to a factor that the ratios cancel
        a, b = y[labels == int(treatment[1])], y[labels == int(reference[1])]
        found = stats.ttest_ind(a, b, equal_var=False)
        low, high = found.confidence_interval(0.95)
        rows.append([found.statistic, a.mean(0) - b.mean(0), low, high, found.pvalue])
    rows = np.array(rows)
    p_values = rows[:, 4].mean(0)
    want = np.column_stack([rows[:, 0].mean(0), rows[:, 1].mean(0) / np.log(2), rows[:, 2].min(0) / np.log(2), rows[:, 3].max(0) / np.log(2), p_values, adjusted(p_values, method)])
    equal(result.drop(columns="Signif").to_numpy(dtype=float), want, "dirmult_ttest differs from Welch's t-test on the same draws", "dirmult_ttest", WHY, rtol=1e-6)


def structural_zeros(p, gen):
    x, names, labels = groups_table(p, gen, p.pick([2, 3]))
    x[(gen.random(x.shape) < 0.3)] = 0
    for _ in range(2):
        x[labels == int(gen.integers(0, 2)), int(gen.integers(0, x.shape[1]))] = 0
    bound = harness.setting("neg_lb", p.bool(), False)
    harness.code(f"table = np.array({text(x)})", f"groups = pd.DataFrame({{'group': {names!r}}})", f"print(struc_zero(table, groups, 'group', neg_lb={bound}).values.tolist())", imports=IMPORTS)
    got = struc_zero(x, pd.DataFrame({"group": names}), "group", neg_lb=bound)
    want = []
    for i in range(x.shape[1]):
        row = []
        for g in sorted(set(labels.tolist())):
            share = (x[labels == g, i] > 0).mean()
            row.append(bool(share - (1.96 * np.sqrt(share * (1 - share) / (labels == g).sum()) if bound else 0) <= 0))
        want.append(row)
    exact(got.to_numpy().tolist(), want, "struc_zero differs from its formula", "struc_zero", WHY)


def order_of_table(p, gen):
    """ancombc has no simple formula; its result must not depend on the order of the samples or features."""
    x, names, _ = groups_table(p, gen)
    x = x + 1
    samples, features = ids(len(x)), ids(x.shape[1], "f")
    table, info = pd.DataFrame(x, samples, features), pd.DataFrame({"group": names}, samples)
    rows, columns = gen.permutation(len(x)), gen.permutation(x.shape[1])
    harness.code(f"table = pd.DataFrame({text(x)}, {samples!r}, {features!r})", f"groups = pd.DataFrame({{'group': {names!r}}}, {samples!r})", "a = ancombc(table, groups, 'group')",
                 f"b = ancombc(table.iloc[{rows.tolist()}, {columns.tolist()}], groups.iloc[{rows.tolist()}], 'group')", "print(a.result['Log(FC)'].tolist())", "print(b.result['Log(FC)'].reindex(a.result.index).tolist())", imports=IMPORTS)
    a = ancombc(table, info, "group").result
    b = ancombc(table.iloc[rows, columns], info.iloc[rows], "group").result
    b = b.reindex(a.index)
    column = "Log(FC)"
    want, got = (r[column].unstack(0).to_numpy(dtype=float) for r in (a, b))  # one row per covariate
    # The search for the bias starts from the features below and above some quantiles. Two features with equal values can
    # stand at a quantile, and then rounding decides which of them counts.
    apart = np.diff(np.sort(want), axis=1).min(1) > 1e-9
    # The search for the bias can also have several end points when there are few features, and then rounding decides where it
    # ends. Skip the covariates whose result changes in the same order too, after a change of the counts by a rounding error.
    for _ in range(20):
        if np.allclose(got[apart], want[apart], rtol=1e-3, atol=1e-3):
            break
        noisy = table * (1 + 1e-13 * gen.standard_normal(table.shape))
        again = ancombc(noisy, info, "group").result[column].unstack(0).to_numpy(dtype=float)
        apart &= np.isclose(again, want, rtol=1e-3, atol=1e-3).all(axis=1)
    equal(got[apart], want[apart], "ancombc gives other fold changes when the table has another order", "ancombc: order of the table", WHY, rtol=1e-3, atol=1e-3)


MODES = [transforms, transforms, transforms, geometry, bases, bases, ancom_test, dirichlet_test, structural_zeros, order_of_table]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
