#!/usr/bin/env python3
"""Fuzz scikit-bio's regression models for abundance tables: ANCOM-BC, ANCOM-BC2 and the tests that follow them.

Each input is a study of 9 to 24 samples in three or four groups, with a second covariate and 6 to 12 taxa. The bias
correction has no simple formula, but it shifts all taxa alike. Checks:

1. Differences between taxa equal ordinary least squares on the logs. The standard errors of ANCOM-BC equal the formula
   of the article. Statistics, p-values and corrected p-values follow from them.
2. The result does not depend on the order of samples, taxa or metadata, also with zeros in the table.
3. ``pairwise_test``, ``dunnett_test``, ``global_test`` and ``trend_test`` agree with the main table and each other.
"""

import numpy as np
import pandas as pd
from scipy import stats
from skgen import equal, exact, ids, rng, same

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio.stats.composition import ancombc, ancombc2

IMPORTS = ["import numpy as np", "import pandas as pd", "from skbio.stats.composition import ancombc, ancombc2"]
WHY = "The taxa that differ between patients and controls are read from this table."


def corrected(values, method):
    """Holm or Benjamini-Hochberg, down each column"""
    n = len(values)
    order = np.argsort(values, axis=0)
    ranked = np.take_along_axis(values, order, axis=0)
    rank = np.arange(1, n + 1)[:, None]
    steps = np.maximum.accumulate(ranked * (n + 1 - rank), axis=0) if method == "holm" else np.minimum.accumulate((ranked * n / rank)[::-1], axis=0)[::-1]
    out = np.empty_like(values)
    np.put_along_axis(out, order, np.minimum(steps, 1), axis=0)
    return out


def study(p, gen, zeros):
    k = p.pick([3, 3, 4])
    n, taxa = p.int(3, 6) * k, p.int(6, 12)
    group = [["a", "b", "c", "d"][i % k] for i in range(n)]
    base = gen.uniform(2.5, 6, size=taxa)
    effect = np.where(gen.random((k, taxa)) < 0.3, gen.normal(scale=1.5, size=(k, taxa)), 0)
    effect[0] = 0
    depth = gen.normal(scale=0.5, size=n)
    mean = np.exp(base + effect[[ord(g) - 97 for g in group]] + depth[:, None] + gen.normal(scale=0.3, size=(n, taxa)))
    x = gen.poisson(mean) + (0 if zeros else 1)
    if zeros:
        x[gen.random(x.shape) < 0.08] = 0
    age = [int(v) for v in gen.integers(20, 70, size=n)]
    samples, names = ids(n), ids(taxa, "taxon")
    harness.code(f"table = pd.DataFrame({x.tolist()!r}, {samples!r}, {names!r})", f"info = pd.DataFrame({{'group': {group!r}, 'age': {age!r}}}, table.index)", imports=IMPORTS)
    return pd.DataFrame(x, samples, names), pd.DataFrame({"group": group, "age": age}, samples)


def wide(result, column):
    """taxa x covariates (or comparisons)"""
    return result[column].astype(float).unstack(level=1, sort=False)


def fit(p, gen, zeros):
    table, info = study(p, gen, zeros)
    name = "ancombc2" if zeros or p.bool() else "ancombc"
    call = {"ancombc": ancombc, "ancombc2": ancombc2}[name]
    formula = harness.setting("formula", p.pick(["group", "group + age", "age + group"]), "group")
    options = {"formula": formula, "p_adjust": harness.setting("p_adjust", p.pick(["holm", "bh"]), "holm"), "alpha": harness.setting("alpha", p.pick([0.05, 0.1]), 0.05), "grouping": "group"}
    harness.feature(name, formula)
    harness.code(f"model = {name}(table, info, **{options!r})", "result = model.result", "print(result)")
    return table, info, name, call, options, call(table, info, **options)


def design(info, formula):
    names, columns = ["Intercept"], [np.ones(len(info))]
    for term in formula.split(" + "):
        if term == "age":
            names.append("age")
            columns.append(info["age"].to_numpy(dtype=float))
        else:
            for level in sorted(set(info["group"]))[1:]:
                names.append(f"group[T.{level}]")
                columns.append((info["group"] == level).to_numpy(dtype=float))
    return names, np.column_stack(columns)


def main_table(p, gen):
    table, info, name, _, options, model = fit(p, gen, False)
    result = model.result
    names, X = design(info, options["formula"])
    change, error = wide(result, "Log(FC)")[names].to_numpy(), wide(result, "SE")[names].to_numpy()
    logs = np.log(table.to_numpy(dtype=float))
    inverse = np.linalg.pinv(X)
    beta = (inverse @ logs).T
    first = 1 if name == "ancombc2" else 0  # ANCOM-BC2 centers every taxon, which only changes the intercept
    equal((change - change[:1])[:, first:], (beta - beta[:1])[:, first:], "The differences of the fold changes between taxa are not those of least squares", f"{name}: fold changes", WHY, rtol=1e-6, atol=1e-8)
    if name == "ancombc":
        rest = logs - X @ beta.T
        rest -= rest.mean(axis=1, keepdims=True)
        equal(error, np.sqrt((rest ** 2).T @ (inverse.T ** 2)), "The standard errors differ from the formula of the article", "ancombc: standard errors", WHY, rtol=1e-6)
    statistic, value = wide(result, "W")[names].to_numpy(), wide(result, "pvalue")[names].to_numpy()
    equal(statistic, change / error, "W is not the fold change divided by its standard error", f"{name}: W", WHY, rtol=1e-6)
    want = 2 * stats.norm.sf(np.abs(statistic)) if name == "ancombc" else 2 * stats.t.sf(np.abs(statistic), len(X) - X.shape[1])
    equal(value, want, "The p-value does not belong to W", f"{name}: p-value", WHY, rtol=1e-6)
    q = wide(result, "qvalue")[names].to_numpy()
    equal(q, corrected(value, options["p_adjust"]), "The corrected p-values differ from the definition of the correction", f"{name}: corrected p-values", WHY, rtol=1e-6)
    exact(wide(result, "Signif")[names].to_numpy().tolist(), (q <= options["alpha"]).astype(float).tolist(), "Signif does not follow from the corrected p-value", f"{name}: Signif", WHY)


def same_study(p, gen):
    """Another order of the rows and columns. (Not checked: another sequencing depth. The bias estimate starts
    from values that include the shift, so it can end in another optimum.)"""
    table, info, name, call, options, model = fit(p, gen, p.bool())
    rows, columns = gen.permutation(len(table)), gen.permutation(table.shape[1])
    harness.code(f"other = {name}(table.iloc[{rows.tolist()}, {columns.tolist()}], info, **{options!r}).result.reindex(result.index)", "print(float((other['Log(FC)'] - result['Log(FC)']).abs().max()))")
    other = call(table.iloc[rows, columns], info, **options).result.reindex(model.result.index)
    # With so few taxa the search for the bias can have several end points, and then rounding decides where it ends. Skip the covariates
    # whose result changes in the same order too, after a change of the counts by a rounding error.
    covariate = model.result.index.get_level_values(1)
    stable = np.ones(len(covariate), dtype=bool)
    for _ in range(20):
        if all(same(other[c].to_numpy(dtype=float)[stable], model.result[c].to_numpy(dtype=float)[stable], 2e-3, 2e-3) for c in ("Log(FC)", "SE")):
            break
        again = call(table * (1 + 1e-13 * gen.standard_normal(table.shape)), info, **options).result.reindex(model.result.index)
        moved = ~np.isclose(again[["Log(FC)", "SE"]].to_numpy(dtype=float), model.result[["Log(FC)", "SE"]].to_numpy(dtype=float), rtol=1e-3, atol=1e-3, equal_nan=True).all(axis=1)
        stable &= ~np.isin(covariate, covariate[moved].unique())
    for column in ("Log(FC)", "SE"):
        equal(other[column].to_numpy(dtype=float)[stable], model.result[column].to_numpy(dtype=float)[stable], "Another order of the table gives another result", f"{name}: order: {column}", WHY, rtol=2e-3, atol=2e-3)


def follow_up(p, gen):
    zeros = p.bool()
    table, info, name, _, options, model = fit(p, gen, zeros)
    result = model.result
    groups = [f"group[T.{g}]" for g in sorted(set(info["group"]))[1:]]
    change, error = wide(result, "Log(FC)")[groups], wide(result, "SE")[groups]
    if change.isna().any(axis=None) or error.isna().any(axis=None):
        return
    harness.code("pairs = model.pairwise_test()", "print(pairs)")
    pairs = model.pairwise_test()
    delta, spread = wide(pairs, "Log(FC)"), wide(pairs, "SE")
    couples = [(i, j) for i in range(len(groups)) for j in range(i)]
    want = pd.concat([change, pd.DataFrame({f"{groups[i]}_{groups[j]}": change[groups[i]] - change[groups[j]] for i, j in sorted(couples, key=lambda c: c[::-1])})], axis=1)
    exact(sorted(delta.columns), sorted(want.columns), "pairwise_test compares other groups", "pairwise_test: comparisons", WHY)
    equal(delta[want.columns].to_numpy(), want.to_numpy(), "pairwise_test gives another difference than the main table", "pairwise_test: fold changes", WHY)
    equal(spread[groups].to_numpy(), error.to_numpy(), "pairwise_test gives a group another standard error than the main table", "pairwise_test: standard errors", WHY)
    # The covariance follows from the errors of the differences, and gives the statistic of the global test.
    k, taxa = len(groups), len(change)
    cov = np.empty((taxa, k, k))
    for i in range(k):
        cov[:, i, i] = error[groups[i]] ** 2
        for j in range(i):
            cov[:, i, j] = cov[:, j, i] = (error[groups[i]] ** 2 + error[groups[j]] ** 2 - spread[f"{groups[i]}_{groups[j]}"] ** 2) / 2
    lowest = np.linalg.eigvalsh(cov)[:, 0] / np.linalg.eigvalsh(cov)[:, -1]
    harness.code("overall = model.global_test()", "print(overall)")
    overall = model.global_test()
    if lowest.min() > 1e-6:
        b = change.to_numpy()
        equal(overall["W"].to_numpy(dtype=float), np.einsum("ni,nij,nj->n", b, np.linalg.inv(cov), b), "The statistic of global_test does not follow from the groups", "global_test: W", WHY, rtol=1e-4, atol=1e-6)
    signif = pairs["Signif"].astype(bool)
    harness.check(bool((pairs["qvalue"] >= pairs["pvalue"] - 1e-12).all()) and bool((signif == (pairs["qvalue"] <= options["alpha"])).all()), "pairwise_test corrects p-values downwards", check="pairwise_test: corrected p-values", why=WHY)
    seed = p.int(0, 99)
    harness.code(f"dunnett = model.dunnett_test(seed={seed})", "print(dunnett)")
    dunnett = model.dunnett_test(seed=seed)
    for column in ("Log(FC)", "SE", "W"):
        equal(wide(dunnett, column)[groups].to_numpy(), wide(result, column)[groups].to_numpy(), "dunnett_test gives other values than the main table", f"dunnett_test: {column}", WHY)
    if p.int(0, 2) == 0:
        harness.code(f"trend = model.trend_test(seed={seed}, bootstraps=20)", "print(trend)")
        trend = model.trend_test(seed=seed, bootstraps=20)["W"].to_numpy(dtype=float)
        steps = np.diff(np.column_stack([np.zeros(taxa), change.to_numpy()]), axis=1)
        steady = (steps >= 0).all(axis=1) | (steps <= 0).all(axis=1)
        last = np.abs(change.to_numpy()[:, -1])
        harness.check(bool((trend[steady] >= last[steady] - 1e-4).all()), "trend_test gives a taxon that rises from group to group a smaller statistic than its total change", check="trend_test: W", expected=last[steady], got=trend[steady], why=WHY)


MODES = [main_table, main_table, same_study, follow_up, follow_up]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
