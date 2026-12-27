#!/usr/bin/env python3
"""Fuzz scikit-bio's tests on distance matrices: ``permanova``, ``anosim``, ``permdisp``, ``mantel``, ``pwmantel``, ``bioenv``.

Each input is a matrix of distances between 5 to 14 samples in 2 or 3 groups. The references are the published
formulas in plain NumPy and SciPy. Checks:

1. The statistic equals its formula with every engine, and for a table of samples in another order.
2. With 5 to 7 samples, the p-value agrees with the exact one, from every possible order of the samples.
3. ``mantel`` equals SciPy's correlation of the distances, for matrices whose samples are in another order too.
4. ``bioenv`` finds the variables with the highest rank correlation.
"""

import functools
import itertools

import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist, pdist, squareform
from skgen import engine, equal, exact, ids, rng, text

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import pandas as pd
    from skbio import DistanceMatrix
    from skbio.stats.distance import anosim, bioenv, mantel, permanova, permdisp, pwmantel

IMPORTS = ["import pandas as pd", "from skbio import DistanceMatrix", "from skbio.stats.distance import anosim, bioenv, mantel, permanova, permdisp, pwmantel"]
WHY = "These tests decide whether groups of samples differ. A wrong statistic or p-value gives a wrong conclusion."
PERMUTATIONS = 999
FEW = 19  # for the engine that runs as plain Python while fuzzing; its p-value must equal that of the default engine


@functools.lru_cache(None)
def orders(n):
    return np.array(list(itertools.permutations(range(n))))


def grouping(p, gen, n):
    groups = p.int(2, 3) if n >= 6 else 2
    out = [i % groups for i in range(n)]
    if p.bool() and n >= 9:  # groups of other sizes
        out = [i % groups if i < 2 * groups else 0 for i in range(n)]
    return np.array(out)[gen.permutation(n)], groups


def ss_within(square, groups, count):
    """Sum of squares inside the groups, for each row of ``groups``"""
    total = 0.0
    for g in range(count):
        inside = (groups == g).astype(float)
        total = total + np.einsum("ri,ij,rj->r", inside, square, inside) / 2 / inside.sum(1)
    return total


def pseudo_f(d, groups, count):
    n = len(d)
    within = ss_within(d**2, groups, count)
    total = (d**2).sum() / 2 / n
    return (total - within) / (count - 1) / (within / (n - count))


def anosim_r(d, groups, count):
    n = len(d)
    ranks = squareform(stats.rankdata(squareform(d, checks=False)))
    same = groups[:, :, None] == groups[:, None, :]
    upper = np.triu(np.ones((n, n), dtype=bool), 1)
    inside, across = same & upper, ~same & upper
    means = [(ranks * m).sum((1, 2)) / m.sum((1, 2)) for m in (across, inside)]
    return (means[0] - means[1]) / (n * (n - 1) / 4)


def check_p(got, statistics, observed, name, tail="greater"):
    """The p-value from random orders is close to that from all orders: 999 draws are at most about 0.016 off on average."""
    slack = 1e-9 * (1 + abs(observed))
    hits = {"greater": statistics >= observed - slack, "less": statistics <= observed + slack, "two-sided": np.abs(statistics) >= abs(observed) - slack}[tail]
    want = float(hits.mean())
    harness.check(abs(got - want) < 0.1, f"the p-value of {name} is far from the exact one", check=f"{name}: p-value", expected=want, got=got, why=WHY)


def grouped(p, gen):
    name = p.pick(["permanova", "permanova", "anosim", "permdisp", "permdisp"])
    n = p.pick([9, 10, 12, 14] if name == "permdisp" else [5, 6, 7, 7, 10, 14])  # three samples or more have a spread
    groups, count = grouping(p, gen, n)
    points = gen.normal(0, 1, (n, p.int(2, 4))) + groups[:, None] * p.pick([0.0, 0.7, 2.0])
    if name == "permdisp":
        points = points * (1 + groups[:, None] * p.pick([0.0, 1.0]))
        d = np.round(squareform(pdist(points)), 12)
    else:
        d = np.round(squareform(pdist(points, p.pick(["euclidean", "cityblock", "braycurtis"]))), 4)
    if len(np.unique(d)) < n * (n - 1) // 2:
        return
    samples, labels = ids(n), [f"g{g}" for g in groups]
    seed = p.int(0, 999)
    options = {"permutations": PERMUTATIONS, "seed": seed}
    if name != "anosim":
        options["engine"] = engine(p)
        if options["engine"] == "numba":
            options["permutations"] = FEW
    if name == "permdisp":
        options["test"] = harness.setting("test", p.pick(["median", "centroid"]), "median")
        options["dimensions"] = harness.setting("dimensions", 0, 10)
    arguments = ", ".join(f"{k}={v!r}" for k, v in options.items())
    condensed = harness.setting("condensed", p.pick([False, False, True]), False)
    harness.code(f"dm = DistanceMatrix({text(d)}, {samples!r}, condensed={condensed})", imports=IMPORTS)
    fn = {"permanova": permanova, "anosim": anosim, "permdisp": permdisp}[name]
    dm = DistanceMatrix(d, samples, condensed=condensed)
    if p.bool():
        order = gen.permutation(n)
        frame = {"group": [labels[i] for i in order]}
        index = [samples[i] for i in order]
        harness.code(f"table = pd.DataFrame({frame!r}, index={index!r})", f"result = {name}(dm, table, column='group', {arguments})")
        result = fn(dm, pd.DataFrame(frame, index=index), column="group", **options)
    else:
        harness.code(f"result = {name}(dm, {labels!r}, {arguments})")
        result = fn(dm, labels, **options)
    harness.code("print(float(result['test statistic']), float(result['p-value']))")
    if options.get("engine") == "numba" and n > 7:  # with few samples, many orders have the same statistic up to rounding
        other = fn(dm, labels, **{**options, "engine": "cython"})
        exact(float(result["p-value"]), float(other["p-value"]), f"{name} gives another p-value with the numba engine", f"{name}: engines", WHY)
    every = groups[orders(n)] if n <= 7 else groups[None, :]
    if name == "permdisp":
        # Distances of the samples to the center of their group; the points are the principal coordinates, rotated.
        away = np.empty(n)
        for g in range(count):
            mine = points[groups == g]
            center = mine.mean(0) if options["test"] == "centroid" else median(mine)
            if center is None:
                return
            away[groups == g] = np.sqrt(((mine - center) ** 2).sum(1))
        observed = float(stats.f_oneway(*[away[groups == g] for g in range(count)])[0])
        if not np.isfinite(observed) or observed > 1e6:
            return
        equal(float(result["test statistic"]), observed, "permdisp differs from the analysis of variance of the distances to the centers", f"permdisp ({options['test']}): statistic", WHY,
              rtol=1e-5 if options["test"] == "centroid" else 2e-2, atol=1e-5 if options["test"] == "centroid" else 2e-2)
        return
    formula = pseudo_f if name == "permanova" else anosim_r
    observed = float(formula(d, groups[None, :], count)[0])
    equal(float(result["test statistic"]), observed, f"{name} differs from its formula", f"{name}: statistic", WHY)
    exact((result["sample size"], result["number of groups"]), (n, count), f"{name} counts the samples or groups wrongly", f"{name}: sizes", WHY)
    if n <= 7 and options["permutations"] == PERMUTATIONS:
        check_p(float(result["p-value"]), formula(d, every, count), observed, name)


def median(points):
    """The point with the smallest sum of distances to the given points.

    None when scikit-bio's iteration (500 steps, or steps below 1e-7) ends too early: near one of the points the
    steps get tiny long before the end. This happens for few points per group only.
    """
    x, early = points.mean(0), None
    for step in range(3000):
        away = np.maximum(cdist([x], points)[0], 1e-12)
        new = (points / away[:, None]).sum(0) / (1 / away).sum()
        if early is None and (step == 499 or np.linalg.norm(new - x) < 1e-7):
            early = x
        if np.abs(new - x).max() < 1e-12:
            break
        x = new
    return x if np.abs(x - early).max() < 1e-3 else None


def _correlate(method, a, b):
    if method == "kendalltau":
        return float(stats.kendalltau(a, b)[0])
    if method == "spearman":
        a, b = stats.rankdata(a), stats.rankdata(b)
    return float(np.corrcoef(a, b)[0, 1])


def correlated(p, gen):
    n = p.pick([4, 5, 6, 7, 10, 14])
    base = gen.normal(0, 1, (n, 3))
    matrices = [np.round(squareform(pdist(base + gen.normal(0, p.pick([0.1, 1.0, 5.0]), base.shape))), 4) for _ in range(3)]
    method = harness.setting("method", p.pick(["pearson", "spearman", "kendalltau"]), "pearson")
    tail = harness.setting("alternative", p.pick(["two-sided", "greater", "less"]), "two-sided")
    samples, seed = ids(n), p.int(0, 999)
    order = gen.permutation(n)
    shuffled = matrices[1][np.ix_(order, order)]
    options = {"method": method, "alternative": tail, "permutations": PERMUTATIONS if method != "kendalltau" else 99, "seed": seed}
    harness.code(f"x = DistanceMatrix({text(matrices[0])}, {samples!r})", f"y = DistanceMatrix({text(shuffled)}, {[samples[i] for i in order]!r})", imports=IMPORTS)
    x, y = DistanceMatrix(matrices[0], samples), DistanceMatrix(shuffled, [samples[i] for i in order])
    flat = [squareform(m, checks=False) for m in matrices]
    if p.int(0, 3) == 0 and method != "kendalltau":
        arguments = ", ".join(f"{k}={v!r}" for k, v in options.items())
        harness.code(f"z = DistanceMatrix({text(matrices[2])}, {samples!r})", f"result = pwmantel([x, y, z], {arguments})", "print(result['statistic'].tolist())")
        result = pwmantel([x, y, DistanceMatrix(matrices[2], samples)], **options)
        want = [_correlate(method, flat[i], flat[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
        equal(result["statistic"].to_numpy(dtype=float), want, "pwmantel differs from SciPy's correlation of the distances", "pwmantel: statistic", WHY)
        return
    options["engine"] = engine(p)
    if options["engine"] == "numba":
        options["permutations"] = FEW
    harness.code(f"r, p_value, n = mantel(x, y, {', '.join(f'{k}={v!r}' for k, v in options.items())})", "print(r, p_value)")
    r, p_value, size = mantel(x, y, **options)
    want = _correlate(method, flat[0], flat[1])
    equal(float(r), want, "mantel differs from SciPy's correlation of the distances", f"mantel ({method}): statistic", WHY)
    if options["engine"] == "numba" and n > 7:
        exact(float(p_value), float(mantel(x, y, **{**options, "engine": "cython"})[1]), "mantel gives another p-value with the numba engine", "mantel: engines", WHY)
    if n > 7 or options["permutations"] != PERMUTATIONS:
        return
    if method == "spearman" and n < 6:  # up to a third of the few orders have the observed rank correlation, up to rounding
        return
    a, b = (squareform(stats.rankdata(f)) if method == "spearman" else squareform(f) for f in flat[:2])
    every = orders(n)
    upper = np.triu_indices(n, 1)
    moved = a[every[:, upper[0]], every[:, upper[1]]]
    fixed = b[upper] - b[upper].mean()
    moved = moved - moved.mean(1, keepdims=True)
    check_p(float(p_value), moved @ fixed / np.sqrt((moved**2).sum(1) * (fixed**2).sum()), want, f"mantel ({method})", tail)


def environment(p, gen):
    n, variables = p.int(5, 12), p.int(2, 4)
    values = np.round(gen.normal(0, 1, (n, variables)) * gen.choice([1.0, 30.0], variables) + gen.choice([0.0, 7.0], variables), 9)
    d = np.round(squareform(pdist(values[:, : p.int(1, variables)] / values.std(0)[: 1]) + gen.random(n * (n - 1) // 2) * p.pick([0.1, 1.0])), 4)
    samples, names = ids(n), ids(variables, "v")
    order = gen.permutation(n)
    index = [samples[i] for i in order]
    harness.code(f"dm = DistanceMatrix({text(d)}, {samples!r})", f"table = pd.DataFrame({text(values[order])}, index={index!r}, columns={names!r})", "print(bioenv(dm, table)['correlation'].tolist())", imports=IMPORTS)
    got = bioenv(DistanceMatrix(d, samples), pd.DataFrame(values[order], index=index, columns=names))
    scaled = (values - values.mean(0)) / values.std(0, ddof=1)
    flat = squareform(d, checks=False)
    want, sets = [], []
    for size in range(1, variables + 1):
        found = [(float(stats.spearmanr(flat, pdist(scaled[:, list(c)]))[0]), ", ".join(names[i] for i in c)) for c in itertools.combinations(range(variables), size)]
        best = max(x for x, _ in found)
        want.append(best)
        sets.append([label for x, label in found if best - x < 1e-9])
    equal(got["correlation"].to_numpy(dtype=float), want, "bioenv does not find the highest rank correlation", "bioenv: correlation", WHY)
    harness.check(all(a in b for a, b in zip(got.index, sets)), "bioenv names other variables than those with the highest correlation", check="bioenv: variables", expected=sets, got=list(got.index), why=WHY)


MODES = [grouped, grouped, correlated, correlated, environment]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=16))
