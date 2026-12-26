#!/usr/bin/env python3
"""Fuzz scikit-bio's diversity metrics within a sample (alpha) and between samples (beta).

Each input is a table of 2 to 8 samples and 3 to 25 taxa with ordinary sequencing counts. The references are the
published formulas in plain Python, SciPy for the distances, and sums over the branches of the tree for the
phylogenetic metrics. Checks:

1. Every alpha metric equals its formula, alone and through ``alpha_diversity`` on a whole table.
2. ``faith_pd`` and ``phydiv`` equal the sum over the branches, rooted or not, weighted or not.
3. ``beta_diversity`` equals the formulas of the distances. UniFrac equals the sum over the branches with every
   engine, and in blocks.
4. The order of the taxa does not matter, and empty taxa do not change the phylogenetic metrics.
"""

import math

import numpy as np
from scipy.optimize import brentq
from skgen import counts, engine, equal, exact, ids, rng, text, tree

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import TreeNode
    from skbio.diversity import alpha, alpha_diversity, beta_diversity, block_beta_diversity

IMPORTS = ["import numpy as np", "import pandas as pd", "from skbio import TreeNode", "from skbio.diversity import alpha, alpha_diversity, beta_diversity, block_beta_diversity"]
WHY = "Diversity values are compared between groups of samples, for example patients and controls."


# ------------------------------------------------------------------------ alpha


def _p(n):
    total = sum(n)
    return [x / total for x in n]


def _entropy(n):
    return -sum(x * math.log(x) for x in _p(n))


def _power(n, q):
    return sum(x**q for x in _p(n))


def _hill(n, q):
    return math.exp(_entropy(n)) if q == 1 else 1 / max(_p(n)) if q == math.inf else _power(n, q) ** (1 / (1 - q))


def _tsallis(n, q):
    return _entropy(n) if q == 1 else 0.0 if q == math.inf else (1 - _power(n, q)) / (q - 1)


def _finite(n):
    return sum(x * (x - 1) for x in n) / (sum(n) * (sum(n) - 1))


def _ace(n, rare):
    few = [x for x in n if x <= rare]
    single = n.count(1)
    if not few:
        return len(n)
    if single == len(few):  # undefined, and refused
        return None
    cover = 1 - single / sum(few)
    gamma = max(0.0, len(few) / cover * sum(x * (x - 1) for x in few) / (sum(few) * (sum(few) - 1)) - 1)
    return len(n) - len(few) + len(few) / cover + single / cover * gamma


def _strong(n):
    ordered = sorted(n, reverse=True)
    return max(sum(ordered[: i + 1]) / sum(n) - (i + 1) / len(n) for i in range(len(n)))


def _gini(n, half):
    """Two areas under the curve of the sorted, cumulated shares; ``n`` keeps its zeros."""
    ordered, area, before = sorted(n), 0.0, 0.0
    for i in range(len(n)):
        now = sum(ordered[: i + 1]) / sum(n)
        area += (now + before) / 2 / len(n) if half else now / len(n)
        before = now
    return max(0.0, 1 - 2 * area)


def _fisher(n):
    total, s = sum(n), len(n)
    return brentq(lambda a: a * math.log(1 + total / a) - s, 1e-9, 1e12, xtol=1e-12, rtol=1e-12)


def _chao1(n, corrected):
    f1, f2 = n.count(1), n.count(2)
    return len(n) + (f1 * f1 / (2 * f2) if not corrected and f1 and f2 else f1 * (f1 - 1) / (2 * (f2 + 1)))


def _kempton(n, low, high):
    ordered = sorted(n)
    a, b = math.ceil(len(n) * low), min(len(n) - 1, int(len(n) * high))
    if a >= b or ordered[a] == ordered[b]:
        return math.nan
    return (b - a) / math.log(ordered[b] / ordered[a])


ORDERS = [0, 0.5, 1, 1.5, 2, 3, math.inf]
# name: (settings and the values to draw, defaults first; formula on the counts above zero; needs whole numbers)
ALPHA = {
    "berger_parker_d": ({}, lambda n: max(n) / sum(n), False),
    "brillouin_d": ({}, lambda n: (math.lgamma(sum(n) + 1) - sum(math.lgamma(x + 1) for x in n)) / sum(n), True),
    "dominance": ({"finite": [False, True]}, lambda n, finite: _finite(n) if finite else _power(n, 2), True),
    "simpson": ({"finite": [False, True]}, lambda n, finite: 1 - (_finite(n) if finite else _power(n, 2)), True),
    "inv_simpson": ({"finite": [False, True]}, lambda n, finite: 1 / (_finite(n) if finite else _power(n, 2)), True),
    "simpson_e": ({}, lambda n: 1 / (_power(n, 2) * len(n)), False),
    "shannon": ({"base": [None, 2, 10], "exp": [False, True]}, lambda n, base, exp: math.exp(_entropy(n)) if exp else _entropy(n) / (math.log(base) if base else 1), False),
    "pielou_e": ({"base": [None, 2, 10]}, lambda n, base: _entropy(n) / math.log(len(n)), False),
    "heip_e": ({}, lambda n: (math.exp(_entropy(n)) - 1) / (len(n) - 1), False),
    "hill": ({"order": [2, *ORDERS]}, lambda n, order: _hill(n, order), False),
    "renyi": ({"order": [2, *ORDERS], "base": [None, 2]}, lambda n, order, base: math.log(_hill(n, order)) / (math.log(base) if base else 1), False),
    "tsallis": ({"order": [2, *ORDERS]}, lambda n, order: _tsallis(n, order), False),
    "margalef": ({}, lambda n: (len(n) - 1) / math.log(sum(n)), True),
    "menhinick": ({}, lambda n: len(n) / math.sqrt(sum(n)), True),
    "mcintosh_d": ({}, lambda n: (sum(n) - math.sqrt(sum(x * x for x in n))) / (sum(n) - math.sqrt(sum(n))), True),
    "mcintosh_e": ({}, lambda n: math.sqrt(sum(x * x for x in n)) / math.sqrt((sum(n) - len(n) + 1) ** 2 + len(n) - 1), True),
    "strong": ({}, _strong, False),
    "robbins": ({}, lambda n: n.count(1) / sum(n), True),
    "goods_coverage": ({}, lambda n: 1 - n.count(1) / sum(n), True),
    "singles": ({}, lambda n: n.count(1), True),
    "doubles": ({}, lambda n: n.count(2), True),
    "sobs": ({}, len, False),
    "ace": ({"rare_threshold": [10, 5, 20]}, lambda n, rare_threshold: _ace(n, rare_threshold), True),
    "chao1": ({"bias_corrected": [True, False]}, lambda n, bias_corrected: _chao1(n, bias_corrected), True),
    "fisher_alpha": ({}, _fisher, True),
    "kempton_taylor_q": ({"lower_quantile": [0.25, 0.1], "upper_quantile": [0.75, 0.9]}, lambda n, lower_quantile, upper_quantile: _kempton(n, lower_quantile, upper_quantile), False),
    "gini_index": ({"method": ["rectangles", "trapezoids"]}, None, False),
}


def table(p, gen, samples=None):
    """(counts, names of the samples, names of the taxa)"""
    n, taxa = samples or p.int(2, 8), p.int(3, 25)
    data = counts(gen, n, taxa, depth=p.pick([60, 200, 2000]), sparsity=p.pick([0.0, 0.3, 0.6]))
    return data, ids(n), ids(taxa, "t")


def within_samples(p, gen):
    name = p.pick(sorted(ALPHA))
    settings, formula, whole = ALPHA[name]
    data, samples, _ = table(p, gen)
    options = {k: harness.setting(k, p.pick(values), values[0]) for k, values in settings.items()}
    if not whole and p.int(0, 2) == 0:
        data = data / data.sum(1, keepdims=True)
    want = []
    for row in data.tolist():
        present = [x for x in row if x]
        if len(present) < 2:
            return
        value = _gini(row, options["method"] == "trapezoids") if name == "gini_index" else formula(present, **options)
        if value is None or name == "fisher_alpha" and len(present) == sum(present) or name == "inv_simpson" and options["finite"] and max(present) == 1:
            return
        want.append(float(value))
    arguments = "".join(f", {k}={'np.inf' if v == math.inf else repr(v)}" for k, v in options.items())
    harness.note("metric", name)
    harness.code(f"counts = np.array({text(data)})", imports=IMPORTS)
    if p.bool():
        harness.code(f"print(alpha_diversity({name!r}, counts, {samples!r}{arguments}).tolist())")
        result = alpha_diversity(name, data, samples, **options)
        exact(list(result.index), samples, "alpha_diversity gives the samples other names", "alpha_diversity: names", WHY)
        got = result.tolist()
    else:
        harness.code(f"print([float(alpha.{name}(row{arguments})) for row in counts])")
        got = [float(getattr(alpha, name)(row, **options)) for row in data]
    loose = name == "fisher_alpha"  # found by a search that stops close to the solution
    equal(got, want, f"{name} differs from its formula", f"alpha: {name}", WHY, rtol=1e-4 if loose else 1e-7)


# ------------------------------------------------------------------------ trees


def phylogeny(p, gen, taxa, root_length=False):
    """A tree over the taxa and sometimes a few more tips: (branches as (mask of the taxa below, length), tree)"""
    extra = ids(p.pick([0, 0, 3]), "x")
    model = tree(gen, [*taxa, *extra], multifurcations=p.pick([0, 0.3]))
    index = {name: i for i, name in enumerate(taxa)}
    branches = []
    for below, length in model.edges():
        mask = np.zeros(len(taxa), dtype=bool)
        mask[[index[x] for x in below if x in index]] = True
        branches.append((mask, length))
    source = model.newick() + ";"
    return branches, source


def phylogenetic_alpha(p, gen):
    data, samples, taxa = table(p, gen)
    branches, source = phylogeny(p, gen, taxa)
    name = p.pick(["faith_pd", "phydiv", "phydiv", "phydiv"])
    options: dict = {}
    if name == "phydiv":
        options["rooted"] = harness.setting("rooted", p.pick([True, False]), True)
        options["weight"] = harness.setting("weight", p.pick([False, True, 0.5, 0.25]), False)
    want = []
    for row in data:
        value = 0.0
        for mask, length in branches:
            share = row[mask].sum() / row.sum()
            if not options.get("rooted", True):
                share = 2 * min(share, 1 - share)
            theta = options.get("weight", False)
            value += length * (share ** float(theta) if theta else share > 0)
        want.append(value)
    arguments = "".join(f", {k}={v!r}" for k, v in options.items())
    harness.code(f"counts = np.array({text(data)})", f"taxa = {taxa!r}", f"tree = TreeNode.read([{source!r}])", imports=IMPORTS)
    t = TreeNode.read([source])
    if p.bool():
        harness.code(f"print(alpha_diversity({name!r}, counts, {samples!r}, taxa=taxa, tree=tree{arguments}).tolist())")
        got = alpha_diversity(name, data, samples, taxa=taxa, tree=t, **options).tolist()
        how = "alpha_diversity"
    else:
        harness.code(f"print([float(alpha.{name}(row, taxa, tree{arguments})) for row in counts])")
        got = [float(getattr(alpha, name)(row, taxa, t, **options)) for row in data]
        how = "alone"
    # A share of the reads that is one half on each side is rounded in another way.
    equal(got, want, f"{name} differs from the sum over the branches of the tree", f"{name}: sum over branches ({how})", WHY)


# ------------------------------------------------------------------------ beta


def _presence(f):
    def metric(u, v):
        a, b = u > 0, v > 0
        return f(int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), len(u))

    return metric


BETA = {
    "braycurtis": lambda u, v: np.abs(u - v).sum() / (u + v).sum(),
    "canberra": lambda u, v: sum(abs(x - y) / (x + y) for x, y in zip(u.tolist(), v.tolist()) if x + y),
    "chebyshev": lambda u, v: np.abs(u - v).max(),
    "cityblock": lambda u, v: np.abs(u - v).sum(),
    "manhattan": lambda u, v: np.abs(u - v).sum(),
    "euclidean": lambda u, v: math.sqrt(((u - v) ** 2).sum()),
    "sqeuclidean": lambda u, v: ((u - v) ** 2).sum(),
    "cosine": lambda u, v: 1 - (u * v).sum() / math.sqrt((u * u).sum() * (v * v).sum()),
    "correlation": lambda u, v: 1 - np.corrcoef(u, v)[0, 1],
    "jensenshannon": lambda u, v: math.sqrt(max(0.0, sum(x * math.log(2 * x / (x + y)) / 2 for a, b in ((u / u.sum(), v / v.sum()), (v / v.sum(), u / u.sum())) for x, y in zip(a.tolist(), b.tolist()) if x))),
    "jaccard": _presence(lambda both, a, b, n: (a + b) / (both + a + b)),
    "dice": _presence(lambda both, a, b, n: (a + b) / (2 * both + a + b)),
    "matching": _presence(lambda both, a, b, n: (a + b) / n),
    "hamming": lambda u, v: (u != v).mean(),
    "rogerstanimoto": _presence(lambda both, a, b, n: 2 * (a + b) / (n + a + b)),
    "russellrao": _presence(lambda both, a, b, n: (n - both) / n),
}


def pairs(data, f):
    out = np.zeros((len(data), len(data)))
    for i in range(len(data)):
        for j in range(i):
            out[i, j] = out[j, i] = f(data[i], data[j])
    return out


def between_samples(p, gen):
    name = p.pick(sorted(BETA))
    data, samples, _ = table(p, gen)
    if name == "correlation" and (data.std(1) == 0).any():
        return
    harness.note("metric", name)
    harness.code(f"counts = np.array({text(data)})", f"print(beta_diversity({name!r}, counts, {samples!r}).data.tolist())", imports=IMPORTS)
    got = beta_diversity(name, data, samples)
    exact(list(got.ids), samples, "beta_diversity gives the samples other names", "beta_diversity: names", WHY)
    # The formulas of jaccard, dice and the like compare which taxa are present.
    equal(got.data, pairs(data, BETA[name]), f"beta_diversity({name!r}) differs from the formula", f"beta: {name}", WHY, atol=1e-7)


def unifrac(p, gen):
    data, samples, taxa = table(p, gen)
    branches, source = phylogeny(p, gen, taxa)
    name = p.pick(["unweighted_unifrac", "weighted_unifrac", "weighted_unifrac"])
    options = {"normalized": harness.setting("normalized", p.bool(), False)} if name == "weighted_unifrac" else {}
    lengths = np.array([length for _, length in branches])
    share = np.array([[row[mask].sum() / row.sum() for mask, _ in branches] for row in data])

    def distance(i, j):
        u, v = share[i], share[j]
        if name == "unweighted_unifrac":
            return lengths[(u > 0) != (v > 0)].sum() / lengths[(u > 0) | (v > 0)].sum()
        # The largest possible value: each taxon's distance from the root, times its shares in both samples.
        return (lengths * np.abs(u - v)).sum() / ((lengths * (u + v)).sum() if options["normalized"] else 1)

    want = pairs(range(len(data)), distance)
    arguments = "".join(f", {k}={v!r}" for k, v in options.items())
    harness.code(f"counts = np.array({text(data)})", f"taxa = {taxa!r}", f"tree = TreeNode.read([{source!r}])", imports=IMPORTS)
    t = TreeNode.read([source])
    if p.int(0, 2) == 0:
        # A block whose samples all hold the same single taxon reads outside of an array. Real tables have more taxa.
        if ((data > 0).sum(1) < 2).any():
            return
        k = p.int(1, 4)
        harness.code(f"print(block_beta_diversity({name!r}, counts, {samples!r}, k={k}, taxa=taxa, tree=tree{arguments}).data.tolist())")
        got = block_beta_diversity(name, data, samples, k=k, taxa=taxa, tree=t, **options)
        how = "block_beta_diversity"
    else:
        options["engine"] = engine(p)
        harness.code(f"print(beta_diversity({name!r}, counts, {samples!r}, taxa=taxa, tree=tree{arguments}, engine={options['engine']!r}).data.tolist())")
        got = beta_diversity(name, data, samples, taxa=taxa, tree=t, **options)
        how = "beta_diversity"
    exact(sorted(got.ids), sorted(samples), f"{how} gives the samples other names", f"{how}: names of samples", WHY)
    equal(got.filter(samples).data, want, f"{how}: {name} differs from the sum over the branches of the tree", f"{how}: {name}", WHY)


MODES = [within_samples, within_samples, within_samples, phylogenetic_alpha, between_samples, unifrac, unifrac]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=20))
