#!/usr/bin/env python3
"""Fuzz the statistics of scikit-bio that follow R's vegan package on ordinary tables of species counts.

Each input is a table of counts and two environmental variables. The share of the variance that each axis of ``rda``
explains must be the share that the regression and the principal components give. ``permdisp`` must give the F value of
the distances to the centroids of the groups, which follow from the distance matrix alone. The expected values agree
with ``rda`` and ``betadisper`` of vegan 2.6-4 on its example data (``varespec``), to six digits.
"""

import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import skbio.diversity
    import skbio.stats.distance
    import skbio.stats.ordination  # noqa: F401

warnings.filterwarnings("ignore")
IMPORTS = ["import numpy as np", "import pandas as pd", "from skbio.diversity import beta_diversity", "from skbio.stats.distance import permdisp", "from skbio.stats.ordination import rda"]


def table(p):
    """Counts of species that partly follow the first variable, as lines of a script"""
    n, species = p.int(12, 30), p.int(4, 10)
    return n, [f"rng = np.random.default_rng({p.int(0, 65535)})", f"site = pd.DataFrame({{'ph': rng.normal(7, 1, {n}), 'depth': rng.uniform(0, 50, {n})}})",
               f"counts = pd.DataFrame(rng.poisson(rng.gamma({p.pick([1, 2, 5])}, 10, ({n}, {species})) * np.exp(np.outer(site['ph'] - 7, rng.normal(0, 0.4, {species})))) + 1)"]


def explained(p):
    _, lines = table(p)
    lines += ["result = rda(counts, site)", "found = np.asarray(result.proportion_explained, dtype=float)", "",
              "# The same by hand: regression on the variables, then the variance along each axis of the fit and of the rest.",
              "Y = (counts - counts.mean()).to_numpy()", "X = (site - site.mean()).to_numpy()", "fit = X @ np.linalg.lstsq(X, Y, rcond=None)[0]",
              "variances = np.r_[np.linalg.svd(fit)[1][:2] ** 2, np.linalg.svd(Y - fit)[1] ** 2]", "expected = (variances / (Y ** 2).sum())[:len(found)]"]
    return lines, "`rda` reports other shares of the variance than its axes explain", "vegan results: rda proportion_explained", \
        "The share of the variance per axis is the main number that papers report from an RDA. scikit-bio divides singular values, not variances, so the first axis explains too little."


def dispersion(p):
    n, lines = table(p)
    metric = p.pick(["braycurtis", "braycurtis", "jensenshannon", "cityblock", "euclidean"])
    harness.feature("metric", metric)
    first = p.int(n // 3, 2 * n // 3)
    lines += [f"distances = beta_diversity({metric!r}, counts.to_numpy())", f"groups = np.array(['a'] * {first} + ['b'] * {n - first})",
              "found = permdisp(distances, groups, test='centroid', permutations=0, dimensions=len(groups))['test statistic']", "",
              "# The same by hand: the squared distance to a centroid follows from the squared distances inside the group.",
              "to_center = []", "for group in 'ab':", "    d2 = distances.data[np.ix_(groups == group, groups == group)] ** 2", "    to_center.append(np.sqrt(np.abs(d2.mean(1) - d2.mean() / 2)))",
              "means, total = [z.mean() for z in to_center], np.concatenate(to_center).mean()",
              "between = sum(len(z) * (m - total) ** 2 for z, m in zip(to_center, means))", "within = sum(((z - m) ** 2).sum() for z, m in zip(to_center, means))", "expected = between / (within / (len(groups) - 2))"]
    return lines, "`permdisp` gives another F value than the distances to the centroids", "vegan results: permdisp", \
        "The docs promise the results of vegan's `betadisper`. scikit-bio leaves out the axes with negative eigenvalues, which Bray-Curtis distances usually have, so the test of equal dispersion changes."


MODES = [explained, dispersion, dispersion]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode.__name__)
    lines, summary, check, why = mode(p)
    harness.code(*lines, "print(expected, found)", imports=IMPORTS)
    space = {}
    exec("\n".join(IMPORTS + lines), space)  # noqa: S102 -- source from the lines above
    found, expected = space["found"], space["expected"]
    harness.check(np.allclose(found, expected, rtol=1e-3, atol=1e-6), summary, check=check, expected=np.round(expected, 5).tolist(), got=np.round(found, 5).tolist(), why=why, priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
