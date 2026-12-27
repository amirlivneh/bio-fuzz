#!/usr/bin/env python3
"""Fuzz scikit-bio's ordination: ``pcoa``, ``pca``, ``ca``, ``rda``, ``cca`` and their helpers.

Each input is a table of 5 to 14 samples: measurements, or counts of species. An axis may point either way, so the checks
use what the methods promise about distances and sums, not single coordinates:

1. PCoA of Euclidean distances gives back the distances. PCA keeps them too and equals the singular values of the data.
2. CA keeps the chi-square distances of the rows (scaling 1) or columns (scaling 2).
3. In RDA and CCA the scores of samples and features multiply back to the table that was analyzed.
4. Weighted means and standard deviations, scaling and correlation equal their formulas.
5. A result written to a file and read again is the same.
"""

import io

import numpy as np
from scipy.spatial.distance import pdist, squareform
from skgen import counts, engine, equal, exact, ids, rng, text

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import pandas as pd
    from skbio import DistanceMatrix, OrdinationResults
    from skbio.stats.ordination import ca, cca, corr, e_matrix, f_matrix, mean_and_std, pca, pcoa, pcoa_biplot, rda, scale

IMPORTS = ["import io", "import numpy as np", "import pandas as pd", "from scipy.spatial.distance import pdist", "from skbio import DistanceMatrix, OrdinationResults",
           "from skbio.stats.ordination import ca, cca, corr, e_matrix, f_matrix, mean_and_std, pca, pcoa, pcoa_biplot, rda, scale"]
WHY = "Ordination plots show which samples are alike. Wrong coordinates move the samples on the plot."


def coordinates(result, attribute="samples"):
    return getattr(result, attribute).to_numpy(dtype=float)


def share(result, total, how):
    """The part of the variation that each axis explains."""
    equal(np.asarray(result.proportion_explained, dtype=float), np.asarray(result.eigvals, dtype=float) / total, f"{how} gives other proportions than its eigenvalues", f"{how}: proportion explained", WHY)


def measurements(p, gen, n):
    """Correlated numbers, one row per sample"""
    k = p.int(2, 6)
    data = gen.normal(0, 1, (n, k)) @ (np.diag(gen.uniform(0.5, 3, k)) + 0.3 * gen.normal(0, 1, (k, k))) + gen.normal(0, 5, k)
    return np.round(data, 4)


def round_trip(p, result, samples):
    """Write the result in the format of scikit-bio and read it again."""
    if p.int(0, 3):
        return
    harness.code("file = io.StringIO()", "result.write(file)", "file.seek(0)", "again = OrdinationResults.read(file)", "print(again.samples.values.tolist())")
    file = io.StringIO()
    result.write(file)
    file.seek(0)
    again = OrdinationResults.read(file)
    exact([str(x) for x in again.samples.index], samples, "a written and read ordination has other sample names", "ordination file: names", WHY)
    equal(coordinates(again), coordinates(result), "a written and read ordination has other coordinates", "ordination file: samples", WHY)
    equal(np.asarray(again.eigvals, dtype=float), np.asarray(result.eigvals, dtype=float), "a written and read ordination has other eigenvalues", "ordination file: eigenvalues", WHY)
    equal(np.asarray(again.proportion_explained, dtype=float), np.asarray(result.proportion_explained, dtype=float), "a written and read ordination has other proportions", "ordination file: proportions", WHY)
    if result.features is not None:
        equal(coordinates(again, "features"), coordinates(result, "features"), "a written and read ordination has other feature scores", "ordination file: features", WHY)


def principal_coordinates(p, gen):
    n = p.int(5, 14)
    data = measurements(p, gen, n)
    d = squareform(pdist(data))
    samples = ids(n)
    condensed = harness.setting("condensed", p.pick([False, False, True]), False)
    options = {"method": harness.setting("method", p.pick(["eigh", "eigh", "fsvd"]), "eigh"), "engine": engine(p)}
    rank = np.linalg.matrix_rank(data - data.mean(0))
    dimensions = harness.setting("dimensions", p.pick([0, min(n, rank + 1), 2, 0.7]), 0)
    if options["method"] == "fsvd":
        options["seed"] = 1
    harness.code(f"d = {text(d)}", f"dm = DistanceMatrix(d, {samples!r}, condensed={condensed})",
                 f"result = pcoa(dm, dimensions={dimensions}, {', '.join(f'{k}={v!r}' for k, v in options.items())})", "print(pdist(result.samples.values).tolist())", imports=IMPORTS)
    result = pcoa(DistanceMatrix(d, samples, condensed=condensed), dimensions=dimensions, **options)
    values = np.sort(np.linalg.eigvalsh(np.cov(data - data.mean(0), rowvar=False)) * (n - 1))[::-1]
    exact(list(result.samples.index), samples, "pcoa gives the samples other names", "pcoa: names", WHY)
    got = np.asarray(result.eigvals, dtype=float)
    k = min(len(got), rank)
    # The eigenvalues are the sums of squares along the principal axes of the points.
    if options["method"] == "eigh":
        equal(got[:k], values[:k], "pcoa of Euclidean distances gives other eigenvalues than PCA", "pcoa: eigenvalues", WHY, rtol=1e-6, atol=1e-6)
        share(result, values.sum(), "pcoa")
        if dimensions == 0.7:
            before = np.cumsum(values) / values.sum()
            exact(len(got), int(np.argmax(before >= 0.7)) + 1, "pcoa keeps another number of axes than needed for the requested share", "pcoa: share of the variation", WHY)
            return
    if len(got) >= rank:
        equal(squareform(pdist(coordinates(result))), d, "distances between the coordinates of pcoa differ from the distances given", f"pcoa ({options['method']}): distances", WHY, rtol=1e-5, atol=1e-5)
    round_trip(p, result, samples)


def biplot(p, gen):
    """The arrows of the descriptors are their covariances with the standardized axes, divided by the axes' lengths."""
    n = p.int(6, 14)
    data = measurements(p, gen, n)
    samples = ids(n)
    d, y = squareform(pdist(data)), measurements(p, gen, n)
    order = gen.permutation(n)
    names = ids(y.shape[1], "v")
    k = min(2, np.linalg.matrix_rank(data - data.mean(0)))
    harness.code(f"result = pcoa(DistanceMatrix({text(d)}, {samples!r}), dimensions={k})", f"table = pd.DataFrame({text(y[order])}, index={[samples[i] for i in order]!r}, columns={names!r})",
                 "print(pcoa_biplot(result, table).features.values.tolist())", imports=IMPORTS)
    result = pcoa(DistanceMatrix(d, samples), dimensions=int(k))
    axes, values = coordinates(result), np.asarray(result.eigvals, dtype=float)
    got = pcoa_biplot(result, pd.DataFrame(y[order], index=[samples[i] for i in order], columns=names))
    centered = y - y.mean(0)
    want = np.sqrt(n - 1) * centered.T @ (axes / axes.std(0, ddof=1)) / (n - 1) / np.sqrt(values)
    equal(coordinates(got, "features"), want, "pcoa_biplot differs from the covariances of the descriptors with the axes", "pcoa_biplot", WHY, rtol=1e-6, atol=1e-7)


def principal_components(p, gen):
    n = p.int(7, 14)
    data = measurements(p, gen, n)
    k = data.shape[1]
    options = {"method": harness.setting("method", p.pick(["eigh", "svd"]), "eigh")}
    kept = k
    if p.bool() and k > 2:
        kept = p.int(1, k - 1)
        options["dimensions"] = harness.setting("dimensions", kept, None)
        options["iterative"] = harness.setting("iterative", p.bool(), False)
    arguments = "".join(f", {a}={b!r}" for a, b in options.items())
    harness.code(f"X = np.array({text(data)})", f"result = pca(X{arguments})", "print(result.eigvals.tolist(), result.proportion_explained.tolist())", imports=IMPORTS)
    result = pca(data, **options)
    centered = data - data.mean(0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    how = f"pca ({options['method']})"
    equal(np.asarray(result.eigvals, dtype=float), s[:kept] ** 2 / (n - 1), "pca gives other variances than the singular values of the centered data", f"{how}: variances", WHY, rtol=1e-6, atol=1e-9)
    equal(np.asarray(result.proportion_explained, dtype=float), s[:kept] ** 2 / (s**2).sum(), "pca gives other proportions than the singular values", f"{how}: proportion explained", WHY, rtol=1e-6)
    equal(np.abs(coordinates(result)), np.abs(centered @ vt[:kept].T), "pca gives the samples other coordinates than the singular vectors", f"{how}: samples", WHY, rtol=1e-4, atol=1e-5)


def species(p, gen, n):
    y = counts(gen, n, p.int(3, 9), depth=p.pick([80, 1000]), sparsity=p.pick([0.0, 0.3]))
    y[gen.integers(0, n, y.shape[1]), np.arange(y.shape[1])] += 1  # every species is found in a sample
    return y


def chi_square(y):
    """Chi-square distances between the rows of a table of counts"""
    profile = y / y.sum(1, keepdims=True)
    return squareform(pdist(profile / np.sqrt(y.sum(0) / y.sum())))


def correspondence(p, gen):
    n = p.int(4, 12)
    y = species(p, gen, n)
    scaling = harness.setting("scaling", p.pick([1, 2]), 1)
    harness.code(f"Y = np.array({text(y)})", f"result = ca(Y, scaling={scaling})", f"print(pdist(result.{'samples' if scaling == 1 else 'features'}.values).tolist())", imports=IMPORTS)
    result = ca(y, scaling=scaling)
    side, table = ("samples", y) if scaling == 1 else ("features", y.T)
    equal(squareform(pdist(coordinates(result, side))), chi_square(table), f"ca with scaling {scaling} does not keep the chi-square distances of the {side}", f"ca: distances of {side}", WHY, rtol=1e-6, atol=1e-6)
    q = y / y.sum()
    expected = np.outer(q.sum(1), q.sum(0))
    inertia = ((q - expected) ** 2 / expected).sum()
    equal(float(np.sum(np.asarray(result.eigvals, dtype=float))), float(inertia), "the eigenvalues of ca do not add up to the inertia of the table", "ca: inertia", WHY)
    share(result, inertia, "ca")
    round_trip(p, result, [str(x) for x in result.samples.index])


def constrained(p, gen):
    """RDA and CCA: a regression on the explanatory variables, then an ordination of the fit and of the rest."""
    n = p.int(7, 14)
    x = np.round(gen.normal(0, 1, (n, p.int(1, 3))), 3)
    names = [ids(n), ids(x.shape[1], "v")]
    scaling = harness.setting("scaling", p.pick([1, 2]), 1)
    method = p.pick(["rda", "cca", "cca"])
    y = species(p, gen, n) if method == "cca" else measurements(p, gen, n)
    options = {"scaling": scaling}
    if method == "rda":
        options["scale_Y"] = harness.setting("scale_Y", p.bool(), False)
        y = y + np.round(x @ gen.normal(0, 1, (x.shape[1], y.shape[1])), 3)
    arguments = "".join(f", {a}={b!r}" for a, b in options.items())
    harness.code(f"y = np.array({text(y)})", f"x = np.array({text(x)})", f"result = {method}(y, x{arguments}, sample_ids={names[0]!r}, constraint_ids={names[1]!r})",
                 "print((result.sample_constraints.values @ result.features.values.T).tolist())", imports=IMPORTS)
    result = {"rda": rda, "cca": cca}[method](y, x, **options, sample_ids=names[0], constraint_ids=names[1])
    if method == "rda":
        want = y - y.mean(0)
        if options["scale_Y"]:
            want = want / y.std(0)
        weights = np.ones(n) / n
        analyzed = want
    else:
        q = y / y.sum()
        expected = np.outer(q.sum(1), q.sum(0))
        weights = q.sum(1)
        analyzed = (q - expected) / np.sqrt(expected)
        want = (q - expected) / expected
    got = coordinates(result, "sample_constraints") @ coordinates(result, "features").T
    equal(got, want, f"the scores of {method} do not multiply back to the table", f"{method}: scores", WHY, rtol=1e-6, atol=1e-7)
    # The fitted part is the projection of the table on the explanatory variables.
    centered = (x - weights @ x) * np.sqrt(weights)[:, None]
    base = np.linalg.qr(centered)[0]
    fit = base @ (base.T @ analyzed)
    singular = np.concatenate([np.linalg.svd(m, compute_uv=False) for m in (fit, analyzed - fit)])
    singular = singular[singular > 1e-7 * singular.max()]
    values = singular**2 if method == "cca" else singular
    if len(values) == len(result.eigvals):
        equal(np.asarray(result.eigvals, dtype=float), values, f"{method} gives other eigenvalues than the regression on the variables", f"{method}: eigenvalues", WHY, rtol=1e-6, atol=1e-7)
    if method == "cca":
        share(result, (analyzed**2).sum(), method)
    exact([list(result.samples.index), list(result.biplot_scores.index)], names, f"{method} gives the samples or variables other names", f"{method}: names", WHY)
    round_trip(p, result, names[0])
    lines = [f"weights = {'y.sum(1) / y.sum()' if method == 'cca' else 'np.full(len(y), 1 / len(y))'}", f"axes = min(np.linalg.matrix_rank(x - x.mean(0)), y.shape[1]{' - 1' if method == 'cca' else ''})  # axes of the fit, the others belong to the rest",
             "scores = result.sample_constraints.values[:, :axes]",
             "def standard(table):", "    centered = table - weights @ table", "    return centered / np.sqrt(weights @ centered ** 2)",
             "expected = (standard(x).T * weights) @ standard(scores)  # correlation of each variable with each axis",
             "found = result.biplot_scores.values[:, :axes]"]
    harness.code(*lines, "print(expected.tolist(), found.tolist())")
    space = {"np": np, "x": x, "y": y, "result": result}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    equal(space["found"], space["expected"], f"the biplot scores of {method} are not the correlations of the variables with the axes", f"{method}: biplot scores",
          "The biplot scores place the arrows of the explanatory variables. vegan gives the correlations in which each sample counts with its total. "
          "scikit-bio weights the table in the same way, but then subtracts the plain mean again, so the scores change when the samples have different totals.",
          rtol=1e-3, atol=1e-3, priority=harness.MID)


def helpers(p, gen):
    data = measurements(p, gen, p.int(4, 10))
    axis = p.pick([0, 1, None])
    ddof = harness.setting("ddof", p.pick([0, 1]), 0)
    size = data.size if axis is None else data.shape[axis]
    weights = np.round(gen.uniform(0.1, 2, size if axis is not None else data.shape), 3) if p.bool() else None
    call = f"axis={axis}, weights={'None' if weights is None else 'np.array(' + text(weights) + ')'}, ddof={ddof}"
    harness.code(f"a = np.array({text(data)})", f"mean, std = mean_and_std(a, {call})", "print(np.asarray(std).tolist(), np.asarray(mean).tolist())", imports=IMPORTS)
    mean, std = mean_and_std(data, axis=axis, weights=weights, ddof=ddof)
    moved = data.reshape(-1, 1) if axis is None else np.moveaxis(data, axis, 0)
    w = np.ones(size) if weights is None else weights.ravel()
    want = (w[:, None] * moved).sum(0) / w.sum()
    spread = np.sqrt((w[:, None] * (moved - want) ** 2).sum(0) / w.sum() * size / (size - ddof))
    equal(np.atleast_1d(mean), want, "mean_and_std differs from the weighted mean", "mean_and_std: mean", WHY)
    equal(np.atleast_1d(std), spread, "mean_and_std differs from the weighted standard deviation", "mean_and_std: standard deviation", WHY)
    harness.code("print(corr(a).tolist())", "print(scale(a, ddof=1).tolist())", "print(e_matrix(a ** 2).tolist(), f_matrix(a).tolist())")
    equal(corr(data), np.corrcoef(data, rowvar=False), "corr differs from the correlation of NumPy", "corr", WHY)
    equal(scale(data, ddof=1), (data - data.mean(0)) / data.std(0, ddof=1), "scale differs from its formula", "scale", WHY)
    equal(e_matrix(data**2), data**4 / -2, "e_matrix differs from its formula", "e_matrix", WHY)
    equal(f_matrix(data), data - data.mean(0) - data.mean(1, keepdims=True) + data.mean(), "f_matrix differs from its formula", "f_matrix", WHY)


MODES = [principal_coordinates, principal_coordinates, biplot, principal_components, correspondence, constrained, constrained, helpers]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=16))
