#!/usr/bin/env python3
"""Fuzz that statistics on two labelled tables match the samples by name, not by position.

A table of counts and a table of sample metadata often come from different files, with the samples in another
order. Each input gives a function both tables in the same order, then the second one in another order. The names of
the samples are the same, so the result must be the same. A clear error is fine too.
"""

import warnings

import numpy as np
import pandas as pd

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import DistanceMatrix
    from skbio.stats.composition import ancom, ancombc, struc_zero
    from skbio.stats.distance import anosim, bioenv, permanova, permdisp
    from skbio.stats.ordination import cca, mmvec, pcoa, pcoa_biplot, rda

warnings.filterwarnings("ignore")
IMPORTS = ["import numpy as np", "import pandas as pd", "from skbio import DistanceMatrix", "from skbio.stats.composition import ancom, ancombc, struc_zero",
           "from skbio.stats.distance import anosim, bioenv, permanova, permdisp", "from skbio.stats.ordination import cca, mmvec, pcoa, pcoa_biplot, rda"]
# Each call takes `metadata` and gives numbers that do not depend on the order of the samples.
CALLS = {
    "rda": "rda(counts, metadata[['ph', 'depth']]).eigvals.to_numpy()",
    "cca": "cca(counts, metadata[['ph', 'depth']]).eigvals.to_numpy()",
    "mmvec": "mmvec(counts, metadata[['m1', 'm2', 'm3']], dimensions=1, max_iter=50, seed=1).ranks.to_numpy()",
    "pcoa_biplot": "pcoa_biplot(pcoa(distances, dimensions=3), metadata[['ph', 'depth']]).features.abs().to_numpy()",
    "bioenv": "bioenv(distances, metadata[['ph', 'depth']])['correlation'].to_numpy()",
    "permanova": "permanova(distances, metadata, column='site', permutations=0)['test statistic']",
    "anosim": "anosim(distances, metadata, column='site', permutations=0)['test statistic']",
    "permdisp": "permdisp(distances, metadata, column='site', permutations=0, dimensions=3)['test statistic']",
    "ancom": "ancom(counts, metadata['site'])[0]['W'].to_numpy()",
    "ancombc": "ancombc(counts, metadata, 'site').result.select_dtypes('number').to_numpy()",
    "struc_zero": "struc_zero(counts, metadata, 'site').to_numpy()",
}
NAMES = ["rda", "cca", "mmvec", *CALLS]
NAMESPACE = {}
exec("\n".join(IMPORTS), NAMESPACE)  # noqa: S102 -- the imports of the issue scripts


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    name = p.pick(NAMES)
    n, seed = p.int(8, 16), p.int(0, 999)
    order = [int(i) for i in np.random.default_rng(p.int(0, 65535)).permutation(n)]
    lines = [f"rng = np.random.default_rng({seed})", f"samples = [f's{{i}}' for i in range({n})]", f"counts = pd.DataFrame(rng.poisson(20, ({n}, 5)) + 1, index=samples, columns=list('ABCDE'))",
             f"metadata = pd.DataFrame({{'ph': rng.normal(7, 1, {n}), 'depth': rng.random({n}) * 50, 'site': (['north', 'south'] * {n})[:{n}]}}, index=samples)",
             "counts['A'] = (counts['A'] * (1 + (metadata['ph'] - 4).clip(0.1))).round().astype(int)  # A follows the pH",
             "metadata[['m1', 'm2', 'm3']] = rng.poisson(30, (len(samples), 3)) + counts[['A', 'B', 'C']].to_numpy()",
             "distances = DistanceMatrix(np.abs(counts.to_numpy()[:, None] - counts.to_numpy()[None]).sum(-1).astype(float), samples)"]
    harness.feature("order", name)
    harness.code(*lines, f"expected = {CALLS[name]}", f"metadata = metadata.iloc[{order}]  # the same samples in another order", f"found = {CALLS[name]}", "print(expected, found)", imports=IMPORTS)
    space = dict(NAMESPACE)
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    want = np.asarray(eval(CALLS[name], space), float)  # noqa: S307 -- one of CALLS
    space["metadata"] = space["metadata"].iloc[order]
    with harness.rejects(strict=True) as r:
        found = np.asarray(eval(CALLS[name], space), float)  # noqa: S307 -- one of CALLS
    if not r.ok:
        return
    harness.check(want.shape == found.shape and np.allclose(want, found, rtol=1e-3, atol=1e-4, equal_nan=True), f"{name} pairs the samples of its two tables by position, although both tables name them",
                  check=f"sample order: {name}", expected=want.tolist(), got=found.tolist(), priority=harness.HIGH,
                  why="Counts and metadata often come from different files. Each sample gets the metadata of another one here, without an error. The other functions of scikit-bio match the names.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(NAMES), per=6))
