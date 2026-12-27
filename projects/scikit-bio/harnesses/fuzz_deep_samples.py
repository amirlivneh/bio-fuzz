#!/usr/bin/env python3
"""Fuzz the diversity metrics of scikit-bio on samples with millions of reads.

1. ``integers``: a metric gives the same value for whole numbers as for the same numbers with a decimal point.
2. ``short_integers``: a metric gives the same value for 32-bit counts, which many readers and R produce.
3. ``table``: ``alpha_diversity`` accepts a BIOM table, whose counts always have a decimal point.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import skbio.diversity.alpha  # noqa: F401
    import skbio.table  # noqa: F401

warnings.filterwarnings("ignore")
IMPORTS = ["import numpy as np", "from skbio.diversity import alpha, alpha_diversity", "from skbio.table import Table"]
METRICS = ["esty_ci", "mcintosh_d", "mcintosh_e", "berger_parker_d", "brillouin_d", "chao1", "chao1_ci", "dominance", "enspie", "fisher_alpha", "gini_index", "goods_coverage",
           "heip_e", "hill", "kempton_taylor_q", "margalef", "menhinick", "pielou_e", "renyi", "robbins", "shannon", "simpson", "simpson_e", "strong", "tsallis"]
WHY = {
    "esty_ci": "The function computes the cube of the number of reads with 64-bit integers. The cube is too large from 2,097,152 reads on, so the interval becomes NaN or wrong. "
               "Samples of metagenomes and deep amplicon runs have more reads.",
    "mcintosh": "The function squares the counts in their own number type. A 32-bit count above 46,340 has a square that is too large, so the index is wrong without a warning.",
}


def run(lines):
    harness.code(*lines, 'print("expected", expected)', 'print("got     ", got)', imports=IMPORTS)
    space = {}
    exec("\n".join([*IMPORTS, *lines]), space)  # noqa: S102 -- source from the lines above
    return space["expected"], space["got"], space["same"]


def sample(p, low, high):
    """Reads of one sample: a few common species, many rare ones."""
    return [f"rng = np.random.default_rng({p.int(0, 65535)})",
            f"counts = rng.multinomial({p.int(low, high) * 1_000_000}, rng.dirichlet(np.full({p.int(20, 200)}, 0.3)))",
            f"counts = np.concatenate([counts, [1] * {p.int(3, 30)}, [2] * {p.int(2, 15)}, [5] * {p.int(2, 9)}])  # rare species"]


def compare(p, lines, changed):
    metric = p.pick(METRICS)
    harness.feature("metric", metric)
    want, got, same = run([*lines, f"expected = np.array(alpha.{metric}(counts.astype(float)))", f"got = np.array(alpha.{metric}({changed}))",
                           "same = np.allclose(got, expected, rtol=1e-6, atol=1e-9)"])
    group = "mcintosh" if metric.startswith("mcintosh") else metric
    harness.check(same, f"`{metric}` gives a wrong value for a sample with many reads", check=f"deep sample: {group}", expected=want, got=got,
                  why=WHY.get(group, "The value depends on the number type of the counts, although the counts are the same."))


def integers(p):
    compare(p, sample(p, 1, 40), "counts")


def short_integers(p):
    compare(p, sample(p, 1, 20), "counts.astype(np.int32)")


def table(p):
    metric = p.pick(["ace", "ace", "chao1", "shannon", "simpson", "sobs", "goods_coverage"])
    harness.feature("metric", metric)
    lines = [*sample(p, 1, 3), "table = Table(counts[:, None], [f'species{i}' for i in range(len(counts))], ['sample'])",
             f"expected = float(alpha.{metric}(counts))", "try:", f"    got = float(alpha_diversity({metric!r}, table).iloc[0])", "except TypeError as error:", "    got = repr(error)",
             "same = not isinstance(got, str) and np.isclose(got, expected)"]
    want, got, same = run(lines)
    harness.check(same, f"`{metric}` does not accept the counts of a BIOM table", check=f"deep sample: {metric} of a BIOM table", expected=want, got=got, priority=harness.MID,
                  why="A BIOM table stores its counts with a decimal point, and `alpha_diversity` accepts such tables. The other metrics accept these counts, so this one fails for every table.")


MODES = [integers, short_integers, table]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    p.pick(MODES)(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=30))
