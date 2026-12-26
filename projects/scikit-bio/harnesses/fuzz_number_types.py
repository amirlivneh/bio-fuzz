#!/usr/bin/env python3
"""Fuzz that the diversity of a sample does not depend on the number type of its counts.

A deep sequencing run gives some taxa more than 50,000 reads, and tables from files or other programs often hold
int32 counts. The square of such a count does not fit in 32 bits.

1. ``alpha``: every measure of alpha diversity for int32 and uint32 counts vs the same counts in int64, and the
   Simpson measures with their correction for finite samples (``finite=True``).
2. ``beta``: every measure of beta diversity, in the same way.
"""

import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio.diversity import alpha_diversity, beta_diversity, get_alpha_diversity_metrics, get_beta_diversity_metrics

warnings.filterwarnings("ignore")
# Random results: lladser_pe, michaelis_menten_fit. Pairs of values: chao1_ci, esty_ci, osd. Need a tree: faith_pd, phydiv, unifrac.
# Old name of sobs: observed_otus. Needs more samples than taxa: mahalanobis. Not a measure: register_aliases.
LEFT_OUT = {"lladser_pe", "lladser_ci", "michaelis_menten_fit", "faith_pd", "phydiv", "observed_otus", "osd", "chao1_ci", "esty_ci",
            "mahalanobis", "register_aliases", "unweighted_unifrac", "weighted_unifrac"}
ALPHA = sorted(set(get_alpha_diversity_metrics()) - LEFT_OUT)
SIMPSON = ["simpson", "simpson_d", "inv_simpson"]
BETA = sorted(set(get_beta_diversity_metrics()) - LEFT_OUT)
WHY = "The counts are the same, only the number type differs. The result is wrong without an error."


def table(p):
    gen = np.random.default_rng(p.int(0, 65535))
    counts = np.round(gen.lognormal(5, 2, (p.int(2, 4), p.int(6, 15)))).astype(np.int64)
    counts[gen.random(counts.shape) < 0.3] = 0
    counts[:, 0] = gen.integers(1, p.pick([1_000, 60_000, 150_000]), len(counts))
    counts[:, 1:3] = gen.integers(1, 3, (len(counts), 2))  # rare taxa, which some measures need
    return counts


def compare(p, measure, call, function, group="", **kw):
    options = "".join(f", {k}={v}" for k, v in kw.items())
    counts, kind = table(p), p.pick(["int32", "uint32"])
    harness.feature(call, measure)
    harness.code(f"counts = np.array({counts.tolist()})", f"found = {call}({measure!r}, counts.astype('{kind}'){options})", f"want = {call}({measure!r}, counts{options})",
                 "found, want = (np.asarray(x.to_data_frame() if hasattr(x, 'to_data_frame') else x, dtype=float) for x in (found, want))", "print(found, want)",
                 imports=["import numpy as np", f"from skbio.diversity import {call}"])
    with harness.rejects(ValueError):  # ACE is not defined when every rare taxon has one read
        want, found = function(measure, counts, **kw), function(measure, counts.astype(kind), **kw)
    if "found" not in locals():
        raise harness.Skipped("the measure is not defined for these counts")
    want, found = (np.asarray(x.to_data_frame() if hasattr(x, "to_data_frame") else x, dtype=float) for x in (want, found))
    harness.check(np.allclose(want, found, rtol=1e-6, atol=1e-9, equal_nan=True), f"{measure} gives another value for {kind} counts", check=f"{call}: number type{group}",
                  expected=want.tolist(), got=found.tolist(), why=WHY)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.int(0, 3)
    if mode < 2:
        measure = p.pick(ALPHA)
        compare(p, measure, "alpha_diversity", alpha_diversity, " (McIntosh)" if "mcintosh" in measure else "")
    elif mode == 2:
        compare(p, p.pick(SIMPSON), "alpha_diversity", alpha_diversity, " (finite Simpson)", finite=True)
    else:
        compare(p, p.pick(BETA), "beta_diversity", beta_diversity)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=30))
