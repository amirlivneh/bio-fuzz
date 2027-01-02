#!/usr/bin/env python3
"""Fuzz scikit-bio's evolutionary distances between aligned sequences against the published formulas.

Each input is an alignment of related sequences with gaps and ambiguous letters, a model and its settings.
The reference counts letters in plain Python and applies the formula in the documentation of each model. Checks:

1. Each distance function equals its formula, with observed or given letter frequencies and with gamma rates.
2. ``align_dists`` equals the same formula for each pair, when columns are dropped for all sequences or for each pair.
3. Distances do not change when the two sequences are exchanged, and DNA equals RNA.
"""

import math

import numpy as np
from skgen import LETTERS, aligned, equal, exact, ids, rng

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import skbio.sequence.distance as sd
    from skbio import DNA, RNA, Protein, TabularMSA
    from skbio.alignment import align_dists

TYPES = {"DNA": DNA, "RNA": RNA, "Protein": Protein}
IMPORTS = ["from skbio import DNA, RNA, Protein, TabularMSA", "from skbio.alignment import align_dists", "import skbio.sequence.distance as sd"]
WHY = "Trees and clusters are built from these distances, so a wrong distance puts sequences in the wrong place."
NAN = float("nan")
MODELS = ["hamming", "pdist", "jc69", "f81", "k2p", "f84", "tn93", "logdet", "paralin", "kmer_distance"]


def log(x):
    return math.log(x) if x > 1e-12 else NAN


def frequencies(rows, letters):
    text = "".join(rows)
    n = [text.count(c) for c in letters]
    return [x / sum(n) for x in n] if sum(n) else [NAN] * len(letters)


def reference(model, a, b, letters, freqs=None, gamma=None, pseudocount=None, proportion=True):
    """The distance between two aligned texts, or None when rounding decides whether it exists."""
    if model == "hamming":
        n = sum(x != y for x, y in zip(a, b))
        return n / len(a) if proportion else n
    pairs = [(x, y) for x, y in zip(a, b) if x in letters and y in letters]
    if not pairs:
        return NAN
    n, k = len(pairs), len(letters)
    if model in ("logdet", "paralin"):
        table = np.array([[float(pairs.count((x, y))) for y in letters] for x in letters]) + (pseudocount or 0)
        table /= table.sum()
        sign, logdet = np.linalg.slogdet(table)
        if np.linalg.cond(table) > 1e10:
            return None if table.any(axis=0).all() and table.any(axis=1).all() else NAN
        if sign <= 0:
            return NAN
        if model == "logdet":
            return -logdet / k - math.log(k)
        return -logdet / k + (np.log(table.sum(0)).sum() + np.log(table.sum(1)).sum()) / (2 * k)
    p = sum(x != y for x, y in pairs) / n
    if model == "pdist":
        return p
    purines, pyrimidines = {letters[0], letters[2]}, {letters[1], letters[3]}
    p1 = sum(x != y and {x, y} == purines for x, y in pairs) / n
    p2 = sum(x != y and {x, y} == pyrimidines for x, y in pairs) / n
    q = p - p1 - p2
    if model in ("f84", "tn93", "f81"):
        fa, fc, fg, ft = freqs
        r, y = fa + fg, fc + ft
    if model in ("jc69", "f81"):
        b_ = 0.75 if model == "jc69" else 1 - sum(f * f for f in freqs)
        terms, constant = [(b_, 1 - p / b_)], b_
    elif model == "k2p":
        terms, constant = [(0.5, 1 - 2 * (p1 + p2) - q), (0.25, 1 - 2 * q)], 0.75
    elif model == "f84":
        if min(fa * fg + fc * ft, r, y) <= 0:
            return NAN
        ca, cb, cc = fa * fg / r + fc * ft / y, fa * fg + fc * ft, r * y
        terms = [(2 * ca, 1 - (p1 + p2) / (2 * ca) - (ca - cb) * q / (2 * ca * cc)), (-2 * (ca - cb - cc), 1 - q / (2 * cc))]
        constant = 0
    else:
        if min(freqs) <= 0:
            return NAN
        ca, cb = fa * fg / r, fc * ft / y
        cc = r * y - ca * y - cb * r
        terms = [(2 * ca, 1 - p1 / (2 * ca) - q / (2 * r)), (2 * cb, 1 - p2 / (2 * cb) - q / (2 * y)), (2 * cc, 1 - q / (2 * r * y))]
        constant = 2 * (ca + cb + cc)
    if any(abs(x) < 1e-9 for _, x in terms):
        return None
    if any(x < 0 for _, x in terms):
        return NAN
    if gamma:
        return gamma * (sum(c * x ** (-1 / gamma) for c, x in terms) - constant)
    return -sum(c * math.log(x) for c, x in terms)


def custom(p, kind, rows):
    """align_dists with a function of the user: it gets each pair without the columns that have a gap"""
    shared = harness.setting("shared_by_all", p.bool(), True)
    harness.code(f"msa = TabularMSA([{kind}(s) for s in {rows!r}])", f"print(align_dists(msa, lambda a, b: len(a) + a.mismatches(b).sum() / 1000, shared_by_all={shared}).data.tolist())")
    got = align_dists(TabularMSA([TYPES[kind](s) for s in rows]), lambda a, b: len(a) + a.mismatches(b).sum() / 1000, shared_by_all=shared)
    n, want = len(rows), np.zeros((len(rows), len(rows)))
    for i in range(n):
        for j in range(n):
            if i != j:
                keep = [k for k in range(len(rows[0])) if all(r[k] not in "-." for r in (rows if shared else (rows[i], rows[j])))]
                want[i, j] = len(keep) + sum(rows[i][k] != rows[j][k] for k in keep) / 1000
    equal(np.asarray(got.data), want, f"align_dists with a function and shared_by_all={shared} uses other columns than those without a gap", f"align_dists with a function, shared_by_all={shared}", WHY)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gen = rng(p)
    model = p.pick(MODELS)
    kind = p.pick(["DNA", "DNA", "RNA"] if model not in ("logdet", "paralin", "pdist", "hamming", "kmer_distance") else ["DNA", "RNA", "Protein"])
    letters = LETTERS[kind]
    rows = aligned(gen, p.int(2, 6), p.int(40, 150), kind, p.pick([0.0, 0.1, 0.1]), p.pick([0.0, 0.05]), p.pick([0.05, 0.2, 0.4]))
    options = {}
    if model in ("jc69", "f81", "k2p", "tn93"):
        gamma = harness.setting("gamma", p.pick([None, 0.5, 1.0, 2.5]), None)
        if gamma:
            options["gamma"] = gamma
    if model in ("logdet", "paralin"):
        pseudocount = harness.setting("pseudocount", p.pick([None, 0.5]), None)
        if pseudocount and not (model == "paralin" and kind == "Protein"):
            options["pseudocount"] = pseudocount
    if model in ("f81", "f84", "tn93"):
        freqs = harness.setting("freqs", p.pick([None, (0.3, 0.2, 0.2, 0.3), (0.25, 0.25, 0.25, 0.25)]), None)
        if freqs:
            options["freqs"] = freqs
    if model == "hamming" and p.bool():
        options["proportion"] = False
    harness.note("alignment", "\n".join(rows))
    harness.note("model", f"{model} {options}")
    harness.feature(model, kind, *options)
    seqs = [TYPES[kind](r) for r in rows]
    a, b = seqs[0], seqs[1]
    source = "".join(f", {k}={v!r}" for k, v in options.items())
    function = getattr(sd, model)
    harness.code(f"a, b = {kind}({rows[0]!r}), {kind}({rows[1]!r})", imports=IMPORTS)
    if model == "kmer_distance":
        k, overlap = p.int(1, 5), p.bool()
        harness.code(f"print(sd.kmer_distance(a, b, {k}, overlap={overlap}))")
        x, y = ({r[i:i + k] for i in range(0, len(r) - k + 1, 1 if overlap else k)} for r in rows[:2])
        equal(sd.kmer_distance(a, b, k, overlap=overlap), len(x ^ y) / len(x | y), "kmer_distance is not the share of k-mers found in one sequence only", "kmer_distance", WHY)
        return
    harness.code(f"print(sd.{model}(a, b{source}))")

    def with_frequencies(pool):
        if model in ("f81", "f84", "tn93") and "freqs" not in options:
            return {**options, "freqs": frequencies(pool, letters)}
        return options

    got = function(a, b, **options)
    want = reference(model, rows[0], rows[1], letters, **with_frequencies(rows[:2]))
    if want is not None:
        equal(got, want, f"{model} differs from its formula", f"{model} equals its formula", WHY, rtol=1e-6)
        equal(function(b, a, **options), got, f"{model} changes when the two sequences are exchanged", f"{model} is symmetric", WHY, rtol=1e-6)
    if p.int(0, 4) == 0:
        custom(p, kind, rows)
        return
    shared = harness.setting("shared_by_all", p.bool(), True)
    msa = TabularMSA(seqs, index=ids(len(rows)))
    harness.code(f"msa = TabularMSA([{kind}(s) for s in {rows!r}])", f"print(align_dists(msa, {model!r}, shared_by_all={shared}{source}).data.tolist())")
    options_all = with_frequencies(rows)
    table = align_dists(msa, model, shared_by_all=shared, **options)
    exact(list(table.ids), ids(len(rows)), "align_dists changes the names of the sequences", "align_dists: names", WHY)
    if shared and model != "hamming":
        keep = [i for i in range(len(rows[0])) if all(r[i] in letters for r in rows)]
        rows = ["".join(r[i] for i in keep) for r in rows]
    want = np.zeros((len(rows), len(rows)))
    for i in range(len(rows)):
        for j in range(i):
            value = reference(model, rows[i], rows[j], letters, **options_all) if rows[i] else NAN
            want[i, j] = want[j, i] = table.data[i, j] if value is None else value
    equal(np.asarray(table.data), want, f"align_dists(metric={model!r}, shared_by_all={shared}) differs from the formula for each pair", f"align_dists {model}, shared_by_all={shared}", WHY, rtol=1e-6)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(1, per=60))
