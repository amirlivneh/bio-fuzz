#!/usr/bin/env python3
"""Fuzz scikit-bio's substitution models and substitution matrices.

Checks:

1. The transition probabilities of ``jc69``, ``k2p``, ``f81``, ``hky85`` and ``tn93`` equal the matrix exponential of
   the rates that define each model, scaled to one substitution per site and unit of distance. SciPy computes it.
2. Two steps of evolution give the same probabilities as one long step, and the base frequencies stay the same.
3. ``jc69_correct`` gives back the distance from the proportion of different letters.
4. ``SubstitutionMatrix`` gives every pair of letters its own score, also after a copy or as a dictionary.
"""

import numpy as np
from scipy.linalg import expm
from skgen import equal, exact, rng

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import SubstitutionMatrix
    from skbio.sequence import distance, transition

IMPORTS = ["import numpy as np"]
WHY = "Likelihoods of trees and simulated sequences are computed from these probabilities."
BASES = "ACGT"


def rates(freqs, purines, pyrimidines, scaled=True):
    """Rate of A, C, G, T (rows) to A, C, G, T (columns): the frequency of the target, times kappa for a transition."""
    q = np.tile(np.asarray(freqs, dtype=float), (4, 1))
    for i, j, k in ((0, 2, purines), (1, 3, pyrimidines)):
        q[i, j] *= k
        q[j, i] *= k
    np.fill_diagonal(q, 0)
    np.fill_diagonal(q, -q.sum(axis=1))
    return q / -(freqs * np.diag(q)).sum() if scaled else q


def models(p, gen):
    name = p.pick(["jc69", "k2p", "f81", "hky85", "hky85", "tn93"])
    d = harness.setting("d", p.pick([0.01, 0.1, 0.5, 1.0, 2.0]), 0.1)
    kappa, other = p.pick([0.2, 0.5, 0.8, 1.0]), p.pick([0.3, 0.6, 1.0])
    freqs = (gen.dirichlet([6] * 4)).round(2)
    freqs[3] = round(1 - freqs[:3].sum(), 2)
    if freqs.min() < 0.02:
        return
    given = {"jc69": {}, "k2p": {"kappa": kappa}, "f81": {"freqs": freqs.tolist()}, "hky85": {"freqs": freqs.tolist(), "kappa": kappa}, "tn93": {"freqs": freqs.tolist(), "kappa_r": kappa, "kappa_y": other}}[name]
    pi = freqs if "freqs" in given else np.full(4, 0.25)
    both = (1.0, 1.0) if name in ("jc69", "f81") else (kappa, other if name == "tn93" else kappa)
    harness.feature(name, both == (1.0, 1.0))
    harness.code(f"d, freqs = {d}, np.array({pi.tolist()})", f"P = {name}(d, dtype='float64', **{given!r}).data", "print(P)", imports=IMPORTS + [f"from skbio.sequence.transition import {name}"])
    call = getattr(transition, name)
    P = call(d, dtype="float64", **given).data
    equal(P.sum(axis=1), np.ones(4), "The probabilities of a letter do not add up to one", f"{name}: sum", WHY)
    equal(pi @ P, pi, "The base frequencies change in a model that keeps them", f"{name}: frequencies", WHY)
    equal(P @ P, call(2 * d, dtype="float64", **given).data, "Two steps of evolution differ from one step of double length", f"{name}: two steps", WHY)
    # rates from a very short step
    tiny = 1e-6
    Q = (call(tiny, dtype="float64", **given).data - np.eye(4)) / tiny
    if name in ("k2p", "hky85"):
        harness.code("Q = (" + f"{name}(1e-6, dtype='float64', **{given!r}).data - np.eye(4)) / 1e-6", "kappas = [float(round(Q[a, b] / freqs[b] / (Q[a, c] / freqs[c]), 3)) for a, b, c in ((0, 2, 1), (1, 3, 0))]", "print(kappas)")
        found = [float(round(Q[a, b] / pi[b] / (Q[a, c] / pi[c]), 3)) for a, b, c in ((0, 2, 1), (1, 3, 0))]
        equal(found, [kappa] * 2, "The ratio between the rates of transitions and transversions is not kappa, and differs between purines and pyrimidines", f"{name}: kappa", "This is another model than HKY85: a kappa estimated with other programs gives wrong probabilities here.", atol=2e-3)
    harness.code("Q = (" + f"{name}(1e-6, dtype='float64', **{given!r}).data - np.eye(4)) / 1e-6", "per_site = float(round(-(freqs * np.diag(Q)).sum(), 3))", "print(per_site)")
    unscaled = both != (1.0, 1.0)
    equal(float(round(-(pi * np.diag(Q)).sum(), 3)), 1.0, "One unit of evolutionary distance is not one substitution per site", "distance: substitutions per site" if unscaled else f"{name}: substitutions per site",
          "Branch lengths from a tree give too few substitutions. The documentation defines the distance as substitutions per site.", atol=2e-3)
    equal(P, expm(rates(pi, *both) * d), "The probabilities differ from the matrix exponential of the rates", f"{name}: probabilities", WHY)


def correction(p, gen):
    chars = harness.setting("chars", p.pick([4, 20, 2]), 4)
    top = (chars - 1) / chars
    truth = np.sort(gen.uniform(0.01, 1.5, size=p.int(1, 6))).round(4)
    seen = top * (1 - np.exp(-truth / top))
    inplace = harness.setting("inplace", p.bool(), False)
    harness.code(f"seen = np.array({seen.tolist()})", f"print(jc69_correct(seen, chars={chars}, inplace={inplace}))", imports=IMPORTS + ["from skbio.sequence.distance import jc69_correct"])
    data = seen.copy()
    out = distance.jc69_correct(data, chars=chars, inplace=inplace)
    equal(out, truth, "jc69_correct does not give the distance back", "jc69_correct", WHY)
    equal(data, truth if inplace else seen, "jc69_correct changes the array of the caller, or does not when asked to", "jc69_correct: inplace", WHY)
    equal(distance.jc69_correct(float(seen[0]), chars=chars), truth[0], "jc69_correct of one number differs", "jc69_correct: number", WHY)


def scores(p, gen):
    letters = [str(x) for x in gen.permutation(list("ACGTNRYÅ" if p.int(0, 4) == 4 else "ACGTNRY"))[: p.int(2, 6)]]
    table = {a: {str(b): float(gen.integers(-9, 10)) for b in gen.permutation(letters)} for a in letters}
    harness.code(f"m = SubstitutionMatrix.from_dict({table!r})", "print(m.alphabet, m.scores, m.is_ascii)", imports=["from skbio import SubstitutionMatrix"])
    m = SubstitutionMatrix.from_dict(table)
    exact(m.to_dict(), table, "from_dict and to_dict give a pair of letters another score", "matrix: dictionary", WHY)
    exact([[float(m[a, b]) for b in letters] for a in letters], [[table[a][b] for b in letters] for a in letters], "A pair of letters has another score", "matrix: pair", WHY)
    exact(m.is_ascii, all(ord(x) < 128 for x in letters), "is_ascii is wrong", "matrix: is_ascii", WHY)
    copy = m.copy()
    exact(copy.to_dict(), table, "The copy of a substitution matrix has other scores", "matrix: copy", WHY)
    match, mismatch = float(gen.integers(1, 9)), -float(gen.integers(1, 9))
    exact(SubstitutionMatrix.identity(letters, match, mismatch).to_dict(), {a: {b: match if a == b else mismatch for b in letters} for a in letters}, "identity gives a pair of letters another score", "matrix: identity", WHY)
    name = p.pick(SubstitutionMatrix.get_names())
    named = SubstitutionMatrix.by_name(name.lower())
    harness.code(f"print(SubstitutionMatrix.by_name({name.lower()!r}).scores)")
    harness.check(bool((named.scores == named.scores.T).all()), "A named matrix is not symmetric", check="matrix: symmetric", got=name, why=WHY)
    some = [str(x) for x in gen.permutation(letters)[: p.int(1, len(letters))]]
    harness.code(f"print(m.filter({some!r}).to_dict())")
    exact(m.filter(some).to_dict(), {a: {b: table[a][b] for b in some} for a in some}, "filter gives a pair of letters another score", "matrix: filter", WHY)


MODES = [models, models, models, correction, scores]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
