#!/usr/bin/env python3
"""Fuzz the maximum likelihood dN/dS of ``Bio.Align.analysis`` on two related genes of ordinary length.

The harness evolves a gene of 200 to 400 codons under the codon model of Goldman and Yang, which is also the model of
the ``ML`` method, until 10 to 30% of the codons have a change. It then fits the same model from two starting points.
This fit agrees with codeml of PAML 4.9j to all printed digits for twelve such pairs. Biopython may differ by 15%,
because it also counts stop codons in the codon frequencies and fits kappa again for the number of sites.
"""

import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio.Align import Alignment
    from Bio.Align.analysis import calculate_dn_ds
    from Bio.Data.CodonTable import standard_dna_table

from scipy.linalg import expm
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
WHY = (
    "dN/dS decides whether a gene is under selection. The optimizer of the `ML` method stops before the maximum of the likelihood, so dN/dS can come out above 1 where the model gives a value below 1. "
    "codeml of PAML, which fits the same model, gives the expected values. There is no warning."
)
CODE = standard_dna_table.forward_table
CODONS = sorted(CODE)
TRANSITIONS = ({"A", "G"}, {"C", "T"})
STEPS = [(i, j, k) for i, a in enumerate(CODONS) for j, b in enumerate(CODONS) for k in range(3) if a[k] != b[k] and a[:k] + a[k + 1 :] == b[:k] + b[k + 1 :]]
FROM, TO = np.array([s[0] for s in STEPS]), np.array([s[1] for s in STEPS])
TRANSITION = np.array([{CODONS[i][k], CODONS[j][k]} in TRANSITIONS for i, j, k in STEPS])
SILENT = np.array([CODE[CODONS[i]] == CODE[CODONS[j]] for i, j, _ in STEPS])


def rates(frequencies, kappa, omega):
    """The rate matrix of the codon model, scaled to one change per codon."""
    matrix = np.zeros((61, 61))
    matrix[FROM, TO] = frequencies[TO] * np.where(TRANSITION, kappa, 1) * np.where(SILENT, 1, omega)
    np.fill_diagonal(matrix, -matrix.sum(1))
    return matrix / -(frequencies @ np.diag(matrix))


def fit(first, second):
    """dN and dS at the maximum of the likelihood, or None if two starting points give different maxima."""
    both = first + second
    share = [{base: sum(codon[k] == base for codon in both) / len(both) for base in "ACGT"} for k in range(3)]
    frequencies = np.array([share[0][c[0]] * share[1][c[1]] * share[2][c[2]] for c in CODONS])
    frequencies /= frequencies.sum()
    counts = np.zeros((61, 61))
    for a, b in zip(first, second):
        counts[CODONS.index(a), CODONS.index(b)] += 1

    def loss(logs):
        t, kappa, omega = np.exp(logs)
        return -(counts * np.log(np.maximum(frequencies[:, None] * expm(rates(frequencies, kappa, omega) * t), 1e-300))).sum()

    fits = [minimize(loss, np.log(start), method="L-BFGS-B", bounds=[(-7, 2), (-4, 4), (-6, 3)], options={"ftol": 1e-13, "gtol": 1e-6}) for start in ((0.3, 2, 0.4), (0.1, 5, 1))]
    if abs(fits[0].fun - fits[1].fun) > 1e-4 or np.abs(fits[0].x - fits[1].x).max() > 0.01:
        return None
    t, kappa, omega = np.exp(fits[0].x)
    flow, sites = ((frequencies[FROM] * rates(frequencies, kappa, w)[FROM, TO] for w in (omega, 1)))
    return [float(t * flow[part].sum() / (3 * sites[part].sum())) for part in (~SILENT, SILENT)]


def evolve(p):
    """Two genes that differ by single changes, and the numbers of changed codons that keep or change the amino acid."""
    gen = np.random.default_rng(p.int(0, 65535))
    length, kappa, omega, changes = p.int(200, 400), p.pick([1, 2, 4, 6]), p.pick([0.2, 0.4, 0.7, 1.0]), p.pick([0.1, 0.2, 0.3])
    first = [str(c) for c in gen.choice(CODONS, length, p=gen.dirichlet(np.full(61, 3.0)))]
    second, left = list(first), int(length * changes)
    while left:
        at, k, base = int(gen.integers(length)), int(gen.integers(3)), str(gen.choice(list("ACGT")))
        old = second[at]
        new = old[:k] + base + old[k + 1 :]
        if new == old or new not in CODE:
            continue
        if gen.random() < (1 if {old[k], base} in TRANSITIONS else 1 / kappa) * (1 if CODE[new] == CODE[old] else omega):
            second[at], left = new, left - 1
    changed = [CODE[a] == CODE[b] for a, b in zip(first, second) if a != b]
    return first, second, min(sum(changed), len(changed) - sum(changed))


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    first, second, fewest = evolve(p)
    if fewest < 8:
        return
    expected = fit(first, second)
    if expected is None:
        return
    a, b = "".join(first), "".join(second)
    harness.code(f"a = {a!r}", f"b = {b!r}", f"expected = {[round(x, 4) for x in expected]}  # dN and dS at the maximum of the likelihood, as codeml of PAML gives them",
                 "found = [float(x) for x in calculate_dn_ds(Alignment([a, b]), method='ML')]", "print('dN/dS', expected[0] / expected[1], found[0] / found[1])",
                 imports=["import numpy as np", "from Bio.Align import Alignment", "from Bio.Align.analysis import calculate_dn_ds"])
    found = [float(x) for x in calculate_dn_ds(Alignment([a, b]), method="ML")]
    ratios = [expected[0] / expected[1], found[0] / found[1]]
    harness.feature("ratio", round(ratios[0], 1))
    harness.check(np.allclose(found, expected, rtol=0.15) and np.isclose(*ratios[::-1], rtol=0.15), "the maximum likelihood dN/dS is far from the maximum of the likelihood", check="dn ds fit: ML",
                  expected=f"dN {expected[0]:.4f}, dS {expected[1]:.4f}, dN/dS {ratios[0]:.2f}", got=f"dN {found[0]:.4f}, dS {found[1]:.4f}, dN/dS {ratios[1]:.2f}", why=WHY, priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(8, per=3))
