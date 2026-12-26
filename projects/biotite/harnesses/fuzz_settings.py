#!/usr/bin/env python3
"""Fuzz settings of Biotite functions that no other target changes.

Checks:

1. ``write_alignment_to_cigar`` with the rows in another order gives the same CIGAR string.
2. ``log_odds_matrix`` and ``sequence_score`` follow their formula with other background frequencies.
3. ``read(allow_duplicates=True)`` keeps every entry of a FASTA or FASTQ file.
4. ``partial_charges`` keeps the total charge for any number of steps.
5. Selectors give the same k-mers without the alphabet check.
6. ``sasa`` with the point distribution of the caller gives the surface of separate spheres.
"""

import io

import numpy as np
from btgen import use_ccd

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.sequence as seq
    import biotite.sequence.align as align
    import biotite.sequence.io.fasta as fasta
    import biotite.sequence.io.fastq as fastq
    import biotite.structure as struc

IMPORTS = ["import numpy as np", "import biotite.sequence as seq", "import biotite.sequence.align as align", "import biotite.structure as struc"]
use_ccd()
WHY = "The caller chose this setting, so the result must follow it."


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def dna(gen, n) -> str:
    return "".join(gen.choice(list("ACGT"), n))


def mode_cigar(p, gen):
    reference = dna(gen, p.int(10, 40))
    start = p.int(0, 4)
    segment = list(reference[start : start + p.int(5, 30)])
    for _ in range(p.int(0, 3)):
        i = p.int(1, len(segment) - 2)
        segment[i] = p.pick(["", segment[i] + "T", dna(gen, 1)])
    segment = "".join(segment)
    matrix = align.SubstitutionMatrix.std_nucleotide_matrix()
    result = align.align_optimal(seq.NucleotideSequence(reference), seq.NucleotideSequence(segment), matrix, terminal_penalty=False, gap_penalty=(-10, -1), max_number=1)[0]
    turned = align.Alignment(result.sequences[::-1], result.trace[:, ::-1], result.score)
    options = dict(distinguish_matches=p.bool(), hard_clip=p.bool(), include_terminal_gaps=p.bool())
    harness.note("sequences", (reference, segment))
    harness.note("options", options)
    want = align.write_alignment_to_cigar(result, **options)
    got = align.write_alignment_to_cigar(turned, reference_index=1, segment_index=0, **options)
    harness.check(got == want, "The CIGAR string depends on the order of the rows", check="cigar: row order", expected=want, got=got, why=WHY)


def mode_profile(p, gen):
    rows, width, pseudo = p.int(2, 6), p.int(2, 6), p.int(1, 3)
    texts = [dna(gen, width) for _ in range(rows)]
    background = np.round(gen.dirichlet([3, 3, 3, 3]) * 0.8 + 0.05, 3)
    query = dna(gen, width)
    harness.code(f"texts = {texts}", f"background = np.array({background.tolist()})",
                 f"alignment = align.Alignment([seq.NucleotideSequence(t) for t in texts], np.repeat(np.arange({width})[:, None], {rows}, axis=1), 0)",
                 "profile = seq.SequenceProfile.from_alignment(alignment)", f"found = float(profile.sequence_score(seq.NucleotideSequence({query!r}), background, pseudocount={pseudo}))", "print(found)", imports=IMPORTS)
    alignment = align.Alignment([seq.NucleotideSequence(t) for t in texts], np.repeat(np.arange(width)[:, None], rows, axis=1), 0)
    profile = seq.SequenceProfile.from_alignment(alignment)
    counts = np.array([[sum(t[i] == c for t in texts) for c in "ACGT"] for i in range(width)])
    odds = np.log2((counts + pseudo / 4) / (rows + pseudo) / background)
    made = profile.log_odds_matrix(background, pseudocount=pseudo)
    harness.check(np.allclose(made, odds, atol=1e-5), "The log odds of a profile do not follow the background frequencies", check="profile: log odds", expected=odds.tolist(), got=made.tolist(), why=WHY)
    want = float(sum(odds[i, "ACGT".index(c)] for i, c in enumerate(query)))
    found = float(profile.sequence_score(seq.NucleotideSequence(query), background, pseudocount=pseudo))
    harness.check(abs(found - want) < 1e-4, "The score of a sequence does not follow the background frequencies", check="profile: sequence score", expected=want, got=found, why=WHY)


def mode_twice(p, gen):
    names = [p.pick(["a", "b", "c"]) for _ in range(p.int(1, 6))]
    texts = [dna(gen, p.int(1, 12)) for _ in names]
    scores = [gen.integers(0, 40, len(t)).tolist() for t in texts]
    want, seen = [], {}
    for n in names:
        want.append(n if n not in seen else f"{n}_{seen[n]}")
        seen[n] = seen.get(n, 0) + 1
    if p.bool():
        text = "".join(f">{n}\n{t}\n" for n, t in zip(names, texts))
        harness.code(f"print(dict(fasta.FastaFile.read(io.StringIO({text!r}), allow_duplicates=True).items()))", imports=["import io", "import biotite.sequence.io.fasta as fasta"])
        found = list(fasta.FastaFile.read(io.StringIO(text), allow_duplicates=True).items())
        expected = list(zip(want, texts))
    else:
        text = "".join(f"@{n}\n{t}\n+\n{''.join(chr(33 + s) for s in q)}\n" for n, t, q in zip(names, texts, scores))
        harness.code(f"file = fastq.FastqFile.read(io.StringIO({text!r}), offset=33, allow_duplicates=True)", "print({k: (str(s), q.tolist()) for k, (s, q) in file.items()})", imports=["import io", "import biotite.sequence.io.fastq as fastq"])
        found = [(k, str(s), q.tolist()) for k, (s, q) in fastq.FastqFile.read(io.StringIO(text), offset=33, allow_duplicates=True).items()]
        expected = list(zip(want, texts, scores))
    harness.check(found == expected, "Entries with one name are lost or changed", check="duplicate entries", expected=expected, got=found, why=WHY)


def mode_charges(p, gen):
    n = p.int(2, 6)
    elements = ["C"] + [p.pick(["C", "C", "O", "N"]) for _ in range(n - 1)]
    given = [p.pick([0, 0, 0, 1, -1]) if e != "C" else 0 for e in elements]
    links = [(i, i + 1, 1) for i in range(n - 1)]
    steps = p.int(1, 12)
    harness.code(f"atoms = struc.array([struc.Atom([1.5 * i, 0, 0], element=e, charge=c) for i, (e, c) in enumerate(zip({elements}, {given}))])", f"atoms.bonds = struc.BondList({n}, np.array({links}))",
                 f"found = struc.partial_charges(atoms, iteration_step_num={steps})", "print(found, found.sum())", imports=IMPORTS)
    atoms = struc.array([struc.Atom([1.5 * i, 0, 0], element=e, charge=c) for i, (e, c) in enumerate(zip(elements, given))])
    atoms.bonds = struc.BondList(n, np.array(links))
    found = struc.partial_charges(atoms, iteration_step_num=steps)
    if np.isnan(found).any():
        raise harness.Skipped("no parameters for this atom type")
    harness.check(abs(found.sum() - sum(given)) < 1e-3, "Partial charges do not add up to the charge of the molecule", check="partial charges: total", expected=sum(given), got=float(found.sum()), why=WHY)


def mode_selectors(p, gen):
    text = dna(gen, p.int(12, 40))
    sequence = seq.NucleotideSequence(text)
    k = p.int(3, 5)
    alphabet = align.KmerAlphabet(sequence.alphabet, k)
    name = p.pick(["Minimizer", "Syncmer", "CachedSyncmer", "Mincode"])
    selector = {"Minimizer": lambda: align.MinimizerSelector(alphabet, 4), "Syncmer": lambda: align.SyncmerSelector(sequence.alphabet, k, 2),
                "CachedSyncmer": lambda: align.CachedSyncmerSelector(sequence.alphabet, k, 2), "Mincode": lambda: align.MincodeSelector(alphabet, 3)}[name]()
    harness.note("call", f"{name}Selector, k={k}, {text!r}")
    first, second = selector.select(sequence), selector.select(sequence, alphabet_check=False)
    harness.check(all(np.array_equal(a, b) for a, b in zip(first, second)), "The alphabet check changes the selected k-mers", check="selector: alphabet check", expected=[x.tolist() for x in first], got=[x.tolist() for x in second], why=WHY)


def mode_spheres(p, gen):
    n = p.int(1, 4)
    radii = np.round(gen.uniform(1, 2, n), 2)
    points = gen.normal(size=(200, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    harness.code(f"atoms = struc.array([struc.Atom([20 * i, 0, 0], element='C') for i in range({n})])", f"points = np.random.default_rng(0).normal(size=(200, 3))", "points /= np.linalg.norm(points, axis=1)[:, None]",
                 f"print(struc.sasa(atoms, vdw_radii=np.array({radii.tolist()}), point_distr=lambda n: points[:n], point_number=200))", imports=IMPORTS)
    atoms = struc.array([struc.Atom([20 * i, 0, 0], element="C") for i in range(n)])
    want = 4 * np.pi * (radii + 1.4) ** 2
    for distribution in ("Fibonacci", lambda count: points[:count]):
        found = struc.sasa(atoms, vdw_radii=radii, point_distr=distribution, point_number=200)
        harness.check(np.allclose(found, want, rtol=1e-3), "Atoms that are far apart have another surface than a sphere", check="sasa: point distribution", expected=want.tolist(), got=found.tolist(), why=WHY)


MODES = ["cigar", "profile", "twice", "charges", "selectors", "spheres"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    globals()[f"mode_{p.pick(MODES)}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
