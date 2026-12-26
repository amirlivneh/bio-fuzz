#!/usr/bin/env python3
"""Fuzz Biotite's helpers for substitution matrices and k-mer selection that no other target calls.

Checks:

1. ``transpose``, ``is_symmetric``, ``get_score`` and ``get_score_by_code`` read the same table.
2. ``dict_from_str`` reads the numbers and symbols of an NCBI matrix file.
3. ``as_positional`` gives matrices and sequences with the same scores and the same best alignment score.
4. ``select_from_kmers`` picks the same k-mers as ``select`` on the sequence.
5. ``fuse`` of a k-mer alphabet undoes ``split``.
"""

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.sequence as seq
    import biotite.sequence.align as align

IMPORTS = ["import numpy as np", "import biotite.sequence as seq", "import biotite.sequence.align as align"]
WHY = "Alignments and searches rest on these values."
AMINO = "ACDEFGHIKLMNPQRSTVWY"


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def table(p, gen):
    first = "".join(gen.permutation(list("ABCDEFGH"))[: p.int(2, 6)])
    second = first if p.bool() else "".join(gen.permutation(list("abcdefgh"))[: p.int(2, 6)])
    scores = gen.integers(-9, 10, (len(first), len(second)))
    if first == second and p.bool():
        scores = np.triu(scores) + np.triu(scores, 1).T
    build = f"matrix = align.SubstitutionMatrix(seq.LetterAlphabet({list(first)}), seq.LetterAlphabet({list(second)}), np.array({scores.tolist()}))"
    return first, second, scores, build, align.SubstitutionMatrix(seq.LetterAlphabet(list(first)), seq.LetterAlphabet(list(second)), scores)


def mode_transpose(p, gen):
    first, second, scores, build, matrix = table(p, gen)
    harness.code(build, "turned = matrix.transpose()", f"found = [[int(turned.get_score(b, a)) for b in {list(second)}] for a in {list(first)}]", "print(found)", imports=IMPORTS)
    turned = matrix.transpose()
    found = [[int(turned.get_score(b, a)) for b in second] for a in first]
    harness.check(found == scores.tolist(), "The transposed matrix gives other scores", check="matrix: transpose", expected=scores.tolist(), got=found, why=WHY)
    codes = [[int(matrix.get_score_by_code(i, j)) for j in range(len(second))] for i in range(len(first))]
    harness.check(codes == scores.tolist(), "get_score_by_code gives other scores", check="matrix: score by code", expected=scores.tolist(), got=codes, why=WHY)
    want = first == second and np.array_equal(scores, scores.T)
    harness.check(matrix.is_symmetric() == want, "is_symmetric is wrong", check="matrix: is_symmetric", expected=want, got=matrix.is_symmetric(), why=WHY)


def mode_text(p, gen):
    first, second, scores, _, _ = table(p, gen)
    gap = " " * p.int(1, 3)
    text = "# a comment\n" + gap + gap.join(second) + "\n" + "".join(a + gap + gap.join(map(str, row)) + "\n" for a, row in zip(first, scores.tolist()))
    harness.code(f"table = align.SubstitutionMatrix.dict_from_str({text!r})", f"found = [[int(table[a, b]) for b in {list(second)}] for a in {list(first)}]", "print(found)", imports=IMPORTS)
    read = align.SubstitutionMatrix.dict_from_str(text)
    found = [[int(read[a, b]) for b in second] for a in first]
    harness.check(found == scores.tolist(), "dict_from_str reads other scores than the file holds", check="matrix: dict_from_str", expected=scores.tolist(), got=found, why=WHY)


def mode_positional(p, gen):
    a, b = ("".join(gen.choice(list(AMINO), p.int(5, 30))) for _ in range(2))
    name = p.pick(["BLOSUM62", "PAM250", "BLOSUM45"])
    protein = align.SubstitutionMatrix.std_protein_matrix()
    matrix = align.SubstitutionMatrix(protein.get_alphabet1(), protein.get_alphabet2(), name)
    one, two = seq.ProteinSequence(a), seq.ProteinSequence(b)
    gaps, local = p.pick([-10, (-10, -1), (-5, -2)]), p.bool()
    harness.code("alphabet = seq.ProteinSequence.alphabet", f"matrix = align.SubstitutionMatrix(alphabet, alphabet, {name!r})", f"one, two = seq.ProteinSequence({a!r}), seq.ProteinSequence({b!r})", "table, first, second = matrix.as_positional(one, two)", f"found = align.align_optimal(first, second, table, gap_penalty={gaps}, local={local}, max_number=1)[0].score", "print(found)", imports=IMPORTS)
    positional, first, second = matrix.as_positional(one, two)
    want = matrix.score_matrix()[np.ix_(one.code, two.code)]
    got = positional.score_matrix()[np.ix_(first.code, second.code)]
    harness.check(np.array_equal(got, want), "A positional matrix gives other scores for the same letters", check="matrix: positional scores", expected=want.tolist(), got=got.tolist(), why=WHY)
    plain = align.align_optimal(one, two, matrix, gap_penalty=gaps, local=local, max_number=1)[0].score
    found = align.align_optimal(first, second, positional, gap_penalty=gaps, local=local, max_number=1)[0].score
    harness.check(found == plain, "An alignment with a positional matrix has another score", check="matrix: positional alignment", expected=plain, got=found, why=WHY)


def mode_selectors(p, gen):
    k = p.int(3, 6)
    text = "".join(gen.choice(list("ACGT"), p.int(k + 6, 80)))
    kind = p.pick(["Minimizer", "Mincode", "Syncmer", "CachedSyncmer"])
    order = p.pick(["None", "align.RandomPermutation()"])
    s = p.int(2, k - 1)
    offset = (p.int(0, k - s),)
    make = {"Minimizer": f"align.MinimizerSelector(alphabet, {p.int(2, 5)}, {order})", "Mincode": f"align.MincodeSelector(alphabet, {p.pick([1.5, 2, 4])}, {order})", "Syncmer": f"align.SyncmerSelector(sequence.alphabet, {k}, {s}, {order}, {offset})", "CachedSyncmer": f"align.CachedSyncmerSelector(sequence.alphabet, {k}, {s}, {order}, {offset})"}[kind]
    lines = [f"sequence = seq.NucleotideSequence({text!r})", f"alphabet = align.KmerAlphabet(sequence.alphabet, {k})", f"selector = {make}"]
    harness.code(*lines, "places, _ = selector.select_from_kmers(alphabet.create_kmers(sequence.code))", "found = places.tolist()", "print(found)", imports=IMPORTS)
    scope = {"seq": seq, "align": align, "np": np}
    exec("\n".join(lines), scope)
    sequence, alphabet, selector = scope["sequence"], scope["alphabet"], scope["selector"]
    kmers = alphabet.create_kmers(sequence.code)
    places, codes = selector.select_from_kmers(kmers)
    want, wanted = selector.select(sequence)
    harness.check(places.tolist() == want.tolist() and codes.tolist() == wanted.tolist(), f"{kind}Selector picks other k-mers from the codes than from the sequence", check=f"select_from_kmers: {kind}", expected=want.tolist(), got=places.tolist(), why=WHY)
    back = alphabet.fuse(alphabet.split(kmers))
    harness.check(back.tolist() == kmers.tolist(), "fuse does not undo split", check="k-mer alphabet: split and fuse", expected=kmers.tolist(), got=back.tolist(), why=WHY)


MODES = ["transpose", "text", "positional", "selectors", "selectors"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    globals()[f"mode_{p.pick(MODES)}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
