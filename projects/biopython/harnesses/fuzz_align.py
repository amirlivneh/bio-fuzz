#!/usr/bin/env python3
"""Fuzz Biopython's ``PairwiseAligner`` against a textbook dynamic-programming reference.

Each input draws two DNA or protein sequences and the aligner's settings: global or local mode,
match and mismatch scores or a substitution matrix (BLOSUM62, PAM250), gap open and extend scores,
and the strand. It checks:

1. The best score equals the score from an independent Gotoh (affine-gap) implementation.
2. Every alignment returned has that score when its columns are re-scored one by one, and its rows
   are the input sequences (global) or pieces of them (local) once gaps are removed.
3. Swapping the two sequences gives the same score; aligning to the reverse complement on the minus
   strand gives the same score as the plain alignment.
"""

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio.Align import PairwiseAligner, substitution_matrices
    from Bio.Seq import reverse_complement

NEG = float("-inf")
MATRICES = {name: substitution_matrices.load(name) for name in ("BLOSUM62", "PAM250")}
WHY = ("Alignment scores decide which sequences are called similar. A score that is not the optimum, or an "
       "alignment that does not have the score it reports, gives wrong homology and variant calls with no error.")


def reference(a, b, sub, gap_open, gap_extend, local):
    """Gotoh: best score with gaps costing open + (k - 1) * extend."""
    n, m = len(a), len(b)
    M = [[NEG] * (m + 1) for _ in range(n + 1)]
    X = [[NEG] * (m + 1) for _ in range(n + 1)]  # gap in b (a letter over a gap)
    Y = [[NEG] * (m + 1) for _ in range(n + 1)]  # gap in a
    M[0][0] = 0
    best = 0 if local else NEG
    for i in range(n + 1):
        for j in range(m + 1):
            if i or j:
                if i and j:
                    prev = max(M[i - 1][j - 1], X[i - 1][j - 1], Y[i - 1][j - 1], 0 if local else NEG)
                    M[i][j] = prev + sub(a[i - 1], b[j - 1])
                if i:
                    X[i][j] = max(max(M[i - 1][j], Y[i - 1][j]) + gap_open, X[i - 1][j] + gap_extend)
                if j:
                    Y[i][j] = max(max(M[i][j - 1], X[i][j - 1]) + gap_open, Y[i][j - 1] + gap_extend)
            if local:
                best = max(best, M[i][j])
    return best if local else max(M[n][m], X[n][m], Y[n][m])


def rescore(alignment, a, b, sub, gap_open, gap_extend):
    """Score an alignment from its coordinates, column by column."""
    total, coords = 0, alignment.coordinates
    for k in range(coords.shape[1] - 1):
        (i0, i1), (j0, j1) = (int(coords[0][k]), int(coords[0][k + 1])), (int(coords[1][k]), int(coords[1][k + 1]))
        if i1 - i0 and j1 - j0:
            total += sum(sub(x, y) for x, y in zip(a[i0:i1], b[j0:j1]))
        else:
            total += gap_open + (max(i1 - i0, j1 - j0) - 1) * gap_extend
    return total


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    protein = p.bool()
    letters = "ACDEFGHIKLMNPQRSTVWY" if protein else p.pick(["ACGT", "AC"])
    a = "".join(p.pick(letters) for _ in range(p.int(1, 14)))
    b = "".join(p.pick(letters) for _ in range(p.int(1, 14)))
    mode = harness.setting("mode", p.pick(["global", "local"]), "global")
    aligner = PairwiseAligner()
    aligner.mode = mode
    lines = ["aligner = PairwiseAligner()", f"aligner.mode = {mode!r}"]
    matrix = p.pick(sorted(MATRICES)) if protein and p.bool() else None
    if matrix:
        aligner.substitution_matrix = MATRICES[matrix]
        lines.append(f"aligner.substitution_matrix = substitution_matrices.load({matrix!r})")
        table = MATRICES[matrix]

        def sub(x, y):
            return int(table[x, y])
    else:
        match, mismatch = p.int(0, 5), p.int(-5, 1)
        aligner.match_score, aligner.mismatch_score = match, mismatch
        lines += [f"aligner.match_score = {match}", f"aligner.mismatch_score = {mismatch}"]

        def sub(x, y):
            return match if x == y else mismatch
    gap_open = p.int(-12, -1 if mode == "local" else 0)
    gap_extend = p.int(gap_open, -1 if mode == "local" else 0)  # extending never costs more than opening
    aligner.open_gap_score, aligner.extend_gap_score = gap_open, gap_extend
    lines += [f"aligner.open_gap_score = {gap_open}", f"aligner.extend_gap_score = {gap_extend}"]
    harness.setting("substitution matrix", matrix, None)
    harness.note("sequences", (a, b))
    harness.note("settings", dict(mode=mode, matrix=matrix, open_gap_score=gap_open, extend_gap_score=gap_extend,
                                  **({} if matrix else dict(match=match, mismatch=mismatch))))
    harness.code(*lines, f"alignments = aligner.align({a!r}, {b!r})", "print(aligner.score(" + repr(a) + ", " + repr(b) + "))",
                 "print(alignments[0].score)", "print(alignments[0])",
                 imports=["from Bio.Align import PairwiseAligner, substitution_matrices"])

    want = reference(a, b, sub, gap_open, gap_extend, mode == "local")
    score = aligner.score(a, b)
    harness.check(score == want, "PairwiseAligner.score is not the optimal alignment score", check="score is optimal",
                  expected=want, got=score, why=WHY)
    alignments = aligner.align(a, b)
    harness.check((len(alignments) >= 1 or (mode == "local" and want == 0)) and alignments.score == want, "PairwiseAligner.align reports a different score from "
                  "PairwiseAligner.score", check="align score equals score", expected=want, got=alignments.score, why=WHY)
    for k, alignment in enumerate(alignments):
        if k >= 4:
            break
        got = rescore(alignment, a, b, sub, gap_open, gap_extend)
        harness.check(got == want, "An alignment returned as optimal does not have the optimal score when its columns "
                      "are scored one by one", check="alignment has its score", expected=want, got=got, why=WHY)
        coords = alignment.coordinates
        span = [(int(coords[r][0]), int(coords[r][-1])) for r in (0, 1)]
        if mode == "global":
            harness.check(span == [(0, len(a)), (0, len(b))], "A global alignment does not cover both sequences end to end",
                          check="global covers sequences", expected=[(0, len(a)), (0, len(b))], got=span, why=WHY)
        rows = [str(alignment[r]).replace("-", "") for r in (0, 1)]
        pieces = [a[span[0][0]:span[0][1]], b[span[1][0]:span[1][1]]]
        harness.check(rows == pieces, "The rows of an alignment are not the aligned parts of the input sequences",
                      check="rows are the sequences", expected=pieces, got=rows, why=WHY)

    # tail draws
    extra = p.pick(["none", "swap", "strand"])
    if extra == "swap":
        got = aligner.score(b, a)
        harness.check(got == want, "Swapping the two sequences changes the score although the scoring is symmetric",
                      check="score symmetric", expected=want, got=got, why=WHY)
    elif extra == "strand" and not protein:
        got = aligner.score(a, reverse_complement(b), strand="-")
        harness.check(got == want, "Aligning to the reverse complement on the minus strand gives a different score from "
                      "the plain alignment", check="minus strand score", expected=want, got=got, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input)
