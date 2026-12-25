#!/usr/bin/env python3
"""Fuzz Biotite's pairwise alignment functions against Biopython and a plain dynamic program.

Each input is two sequences, a scoring scheme (match and mismatch, a published matrix or a random
one), a linear or affine gap penalty, and the options of ``align_optimal``, ``align_banded``,
``align_ungapped``, ``align_local_gapped`` and ``align_local_ungapped``. Checks:

1. ``align_optimal`` finds the score that ``Bio.Align.PairwiseAligner`` finds.
2. A band that covers the whole table gives the same score as no band; a narrow band never gives more.
3. A seed extension with an unlimited threshold finds the best alignment through the seed.
4. Every alignment returned is made of the input sequences, is listed once, has the best score, and
   its score is the one that its own columns add up to. ``score_only`` gives the same score.
"""

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.sequence as seq
    import biotite.sequence.align as align
from Bio.Align import PairwiseAligner
from Bio.Align.substitution_matrices import Array

WHY = "Alignment scores decide which sequences count as related, and the alignment says which positions correspond."
IMPORTS = ["import numpy as np", "import biotite.sequence as seq", "import biotite.sequence.align as align"]
PROTEIN_MATRICES = ["BLOSUM62", "BLOSUM45", "PAM250", "BLOSUM100"]


def columns(alignment):
    return [tuple(int(x) for x in row) for row in alignment.trace]


def rescore(trace, a, b, table, opening, extend, free_ends=False):
    """Score of an alignment, column by column."""
    trace = list(trace)
    inside = []
    for k in (0, 1):  # an end gap lies before the first or after the last aligned position of its sequence
        used = [n for n, column in enumerate(trace) if column[k] != -1]
        if not used:
            inside.append((0, -1))
            continue
        # align_banded leaves end gaps out of the alignment, so a position may be missing instead
        starts, stops = trace[used[0]][k] == 0, trace[used[-1]][k] == len((a, b)[k]) - 1
        inside.append((used[0] if starts else -1, used[-1] if stops else len(trace)))
    total, gap = 0, None
    for n, (i, j) in enumerate(trace):
        if i == -1 or j == -1:
            side = 0 if i == -1 else 1
            if not free_ends or inside[side][0] < n < inside[side][1]:
                total += extend if gap == side else opening
            gap = side
        else:
            total += table[a[i]][b[j]]
            gap = None
    return total


def gotoh(a, b, table, opening, extend, mode, switch):
    """Best score of the plain three-table dynamic program.

    ``mode``: "global", "free" (end gaps cost nothing), "cut" (starts and stops at any end of a
    sequence, so a gap may directly precede the part that is left out), "local", or "extension"
    (starts at the first positions and may stop anywhere). With ``switch`` a gap in one sequence may
    directly follow a gap in the other one. Biotite's affine alignments leave that out, as many
    programs do, so both scores are accepted there.
    """
    low = -10 ** 9
    n, m = len(a), len(b)
    M = [[low] * (m + 1) for _ in range(n + 1)]
    X = [[low] * (m + 1) for _ in range(n + 1)]
    Y = [[low] * (m + 1) for _ in range(n + 1)]
    M[0][0] = 0
    cross = opening if switch else low
    best = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if mode == "local" or mode == "cut" and not (i and j):
                M[i][j] = 0
            if i and j:
                M[i][j] = max(M[i - 1][j - 1], X[i - 1][j - 1], Y[i - 1][j - 1]) + table[a[i - 1]][b[j - 1]]
                if mode == "local":
                    M[i][j] = max(M[i][j], 0)
            if i:
                X[i][j] = max(M[i - 1][j] + opening, Y[i - 1][j] + cross, X[i - 1][j] + extend)
            if j:
                Y[i][j] = max(M[i][j - 1] + opening, X[i][j - 1] + cross, Y[i][j - 1] + extend)
            if mode == "free" and i == 0 and j:
                Y[i][j] = 0
            if mode == "free" and j == 0 and i:
                X[i][j] = 0
            best = max(best, M[i][j], X[i][j], Y[i][j])
    if mode == "global":
        return max(M[n][m], X[n][m], Y[n][m])
    if mode == "free":
        ends = [M[n][m], X[n][m], Y[n][m]]
        for j in range(m):
            ends += [M[n][j], Y[n][j], X[n][j] if switch else low]
        for i in range(n):
            ends += [M[i][m], X[i][m], Y[i][m] if switch else low]
        return max(ends)
    if mode == "cut":
        return max(max(t[i][j] for t in (M, X, Y)) for i in range(1, n + 1) for j in range(1, m + 1) if i == n or j == m)
    return best


def check_alignments(name, found, a, b, best, table, opening, extend, *, whole, free_ends=False):
    traces = [tuple(columns(x)) for x in found]
    harness.check(len(set(traces)) == len(traces) or best == 0, f"{name} returns the same alignment more than once", check=f"{name}: distinct alignments",
                  expected=len(set(traces)), got=len(traces), why=WHY, priority=harness.MID)
    for x, trace in list(zip(found, traces))[:20]:
        left, right = [i for i, _ in trace if i != -1], [j for _, j in trace if j != -1]
        for part, n, which in ((left, len(a), "first"), (right, len(b), "second")):
            ok = part == list(range(part[0], part[-1] + 1)) if part else True
            harness.check(ok and (not whole or len(part) == n), f"{name} returns an alignment that skips or repeats positions of the {which} sequence",
                          check=f"{name}: made of the inputs", expected=f"consecutive positions of {n}", got=part, why=WHY)
        harness.check(all(c != (-1, -1) for c in trace), f"{name} returns a column of two gaps", check=f"{name}: no empty column", got=trace, why=WHY)
        harness.check(x.score == best, f"{name} returns an alignment that does not have the best score", check=f"{name}: alignments have the best score",
                      expected=best, got=x.score, why=WHY)
        again = rescore(trace, a, b, table, opening, extend, free_ends)
        harness.check(again == x.score, f"{name} reports a score its own alignment does not have", check=f"{name}: score matches the alignment",
                      expected=again, got=x.score, why=WHY)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    protein = p.bool()
    pool = btgen.PROT if protein else btgen.NUC
    a = btgen.letters(p, pool, 1, 24)
    b = btgen.related(p, a, pool, 26) if p.int(0, 2) else btgen.letters(p, pool, 1, 24)
    cls = seq.ProteinSequence if protein else seq.NucleotideSequence
    s1, s2 = cls(a), cls(b)
    if p.int(0, 3) == 3:  # the two sequences may have different alphabets when a matrix is given
        s2 = cls(b, ambiguous=True)
    kind = p.int(0, 3)
    n1, n2 = len(s1.alphabet), len(s2.alphabet)
    if kind == 0:
        match, mismatch = p.int(1, 6), p.int(-6, 0)
        matrix, src = (match, mismatch), f"({match}, {mismatch})"
        table = [[match if i == j else mismatch for j in range(n2)] for i in range(n1)]
        if len(s1.alphabet) != len(s2.alphabet):
            s2 = cls(b)
            table = [[match if i == j else mismatch for j in range(n1)] for i in range(n1)]
    elif kind == 1 and protein:
        name = p.pick(PROTEIN_MATRICES)
        alph = seq.ProteinSequence.alphabet_ambiguous
        matrix = align.SubstitutionMatrix(alph, alph, name)
        src = f"align.SubstitutionMatrix(seq.ProteinSequence.alphabet_ambiguous, seq.ProteinSequence.alphabet_ambiguous, {name!r})"
        table = matrix.score_matrix().tolist()
    else:
        rng = np.random.default_rng(p.int(0, 65535))
        values = rng.integers(-6, 7, (n1, n2))
        if kind == 2:
            np.fill_diagonal(values, rng.integers(1, 9))
        matrix = align.SubstitutionMatrix(s1.alphabet, s2.alphabet, values)
        src = f"align.SubstitutionMatrix(s1.alphabet, s2.alphabet, {btgen.lit(values)})"
        table = values.tolist()
    if p.bool():
        opening = p.pick([-1, -2, -5, -12, 0])
        extend = max(opening, p.pick([-1, -2, 0, -5]))
        gap = (opening, extend)
    else:
        opening = extend = p.pick([-1, -2, -7, 0])
        gap = opening
    c1, c2 = s1.code.tolist(), s2.code.tolist()
    mode = p.int(0, 4)
    harness.note("sequences", (a, b))
    harness.note("scoring", f"matrix {src[:120]}, gap penalty {gap}")
    harness.code(f"s1 = seq.{cls.__name__}({a!r})", f"s2 = seq.{cls.__name__}({b!r}, ambiguous={len(s2.alphabet) > len(cls.unambiguous_alphabet())})",
                 f"matrix = {src}", imports=IMPORTS)
    if mode <= 1:
        optimal(p, s1, s2, c1, c2, matrix, table, gap, opening, extend)
    elif mode == 2:
        banded(p, s1, s2, c1, c2, matrix, table, gap, opening, extend)
    elif mode == 3:
        seeded(p, s1, s2, c1, c2, matrix, table, gap, opening, extend)
    else:
        ungapped(p, s1, s2, c1, c2, matrix, table)


def reference(c1, c2, table, opening, extend, local, terminal, linear):
    """The scores accepted as the best one: Biopython's, and that of an affine program without switches."""
    w = np.array(table, dtype=float)
    size = max(w.shape)
    square = np.zeros((size, size))
    square[: w.shape[0], : w.shape[1]] = w
    aligner = PairwiseAligner(mode="local" if local else "global")
    aligner.substitution_matrix = Array(alphabet=''.join(chr(65 + i) for i in range(size)), dims=2, data=square)
    aligner.open_gap_score, aligner.extend_gap_score = opening, extend
    if not terminal and not local:
        aligner.end_gap_score = 0
    score = int(round(aligner.score("".join(chr(65 + c) for c in c1), "".join(chr(65 + c) for c in c2))))
    mode = "local" if local else "global" if terminal else "free"
    return [score, gotoh(c1, c2, table, opening, extend, mode, opening == extend and linear)]


def optimal(p, s1, s2, c1, c2, matrix, table, gap, opening, extend):
    local = harness.setting("local", p.bool(), False)
    terminal = harness.setting("terminal_penalty", p.bool(), True)
    limit = p.pick([1000, 1, 5])
    call = f"align.align_optimal(s1, s2, matrix, gap_penalty={gap}, terminal_penalty={terminal}, local={local}"
    harness.code(f"alignments = {call}, max_number={limit})", "print(alignments[0], alignments[0].score)" if not local else "print([(str(a), a.score) for a in alignments])",
                 f"print({call}, score_only=True))")
    best = align.align_optimal(s1, s2, matrix, gap_penalty=gap, terminal_penalty=terminal, local=local, score_only=True)
    want = reference(c1, c2, table, opening, extend, local, terminal, isinstance(gap, int))
    harness.check(best in want, "align_optimal does not find the best score", check=f"optimal score equals Biopython ({'local' if local else 'global'})",
                  expected=want[-1], got=best, why=WHY)
    found = align.align_optimal(s1, s2, matrix, gap_penalty=gap, terminal_penalty=terminal, local=local, max_number=limit)
    harness.check(len(found) <= limit and (len(found) > 0 or best == 0), "align_optimal returns the wrong number of alignments", check="optimal: number of alignments",
                  expected=f"1 to {limit}", got=len(found), why=WHY)
    check_alignments("align_optimal", found, c1, c2, best, table, opening, extend, whole=not local, free_ends=not terminal and not local)
    if found and not local:
        again = align.score(found[0], matrix, gap, terminal)
        harness.check(again == best, "score() disagrees with the score of align_optimal", check="score() equals align_optimal", expected=best, got=again, why=WHY)


def banded(p, s1, s2, c1, c2, matrix, table, gap, opening, extend):
    n, m = len(c1), len(c2)
    local = harness.setting("local", p.bool(), False)
    full = p.bool()
    band = (-n, m) if full else tuple(sorted((p.int(-n, m), p.int(-n, m))))
    if p.int(0, 7) == 7:
        band = band[::-1]
    call = f"align.align_banded(s1, s2, {band}, matrix, gap_penalty={gap}, local={local}"
    harness.code(f"alignments = {call})", "print([(str(a), a.score) for a in alignments])", f"print({call}, score_only=True))")
    with harness.rejects(strict=True) as r:
        best = align.align_banded(s1, s2, band, matrix, gap_penalty=gap, local=local, score_only=True)
        found = align.align_banded(s1, s2, band, matrix, gap_penalty=gap, local=local, max_number=50)
    if not r.ok:
        return
    linear = isinstance(gap, int)
    want = reference(c1, c2, table, opening, extend, local, False, linear)
    if not local:
        want.append(gotoh(c1, c2, table, opening, extend, "cut", opening == extend and linear))
    if full and want[-1] > 0:  # a band always aligns something: it leaves out the empty alignment, which scores 0
        harness.check(best in want, "align_banded with a band over the whole table does not find the best score", check=f"full band equals no band (local={local})",
                      expected=want[-1], got=best, why=WHY)
    else:
        harness.check(best <= max(want), "align_banded finds a better score than the best alignment has", check=f"band never beats no band (local={local})",
                      expected=f"at most {max(want)}", got=best, why=WHY)
    if best <= 0:  # nothing worth aligning: what comes back may be a single gap
        return
    lo, hi = min(band), max(band)
    for x in found[:20]:
        off = [(i, j) for i, j in columns(x) if i != -1 and j != -1 and not lo <= j - i <= hi]
        harness.check(not off, "align_banded aligns two positions outside of the band", check="banded: inside the band", expected=band, got=off, why=WHY)
    check_alignments("align_banded", found, c1, c2, best, table, opening, extend, whole=False, free_ends=not local)


def seeded(p, s1, s2, c1, c2, matrix, table, gap, opening, extend):
    i, j = p.int(0, len(c1) - 1), p.int(0, len(c2) - 1)
    threshold = harness.setting("threshold", p.pick([10000, 0, 3, 20]), 10000)
    direction = harness.setting("direction", p.pick(["both", "upstream", "downstream"]), "both")
    if opening == 0 or extend == 0:
        opening = extend = gap = -1
    call = f"align.align_local_gapped(s1, s2, ({i}, {j}), {threshold}, matrix, gap_penalty={gap}, direction={direction!r}"
    harness.code(f"alignments = {call}, max_number=20)", "print([(str(a), a.score, a.trace.tolist()) for a in alignments])", f"print({call}, score_only=True))",
                 f"print(align.SeedExtension(matrix, {threshold}, {direction!r}).align(s1, s2, ({i}, {j})))")
    best = align.align_local_gapped(s1, s2, (i, j), threshold, matrix, gap_penalty=gap, direction=direction, score_only=True)
    found = align.align_local_gapped(s1, s2, (i, j), threshold, matrix, gap_penalty=gap, direction=direction, max_number=20)
    want = []
    for switch in (True, False) if isinstance(gap, tuple) else (True,):
        up = gotoh(c1[:i][::-1], c2[:j][::-1], table, opening, extend, "extension", switch) if direction != "downstream" else 0
        down = gotoh(c1[i + 1:], c2[j + 1:], table, opening, extend, "extension", switch) if direction != "upstream" else 0
        want.append(table[c1[i]][c2[j]] + up + down)
    if threshold == 10000:
        harness.check(best in want, "align_local_gapped does not find the best alignment through the seed", check="seed extension equals the exact answer",
                      expected=want[-1], got=best, why=WHY)
    harness.check(best <= max(want), "align_local_gapped finds a better score than the best alignment has", check="seed extension never beats the exact answer",
                  expected=f"at most {max(want)}", got=best, why=WHY)
    for x in found:
        harness.check((i, j) in columns(x), "align_local_gapped returns an alignment without the seed", check="gapped: contains the seed", expected=(i, j),
                      got=columns(x), why=WHY)
    check_alignments("align_local_gapped", found, c1, c2, best, table, opening, extend, whole=False)
    # without gaps
    ext = align.SeedExtension(matrix, threshold, direction)
    got, only = ext.align(s1, s2, (i, j)), ext.align(s1, s2, (i, j), score_only=True)

    def run(pairs):
        total = best = 0
        for x, y in pairs:
            total += table[x][y]
            if best - total > threshold:
                break
            best = max(best, total)
        return best

    want = table[c1[i]][c2[j]]
    want += run(zip(c1[:i][::-1], c2[:j][::-1])) if direction != "downstream" else 0
    want += run(zip(c1[i + 1:], c2[j + 1:])) if direction != "upstream" else 0
    harness.check(got.score == only, "SeedExtension gives another score with score_only", check="ungapped extension: score_only", expected=only, got=got.score, why=WHY)
    if threshold == 10000:
        harness.check(only == want, "SeedExtension does not find the best ungapped alignment through the seed", check="ungapped extension equals the exact answer",
                      expected=want, got=only, why=WHY)
    check_alignments("SeedExtension.align", [got], c1, c2, only, table, 0, 0, whole=False)


def ungapped(p, s1, s2, c1, c2, matrix, table):
    n = min(len(c1), len(c2))
    s1, s2 = s1[:n], s2[:n]
    harness.code(f"s1, s2 = s1[:{n}], s2[:{n}]", "print(align.align_ungapped(s1, s2, matrix).score)")
    got = align.align_ungapped(s1, s2, matrix)
    want = sum(table[x][y] for x, y in zip(c1, c2))
    harness.check(got.score == want == align.align_ungapped(s1, s2, matrix, score_only=True), "align_ungapped gives the wrong score", check="ungapped score",
                  expected=want, got=got.score, why=WHY)
    harness.check(columns(got) == [(i, i) for i in range(n)], "align_ungapped does not align position by position", check="ungapped trace",
                  got=columns(got), why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(2))
