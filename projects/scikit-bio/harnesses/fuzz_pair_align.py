#!/usr/bin/env python3
"""Fuzz scikit-bio's pairwise alignment against a plain dynamic program and Biopython.

Each input is a pair of related DNA, RNA or protein sequences with a scoring scheme, a gap penalty and a policy for
end gaps. Checks:

1. The score of ``pair_align`` equals the optimum of a separate implementation in this file, and Biopython's.
2. Every returned path spells the two sequences and has the reported score. All paths are different.
3. ``align_score`` of the returned alignment equals the score, for paths, texts and tables.
4. Trimmed ends are exactly the free gaps, and exchanging the sequences keeps the score.

The older ``global_pairwise_align`` and ``local_pairwise_align`` functions are deprecated and not tested.
"""

import contextlib
import itertools

from Bio.Align import PairwiseAligner, substitution_matrices
from skgen import equal, exact, mutate, rng, sequence

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import skbio.alignment as sa
    import skbio.alignment._pair as pair_module
    from skbio import DNA, RNA, Protein, SubstitutionMatrix, TabularMSA

TYPES = {"DNA": DNA, "RNA": RNA, "Protein": Protein}
IMPORTS = ["import numpy as np", "import skbio.alignment as sa", "from skbio import DNA, RNA, Protein, SubstitutionMatrix, TabularMSA"]
WHY = "An alignment that is not the best one shows false differences between two sequences."
TOO_MANY = "A few thousand paths instead of the requested number take seconds and much memory."
INF = float("inf")
SCORES = {
    "DNA": [(1.0, -1.0), (2.0, -3.0), (1.0, -2.0), (5.0, -4.0), "NUC.4.4"],
    "Protein": ["BLOSUM62", "PAM250", "BLOSUM45", (1.0, -1.0)],
}
GAPS = [2.0, 1.0, 2.5, (5.0, 2.0), (3.0, 1.0), (11.0, 1.0), (4.0, 0.0), (0.5, 0.5)]


def score_table(a, b, scheme):
    """The substitution score for each pair of positions."""
    if isinstance(scheme, tuple):
        return [[scheme[0] if x == y else scheme[1] for y in b] for x in a]
    matrix = SubstitutionMatrix.by_name(scheme)
    scores = matrix.to_dict()
    return [[float(scores[x][y]) for y in b] for x in a]


def best(table, gap, local, free):
    """The best score (Gotoh's algorithm). ``free``: gaps in a at the start and end, gaps in b at the start and end."""
    first, extend = (gap[0] + gap[1], gap[1]) if isinstance(gap, tuple) else (gap, gap)
    m, n = len(table), len(table[0])
    lead_a, trail_a, lead_b, trail_b = free

    def edge(k, is_free):
        return 0.0 if is_free or local or k == 0 else -(first + extend * (k - 1))

    above = [edge(j, lead_a) for j in range(n + 1)]
    down = [-INF] * (n + 1)
    highest = 0.0
    last_column = [above[n]]
    for i in range(1, m + 1):
        row, right = [edge(i, lead_b)], -INF
        scores = table[i - 1]
        for j in range(1, n + 1):
            right = max(row[j - 1] - first, right - extend)
            down[j] = max(above[j] - first, down[j] - extend)
            x = max(above[j - 1] + scores[j - 1], right, down[j])
            row.append(max(x, 0.0) if local else x)
        above = row
        highest = max(highest, max(row))
        last_column.append(row[n])
    if local:
        return highest
    options = [above[n]]
    if trail_a:  # letters of b after the end of a
        options += above
    if trail_b:
        options += last_column
    return max(options)


def path_score(x, y, scheme, gap, free):
    """The score of two gapped texts. A free gap touches the start or the end of its sequence."""
    first, extend = (gap[0] + gap[1], gap[1]) if isinstance(gap, tuple) else (gap, gap)
    total = 0.0
    letters = [(a, b) for a, b in zip(x, y) if a != "-" and b != "-"]
    if letters:
        table = SubstitutionMatrix.by_name(scheme).to_dict() if isinstance(scheme, str) else None
        total += sum(float(table[a][b]) if table else (scheme[0] if a == b else scheme[1]) for a, b in letters)
    for text, lead, trail in ((x, free[0], free[1]), (y, free[2], free[3])):
        i = 0
        while i < len(text):
            if text[i] != "-":
                i += 1
                continue
            j = i
            while j < len(text) and text[j] == "-":
                j += 1
            if not (i == 0 and lead or j == len(text) and trail):
                total -= first + extend * (j - i - 1)
            i = j
    return total


def draw(p, gen):
    kind = p.pick(["DNA", "DNA", "RNA", "Protein"])
    a = sequence(gen, p.int(12, 60), kind)
    style = p.pick(["relative", "part", "relative", "unrelated"])
    if style == "relative":
        b = mutate(gen, a, kind, p.pick([0.05, 0.2, 0.4]), p.pick([0.02, 0.1]))
    elif style == "part":  # a read inside of a longer sequence
        b, a = a, mutate(gen, a[len(a) // 4: len(a) // 4 + p.int(8, 25)], kind)
    else:
        b = sequence(gen, p.int(12, 60), kind)
    if len(b) < 4:
        b += a[:4]
    harness.feature(kind, style)
    harness.note("sequences", f"{kind}: {a} and {b}")
    return kind, a, b


MANY = 1000  # paths; pair_align lists all paths, up to millions, after it missed the limit


class TooManyPaths(Exception):
    pass


@contextlib.contextmanager
def stop_after(limit):
    """Let pair_align fail after this number of paths, so that a missed limit is not a hang as well."""
    original, count = getattr(pair_module, "_encode_path", None), itertools.count(1)
    if original is None:  # another version of scikit-bio
        yield
        return

    def encode(*args, **kwargs):
        if next(count) > limit:
            raise TooManyPaths
        return original(*args, **kwargs)

    pair_module._encode_path = encode
    try:
        yield
    finally:
        pair_module._encode_path = original


def pairs(p, gen):
    kind, a, b = draw(p, gen)
    local = harness.setting("mode", p.pick(["global", "global", "local"]), "global") == "local"
    scheme = harness.setting("sub_score", p.pick(SCORES["Protein" if kind == "Protein" else "DNA"][: 4 if kind == "RNA" else 5]), (1.0, -1.0))
    gap = harness.setting("gap_cost", p.pick(GAPS), 2.0)
    free = harness.setting("free_ends", p.pick([True, False, (True, False), (False, True), (False, True, True, False), (True, True, False, True)]), True)
    four = (free,) * 4 if isinstance(free, bool) else (free[0], free[0], free[1], free[1]) if len(free) == 2 else free
    trim = harness.setting("trim_ends", p.bool(), False)
    most = harness.setting("max_paths", p.pick([1, 5, 20]), 1)
    if p.int(0, 7) == 0 and isinstance(scheme, str):  # an ambiguous letter counts as N or X
        i = p.int(0, len(a) - 1)
        a = a[:i] + ("N" if kind == "DNA" else "X") + a[i + 1:]
    if most > 1 and gap in (1.0, (4.0, 0.0), (0.5, 0.5)):  # cheap gaps have so many equally good paths that listing them takes a minute
        gap = 2.5
    harness.feature(local, str(scheme), str(gap), str(free), trim, most)
    kwargs = f"mode={'local' if local else 'global'!r}, sub_score={scheme!r}, gap_cost={gap!r}, free_ends={free!r}"
    harness.code(f"a, b = {kind}({a!r}), {kind}({b!r})", f"result = sa.pair_align(a, b, {kwargs}, trim_ends={trim}, max_paths={most})",
                 "print(result.score, len(result.paths), [path.to_aligned((a, b)) for path in result.paths[:5]])", imports=IMPORTS)
    x, y = TYPES[kind](a), TYPES[kind](b)
    settings = dict(mode="local" if local else "global", sub_score=scheme, gap_cost=gap, free_ends=free)
    try:
        with stop_after(MANY):
            result = sa.pair_align(x, y, **settings, trim_ends=trim, max_paths=most)
    except TooManyPaths:
        harness.check(False, f"pair_align(max_paths={most}) returns more than {MANY} paths", check="pair_align: max_paths", expected=most, got=f"more than {MANY}", why=TOO_MANY)
    table = score_table(a, b, scheme)
    want = best(table, gap, local, four)
    equal(result.score, want, "pair_align does not find the best score", "pair_align: best score", WHY, atol=1e-3)
    if local or free in (True, False):
        equal(biopython(a, b, scheme, gap, local, free), want, "Biopython finds another best score than the reference", "reference equals Biopython", WHY, atol=1e-3)
    equal(sa.pair_align(y, x, **{**settings, "free_ends": (*four[2:], *four[:2])}, max_paths=0).score, want, "pair_align finds another score when the sequences are exchanged", "pair_align: exchanged sequences", WHY, atol=1e-3)
    if local and want == 0:
        exact(result.paths, [], "pair_align returns a path for a local alignment without a score", "pair_align: empty local alignment", WHY)
        return
    harness.check(len(result.paths) <= most, f"pair_align(max_paths={most}) returns {len(result.paths)} paths", check="pair_align: max_paths", expected=most, got=len(result.paths),
                  why=TOO_MANY)
    seen = set()
    for path in result.paths:
        top, bottom = path.to_aligned((x, y))
        (s1, e1), (s2, e2) = path.ranges.tolist()
        exact((top.replace("-", ""), bottom.replace("-", "")), (a[s1:e1], b[s2:e2]), "A path of pair_align does not spell the sequences", "pair_align: path spells the sequences", WHY)
        if not local and not trim:
            exact((s1, e1, s2, e2), (0, len(a), 0, len(b)), "A global alignment does not cover the sequences", "pair_align: global path covers the sequences", WHY)
        if trim and not local:
            gaps = top and [four[0] and top[0] == "-" and s1 == 0, four[1] and top[-1] == "-" and e1 == len(a), four[2] and bottom[0] == "-" and s2 == 0, four[3] and bottom[-1] == "-" and e2 == len(b)]
            harness.check(not any(gaps), "pair_align(trim_ends=True) leaves a free gap at an end", check="pair_align: trim_ends", got=[top, bottom], why=WHY)
        # in a trimmed path, a gap at the end is free only where the sequence ends too
        inner = (False,) * 4 if local else tuple(f and at_end for f, at_end in zip(four, (s1 == 0, e1 == len(a), s2 == 0, e2 == len(b))))
        equal(path_score(top, bottom, scheme, gap, inner), want, "A path of pair_align has another score than reported", "pair_align: score of a path", WHY, atol=1e-3)
        if local or free in (True, False):
            free_end = free if not local else False
            if not trim or local:
                equal(sa.align_score((path, (x, y)), sub_score=scheme, gap_cost=gap, free_ends=free_end), want, "align_score of a path differs from pair_align's score", "align_score of a path", WHY, atol=1e-3)
                equal(sa.align_score([top, bottom], sub_score=scheme, gap_cost=gap, free_ends=free_end), want, "align_score of two gapped texts differs from pair_align's score", "align_score of texts", WHY, atol=1e-3)
                msa = TabularMSA.from_path_seqs(path, (x, y))
                equal(sa.align_score(msa, sub_score=scheme, gap_cost=gap, free_ends=free_end), want, "align_score of a table differs from pair_align's score", "align_score of a TabularMSA", WHY, atol=1e-3)
        seen.add((top, bottom, s1, s2))
    exact(len(seen), len(result.paths), "pair_align returns one path twice", "pair_align: different paths", WHY)


def biopython(a, b, scheme, gap, local, free):
    aligner = PairwiseAligner()
    aligner.mode = "local" if local else "global"
    if isinstance(scheme, tuple):
        aligner.match_score, aligner.mismatch_score = scheme
    else:
        aligner.substitution_matrix = substitution_matrices.load(scheme)
    first, extend = (gap[0] + gap[1], gap[1]) if isinstance(gap, tuple) else (gap, gap)
    aligner.open_gap_score, aligner.extend_gap_score = -first, -extend
    if free and not local:
        aligner.end_gap_score = 0.0
    return aligner.score(a, b)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    pairs(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(1, per=60))
