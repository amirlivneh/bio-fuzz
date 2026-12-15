#!/usr/bin/env python3
"""Fuzz Biopython's older pairwise aligner (``Bio.pairwise2``) against ``PairwiseAligner`` and itself.

Each input is two sequences, global or local mode, match, mismatch, gap-open and gap-extend
scores, and the end-gap setting. Checks:

1. The compiled and the pure-Python implementation report the same best score.
2. The best score equals the score ``Bio.Align.PairwiseAligner`` finds with the same settings.
3. Every alignment returned has the best score, is made of the two input sequences, and its
   score equals the score recomputed from its letters and gaps.
"""

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import warnings

    warnings.filterwarnings("ignore")
    from Bio import pairwise2
    from Bio.Align import PairwiseAligner

WHY = "Alignment scores rank homologs and decide which alignment is reported; two implementations that disagree cannot both be right."


def rescore(a, b, match, mismatch, open_, extend, local, start, end):
    score, gap_a, gap_b = 0.0, False, False
    cols = list(zip(a, b))[start:end] if local else list(zip(a, b))
    for x, y in cols:
        if x == "-":
            score += extend if gap_a else open_
            gap_a, gap_b = True, False
        elif y == "-":
            score += extend if gap_b else open_
            gap_a, gap_b = False, True
        else:
            score += match if x == y else mismatch
            gap_a = gap_b = False
    return score


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    local = harness.setting("mode", p.pick(["global", "local"]), "global") == "local"
    letters = p.pick(["ACGT", "AC", "ACDEFGHIKLMNPQRSTVWY"])
    a = "".join(p.pick(letters) for _ in range(p.int(1, 14)))
    b = "".join(p.pick(letters) for _ in range(p.int(1, 14)))
    match = p.pick([1.0, 2.0, 5.0, 0.5])
    mismatch = p.pick([-1.0, 0.0, -3.0, -0.5])
    open_ = p.pick([-2.0, -1.0, -5.0, -0.5, -10.0])
    extend = min(p.pick([-0.5, -1.0, -0.1, -2.0]), 0.0)
    if extend < open_:
        extend = open_
    func = pairwise2.align.localms if local else pairwise2.align.globalms
    name = "localms" if local else "globalms"
    harness.note("sequences", (a, b))
    harness.note("scores", dict(match=match, mismatch=mismatch, open=open_, extend=extend))
    harness.code(f"alignments = pairwise2.align.{name}({a!r}, {b!r}, {match}, {mismatch}, {open_}, {extend})", "print(alignments[0])",
                 f"print(pairwise2.align.{name}({a!r}, {b!r}, {match}, {mismatch}, {open_}, {extend}, score_only=True, force_generic=True))",
                 imports=["from Bio import pairwise2"])
    fast = func(a, b, match, mismatch, open_, extend, score_only=True)
    slow = func(a, b, match, mismatch, open_, extend, score_only=True, force_generic=True)
    fast = 0.0 if fast == [] else float(fast)
    slow = 0.0 if slow == [] else float(slow)
    harness.check(abs(fast - slow) < 1e-9, f"pairwise2 {name}: the compiled and the pure-Python implementation give different best scores",
                  check=f"C equals Python ({name})", expected=slow, got=fast, why=WHY)
    aligner = PairwiseAligner(mode="local" if local else "global", match_score=match, mismatch_score=mismatch,
                              open_gap_score=open_, extend_gap_score=extend)
    want = float(aligner.score(a, b))
    harness.check(abs(fast - want) < 1e-9, f"pairwise2 {name} and PairwiseAligner find different best scores", check=f"pairwise2 equals PairwiseAligner ({name})",
                  expected=want, got=fast, why=WHY)
    found = func(a, b, match, mismatch, open_, extend, one_alignment_only=p.bool())
    for aln in found[:20]:
        harness.check(abs(aln.score - fast) < 1e-9, f"pairwise2 {name} returns an alignment whose score is not the best score",
                      check="alignments have the best score", expected=fast, got=aln.score, why=WHY)
        harness.check(aln.seqA.replace("-", "") == a and aln.seqB.replace("-", "") == b and len(aln.seqA) == len(aln.seqB),
                      f"pairwise2 {name} returns an alignment that is not made of the input sequences", check="alignment made of the inputs",
                      expected=(a, b), got=(aln.seqA, aln.seqB), why=WHY)
        again = rescore(aln.seqA, aln.seqB, match, mismatch, open_, extend, local, aln.start, aln.end)
        harness.check(abs(again - aln.score) < 1e-9, f"pairwise2 {name} reports a score its own alignment does not have",
                      check="score matches the alignment", expected=again, got=aln.score, why=WHY)
        pairwise2.format_alignment(*aln, full_sequences=p.bool())
    # other entry points, for crashes: identity scoring, dictionaries, callbacks, end gaps
    extra = p.int(0, 5)
    harness.feature("extra", extra, local)
    if extra == 1:
        pairwise2.align.globalxx(a, b, penalize_end_gaps=p.bool(), gap_char="-")
    elif extra == 2:
        pairwise2.align.localxs(a, b, open_, extend)
    elif extra == 3:
        pairwise2.align.globalcc(a, b, lambda x, y: match if x == y else mismatch, lambda i, n: open_ + extend * (n - 1),
                                 lambda i, n: open_ + extend * (n - 1))
    elif extra == 4:
        pairwise2.align.globalmd(a, b, match, mismatch, open_, extend, open_ - 1, extend, penalize_extend_when_opening=p.bool())
    elif extra == 5:
        pairwise2.align.globalds(a, b, {(x, y): (match if x == y else mismatch) for x in letters for y in letters}, open_, extend)


if __name__ == "__main__":
    harness.run(test_one_input)
