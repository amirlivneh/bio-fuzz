#!/usr/bin/env python3
"""Fuzz Biopython's motif file readers (JASPAR, MEME, MAST, TRANSFAC, AlignAce, Cluster Buster,
XMS, PFM variants) and the motif mathematics, with file bytes, starting from its own test files.

A damaged file may be refused; for a motif that is accepted, with counts that are plain numbers:

1. The reverse complement of the reverse complement has the original counts.
2. Every column of the position-weight matrix sums to 1.
3. The consensus sequence gets the highest score the position-specific scoring matrix can give.
4. Every hit returned by ``pssm.search`` scores at least the threshold, and its score equals the
   score ``pssm.calculate`` gives at that position.
5. A motif written as JASPAR or PFM and read back has the same counts.
6. The anticonsensus, the relative entropy of each column, and the mean and standard deviation of
   the scoring matrix equal their formulas; columns cut out of a motif keep their counts; a
   scoring matrix has distance 0 from itself.
"""

import io

import filefuzz
from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import numpy as np

    from Bio import motifs
    from Bio.motifs.jaspar import calculate_pseudocounts
    from Bio.Seq import Seq

FORMATS = ["alignace", "clusterbuster", "jaspar", "mast", "meme", "minimal", "pfm", "pfm-four-columns", "pfm-four-rows",
           "sites", "transfac", "xms"]
# The time for a score distribution grows with the square of the length: half a second for 57 columns. A file with four such
# motifs then reached the time limit, although no call hangs. Motifs of real factors are shorter than this.
LONGEST = 35
WHY = ("Motif matrices decide where transcription-factor binding sites are called. A matrix that changes, or a score that "
       "does not match the matrix, moves those sites.")


def parse(fmt, body, limit=4):
    def run(handle):
        return list(motifs.parse(handle, fmt))[:limit]
    return filefuzz.open_both(run, body)


def table(m):
    return {letter: [float(x) for x in m.counts[letter]] for letter in m.alphabet}


def check_statistics(m, counts, pwm, pssm):
    """Numbers that summarize a motif, against their formulas."""
    length = len(m)
    rarest = [min(counts[b][i] for b in "ACGT") for i in range(length)]
    got = [counts[b][i] for i, b in enumerate(str(m.anticonsensus))]
    harness.check(got == rarest, "The anticonsensus of a motif has a letter that is not the least frequent at its position", check="anticonsensus",
                  expected=rarest, got=(str(m.anticonsensus), got), why=WHY)
    if length >= 3:
        part = table(m[1:-1])
        harness.check(part == {b: row[1:-1] for b, row in counts.items()}, "Columns cut out of a motif have other counts than in the motif", check="motif slice",
                      expected={b: row[1:-1] for b, row in counts.items()}, got=part, why=WHY)
    share = dict(m.background)
    column = np.array([[pwm[b][i] for b in "ACGT"] for i in range(length)])
    base = np.array([share[b] / sum(share.values()) for b in "ACGT"])
    if (base <= 0).any():
        return
    with np.errstate(divide="ignore", invalid="ignore"):
        odds = np.where(column > 0, np.log2(column / base), 0.0)
    entropy = (column * odds).sum(axis=1)
    harness.check(np.allclose(m.relative_entropy, entropy, atol=1e-6), "The relative entropy of a motif differs from the sum of p log2(p / background) in each column",
                  check="relative entropy", expected=entropy.tolist(), got=np.asarray(m.relative_entropy).tolist(), why="Sequence logos are drawn from this value.")
    harness.check(abs(pssm.mean(share) - entropy.sum()) < 1e-6 * length, "The mean score of a scoring matrix differs from its relative entropy", check="pssm mean",
                  expected=float(entropy.sum()), got=pssm.mean(share), why=WHY)
    spread = float(max((column * odds ** 2).sum(axis=1).sum() - (entropy ** 2).sum(), 0.0)) ** 0.5
    harness.check(abs(pssm.std(share) - spread) < 1e-4 * length, "The standard deviation of the scores of a scoring matrix differs from its formula", check="pssm std",
                  expected=spread, got=pssm.std(share), why=WHY)
    if (column > 0).all() and np.ptp(odds, axis=1).max() > 0.1:
        with harness.rejects() as r:
            far, _ = pssm.dist_pearson(pssm)
        harness.check(not r.ok or abs(far) < 1e-6, "A scoring matrix does not have distance 0 from itself", check="pearson distance to itself", expected=0.0, got=far if r.ok else None,
                      why="Motifs from different sources are matched by this distance.")


def use(m, fmt, opt, body):
    with harness.rejects() as r:
        counts = table(m)
        length = len(m)
    if not r.ok or not length or length > 60 or sorted(m.alphabet) != list("ACGT"):
        for op in (lambda: str(m), lambda: m.consensus, lambda: m.degenerate_consensus, lambda: m.format("transfac")):
            with harness.rejects():
                op()
        return
    flat = [x for row in counts.values() for x in row]
    sane = all(np.isfinite(x) and 0 <= x < 1e9 for x in flat) and all(sum(counts[b][i] for b in "ACGT") > 0 for i in range(length))
    harness.feature("motif", fmt, sane, min(length, 12) // 4)
    for op in (lambda: str(m), lambda: m.degenerate_consensus, lambda: m.format("transfac"),
               lambda: m.format("clusterbuster"), lambda: m.mask, lambda: m.background,
               lambda: motifs.write([m], "transfac"), lambda: m.pseudocounts, lambda: m.num_occurrences if hasattr(m, "num_occurrences") else None,
               lambda: m.alignment, lambda: m.counts.calculate_consensus(identity=0.7), lambda: m.pssm.gc_content):
        with harness.rejects():
            op()
    if length <= LONGEST:
        with harness.rejects() as r:
            scores = m.pssm.distribution(precision=100)
        for op in (lambda: scores.threshold_fpr(0.05), lambda: scores.threshold_balanced(10)) if r.ok else ():
            with harness.rejects():
                op()
    if not sane:
        return
    even = len({round(sum(counts[b][i] for b in "ACGT"), 6) for i in range(length)}) == 1  # every site has a letter in every column
    rc = m.reverse_complement().reverse_complement()
    harness.check(not even or table(rc) == counts, "The reverse complement of the reverse complement of a motif has different counts",
                  check="reverse complement twice", expected=counts, got=table(rc), why=WHY)
    with harness.rejects() as r:
        pseudo = calculate_pseudocounts(m)
    if r.ok:
        share = dict(m.background) if m.background else dict.fromkeys("ACGT", 1.0)
        root = (sum(flat) / length) ** 0.5
        want = {b: root * share[b] / sum(share.values()) for b in "ACGT"}
        harness.check(set(pseudo) == set(want) and all(abs(pseudo[b] - want[b]) <= 1e-9 * max(1.0, want[b]) for b in want),
                      "The JASPAR pseudocounts differ from the square root of the mean number of sites times the background share of each letter",
                      check="jaspar pseudocounts formula", expected=want, got=dict(pseudo), why=WHY)
    m.pseudocounts = [0.0, 0.5, 1.0][opt % 3]
    harness.note("pseudocounts", m.pseudocounts)
    pwm = m.pwm
    sums = [sum(pwm[b][i] for b in "ACGT") for i in range(length)]
    harness.check(all(abs(s - 1.0) < 1e-9 for s in sums), "A column of the position-weight matrix does not sum to 1",
                  check="pwm columns sum to 1", expected=1.0, got=sums, why=WHY)
    pssm = m.pssm
    check_statistics(m, counts, pwm, pssm)
    best = pssm.max
    uniform = len({round(float(v), 9) for v in (m.background or {"A": 0.25}).values()}) == 1
    if np.isfinite(best) and uniform:
        got = float(pssm.calculate(m.consensus))
        harness.check(abs(got - best) <= 1e-4 * max(1.0, abs(best)), "The consensus sequence of a motif does not get the highest "
                      "possible score", check="consensus has the maximum score", expected=best, got=got, why=WHY)
        seq = Seq("".join("ACGT"[b % 4] for b in body[-80:]) + str(m.consensus) + "ACGT")
        threshold = best - [0.0, 1.0, 3.0][(opt >> 2) % 3] - 1e-3
        scores = np.atleast_1d(pssm.calculate(seq))
        for pos, score in list(pssm.search(seq, threshold=threshold, both=False))[:50]:
            harness.check(score >= threshold - 1e-4 and abs(float(scores[pos]) - score) <= 1e-3 * max(1.0, abs(score)),
                          "pssm.search returns a hit whose score is below the threshold or differs from pssm.calculate",
                          check="search agrees with calculate", expected=float(scores[pos]), got=float(score), why=WHY)
        found = {pos for pos, _ in pssm.search(seq, threshold=threshold, both=False)}
        want = {i for i, s in enumerate(scores) if np.isfinite(s) and s >= threshold + 1e-3}
        harness.check(want <= found, "pssm.search misses a position whose score is above the threshold",
                      check="search finds every hit", expected=sorted(want), got=sorted(found), why=WHY)
        with harness.rejects():
            list(pssm.search(seq, threshold=threshold, both=True))
    integral = all(x == int(x) for x in flat)
    for out_fmt in ("jaspar", "pfm"):
        with harness.rejects() as w:
            written = m.format(out_fmt)
        if w.ok and integral:
            with harness.rejects() as rb:
                back = motifs.read(io.StringIO(written), out_fmt)
            if rb.ok:
                harness.check(table(back) == counts, f"The counts of a motif change when it is written as {out_fmt} and read back",
                              check=f"{out_fmt} keeps counts", expected=counts, got=table(back), why=WHY)


def test_one_input(data: bytes) -> None:
    got = filefuzz.split(data, FORMATS)
    if got is None:
        return
    fmt, opt, body = got
    if not filefuzz.plausible(fmt, body):
        return
    harness.feature("format", fmt)
    harness.note("format", fmt)
    harness.note("file", body[:400])
    harness.attach("input.txt", filefuzz.text(body))
    harness.code(f"found = motifs.parse(open('input.txt'), {fmt!r})", "m = found[0]", "print(m.counts)", imports=["from Bio import motifs"])
    with harness.rejects() as r:
        found = parse(fmt, body)
    if not r.ok or not found:
        return
    with harness.rejects():
        str(found), found.format("transfac") if hasattr(found, "format") else None
    for m in found:
        use(m, fmt, opt, body)


def accepts(fmt, body):
    return bool(parse(fmt, body, limit=1))


def seeds():
    return filefuzz.seeds(FORMATS, accepts, filefuzz.test_files("motifs"), per_format=20)


def tokens():
    return harness.literals(*[f"Bio.motifs.{m}" for m in ("alignace", "clusterbuster", "jaspar", "mast", "meme", "minimal", "pfm",
                                                           "transfac", "xms", "matrix", "thresholds")], limit=800)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, tokens=tokens, time_limit=5)
