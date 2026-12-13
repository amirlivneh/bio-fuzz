#!/usr/bin/env python3
"""Fuzz Biomni's open-reading-frame finder against a brute-force reference.

Each input builds a DNA sequence with start and stop codons and short genes planted in both
orientations, and picks ``min_length``, ``search_reverse`` and ``filter_subsets``. Checks:

1. Every reported ORF is real: it starts with ATG, ends with an in-frame stop, has no internal stop,
   its ``sequence`` is what sits at ``start:end`` (reverse-complemented on the ``-`` strand), its
   ``frame`` matches its position, and its ``aa_sequence`` is its translation.
2. The set of ORFs equals the brute-force set: every ATG paired with the first downstream in-frame
   stop, at least ``min_length`` long.
3. With ``filter_subsets``, only the ORFs the docstring says are filtered ("same end but later start")
   are dropped.
"""

from biofuzz import harness

with harness.instrumented_imports("biomni"):
    from biomni.tool import molecular_biology as mb

from Bio.Seq import Seq  # noqa: E402

from _dna import dna, revcomp  # noqa: E402

STOPS = {"TAA", "TAG", "TGA"}


def reference(seq: str, min_length: int, search_reverse: bool) -> set[tuple]:
    seq = seq.upper()
    out = set()
    strands = [("+", seq)] + ([("-", revcomp(seq))] if search_reverse else [])
    for strand, s in strands:
        n = len(s)
        for i in range(n - 2):
            if s[i:i + 3] != "ATG":
                continue
            for j in range(i, n - 2, 3):
                if s[j:j + 3] in STOPS:
                    if j + 3 - i >= min_length:
                        start, end = (i, j + 3) if strand == "+" else (n - (j + 3), n - i)
                        out.add((strand, start, end))
                    break
    return out


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    seq = dna(p, 150, plant=["ATG", "TAA", "TAG", "TGA", "ATGAAATAA", "ATGATGCCCTGA", "ATGTAG"])
    min_length = p.pick([0, 3, 6, 9, 12, 30, p.int(0, 60)])
    search_reverse = p.bool()
    filter_subsets = p.bool()
    harness.note("sequence", f"{seq} ({len(seq)} bp)")
    harness.note("settings", dict(min_length=min_length, search_reverse=search_reverse, filter_subsets=filter_subsets))
    harness.code(
        f"res = annotate_open_reading_frames({seq!r}, {min_length}, search_reverse={search_reverse}, "
        f"filter_subsets={filter_subsets})",
        "for o in res['orfs']: print(o.strand, o.start, o.end, o.frame, o.sequence)",
        imports=["from biomni.tool.molecular_biology import annotate_open_reading_frames"],
    )

    res = mb.annotate_open_reading_frames(seq, min_length, search_reverse=search_reverse, filter_subsets=filter_subsets)
    up = seq.upper()
    n = len(up)
    got = set()
    for o in res["orfs"]:
        where = up[o.start:o.end] if o.strand == "+" else revcomp(up[o.start:o.end])
        harness.check(
            where == o.sequence,
            "annotate_open_reading_frames reports an ORF whose start/end do not point at its sequence",
            check="ORF coordinates", expected=where, got=f"{o.sequence} at {o.start}:{o.end} ({o.strand})",
            why="Coordinates are how an ORF is located for cloning or annotation; wrong ones send the user to the wrong bases.")
        codons = [o.sequence[k:k + 3] for k in range(0, len(o.sequence), 3)]
        harness.check(
            len(o.sequence) % 3 == 0 and codons[0] == "ATG" and codons[-1] in STOPS
            and not any(c in STOPS for c in codons[1:-1]),
            "annotate_open_reading_frames reports something that is not an open reading frame",
            check="ORF is ATG..stop with no internal stop", got=o.sequence)
        pos = o.start if o.strand == "+" else n - o.end
        harness.check(
            abs(o.frame) == pos % 3 + 1,
            "annotate_open_reading_frames reports the wrong reading frame for an ORF", priority=harness.MID,
            check="frame matches position", expected=(pos % 3 + 1) * (1 if o.strand == "+" else -1), got=o.frame)
        aa = str(Seq(o.sequence).translate(to_stop=True))
        harness.check(o.aa_sequence == aa, "ORF protein sequence is not the translation of the ORF",
                      check="aa_sequence", expected=aa, got=o.aa_sequence)
        got.add((o.strand, o.start, o.end))

    want = reference(seq, min_length, search_reverse)
    if filter_subsets:
        # Documented: drop ORFs with the same end (same stop codon) but a later start.
        keep = set()
        for strand, start, end in want:
            if strand == "+":
                best = min(b for s2, b, e2 in want if s2 == strand and e2 == end)
                if start == best:
                    keep.add((strand, start, end))
            else:
                best = max(e2 for s2, b, e2 in want if s2 == strand and b == start)
                if end == best:
                    keep.add((strand, start, end))
        missing = sorted(keep - got)
        harness.check(
            not missing,
            "filter_subsets=True drops ORFs that the documentation says are kept (ORFs nested in a different "
            "reading frame, not just the same ORF with a later start)",
            check="filter_subsets keeps distinct ORFs", expected=sorted(keep), got=sorted(got), priority=harness.LOW,
            why="The docstring promises only same-stop, later-start duplicates are removed; genes overlapping in "
                "another frame silently disappear from the annotation.")
        harness.check(got <= want, "annotate_open_reading_frames reports ORFs that do not exist",
                      check="ORF set (filtered) within reference", expected=sorted(want), got=sorted(got))
    else:
        harness.check(
            got == want,
            "annotate_open_reading_frames misses or invents ORFs compared with a brute-force scan",
            check="ORF set matches reference", expected=sorted(want), got=sorted(got),
            why="Missing or phantom ORFs change which genes are predicted in a construct or genome fragment.")


if __name__ == "__main__":
    harness.run(test_one_input)
