#!/usr/bin/env python3
"""Fuzz Biomni's ``design_primer`` and ``find_sequence_mutations`` with fuzzed sequences and settings.

``design_primer`` picks the best primer in a window under GC-content and melting-temperature limits;
every limit, the window and the start position are fuzzed. Checks:

1. A returned primer lies inside the template and the search window, has the requested length, and
   its reported GC content and Tm are correct and inside the requested limits.
2. Case does not matter: a lowercase template (as many files and databases store it) gives the same
   primer as the uppercase one.
3. ``find_sequence_mutations`` reports exactly the differing positions, 1-based from ``query_start``.
"""

from biofuzz import harness

with harness.instrumented_imports("biomni"):
    from biomni.tool import molecular_biology as mb

from Bio.SeqUtils import MeltingTemp as mt  # noqa: E402

from _dna import dna  # noqa: E402


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    which = p.pick(["primer", "mutations"])
    if which == "mutations":
        ref = dna(p, 40, lowercase_ok=False)
        qry = "".join(c if p.int(0, 4) else p.pick("ACGT-") for c in ref)
        start = p.pick([1, p.int(1, 1000)])
        harness.code(f"print(find_sequence_mutations({qry!r}, {ref!r}, {start}))",
                     imports=["from biomni.tool.molecular_biology import find_sequence_mutations"])
        got = mb.find_sequence_mutations(qry, ref, start)["mutations"]
        want = [f"{r}{start + i}{q}" for i, (q, r) in enumerate(zip(qry, ref)) if q != r and "-" not in (q, r)]
        if ref and qry:
            harness.check(got == want, "find_sequence_mutations reports the wrong mutations",
                          check="mutations", expected=want, got=got)
        return

    seq = dna(p, 160, lowercase_ok=False).replace("N", "")
    start_pos = p.pick([0, p.int(0, 160)])
    length = p.pick([18, 20, 22, p.int(1, 30)])
    min_gc, max_gc = sorted((p.float(0, 1), p.float(0, 1)))
    min_tm, max_tm = sorted((p.float(0, 100), p.float(0, 100)))
    if p.bool():
        min_gc, max_gc, min_tm, max_tm = 0.4, 0.6, 55.0, 65.0
    window = p.pick([100, p.int(1, 200)])
    kw = dict(start_pos=start_pos, primer_length=length, min_gc=min_gc, max_gc=max_gc,
              min_tm=min_tm, max_tm=max_tm, search_window=window)
    harness.note("template", f"{seq} ({len(seq)} bp)")
    harness.note("settings", kw)
    harness.code(f"seq = {seq!r}",
                 f"print(design_primer(seq, **{kw!r}))",
                 f"print(design_primer(seq.lower(), **{kw!r}))",
                 imports=["from biomni.tool.molecular_biology import design_primer"])

    r = mb.design_primer(seq, **kw)
    if r is not None:
        s, pos = r["sequence"], r["position"]
        harness.check(len(s) == length and seq[pos:pos + length] == s
                      and start_pos <= pos and pos + length <= min(start_pos + window, len(seq)),
                      "design_primer returns a primer outside the template or search window",
                      check="primer location", got=r)
        gc = (s.count("G") + s.count("C")) / length
        tm = mt.Tm_Wallace(s)
        harness.check(abs(r["gc"] - gc) < 1e-9 and abs(r["tm"] - tm) < 1e-9
                      and min_gc <= gc <= max_gc and min_tm <= tm <= max_tm,
                      "design_primer returns a primer that violates the requested GC/Tm limits",
                      check="primer constraints", got=r, expected=kw)
    low = mb.design_primer(seq.lower(), **kw)
    harness.check(
        (low is None) == (r is None) and (r is None or low["sequence"].upper() == r["sequence"]),
        "design_primer gives a different answer for a lowercase sequence: it counts only uppercase G/C, so "
        "lowercase templates get 0% GC and no primer (or a wrong one)",
        check="case-insensitive primer design", expected=r, got=low, priority=harness.MID,
        why="Sequences from GenBank, SnapGene and many tools are lowercase or soft-masked; the tool then "
            "silently reports no suitable primer even though one exists.")


if __name__ == "__main__":
    harness.run(test_one_input)
