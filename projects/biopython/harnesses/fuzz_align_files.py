#!/usr/bin/env python3
"""Fuzz every alignment file parser of Biopython with file bytes, starting from its own test files.

Each input is a file and one of the formats ``Bio.Align.parse`` reads (A2M, BED, bigBed, bigMaf,
bigPsl, chain, Clustal, EMBOSS, Exonerate, FASTA, HHR, MAF, Mauve, MSF, NEXUS, PHYLIP, PSL, SAM,
Stockholm, BLAST/FASTA tabular) or one of the older ``Bio.AlignIO`` formats. A damaged file may
be refused; for a file that is accepted:

1. A slice of columns of an alignment equals the same slice of each of its gapped rows.
2. The row lengths, ``shape`` and ``coordinates`` of an alignment agree with each other.
3. An alignment written as Clustal, FASTA, PHYLIP or Stockholm and read back has the same rows.

Counting, substitution matrices, sorting, reverse complement, mapping and writing in every other
format also run on every accepted file, for hangs and crashes of the interpreter.
"""

import io

import filefuzz
from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Align, AlignIO

NEW = sorted(getattr(Align, "formats", ()))  # missing in old versions, which bisecting runs
OLD = sorted(AlignIO._FormatToIterator)
OLD_WRITERS = sorted(AlignIO._FormatToWriter)
FORMATS = [("Align", f) for f in NEW] + [("AlignIO", f) for f in OLD]
ROUND_TRIP = ("clustal", "fasta", "phylip", "stockholm")
WHY = ("Alignment files carry the evidence for variants, homology and trees. Rows that change on the way "
       "through Biopython change every result computed from them.")


def parse(kind, fmt, body, limit=4):
    def run(handle):
        out = []
        for aln in (Align.parse(handle, fmt) if kind == "Align" else AlignIO.parse(handle, fmt)):
            out.append(aln)
            if len(out) >= limit:
                break
        return out
    return filefuzz.open_both(run, body)


def rows(aln):
    return [str(aln[i]) for i in range(len(aln))]


def use_new(aln, opt):
    with harness.rejects() as r:
        n_rows, n_cols = aln.shape
        spans = [abs(int(row[-1]) - int(row[0])) for row in aln.coordinates]
        longest = max((len(s) for s in aln.sequences), default=0)
    if not r.ok or n_rows > 40 or n_cols > 4000 or max(spans, default=0) > 20000 or longest > 100000:
        return  # genome-scale coordinates (PSL, BED, chain): printing the rows would need gigabytes
    bad = [(i, [int(x) for x in row]) for i, row in enumerate(aln.coordinates)
           if min(row) < 0 or max(row) > len(aln.sequences[i]) or any(abs(int(b) - int(a)) > 10**7 for a, b in zip(row, row[1:]))]
    harness.check(not bad, "A file is accepted as an alignment whose coordinates point outside its sequences",
                  check="coordinates inside the sequences", expected=[len(s) for s in aln.sequences], got=bad[:3],
                  why="The coordinates are then read from memory that was never set, and using the alignment can corrupt the "
                      "memory of the Python process.")
    with harness.rejects() as r:
        text = rows(aln)
        letters = not any(isinstance(aln[i], list) for i in range(n_rows))
    if not r.ok or not letters:  # a tabular file without the letters of its sequences gives an empty list per row
        return
    harness.check(len(text) == n_rows and all(len(t) == n_cols for t in text),
                  "An alignment's rows do not have the length its shape reports", check="rows match shape", priority=harness.MID,
                  expected=(n_rows, n_cols), got=[len(t) for t in text], why=WHY)
    if n_cols >= 2 and n_rows >= 1:
        a, b = (opt % n_cols) // 2, n_cols - (opt % n_cols) // 3
        if a < b:
            harness.code(f"part = alignments[0][:, {a}:{b}]")
            with harness.rejects() as r:
                part = rows(aln[:, a:b])
            if r.ok:
                harness.check(part == [t[a:b] for t in text], f"Columns {a}:{b} of an alignment differ from the same slice of its rows",
                              check="column slice equals row slices", expected=[t[a:b] for t in text], got=part, why=WHY)
    out_fmt = NEW[(opt >> 1) % len(NEW)]
    harness.note("then written as", out_fmt)
    with harness.rejects() as w:
        written = aln.format(out_fmt)
    names = [str(getattr(s, "id", "")) for s in aln.sequences]
    named = len(set(names)) == len(names) and all(x.isascii() and x.isalnum() and len(x) <= 10 for x in names)
    if w.ok and named and out_fmt in ROUND_TRIP and all(t.replace("-", "").isalpha() and t.isascii() for t in text) and n_rows >= 2:
        with harness.rejects() as rb:
            back = parse("Align", out_fmt, written.encode("latin-1", "replace") if isinstance(written, str) else written, limit=1)
        if rb.ok and len(back) == 1:
            with harness.rejects() as r2:
                have = rows(back[0])
            if r2.ok:
                harness.check(have == text, f"An alignment changes when written as {out_fmt} and read back",
                              check=f"rows kept when written as {out_fmt}", expected=text, got=have, why=WHY)
    # last, because sort() reorders the rows in place
    for op in (lambda: aln.counts(), lambda: aln.substitutions, lambda: aln.aligned, lambda: aln.indices,
               lambda: aln.inverse_indices, lambda: aln.frequencies, lambda: str(aln), lambda: repr(aln),
               lambda: aln.sort(), lambda: aln.reverse_complement(), lambda: aln.length, lambda: aln[0, :],
               lambda: aln[:, 0], lambda: aln.map(aln) if len(aln) == 2 else None):
        with harness.rejects():
            op()


def use_old(msa, opt):
    if len(msa) > 40 or msa.get_alignment_length() > 4000:
        return
    with harness.rejects():
        n = msa.get_alignment_length()
        msa[:, n // 3: n - n // 3], msa[0], msa[::-1], str(msa), msa.column_annotations
        msa.sort()
        msa.alignment.counts()
    out_fmt = OLD_WRITERS[(opt >> 1) % len(OLD_WRITERS)]
    with harness.rejects():
        msa.format(out_fmt)


def test_one_input(data: bytes) -> None:
    got = filefuzz.split(data, FORMATS)
    if got is None:
        return
    (kind, fmt), opt, body = got
    promise = filefuzz.promises_too_much(fmt, body)
    if not promise and not filefuzz.plausible(fmt, body):
        return
    filefuzz.forget_parser_state()
    harness.feature("format", kind, fmt)
    harness.note("reader", f"Bio.{kind}.parse(..., {fmt!r})")
    harness.note("file", body[:300])
    harness.attach("input.bin", filefuzz.text(body))
    harness.code(f"alignments = list({kind}.parse('input.bin', {fmt!r}))", "print(alignments[0])", imports=["from Bio import Align, AlignIO"])
    if promise:
        filefuzz.read_promise(fmt, body, lambda: sum(len(a) for a in parse(kind, fmt, body)))
        return
    with harness.rejects() as r:
        alignments = parse(kind, fmt, body)
    if not r.ok or not alignments:
        return
    filefuzz.check_rows(fmt, body, sum(len(a) for a in alignments))
    harness.feature("parsed", kind, fmt, min(len(alignments), 3))
    for aln in alignments:
        (use_new if kind == "Align" else use_old)(aln, opt)


def accepts(fmt, body):
    return bool(parse(fmt[0], fmt[1], body, limit=1))


def seeds():
    files = filefuzz.test_files("Align", "Clustalw", "Stockholm", "Phylip", "ExtendedPhylip", "Nexus", "MAF", "Mauve", "msf",
                                "Emboss", "Exonerate", "HHsuite", "Blat", "SamBam", "Fasta", "Blast", "Hmmer", "Quality")
    return filefuzz.seeds(FORMATS, accepts, files, per_format=16)


def tokens():
    return harness.literals(*[f"Bio.Align.{m}" for m in ("a2m", "bed", "chain", "clustal", "emboss", "exonerate", "fasta", "hhr",
                                                          "maf", "mauve", "msf", "nexus", "phylip", "psl", "sam", "stockholm",
                                                          "tabular", "interfaces")], limit=1200)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, tokens=tokens, time_limit=5)
