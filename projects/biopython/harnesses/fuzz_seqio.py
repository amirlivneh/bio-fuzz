#!/usr/bin/env python3
"""Fuzz Biopython's sequence and alignment file formats with write-then-read round trips.

Each input builds one to four records (ids, descriptions, DNA or protein sequences, per-base
qualities, and for GenBank/EMBL annotated features with strands, joins and fuzzy ends), picks a
format and its settings, and checks:

1. Reading back what ``SeqIO.write`` wrote gives the same records: ids, sequences, qualities,
   features and their locations, for FASTA, tab, FASTQ (Sanger, Illumina, Solexa), QUAL, GenBank,
   EMBL, SeqXML and nib.
2. Writing the records read back gives the identical file (the format is stable).
3. ``SeqIO.convert`` gives the same file as reading and writing; FASTQ variants keep every quality
   score when converted to each other within their ranges.
4. Alignments (Clustal, Stockholm, PHYLIP variants, NEXUS, MAF) keep every row and column.
5. ``SeqIO.index`` and ``SeqIO.to_dict`` find each record under its id with the same content.
"""

import io
import os
import tempfile

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import AlignIO, SeqIO
    from Bio.Align import MultipleSeqAlignment
    from Bio.Seq import Seq
    from Bio.SeqFeature import AfterPosition, BeforePosition, CompoundLocation, ExactPosition, SeqFeature, SimpleLocation
    from Bio.SeqRecord import SeqRecord

SEQ_FORMATS = ["fasta", "fasta-2line", "tab", "fastq", "fastq-illumina", "fastq-solexa", "qual", "genbank", "embl",
               "seqxml", "nib"]
ALN_FORMATS = ["clustal", "stockholm", "phylip", "phylip-relaxed", "phylip-sequential", "nexus", "maf"]
QUAL_RANGE = {"fastq": (0, 93), "fastq-illumina": (0, 62), "fastq-solexa": (-5, 62), "qual": (0, 93)}
INDEXED = ("fasta", "tab", "fastq", "fastq-illumina", "fastq-solexa", "qual", "genbank", "embl")
BINARY = ("nib", "seqxml")
ID_CHARS = "ABCxyz019_"
WORDS = ["kinase", "hypothetical protein", "E. coli K-12", "chr1", "gene 7", "5'UTR", "alpha/beta", "x=1"]
WHY = ("Sequence files are how data moves between tools. A record that changes when written and read "
       "back means a pipeline silently works on different data than it was given.")


def view(rec, fmt):
    out = {"id": rec.id} if fmt == "qual" else {"id": rec.id, "seq": str(rec.seq)}
    if fmt in ("fasta", "fasta-2line"):
        out["description"] = rec.description
    if fmt in QUAL_RANGE:
        key = "solexa_quality" if fmt == "fastq-solexa" else "phred_quality"
        out["quality"] = [round(q) for q in rec.letter_annotations[key]]
    if fmt in ("genbank", "embl"):
        out["features"] = [(f.type, str(f.location), sorted((k, tuple(v)) for k, v in f.qualifiers.items())) for f in rec.features]
        out["topology"] = rec.annotations.get("topology")
        out["molecule_type"] = str(rec.annotations.get("molecule_type")).upper()
    return out


def write(records, fmt):
    if fmt in BINARY:
        handle = io.BytesIO()
        SeqIO.write(records, handle, fmt)
        return handle.getvalue()
    handle = io.StringIO()
    SeqIO.write(records, handle, fmt)
    return handle.getvalue()


def read(text, fmt):
    return list(SeqIO.parse(io.BytesIO(text) if fmt in BINARY else io.StringIO(text), fmt))


def draw_location(p, n):
    def simple():
        a = p.int(0, n - 1)
        b = p.int(a + 1, n)
        start = BeforePosition(a) if p.int(0, 7) == 0 else ExactPosition(a)
        end = AfterPosition(b) if p.int(0, 7) == 0 else ExactPosition(b)
        return a, b, start, end
    strand = p.pick([1, 1, -1])
    if n >= 6 and p.int(0, 3) == 0:
        cut = p.int(2, n - 3)
        a = p.int(0, cut - 2)
        b = p.int(a + 1, cut - 1)
        c = p.int(cut, n - 1)
        d = p.int(c + 1, n)
        parts = [SimpleLocation(a, b, strand), SimpleLocation(c, d, strand)]
        return CompoundLocation(parts[::-1] if strand == -1 else parts)
    _, _, start, end = simple()
    return SimpleLocation(start, end, strand)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    alignment = p.int(0, 3) == 0
    fmt = p.pick(ALN_FORMATS if alignment else SEQ_FORMATS)
    harness.feature("format", fmt)
    protein = p.bool() and fmt not in ("nib",)
    letters = "ACDEFGHIKLMNPQRSTVWY" if protein else p.pick(["ACGT", "ACGT", "ACGTN", "acgt" if fmt == "nib" else "ACGT"])
    if alignment:
        letters += "-"
    count = 1 if fmt == "nib" else p.int(2 if alignment else 1, 4)
    length = p.int(1, 70)
    records, ids = [], set()
    for i in range(count):
        n = length if alignment else p.int(1, 70)
        seq = "".join(p.pick(letters) for _ in range(n))
        if alignment and not seq.strip("-"):
            seq = letters[0] + seq[1:]
        name = "".join(p.pick(ID_CHARS) for _ in range(p.int(1, 9)))
        while name in ids:
            name += str(i)
        ids.add(name)
        desc = p.pick(WORDS) if p.int(0, 2) == 0 else ""
        rec = SeqRecord(Seq(seq), id=name, name=name, description=desc)
        if fmt in QUAL_RANGE:
            lo, hi = QUAL_RANGE[fmt]
            key = "solexa_quality" if fmt == "fastq-solexa" else "phred_quality"
            rec.letter_annotations[key] = [p.pick([lo, hi, p.int(lo, hi)]) for _ in range(n)]
        if fmt in ("genbank", "embl", "seqxml", "nexus"):
            rec.annotations["molecule_type"] = "protein" if protein else "DNA"
        if fmt in ("genbank", "embl"):
            rec.annotations["topology"] = p.pick(["linear", "circular"])
            for _ in range(p.int(0, 3)):
                loc = draw_location(p, n)
                if protein:
                    loc = SimpleLocation(int(loc.start), int(loc.end))
                quals = {}
                if p.bool():
                    quals["gene"] = [p.pick(["abc", "lacZ", "x1"])]
                if p.int(0, 2) == 0:
                    quals["note"] = [p.pick(WORDS)]
                rec.features.append(SeqFeature(loc, type=p.pick(["gene", "CDS", "misc_feature", "exon"]), qualifiers=quals))
        records.append(rec)

    shown = [view(r, fmt) if not alignment else {"id": r.id, "seq": str(r.seq)} for r in records]
    harness.note("format", fmt)
    harness.note("records", shown, limit=3000)

    if alignment:
        msa = MultipleSeqAlignment(records)
        handle = io.StringIO()
        AlignIO.write(msa, handle, fmt)
        text = handle.getvalue()
        harness.attach(f"alignment.{fmt}", text)
        harness.code(f"alignment = AlignIO.read('alignment.{fmt}', {fmt!r})", "for row in alignment:",
                     "    print(row.id, row.seq)", imports=["from Bio import AlignIO"])
        back = AlignIO.read(io.StringIO(text), fmt)
        got = [{"id": r.id, "seq": str(r.seq)} for r in back]
        want = [dict(r) for r in shown]
        if fmt == "maf":  # MAF does not keep a gap-only difference in case; ids and rows must match
            pass
        harness.check(got == want, f"A {fmt} alignment changes when written and read back", check=f"{fmt} alignment round trip",
                      expected=want, got=got, why=WHY)
        handle = io.StringIO()
        AlignIO.write(back, handle, fmt)
        text = handle.getvalue()  # the first write may normalize defaults; from here the file must not change
        handle = io.StringIO()
        AlignIO.write(AlignIO.read(io.StringIO(text), fmt), handle, fmt)
        harness.check(handle.getvalue() == text, f"Writing a {fmt} alignment that was just read gives a different file",
                      check=f"{fmt} alignment stable", expected=text, got=handle.getvalue(), priority=harness.MID, why=WHY)
        return

    text = write(records, fmt)
    if fmt == "seqxml":
        harness.attach("records.seqxml", text.decode())
        harness.code("for rec in SeqIO.parse('records.seqxml', 'seqxml'):", "    print(rec.id, rec.seq)", imports=["from Bio import SeqIO"])
    elif fmt != "nib":
        harness.attach(f"records.{fmt}", text)
        harness.code(f"for rec in SeqIO.parse('records.{fmt}', {fmt!r}):", "    print(rec.id, rec.seq, rec.letter_annotations, rec.features)",
                     imports=["from Bio import SeqIO"])
    back = read(text, fmt)
    got = [view(r, fmt) for r in back]
    want = shown
    if fmt in ("fasta", "fasta-2line"):
        want = [dict(v, description=(v["id"] + " " + v["description"]).strip()) for v in shown]
    if fmt == "nib":
        want = [{"seq": v["seq"]} for v in shown]
        got = [{"seq": v["seq"]} for v in got]
    harness.check(got == want, f"Records change when written as {fmt} and read back", check=f"{fmt} round trip",
                  expected=want, got=got, why=WHY)
    text = write(back, fmt)  # the first write may normalize defaults; from here the file must not change
    again = write(read(text, fmt), fmt)
    harness.check(again == text, f"Writing {fmt} records that were just read gives a different file", check=f"{fmt} stable",
                  expected=text if isinstance(text, str) else repr(text), got=again if isinstance(again, str) else repr(again),
                  priority=harness.MID, why=WHY)

    # tail draws: conversions and indexing
    extra = p.pick(["none", "convert", "index", "dict"])
    harness.feature("extra", extra)
    if extra == "convert" and fmt in ("fastq", "fastq-illumina", "fastq-solexa", "genbank", "embl"):
        target = p.pick(["fasta", "tab"] + ([f for f in ("fastq", "fastq-illumina", "qual", "fastq-solexa") if f != fmt] if fmt.startswith("fastq") else
                                             [f for f in ("genbank", "embl") if f != fmt]))
        harness.note("convert to", target)
        if target in QUAL_RANGE and fmt != "fastq-solexa" and target != "fastq-solexa":
            lo, hi = QUAL_RANGE[target]
            if any(not lo <= q <= hi for v in shown for q in v["quality"]):
                return
        out = io.StringIO()
        first = write(records, fmt)
        SeqIO.convert(io.StringIO(first), fmt, out, target)
        slow = write(read(first, fmt), target)
        fast = out.getvalue()
        if target == "qual":  # the two writers break lines at different places; compare the records
            fast, slow = ([view(r, "qual") for r in read(text, "qual")] for text in (fast, slow))
        harness.check(fast == slow, f"SeqIO.convert from {fmt} to {target} gives a different file from reading "
                      "and writing the records", check="convert equals read and write", expected=slow, got=fast, why=WHY)
        if target in ("fastq", "fastq-illumina") and fmt != "fastq-solexa":
            conv = [view(r, target) for r in read(out.getvalue(), target)]
            want_q = [v["quality"] for v in shown]
            harness.check([v["quality"] for v in conv] == want_q and [v["seq"] for v in conv] == [v["seq"] for v in shown],
                          f"Converting {fmt} to {target} changes quality scores or bases", check="FASTQ conversion keeps qualities",
                          expected=want_q, got=[v["quality"] for v in conv],
                          why="Quality scores decide which bases and reads are trusted in variant calling.")
    elif extra == "dict" and fmt not in BINARY or extra == "index" and fmt in INDEXED:
        if extra == "dict":
            found = SeqIO.to_dict(SeqIO.parse(io.StringIO(text), fmt))
            got = {k: view(v, fmt) for k, v in found.items()}
        else:
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "records." + fmt)
                with open(path, "w") as fh:
                    fh.write(text)
                found = SeqIO.index(path, fmt)
                got = {k: view(found[k], fmt) for k in found}
                found.close()
        want = {r.id: view(r, fmt) for r in back}
        harness.check(got == want, f"SeqIO.{'to_dict' if extra == 'dict' else 'index'} returns different records from SeqIO.parse "
                      f"for the same {fmt} file", check=f"{extra} equals parse", expected=want, got=got, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input)
