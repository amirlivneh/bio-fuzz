#!/usr/bin/env python3
"""Fuzz sequence-file code of Biopython that the round-trip target does not reach.

The harness builds the data, so the expected result follows from the data. Modes:

1. ``sff``: 454 flowgram files. Records written with ``SffWriter`` (with and without the index
   block and the XML manifest) read back with the same bases, qualities, flow values and clip
   points; the trimmed reader returns the part between the clip points; ``SeqIO.index`` finds
   every read through the index block.
2. ``maf``: ``MafIndex``, the SQLite index of a MAF genome alignment. ``search`` returns exactly
   the blocks that overlap the asked ranges, and ``get_spliced`` returns the reference bases of
   the ranges, on both strands.
3. ``qual``: FASTA with a separate QUAL file, ``SeqIO.convert`` between the FASTQ variants and to
   QUAL, FASTA and tab, against reading and writing record by record.
4. ``raw``: ``SeqIO.index(...).get_raw(id)`` returns the bytes of exactly one record, for
   IntelliGenetics, FASTQ, tab, GenBank, EMBL and FASTA files.
5. ``annot``: GenBank and EMBL records with references, comments, structured comments, dates and
   database links are written and read back with the same annotations.
6. ``text``: ``Seq`` methods that mirror ``str`` (``strip``, ``removeprefix``, ``split``, ...)
   give what ``str`` gives; the RNA complement functions agree with a lookup table; a location
   printed as text is parsed back to an equal location.
7. ``firstline``: the first line of a GenBank or EMBL record in each layout that the readers know
   (old and new GenBank columns, lines split by spaces, short lines, the EMBL, patent and IMGT
   lines). The name, sequence, topology, molecule, division and date come from the line.
"""

import io
import os
import shutil
import tempfile
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import Bio
    from Bio import AlignIO, SeqIO
    from Bio.AlignIO.MafIO import MafIndex
    from Bio.Seq import MutableSeq, Seq, complement, complement_rna, reverse_complement, reverse_complement_rna, back_transcribe, transcribe
    from Bio.SeqFeature import (AfterPosition, BeforePosition, BetweenPosition, CompoundLocation, ExactPosition, Location, OneOfPosition, Reference, SeqFeature, SimpleLocation,
                                UnknownPosition, WithinPosition)
    from Bio.SeqIO.InsdcIO import _insdc_location_string
    from Bio.SeqIO.QualityIO import FastqGeneralIterator, PairedFastaQualIterator
    from Bio.SeqIO.SffIO import ReadRocheXmlManifest, SffIterator, SffWriter
    from Bio.SeqRecord import SeqRecord

warnings.filterwarnings("ignore")

HIGH, MID, LOW = harness.HIGH, harness.MID, harness.LOW
WHY = "The harness built the data, so the expected value follows from the data alone."
WORK = tempfile.mkdtemp(prefix="fuzz_seq_tools_")
DNA = "ACGT"


def check(cond, summary, name, expected=None, got=None, priority=HIGH, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, priority=priority, why=why)


def fresh():
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    return WORK


def dna(p, lo, hi, alphabet=DNA):
    return "".join(p.pick(alphabet) for _ in range(p.int(lo, hi)))


# --- sff --------------------------------------------------------------------------------------------------------------


def mode_sff(p):
    flows = 4 * p.int(1, 6)
    flow_chars = ("TACG" * 6)[:flows]
    key = p.pick(["TCAG", "TCAG", "GACT", "T"])
    count = p.int(1, 5)
    records, plain = [], []
    for i in range(count):
        seq = dna(p, 1, 20, "ACGTN")
        n = len(seq)
        quals = [p.pick([0, 2, 20, 37, 40, 93]) for _ in range(n)]
        left, right = p.int(0, n), p.int(0, n)
        a_left, a_right = (p.int(0, n), p.int(0, n)) if p.int(0, 3) == 3 else (0, 0)
        rec = SeqRecord(Seq(seq), id=p.pick(["read", "F3ABCD", "r"]) + str(i) * p.pick([1, 1, 3]), description="")
        rec.letter_annotations["phred_quality"] = quals
        values = [p.pick([0, 100, 101, 250, 9999, 65535]) for _ in range(flows)]
        index = [p.pick([0, 1, 1, 2, 4]) for _ in range(n)]
        rec.annotations.update(flow_values=tuple(values), flow_index=tuple(index), flow_chars=flow_chars, flow_key=key, clip_qual_left=left, clip_qual_right=right,
                               clip_adapter_left=a_left, clip_adapter_right=a_right)
        records.append(rec)
        plain.append((rec.id, seq, quals, values, index, left, right, a_left, a_right))
    use_index = harness.setting("index", p.pick([True, True, False]), True)
    xml = harness.setting("xml", p.pick([None, None, "<!-- manifest -->", "<xml>" + "x" * p.int(0, 40) + "</xml>"]), None)
    as_iterator = p.int(0, 3) == 3
    harness.note("reads (id, bases, qualities, flow values, flow index, clip_qual_left, clip_qual_right, clip_adapter_left, clip_adapter_right)", plain)
    harness.code(f"reads = {plain!r}", f"flow_chars, key = {flow_chars!r}, {key!r}", "records = []", "for name, seq, quals, values, index, ql, qr, al, ar in reads:",
                 "    rec = SeqRecord(Seq(seq), id=name, description='')", "    rec.letter_annotations['phred_quality'] = quals",
                 "    rec.annotations.update(flow_values=tuple(values), flow_index=tuple(index), flow_chars=flow_chars, flow_key=key, clip_qual_left=ql, clip_qual_right=qr, clip_adapter_left=al, clip_adapter_right=ar)",
                 "    records.append(rec)", f"with open('fuzz.sff', 'wb') as handle:", f"    SffWriter(handle, index={use_index}, xml={xml!r}).write_file({'iter(records)' if as_iterator else 'records'})",
                 "for rec in SeqIO.parse('fuzz.sff', 'sff'):", "    print(rec.id, rec.seq, rec.annotations)",
                 imports=["from Bio import SeqIO", "from Bio.Seq import Seq", "from Bio.SeqRecord import SeqRecord", "from Bio.SeqIO.SffIO import SffWriter"])
    fresh()
    path = os.path.join(WORK, "fuzz.sff")
    with open(path, "wb") as handle:
        with harness.rejects(strict=True) as r:
            written = SffWriter(handle, index=use_index, xml=xml).write_file(iter(records) if as_iterator else records)
    if not r.ok:
        return
    check(written == count, "SffWriter.write_file returns another number than the records it was given", "sff: count", count, written, MID)
    back = list(SeqIO.parse(path, "sff"))
    check([b.id for b in back] == [x[0] for x in plain], "An SFF file reads back with other read names than were written", "sff: names", [x[0] for x in plain], [b.id for b in back])
    for b, (name, seq, quals, values, index, left, right, a_left, a_right) in zip(back, plain):
        check(str(b.seq).upper() == seq and b.letter_annotations["phred_quality"] == quals, "An SFF read comes back with other bases or qualities", "sff: bases and qualities",
              (seq, quals), (str(b.seq), b.letter_annotations["phred_quality"]))
        ann = b.annotations
        got = (list(ann["flow_values"]), list(ann["flow_index"]), ann["flow_chars"], ann["flow_key"])
        check(got == (values, index, flow_chars, key), "An SFF read comes back with other flow data", "sff: flow data", (values, index, flow_chars, key), got)
        clips = (ann["clip_qual_left"], ann["clip_qual_right"], ann["clip_adapter_left"], ann["clip_adapter_right"])
        check(clips == (left, right, a_left, a_right), "An SFF read comes back with other clip points than were written", "sff: clip points", (left, right, a_left, a_right), clips,
              why="The clip points say which bases are real sequence; shifted clip points keep adapter bases or drop good ones.")
        # Bases outside the clip points are lower case, the rest upper case.
        start = max(left, a_left)
        end = min(x for x in (right or len(seq), a_right or len(seq)))
        want_case = seq[:start].lower() + seq[start:end].upper() + seq[max(start, end):].lower() if end > start else seq.lower()
        check(str(b.seq) == want_case, "The case of an SFF read does not mark the bases outside its clip points", "sff: case marks the clips", want_case, str(b.seq), MID)
    trimmed = list(SeqIO.parse(path, "sff-trim"))
    for t, b in zip(trimmed, back):
        inner = "".join(c for c in str(b.seq) if c.isupper())
        check(str(t.seq) == inner and len(t.letter_annotations["phred_quality"]) == len(inner) and t.id == b.id, "The trimmed SFF reader does not return the bases between the clip points",
              "sff: trimmed read", inner, str(t.seq))
    with open(path, "rb") as handle:
        manifest = ReadRocheXmlManifest(handle) if use_index and xml else None
    if use_index and xml:
        check(manifest == xml, "ReadRocheXmlManifest returns another manifest than was written", "sff: manifest", xml, manifest)
    elif not use_index:
        with open(path, "rb") as handle, harness.rejects(ValueError) as r:
            ReadRocheXmlManifest(handle)
        check(not r.ok, "ReadRocheXmlManifest returns a manifest from a file that has no index block", "sff: no manifest", "ValueError", "a manifest", LOW)
    names = [x[0] for x in plain]
    if len(set(names)) == len(names):
        for fmt in ("sff", "sff-trim"):
            indexed = SeqIO.index(path, fmt)
            check(sorted(indexed) == sorted(names), "SeqIO.index of an SFF file has other keys than the read names", "sff: index keys", sorted(names), sorted(indexed))
            pick = names[p.int(0, count - 1)]
            source = {b.id: b for b in (back if fmt == "sff" else trimmed)}[pick]
            got = indexed[pick]
            check(str(got.seq) == str(source.seq) and got.letter_annotations == source.letter_annotations, "SeqIO.index of an SFF file returns another read than the file holds under that name",
                  "sff: indexed read", str(source.seq), str(got.seq))
            raw = indexed.get_raw(pick)
            check(pick.encode() in raw and len(raw) % 8 == 0, "get_raw of an SFF index does not return one whole read", "sff: raw read", priority=MID)
            indexed.close()
    else:
        with harness.rejects(ValueError) as r:
            SeqIO.index(path, "sff")
        check(not r.ok, "SeqIO.index accepts an SFF file with two reads of the same name", "sff: duplicate names", "ValueError", "an index", MID)
    # The same file through an open handle that the reader must not close.
    with open(path, "rb") as handle:
        again = [str(rec.seq) for rec in SffIterator(handle)]
    check(again == [str(b.seq) for b in back], "SffIterator on an open handle gives other reads than SeqIO.parse on the path", "sff: handle and path", priority=MID)
    out = io.BytesIO()
    SeqIO.write(back, out, "sff")
    with open(path, "rb") as handle:
        original = handle.read()
    if use_index and not xml:
        check(out.getvalue() == original, "Reads read from an SFF file are written as another file", "sff: stable file", len(original) - len(Bio.__version__),
              len(out.getvalue()) - len(Bio.__version__), MID)  # the file holds the version of Biopython that wrote it


# --- maf --------------------------------------------------------------------------------------------------------------

SPECIES = ["mm9.chr10", "hg19.chr7", "rn4.chr1"]


def mode_maf(p):
    target = "ref.chr1"
    reference = dna(p, 20, 80)
    size = len(reference) + p.pick([0, 0, 1000])
    blocks, pos, lines = [], p.int(0, 6), ["##maf version=1 scoring=fuzz\n", "\n"]
    while pos < len(reference) and len(blocks) < 6:
        length = p.int(1, min(15, len(reference) - pos))
        bases = reference[pos: pos + length]
        gapped = ""
        for c in bases:
            gapped += c + ("-" * p.pick([1, 2]) if p.int(0, 7) == 7 else "")
        rows = [(target, pos, length, "+", size, gapped)]
        for name in SPECIES[: p.int(0, 2)]:
            other = "".join(p.pick("ACGT-") if c != "-" else p.pick("ACGT") for c in gapped)
            if set(other) == {"-"}:
                other = "A" + other[1:]
            rows.append((name, p.pick([0, 17, 3000]), len(other.replace("-", "")), p.pick(["+", "-"]), 100000, other))
        if p.int(0, 5) == 5:
            rows.reverse()  # the target is not always the first row
        lines.append(f"a score={p.pick([0, 10, 2500])}.000000\n")
        lines += [f"s {n:<12} {s:>6} {ln:>3} {strand} {sz:>7} {text}\n" for n, s, ln, strand, sz, text in rows]
        lines.append("\n")
        blocks.append((pos, pos + length, gapped))
        pos += length + p.pick([0, 0, 1, 5])
    if not blocks:
        return
    text = "".join(lines)
    fresh()
    maf, db = os.path.join(WORK, "fuzz.maf"), os.path.join(WORK, "fuzz.mafindex")
    with open(maf, "w") as fh:
        fh.write(text)
    harness.attach("fuzz.maf", text)
    harness.note("reference", reference)
    harness.note("blocks (start, end)", [(s, e) for s, e, _ in blocks])
    index = MafIndex(db, maf, target)
    check(len(index) == len(blocks), "MafIndex counts another number of blocks than the file has for the target sequence", "maf: block count", len(blocks), len(index))
    if p.bool():  # open the saved index again
        index.close()
        index = MafIndex(db, maf, target)
        check(len(index) == len(blocks), "A MafIndex loaded from its file counts another number of blocks", "maf: reloaded count", len(blocks), len(index))
    ranges = []
    for _ in range(p.int(1, 3)):
        s = p.int(0, len(reference) - 1)
        ranges.append((s, min(len(reference), s + p.int(1, 20))))
    ranges.sort()
    starts, ends = [s for s, _ in ranges], [e for _, e in ranges]
    harness.code(f"index = MafIndex('fuzz.mafindex', 'fuzz.maf', {target!r})", f"print([str(b[0].seq) for b in index.search({starts!r}, {ends!r})])",
                 f"print(index.get_spliced({starts!r}, {ends!r}))", imports=["from Bio.AlignIO.MafIO import MafIndex"])
    found = list(index.search(starts, ends))
    got = sorted({next(rec.annotations["start"] for rec in block if rec.id == target) for block in found})
    want = sorted({s for s, e, _ in blocks if any(s < qe and qs < e for qs, qe in ranges)})
    check(got == want and len(found) == len(want), "MafIndex.search does not return exactly the blocks that overlap the asked ranges", "maf: search", want, got,
          why="A missed block silently drops part of a genome alignment from every later analysis.")
    for block in found:
        row = next(rec for rec in block if rec.id == target)
        s = row.annotations["start"]
        check(str(row.seq).replace("-", "") == reference[s: s + row.annotations["size"]], "A block returned by MafIndex.search holds other target bases than the file", "maf: block content",
              reference[s: s + row.annotations["size"]], str(row.seq))
    overlap = any(a[1] > b[0] for a, b in zip(ranges, ranges[1:]))
    if not overlap:
        strand = harness.setting("strand", p.pick([1, 1, -1]), 1)
        with harness.rejects(strict=True) as r:
            spliced = index.get_spliced(starts, ends, strand=strand)
        if r.ok:
            row = next(rec for rec in spliced if rec.id == target)
            covered = "".join(reference[i] if any(s <= i < e for s, e, _ in blocks) else "N" for qs, qe in ranges for i in range(qs, qe))
            want_row = covered if strand == 1 else reverse_complement(covered)
            got_row = str(row.seq).replace("-", "")
            if want:
                check(got_row.upper() == want_row.upper(), "MafIndex.get_spliced does not return the reference bases of the asked ranges", "maf: spliced target", want_row, got_row,
                      why="get_spliced is used to cut the alignment of a gene's exons out of a genome alignment; wrong bases give a wrong gene alignment.")
            else:
                check(got_row == "N" * len(covered), "MafIndex.get_spliced does not return N for ranges that no block covers", "maf: spliced without blocks", "N" * len(covered), got_row, MID)
            lengths = {len(rec.seq) for rec in spliced}
            check(len(lengths) == 1, "The rows of the alignment from MafIndex.get_spliced have different lengths", "maf: spliced rows", 1, sorted(lengths))
    with harness.rejects(ValueError) as r:
        list(index.search([5], [5]))
    check(not r.ok, "MafIndex.search accepts a range of length zero", "maf: empty range", "ValueError", "a result", LOW)
    with harness.rejects(ValueError) as r:
        list(index.search([1, 2], [3]))
    check(not r.ok, "MafIndex.search accepts more starts than ends", "maf: unequal lists", "ValueError", "a result", LOW)
    index.close()
    with harness.rejects(ValueError) as r:
        MafIndex(db, maf, "other.chr1").close()
    check(not r.ok, "MafIndex loads an index that was built for another target sequence", "maf: wrong target", "ValueError", "an index", MID)
    back = list(AlignIO.parse(maf, "maf"))
    out = io.StringIO()
    AlignIO.write(back, out, "maf")
    again = list(AlignIO.parse(io.StringIO(out.getvalue()), "maf"))
    check([[str(r.seq) for r in b] for b in again] == [[str(r.seq) for r in b] for b in back] and [[r.annotations.get("start") for r in b] for b in again] == [[r.annotations.get("start") for r in b] for b in back],
          "A MAF file written by AlignIO reads back with other rows or start positions", "maf: write and read", priority=MID)


# --- qual -------------------------------------------------------------------------------------------------------------

FASTQ = ["fastq-sanger", "fastq-solexa", "fastq-illumina"]


def mode_qual(p):
    count = p.int(1, 4)
    names = [f"read{i}" for i in range(count)]
    seqs = [dna(p, 0 if p.int(0, 9) == 9 else 1, 70, "ACGTN") for _ in range(count)]
    quals = [[p.pick([0, 1, 9, 10, 20, 40, 41, 62, 93]) for _ in s] for s in seqs]
    fresh()
    fasta, qual = os.path.join(WORK, "fuzz.fasta"), os.path.join(WORK, "fuzz.qual")
    records = []
    for n, s, q in zip(names, seqs, quals):
        rec = SeqRecord(Seq(s), id=n, description=p.pick(["", "", "first read", n]))
        rec.letter_annotations["phred_quality"] = q
        records.append(rec)
    harness.note("reads", list(zip(names, seqs, quals)))
    harness.code(f"reads = {list(zip(names, seqs, quals))!r}", "records = []", "for name, seq, quals in reads:", "    rec = SeqRecord(Seq(seq), id=name, description='')",
                 "    rec.letter_annotations['phred_quality'] = quals", "    records.append(rec)", imports=["from Bio import SeqIO", "from Bio.Seq import Seq", "from Bio.SeqRecord import SeqRecord"])
    SeqIO.write(records, fasta, p.pick(["fasta", "fasta-2line"]))
    SeqIO.write(records, qual, "qual")
    with open(qual) as fh:
        qual_text = fh.read()
    for line in qual_text.splitlines():
        check(len(line) <= 60 or line.startswith(">"), "A line of a QUAL file is longer than 60 characters", "qual: line width", "<= 60", len(line), LOW)
    paired = list(PairedFastaQualIterator(fasta, qual))
    got = [(r.id, str(r.seq), r.letter_annotations["phred_quality"]) for r in paired]
    check(got == list(zip(names, seqs, quals)), "FASTA and QUAL files read together give other reads than were written", "qual: paired files", list(zip(names, seqs, quals)), got)
    # A QUAL file that does not match its FASTA file must be refused.
    if count >= 2:
        broken = os.path.join(WORK, "broken.qual")
        SeqIO.write(records[:-1] if p.bool() else list(reversed(records)), broken, "qual")
        with harness.rejects(ValueError) as r:
            list(PairedFastaQualIterator(fasta, broken))
        check(not r.ok, "FASTA and QUAL files with different reads are accepted as a pair", "qual: unmatched pair", "ValueError", "reads", MID)
    src, dst = p.pick(FASTQ), p.pick(FASTQ + ["qual", "fasta", "tab", "fastq", "phd", "fasta-2line"])
    harness.note("conversion", (src, dst))
    low, high = {"fastq-sanger": (0, 93), "fastq-solexa": (0, 62), "fastq-illumina": (0, 62)}[src]
    usable = [r for r in records if all(low <= q <= high for q in r.letter_annotations["phred_quality"]) and (len(r.seq) or dst != "phd")]
    if not usable:
        return
    source = io.StringIO()
    SeqIO.write(usable, source, src)
    text = source.getvalue()
    harness.attach("fuzz.fastq", text)
    harness.code(f"print(SeqIO.convert('fuzz.fastq', {src!r}, 'out.txt', {dst!r}))", "print(open('out.txt').read())")
    triples = list(FastqGeneralIterator(io.StringIO(text)))
    check([(t, s) for t, s, _ in triples] == [(r.description if r.description and r.description != r.id else r.id, str(r.seq)) for r in usable] or [s for _, s, _ in triples] == [str(r.seq) for r in usable],
          "FastqGeneralIterator returns other sequences than the file holds", "qual: general iterator", [str(r.seq) for r in usable], [s for _, s, _ in triples])
    check(all(len(s) == len(q) for _, s, q in triples), "FastqGeneralIterator returns a quality string of another length than its sequence", "qual: quality length")
    converted, direct = io.StringIO(), io.StringIO()
    with harness.rejects(strict=True) as r1:
        n1 = SeqIO.convert(io.StringIO(text), src, converted, dst)
    with harness.rejects(strict=True) as r2:
        n2 = SeqIO.write(list(SeqIO.parse(io.StringIO(text), src)), direct, dst)
    check(r1.ok == r2.ok, "SeqIO.convert accepts a FASTQ file that reading and writing refuses, or the reverse", "qual: convert accepted", r2.ok, r1.ok, MID)
    if r1.ok and r2.ok:
        check(n1 == n2 == len(usable), "SeqIO.convert reports another number of records than the file holds", "qual: convert count", len(usable), (n1, n2))
        if dst == "qual":  # the two ways wrap the lines of a QUAL file at different widths; the values must still agree
            same = [line.split() if not line.startswith(">") else [line] for line in converted.getvalue().replace("\n", " \n").split(">")] == \
                   [line.split() if not line.startswith(">") else [line] for line in direct.getvalue().replace("\n", " \n").split(">")]
            check(same, "SeqIO.convert to QUAL writes other quality values than reading the records and writing them", "qual: convert values", direct.getvalue()[:300], converted.getvalue()[:300],
                  why="convert takes a shortcut that works on the text of the file; it must not change any base or quality.")
            check(converted.getvalue() == direct.getvalue(), "SeqIO.convert to QUAL wraps the lines at another width than SeqIO.write", "qual: convert line width", direct.getvalue()[:300],
                  converted.getvalue()[:300], LOW, "Two files that should be identical differ, which breaks comparisons by checksum.")
        else:
            check(converted.getvalue() == direct.getvalue(), "SeqIO.convert writes another file than reading the records and writing them", "qual: convert equals read and write",
                  direct.getvalue()[:300], converted.getvalue()[:300], why="convert takes a shortcut that works on the text of the file; it must not change any base or quality.")


def letters(record):
    """The sequence of a record as text; a QUAL file has lengths only."""
    try:
        return str(record.seq)
    except Exception:  # noqa: BLE001 - UndefinedSequenceError, which older versions do not have
        return f"{len(record.seq)} letters, {record.letter_annotations.get('phred_quality')}"


# --- raw --------------------------------------------------------------------------------------------------------------

RAW_FORMATS = ["ig", "fastq", "tab", "genbank", "embl", "fasta", "qual", "imgt", "phd"]


def mode_raw(p):
    fmt = p.pick(RAW_FORMATS)
    count = p.int(1, 5)
    records = []
    for i in range(count):
        seq = dna(p, 1, 80)
        rec = SeqRecord(Seq(seq), id=f"seq{i}{p.pick(['', 'x', '.1'])}", name=f"seq{i}", description=p.pick(["", "one two", "x"]))
        rec.annotations["molecule_type"] = "DNA"
        rec.letter_annotations["phred_quality"] = [p.pick([0, 10, 30, 40]) for _ in seq]
        records.append(rec)
    out = io.StringIO()
    if fmt == "ig":
        for rec in records:
            out.write("".join(f";{c}\n" for c in ["comment", "more"][: p.int(0, 2)]) + (";\n" if p.int(0, 5) == 5 else ""))
            out.write(f"{rec.id}\n" + "".join(str(rec.seq)[i: i + 30] + "\n" for i in range(0, len(rec.seq), 30))[:-1] + p.pick(["1", "2", ""]) + "\n")
        text = out.getvalue()
        if not text.startswith(";"):
            text = ";first comment\n" + text
    else:
        with harness.rejects(strict=True) as r:
            SeqIO.write(records, out, "embl" if fmt == "imgt" else fmt)
        if not r.ok:
            return
        text = out.getvalue()
    newline = p.pick(["\n", "\n", "\r\n"])
    data = text.replace("\n", newline).encode()
    fresh()
    path = os.path.join(WORK, "fuzz." + fmt)
    with open(path, "wb") as fh:
        fh.write(data)
    harness.attach("fuzz." + fmt, text)
    harness.note("format", fmt)
    harness.note("line ends", repr(newline))
    harness.code(f"index = SeqIO.index('fuzz.{fmt}', {fmt!r})", "for key in index:", "    print(key, index.get_raw(key))", imports=["from Bio import SeqIO"])
    with harness.rejects(strict=True) as r:
        parsed = list(SeqIO.parse(path, fmt))
    if not r.ok:
        return
    with harness.rejects(strict=True) as r:
        index = SeqIO.index(path, fmt)
    if not r.ok:
        check(len({rec.id for rec in parsed}) < len(parsed), "SeqIO.index refuses a file that SeqIO.parse reads, with a different id for every record", "raw: index accepted",
              "an index", f"refused: {r.error}", MID)
        return
    check(sorted(index) == sorted(rec.id for rec in parsed) and len(index) == len(parsed), "SeqIO.index has other keys than the ids that SeqIO.parse returns", "raw: keys",
          sorted(rec.id for rec in parsed), sorted(index))
    pieces = []
    for rec in parsed:
        got = index[rec.id]
        check(letters(got) == letters(rec) and got.id == rec.id and got.description == rec.description, "SeqIO.index returns another record under an id than SeqIO.parse", "raw: record",
              (rec.id, letters(rec)), (got.id, letters(got)))
        raw = index.get_raw(rec.id)
        pieces.append(raw)
        with harness.rejects(strict=True) as r:
            alone = list(SeqIO.parse(io.StringIO(raw.decode()), fmt))
        check(r.ok and len(alone) == 1 and letters(alone[0]) == letters(rec) and alone[0].id == rec.id, "get_raw does not return the bytes of exactly one record", "raw: one record",
              (rec.id, letters(rec)), [(a.id, letters(a)) for a in alone] if r.ok else f"refused: {r.error}",
              why="get_raw is used to copy selected records to a new file; a cut record corrupts that file.")
    if [rec.id for rec in parsed] == sorted(rec.id for rec in parsed) or True:
        joined = b"".join(pieces)
        check(joined == data or data.endswith(joined) or joined in data, "The raw records of an indexed file, joined in file order, are not the file", "raw: joined records", len(data), len(joined), MID)
    index.close()


# --- annot ------------------------------------------------------------------------------------------------------------

WORDS = ["Homo", "sapiens", "kinase", "gene", "partial", "cds", "complete", "genome", "strain", "K-12", "protein", "putative"]


def phrase(p, lo, hi):
    return " ".join(p.pick(WORDS) for _ in range(p.int(lo, hi)))


def mode_annot(p):
    fmt = p.pick(["genbank", "embl", "genbank", "imgt"])
    seq = dna(p, 1, 150)
    rec = SeqRecord(Seq(seq), id=p.pick(["AB000001.1", "X12345.2", "NC_000913.3"]), name=p.pick(["AB000001", "X12345", "NC_000913"]), description=phrase(p, 1, 12))
    ann = rec.annotations
    ann["molecule_type"] = harness.setting("molecule_type", p.pick(["DNA", "DNA", "mRNA", "genomic DNA", "RNA", "ss-DNA", "protein"]), "DNA")
    if ann["molecule_type"] == "protein":
        rec.seq = Seq("".join(p.pick("ACDEFGHIKLMNPQRSTVWY") for _ in seq))
    if p.bool():
        ann["topology"] = p.pick(["linear", "circular"])
    if p.bool():
        ann["data_file_division"] = p.pick(["BCT", "PRI", "PLN", "UNC", "HUM", "XXX"])
    if p.bool():
        ann["date"] = p.pick(["01-JAN-2000", "31-DEC-1999", "15-MAY-2024", "1-JAN-2000", "bad date", ["02-FEB-2002"]])
    if p.bool():
        ann["organism"] = phrase(p, 1, 3)
        ann["source"] = ann["organism"] + p.pick(["", " (human)"])
        ann["taxonomy"] = [p.pick(["Eukaryota", "Bacteria", "Metazoa", "Chordata"]) for _ in range(p.int(0, 12))]
    if p.bool():
        ann["keywords"] = [phrase(p, 1, 2) for _ in range(p.int(0, 8))]
    if p.bool():
        ann["accessions"] = [rec.id.split(".")[0]] + [f"Z{k:05d}" for k in range(p.int(0, 12))]
    comment_kind = p.pick(["none", "text", "lines", "list", "structured", "both"])
    if comment_kind in ("text", "both"):
        ann["comment"] = phrase(p, 1, 30)
    elif comment_kind == "lines":
        ann["comment"] = phrase(p, 1, 8) + "\n" + phrase(p, 1, 8)
    elif comment_kind == "list":
        ann["comment"] = [phrase(p, 1, 8) for _ in range(p.int(1, 3))]
    if comment_kind in ("structured", "both"):
        ann["structured_comment"] = {"Assembly-Data": {"Assembly Method": phrase(p, 1, 3), "Coverage": "30x"}, **({"Genome-Annotation-Data": {"Genes": "12"}} if p.bool() else {})}
    references = []
    for k in range(p.int(0, 3)):
        ref = Reference()
        ref.authors = p.pick(["", "Smith,J. and Jones,K.", "Smith,J., Jones,K., Brown,L., Miller,M., Davis,D., Wilson,W., Moore,M., Taylor,T. and Anderson,A."])
        ref.consrtm = p.pick(["", "", "The Genome Consortium"])
        ref.title = phrase(p, 0, 14)
        ref.journal = p.pick(["", "Nature 123 (4), 56-78 (2001)", "Unpublished", "Submitted (01-JAN-2000) " + phrase(p, 3, 10)])
        ref.pubmed_id = p.pick(["", "12345678"])
        ref.medline_id = p.pick(["", "", "98765432"])
        ref.comment = p.pick(["", "", phrase(p, 1, 6)])
        if p.bool():
            a = p.int(0, len(seq) - 1)
            ref.location = [SimpleLocation(a, p.int(a + 1, len(seq)))]
        references.append(ref)
    if references or p.bool():
        ann["references"] = references
    if p.bool():
        rec.dbxrefs = [p.pick(["BioProject:PRJNA57779", "BioSample:SAMN02604091", "Project:100", "Assembly:GCF_000005845.2", "GenomeProject:28911"]) for _ in range(p.int(1, 3))]
    if p.int(0, 5) == 5:
        ann["contig"] = f"join({rec.name}.1:1..{len(seq)})"
    if p.bool():
        a = p.int(0, len(seq) - 1)
        b = p.int(a + 1, len(seq))
        qualifiers = {"note": [phrase(p, 1, 20)], "db_xref": ["GeneID:1", "taxon:9606"][: p.int(1, 2)], "codon_start": [1], "pseudo": [""], "number": [p.pick([1, "2", 3.5])],
                      "translation": ["M" * p.int(1, 90)]}
        keep = {k: v for k, v in qualifiers.items() if p.bool()}
        rec.features.append(SeqFeature(SimpleLocation(a, b, strand=p.pick([1, -1, None, 0])), type=p.pick(["CDS", "gene", "misc_feature", "a_very_long_feature_key"]), qualifiers=keep))
    described = {k: (v if k != "references" else [(r.authors, r.title, r.journal, r.pubmed_id) for r in v]) for k, v in ann.items()}
    harness.note("format", fmt)
    harness.note("annotations", described)
    harness.code(f"rec = SeqRecord(Seq({str(rec.seq)!r}), id={rec.id!r}, name={rec.name!r}, description={rec.description!r})",
                 f"rec.annotations.update({ {k: v for k, v in ann.items() if k != 'references'}!r})",
                 *[line for r in references for line in ("ref = Reference()", f"ref.authors, ref.consrtm, ref.title, ref.journal, ref.pubmed_id, ref.medline_id, ref.comment = "
                                                         f"{(r.authors, r.consrtm, r.title, r.journal, r.pubmed_id, r.medline_id, r.comment)!r}",
                                                         "rec.annotations.setdefault('references', []).append(ref)")],
                 f"rec.dbxrefs = {rec.dbxrefs!r}", f"text = rec.format({fmt!r})", "print(text)", f"print(SeqIO.read(io.StringIO(text), {fmt!r}).annotations)",
                 imports=["import io", "from Bio import SeqIO", "from Bio.Seq import Seq", "from Bio.SeqRecord import SeqRecord", "from Bio.SeqFeature import Reference"])
    with harness.rejects(strict=True) as r:
        text = rec.format(fmt)
    if not r.ok:
        return
    for line in text.splitlines():
        check(len(line) <= 80 or " " not in line.strip()[40:] or fmt != "genbank", "A line of a GenBank file is longer than 80 characters although it could be wrapped", "annot: line width", "<= 80", line, LOW)
    with harness.rejects(strict=True) as r:
        back = SeqIO.read(io.StringIO(text), fmt)
    check(r.ok, f"A record written by Biopython in {fmt} format cannot be read by Biopython", "annot: readable", "a record", f"refused: {r.error}" if not r.ok else "", MID,
          "A file that Biopython wrote must be readable by Biopython.")
    if "contig" not in ann:  # a record with a CONTIG line is written without its sequence
        check(str(back.seq).upper() == str(rec.seq).upper(), "An annotated record reads back with another sequence", "annot: sequence", str(rec.seq), str(back.seq))
    got = back.annotations
    if fmt == "genbank":
        def squash(x):
            return " ".join(str(x).split())

        if "organism" in ann:
            check(got.get("organism") == ann["organism"] and got.get("taxonomy") == ann["taxonomy"], "A GenBank record reads back with another organism or taxonomy", "annot: organism",
                  (ann["organism"], ann["taxonomy"]), (got.get("organism"), got.get("taxonomy")))
        if ann.get("keywords"):
            check(got.get("keywords") == ann["keywords"], "A GenBank record reads back with other keywords", "annot: keywords", ann["keywords"], got.get("keywords"))
        if "comment" in ann and comment_kind != "both":
            want = ann["comment"] if isinstance(ann["comment"], str) else "\n".join(ann["comment"])
            check(squash(got.get("comment", "")) == squash(want), "A GenBank record reads back with another comment", "annot: comment", want, got.get("comment"))
        if "structured_comment" in ann:
            check(got.get("structured_comment") == ann["structured_comment"], "A GenBank record reads back with another structured comment", "annot: structured comment",
                  ann["structured_comment"], got.get("structured_comment"))
        if references:
            back_refs = got.get("references", [])
            check(len(back_refs) == len(references), "A GenBank record reads back with another number of references", "annot: reference count", len(references), len(back_refs))
            for a, b in zip(references, back_refs):
                check(squash(b.authors) == squash(a.authors) and squash(b.title) == squash(a.title) and squash(b.journal) == squash(a.journal) and b.pubmed_id == a.pubmed_id
                      and squash(b.consrtm) == squash(a.consrtm), "A reference of a GenBank record reads back with other authors, title, journal or PubMed id", "annot: reference",
                      (a.authors, a.consrtm, a.title, a.journal, a.pubmed_id), (b.authors, b.consrtm, b.title, b.journal, b.pubmed_id))
        if ann.get("date") in ("01-JAN-2000", "31-DEC-1999", "15-MAY-2024"):
            check(got.get("date") == ann["date"], "A GenBank record reads back with another date", "annot: date", ann["date"], got.get("date"))
        if "topology" in ann:
            check(got.get("topology") == ann["topology"], "A GenBank record reads back with another topology", "annot: topology", ann["topology"], got.get("topology"))
        if rec.dbxrefs:
            check(sorted(set(back.dbxrefs)) == sorted(set(rec.dbxrefs)), "A GenBank record reads back with other database links", "annot: database links", rec.dbxrefs, back.dbxrefs, MID)
    if rec.features:
        check(len(back.features) == 1 and back.features[0].location.start == rec.features[0].location.start and back.features[0].location.end == rec.features[0].location.end,
              "The feature of an annotated record reads back at another position", "annot: feature", str(rec.features[0].location), [str(f.location) for f in back.features])
        for key in ("note", "db_xref", "translation"):
            if key in rec.features[0].qualifiers and back.features:
                check([" ".join(v.split()) for v in back.features[0].qualifiers.get(key, [])] == [" ".join(str(v).split()) for v in rec.features[0].qualifiers[key]],
                      "A qualifier of a feature reads back with another value", "annot: qualifier", rec.features[0].qualifiers[key], back.features[0].qualifiers.get(key))
    again = back.format(fmt)
    third = SeqIO.read(io.StringIO(again), fmt).format(fmt)
    check(again == third, f"A record read and written twice gives a different file the second time", "annot: stable file", again[:400], third[:400], MID)


# --- text -------------------------------------------------------------------------------------------------------------

RNA_PAIRS = dict(zip("ACGUacguNnRYryKMkmBVbvDHdhSWsw", "UGCAugcaNnYRyrMKmkVBvbHDhdSWsw"))
DNA_PAIRS = dict(zip("ACGTacgtNnRYryKMkmBVbvDHdhSWsw", "TGCAtgcaNnYRyrMKmkVBvbHDhdSWsw"))


def mode_text(p):
    kind = p.pick(["str methods", "rna", "location"])
    harness.feature("text", kind)
    if kind == "str methods":
        text = dna(p, 0, 24, "ACGT-N acgt")
        arg = p.pick([None, "A", "AC", "-", " ", "ACGT", "N-", "a"])
        make = p.pick([Seq, MutableSeq])
        wrap = p.pick([str, Seq, MutableSeq, str])
        s = make(text)
        harness.note("sequence", text)
        harness.note("argument", arg)
        harness.code(f"s = {make.__name__}({text!r})", f"arg = {arg!r}", "print(repr(s.strip(arg)), repr(s.removeprefix(arg or 'A')), s.split(arg), s.rsplit(arg, 1))", imports=["from Bio.Seq import Seq, MutableSeq"])
        a = None if arg is None else wrap(arg)
        for name in ("strip", "lstrip", "rstrip"):
            got = getattr(s, name)(a) if a is not None else getattr(s, name)()
            check(str(got) == getattr(text, name)(arg), f"Seq.{name} gives another result than str.{name}", f"text: {name}", getattr(text, name)(arg), str(got))
        fixed = arg or "A"
        f = wrap(fixed)
        for name in ("removeprefix", "removesuffix"):
            got = getattr(s, name)(f)
            check(str(got) == getattr(text, name)(fixed), f"Seq.{name} gives another result than str.{name}", f"text: {name}", getattr(text, name)(fixed), str(got))
        for name in ("startswith", "endswith", "count", "find", "rfind", "index", "rindex"):
            try:
                want = getattr(text, name)(fixed)
            except ValueError:
                want = "ValueError"
            try:
                got = getattr(s, name)(f)
            except ValueError:
                got = "ValueError"
            check(got == want, f"Seq.{name} gives another result than str.{name}", f"text: {name}", want, got)
        limit = p.pick([-1, 0, 1, 2])
        for name in ("split", "rsplit"):
            got = [str(x) for x in (getattr(s, name)(a, limit) if a is not None else getattr(s, name)(maxsplit=limit))]
            check(got == getattr(text, name)(arg, limit), f"Seq.{name} gives other pieces than str.{name}", f"text: {name}", getattr(text, name)(arg, limit), got)
        check(str(s.upper()) == text.upper() and str(s.lower()) == text.lower() and s.isupper() == text.isupper() and s.islower() == text.islower(),
              "upper(), lower(), isupper() or islower() of a Seq differ from str", "text: case", priority=MID)
        k = p.pick([0, 1, 2, 3])
        check(str(s * k) == text * k and str(k * s) == text * k and str(s + f) == text + fixed and str(f + s) == fixed + text, "Repeating or joining a Seq differs from str", "text: repeat and join")
        joined = Seq(fixed).join([s, Seq(text[:3]), text[:2]])
        check(str(joined) == fixed.join([text, text[:3], text[:2]]), "Seq.join gives another result than str.join", "text: join", fixed.join([text, text[:3], text[:2]]), str(joined))
        check((f in s) == (fixed in text) and (s == text) and (s != text + "A") and (hash(Seq(text)) == hash(text)) and (s < text + "A") == (text < text + "A"),
              "Membership, equality, order or hash of a Seq differ from str", "text: comparisons", priority=MID)
        return
    if kind == "rna":
        text = dna(p, 0, 30, "ACGUacguNRYKMBVDHSW")
        as_dna = text.replace("U", "T").replace("u", "t")
        wrap = p.pick([str, Seq, MutableSeq])
        harness.note("sequence", text)
        harness.code(f"s = {wrap.__name__}({text!r})", "print(complement_rna(s), reverse_complement_rna(s), back_transcribe(s))",
                     imports=["from Bio.Seq import Seq, MutableSeq, complement_rna, reverse_complement_rna, back_transcribe, transcribe"])
        want = "".join(RNA_PAIRS[c] for c in text)
        got = complement_rna(wrap(text))
        check(str(got) == want and type(got) is type(wrap(text)), "complement_rna does not pair every letter with its RNA complement, or changes the type", "text: complement_rna", want, str(got))
        got = reverse_complement_rna(wrap(text))
        check(str(got) == want[::-1], "reverse_complement_rna is not the reversed RNA complement", "text: reverse_complement_rna", want[::-1], str(got))
        want_dna = "".join(DNA_PAIRS[c] for c in as_dna)
        check(str(complement(wrap(as_dna))) == want_dna and str(reverse_complement(wrap(as_dna))) == want_dna[::-1], "complement or reverse_complement of DNA differs from the lookup table",
              "text: complement", want_dna, str(complement(wrap(as_dna))))
        check(str(back_transcribe(wrap(text))) == as_dna and str(transcribe(wrap(as_dna))) == text, "transcribe and back_transcribe do not swap T and U only", "text: transcribe", (as_dna, text),
              (str(back_transcribe(wrap(text))), str(transcribe(wrap(as_dna)))))
        s = Seq(text)
        check(str(s.complement_rna()) == want and str(s.reverse_complement_rna()) == want[::-1] and str(s.back_transcribe()) == as_dna, "The Seq methods disagree with the functions of the same name",
              "text: methods", priority=MID)
        m = MutableSeq(text)
        with harness.rejects(strict=True) as r:
            m.reverse_complement_rna(inplace=True)
        if r.ok:
            check(str(m) == want[::-1], "MutableSeq.reverse_complement_rna(inplace=True) leaves another sequence", "text: in place", want[::-1], str(m))
        return
    length = p.int(5, 60)

    def position(lo, hi):
        v = p.int(lo, hi)
        style = p.pick(["exact", "exact", "before", "after", "within", "between", "oneof", "unknown"])
        if style == "before":
            return BeforePosition(v)
        if style == "after":
            return AfterPosition(v)
        if style == "within" and v + 2 <= hi:
            return WithinPosition(v, left=v, right=v + 2)
        if style == "between" and v + 2 <= hi:
            return BetweenPosition(v, left=v, right=v + 2)
        if style == "oneof" and v + 3 <= hi:
            return OneOfPosition(v, [ExactPosition(v), ExactPosition(v + 3)])
        if style == "unknown":
            return UnknownPosition()
        return ExactPosition(v)

    def simple(allow_fuzzy=True):
        a = p.int(0, length - 2)
        b = p.int(a + 1, length)
        strand = p.pick([1, -1, None])
        if allow_fuzzy and p.bool():
            return SimpleLocation(position(a, a), position(b, b), strand=strand, ref=p.pick([None, None, "AB000001.1"]))
        return SimpleLocation(a, b, strand=strand)

    parts = [simple() for _ in range(p.int(1, 3))]
    loc = parts[0] if len(parts) == 1 else CompoundLocation(parts, operator=p.pick(["join", "join", "order"]))
    with harness.rejects(ValueError) as r:
        text = _insdc_location_string(loc, length)
    if not r.ok:  # a location with an unknown end has no text form
        return
    harness.note("location", text)
    harness.code(f"loc = Location.fromstring({text!r}, {length})", "print(repr(loc))", imports=["from Bio.SeqFeature import Location"])
    unknown = "?" in text or "UnknownPosition" in repr(loc)
    with harness.rejects(strict=True) as r:
        back = Location.fromstring(text, length)
    if r.ok and not unknown:
        check(_insdc_location_string(back, length) == text, "A location printed as text and parsed back prints differently", "text: location text", text, _insdc_location_string(back, length),
              why="Feature locations are stored as text in GenBank and GFF files; a location that changes on the way moves the feature.")
        if len(parts) == 1 and loc.strand is not None:  # the text form has no way to say "no strand"
            check(back == loc, "A location printed as text and parsed back is not equal to the original", "text: location equal", repr(loc), repr(back))
    elif not unknown:
        check(False, "Location.fromstring refuses the text that str(location) gives", "text: location readable", text, f"refused: {r.error}", MID)
    exact = [SimpleLocation(p.int(0, 10), p.int(11, 20), strand=1) for _ in range(p.int(2, 3))]
    compound = CompoundLocation(exact)
    total = exact[0] + exact[1]
    check(total == CompoundLocation(exact[:2]) and (compound == CompoundLocation(list(exact))) and compound != CompoundLocation(exact[::-1] if exact[::-1] != exact else exact[:1] + exact),
          "Adding two locations, or comparing compound locations, gives a wrong result", "text: compound equality", priority=MID)
    shift = p.int(-5, 30)
    with harness.rejects(strict=True) as r:
        moved = compound + shift
    if r.ok:
        check([int(x.start) for x in moved.parts] == [int(x.start) + shift for x in exact], "Adding an integer to a compound location does not shift every part", "text: shift",
              [int(x.start) + shift for x in exact], [int(x.start) for x in moved.parts], MID)
    probe = p.int(0, 25)
    check((probe in compound) == any(int(x.start) <= probe < int(x.end) for x in exact), "'in' of a compound location disagrees with its parts", "text: contains",
          any(int(x.start) <= probe < int(x.end) for x in exact), probe in compound, MID)
    extra = exact[0] + compound
    check(len(extra.parts) == len(exact) + 1 and len(compound + exact[0]) == len(compound) + len(exact[0]), "Joining a location and a compound location loses a part", "text: join locations", priority=MID)
    parent = Seq(dna(p, 25, 40))
    want = "".join(str(parent[int(x.start): int(x.end)]) for x in exact)
    check(str(compound.extract(parent)) == want, "extract() of a compound location is not its parts in order", "text: extract", want, str(compound.extract(parent)))


def put(line, start, text):
    line = line.ljust(start + len(text))
    return line[:start] + text + line[start + len(text):]


def mode_firstline(p):
    """Write the first line of a GenBank or EMBL record in each layout that the readers know."""
    from Bio import BiopythonParserWarning

    protein = p.bool()
    seq = dna(p, 4, 40, "ACDEFGHIKLMNPQRSTVWY" if protein else DNA)
    name = "".join(p.pick("ABCXYZ0123456789_") for _ in range(p.int(2, 9)))
    unit = "aa" if protein else "bp"
    topology = p.pick(["linear", "circular", ""])
    strand = "   " if protein else p.pick(["   ", "ss-", "ds-", "ms-"])
    molecule = "" if protein else p.pick(["DNA", "RNA", "mRNA", "tRNA", "cRNA"])
    division = p.pick(["BCT", "PLN", "VRL", "SYN", "UNK"])
    date = f"{p.int(1, 28):02d}-{p.pick(['JAN', 'FEB', 'JUN', 'OCT', 'DEC'])}-{p.int(1990, 2025)}"
    layout = p.pick(["genbank old", "genbank new", "genbank spaces", "genbank no topology", "genbank short", "genbank name only", "genbank bad",
                     "embl new", "embl old", "embl patent", "embl kipo", "embl bad", "imgt"])
    harness.feature("first line", layout)
    want = dict(name=name, topology=topology or None, division=division, date=date, molecule=(strand.strip() + molecule) or None)
    if layout.startswith("genbank"):
        fmt = "genbank"
        if layout == "genbank old":
            line = "LOCUS       " + name
            line = put(line, 29 - len(str(len(seq))), str(len(seq)))
            line = put(line, 29, f" {unit} ")
            line = put(line, 33, (strand.strip() + molecule)[:8])
            line = put(line, 42, topology)
            line = put(line, 52, division)
            line = put(line, 62, date)
        elif layout == "genbank new":
            line = "LOCUS       " + name
            line = put(line, 40 - len(str(len(seq))), str(len(seq)))
            line = put(line, 40, f" {unit} ")
            line = put(line, 44, strand)
            line = put(line, 47, molecule)
            line = put(line, 55, topology)
            line = put(line, 64, division)
            if p.bool():
                line = put(line, 68, date)
            else:
                want["date"] = None
                if p.int(0, 3):
                    line = line.ljust(79)
        elif layout == "genbank spaces":
            topology = topology or "linear"
            want.update(topology=topology, molecule=None)
            line = f"LOCUS       {name}   {len(seq)} {unit}  {molecule or 'PRT'}   {topology} {division} {date}"
        elif layout == "genbank no topology":
            want.update(topology=None, molecule=None)
            line = f"LOCUS       {name} {len(seq)} {unit} {molecule or 'PRT'} {division} {date}"
        elif layout == "genbank short":
            want.update(topology=None, molecule=None, division=None, date=None)
            line = p.pick([f"LOCUS       {name} {len(seq)} {unit}", f"LOCUS       {name} extra {len(seq)} {unit}"])
            if "extra" in line:
                want["name"] = None
        elif layout == "genbank name only":
            want.update(topology=None, molecule=None, division=None, date=None)
            line = "LOCUS       " + name
        else:
            line = p.pick(["LOCUS  " + name, f"LOCUS       {name} {len(seq)} bases long", put(put("LOCUS       " + name + "123456789012345678", 29, " bp "), 55, "       "),
                           put(put(put("LOCUS       " + name, 36, "77"), 40, " bp "), 44, "zz-DNA")])
        body = "ORIGIN\n" if not p.bool() else "DEFINITION  made up.\nACCESSION   " + name + "\nORIGIN\n"
        for start in range(0, len(seq), 60):
            chunk = seq[start:start + 60].lower()
            body += f"{start + 1:>9} " + " ".join(chunk[i:i + 10] for i in range(0, len(chunk), 10)) + "\n"
        text = line + "\n" + body + "//\n"
    else:
        fmt = "imgt" if layout == "imgt" else "embl"
        embl_unit = "AA" if protein else "BP"
        kind = molecule or "PROTEIN"
        if layout == "embl new":
            line = f"ID   {name}; SV {p.int(1, 9)}; {topology or 'linear'}; {kind}; STD; {division}; {len(seq)} {embl_unit}."
            want.update(topology=topology or "linear", molecule=kind, date=None)
        elif layout == "embl old":
            line = f"ID   {name}  standard; {(topology + ' ' + kind).strip()}; {division}; {len(seq)} {embl_unit}."
            want.update(molecule=kind, date=None)
        elif layout == "embl patent":
            line = f"ID   {name}; {kind}; {division}; {len(seq)} SQ"
            want.update(topology=None, molecule=None, date=None)
        elif layout == "embl kipo":
            line = f"ID   {name}       STANDARD;      {kind};   {len(seq)} {embl_unit}."
            want.update(topology=None, molecule=None, division=None, date=None)
        elif layout == "imgt":
            line = f"ID   {name}; SV {p.int(1, 9)}; standard; {(topology + ' ' + kind).strip()}; {division}; {len(seq)} {embl_unit}."
            want.update(molecule=kind, date=None)
        else:
            line = p.pick([f"ID   {name} {len(seq)} BP.", f"ID   {name}; a; b; c; d; e; f; g; {len(seq)} BP.", f"ID   {name}; SV 1; linear; DNA; STD; PLN; {len(seq)} bases."])
        body = "XX\nSQ   Sequence " + str(len(seq)) + f" {embl_unit};\n"
        for start in range(0, len(seq), 60):
            chunk = seq[start:start + 60].lower()
            body += "     " + " ".join(chunk[i:i + 10] for i in range(0, len(chunk), 10)) + f"   {min(start + 60, len(seq))}\n"
        text = line + "\n" + body + "//\n"
    harness.attach("record.txt", text)
    harness.note("first line", dict(layout=layout, line=line))
    bad = layout in ("genbank bad", "embl bad")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BiopythonParserWarning)
        with harness.rejects(ValueError, AssertionError) as r:
            record = SeqIO.read(io.StringIO(text), fmt)
    if bad:
        return
    why = "The first line carries the name, the topology and the kind of molecule. A reader that takes them from the wrong columns stores wrong facts for every later step."
    check(r.ok, "A reader refuses a first line in a layout that it documents", f"first line: {layout} is read", "a record", repr(r.error)[:200], MID, why)
    if not r.ok:
        return
    check(str(record.seq).upper() == seq, "The sequence of a record changes with the layout of its first line", "first line: sequence", seq, str(record.seq), HIGH, why)
    if want["name"] is not None:
        check(record.name == want["name"], "The reader takes the record name from the wrong part of the first line", f"first line: name ({layout})", want["name"], record.name, HIGH, why)
    ann = record.annotations
    if layout in ("genbank old", "genbank new", "genbank spaces", "embl new", "embl old", "imgt"):
        check(ann.get("topology") == want["topology"], "The reader stores another topology than the first line gives", f"first line: topology ({layout})", want["topology"], ann.get("topology"), HIGH, why)
        check(ann.get("data_file_division") == want["division"], "The reader stores another division than the first line gives", f"first line: division ({layout})", want["division"],
              ann.get("data_file_division"), MID, why)
    if layout in ("genbank old", "genbank new", "embl new", "embl old", "imgt") and want["molecule"]:
        check(ann.get("molecule_type") == want["molecule"], "The reader stores another kind of molecule than the first line gives", f"first line: molecule ({layout})", want["molecule"],
              ann.get("molecule_type"), HIGH, why)
    if want["date"] and layout in ("genbank old", "genbank new", "genbank spaces", "genbank no topology"):
        check(ann.get("date") == want["date"], "The reader stores another date than the first line gives", f"first line: date ({layout})", want["date"], ann.get("date"), MID, why)
    if fmt == "genbank" and ann.get("molecule_type"):
        with harness.rejects(strict=True) as w:
            out = io.StringIO()
            SeqIO.write(record, out, "genbank")
        if w.ok:
            back = SeqIO.read(io.StringIO(out.getvalue()), "genbank")
            same = (back.name, str(back.seq), back.annotations.get("topology"), back.annotations.get("molecule_type")) == (record.name, str(record.seq), ann.get("topology"), ann.get("molecule_type"))
            check(same, "A GenBank record changes its name, sequence, topology or molecule when it is written and read again", "first line: write and read again",
                  (record.name, ann.get("topology"), ann.get("molecule_type")), (back.name, back.annotations.get("topology"), back.annotations.get("molecule_type")), HIGH, why)


def mode_direct(p):
    """``record.format(fmt)`` builds the text without a file; it must be the text that ``SeqIO.write`` puts into a file."""
    fmt = p.pick(["fasta", "fasta-2line", "tab", "qual", "fastq", "fastq-solexa", "fastq-illumina"])
    harness.feature("direct", fmt)
    records = []
    lines = []
    for i in range(p.int(1, 3)):
        length = p.pick([0, 1, 5, 19, 20, 21, 59, 60, 61, 75, 130]) if p.bool() else p.int(1, 40)
        seq = dna(p, length, length) if length else ""
        rid = p.pick([f"r{i}", f"read_{i}/1", "id with space", "", f"r{i}"])
        description = p.pick(["", f"{rid} second word", "a description", f"{rid}", "two\nlines", "tab\there", f"{rid}x not the id"])
        rec = SeqRecord(Seq(seq), id=rid, name="name", description=description)
        key = "solexa_quality" if fmt == "fastq-solexa" and p.bool() else "phred_quality"
        top = 62 if fmt == "fastq-illumina" else 93
        how = p.pick(["int", "int", "float", "large"])
        if how == "int":
            values = [p.int(0, top) for _ in range(length)]
        elif how == "float":
            values = [p.int(0, top * 10) / 10 for _ in range(length)]
        else:
            values = [p.pick([0, 9, 10, 99, 100, 1000]) for _ in range(length)]
        if fmt not in ("fasta", "fasta-2line", "tab") or p.bool():
            rec.letter_annotations[key] = values
        records.append(rec)
        lines.append(f"rec{i} = SeqRecord(Seq({seq!r}), id={rid!r}, description={description!r}); rec{i}.letter_annotations = {dict(rec.letter_annotations)!r}")
    harness.note("format", fmt)
    harness.code(*lines, f"records = [{', '.join(f'rec{i}' for i in range(len(records)))}]", "out = io.StringIO()", f"SeqIO.write(records, out, {fmt!r})",
                 f"print(out.getvalue() == ''.join(r.format({fmt!r}) for r in records))", imports=["import io", "from Bio import SeqIO", "from Bio.Seq import Seq", "from Bio.SeqRecord import SeqRecord"])
    out = io.StringIO()
    with harness.rejects(strict=True) as written:
        SeqIO.write(records, out, fmt)
    with harness.rejects(strict=True) as direct:
        texts = [rec.format(fmt) for rec in records]
    check(written.ok == direct.ok, "record.format and SeqIO.write disagree on whether a record can be written", "direct: same refusals",
          f"SeqIO.write: {'written' if written.ok else written.error}", f"format: {'text' if direct.ok else direct.error}", MID,
          "Both are documented as the same output, so a record that one refuses and the other writes gives files that depend on the call used.")
    if not (written.ok and direct.ok):
        return
    why = "record.format is documented as the text that SeqIO.write puts into a file."
    if fmt == "qual":  # the two writers of QUAL break lines at other columns, so the values are compared
        def tokens(text):
            return [line.split() if not line.startswith(">") else line for line in text.splitlines() if line] and \
                [(part.splitlines()[0], " ".join(part.splitlines()[1:]).split()) for part in text.split(">")[1:]]

        check(tokens(out.getvalue()) == tokens("".join(texts)), "record.format('qual') gives other titles or quality values than SeqIO.write", "direct: same values",
              tokens(out.getvalue()), tokens("".join(texts)), HIGH, why)
        check(all(len(line) <= 60 for text in texts for line in text.splitlines()[1:]), "record.format('qual') writes a line of quality values longer than 60 characters",
              "direct: line length", "<= 60", max((len(line) for text in texts for line in text.splitlines()[1:]), default=0), LOW, why)
    else:
        check(out.getvalue() == "".join(texts), f"record.format({fmt!r}) gives another text than SeqIO.write", "direct: same text", out.getvalue()[:600], "".join(texts)[:600], HIGH, why)
    check(format(records[0], fmt) == texts[0] and f"{records[0]:{fmt}}" == texts[0], "format(record, fmt) gives another text than record.format(fmt)", "direct: format protocol",
          texts[0][:300], format(records[0], fmt)[:300], MID, why)
    check(format(records[0], "") == str(records[0]), "format(record, '') is not str(record)", "direct: empty format", str(records[0])[:200], format(records[0], "")[:200], LOW, why)


MODES = [mode_sff, mode_maf, mode_qual, mode_raw, mode_annot, mode_text, mode_firstline, mode_direct]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = MODES[p.int(0, len(MODES) - 1)]
    harness.feature("mode", mode.__name__[5:])
    harness.note("mode", mode.__name__[5:])
    mode(p)


def seeds():
    out = []
    for mode in range(len(MODES)):
        for k in range(12):
            out.append(bytes([(7 * k + 13 * j + 5 * k * j + mode) % 256 for j in range(300)]) + bytes([mode]))  # Params reads integers from the end
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, time_limit=20)
