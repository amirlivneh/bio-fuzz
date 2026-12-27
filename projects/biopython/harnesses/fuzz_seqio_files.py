#!/usr/bin/env python3
"""Fuzz every sequence file parser of Biopython with file bytes, starting from its own test files.

Each input is a file and one of the 49 formats ``SeqIO.parse`` reads (GenBank, EMBL, Swiss-Prot,
UniProt XML, ABI traces, SFF, PDB, mmCIF, ACE, PHD, PIR, SnapGene, 2bit, GFA ...). A damaged file
may be refused; a file that is accepted must give records that work:

1. A slice or a reverse complement of a record has the right length. Upper case, lower case,
   letter counts and translation equal the same operation on the text, and a feature without
   parts gives the letters between its two ends.
2. A record written in another format and read back has the same letters.
3. Reading the files leaves no state that changes how later files are read.

Slicing, reverse complement, translation, feature extraction, ``SeqIO.index`` and ``SeqIO.to_dict``
also run on every accepted file, for hangs and crashes of the interpreter.
"""

import io
import os
import tempfile

import filefuzz
from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import SeqIO
    from Bio.Seq import UndefinedSequenceError

FORMATS = sorted(SeqIO._FormatToIterator)
WRITERS = sorted(SeqIO._FormatToWriter)
INDEXED = ("ace", "embl", "fasta", "fastq", "fastq-sanger", "fastq-solexa", "fastq-illumina", "genbank", "gb", "ig", "imgt",
           "phd", "pir", "sff", "sff-trim", "swiss", "tab", "qual", "uniprot-xml")
BINARY_OUT = ("nib", "seqxml", "sff", "xdna")
CASE_FOLDING = ("nib", "genbank", "gb", "embl", "imgt", "xdna")  # these formats do not keep letter case
WHY = ("Sequence files are how data moves between tools. A record that changes when written and read "
       "back means a pipeline silently works on different data than it was given.")


def parse(fmt, body, limit=6):
    def run(handle):
        out = []
        for rec in SeqIO.parse(handle, fmt):
            out.append(rec)
            if len(out) >= limit:
                break
        return out
    return filefuzz.open_both(run, body)


def letters(rec):
    try:
        return str(rec.seq)
    except (UndefinedSequenceError, TypeError, UnicodeDecodeError):
        return None


def as_dna(seq):
    return seq.replace("U", "T").replace("u", "t")


def use(rec, opt):
    """Exercise a parsed record. Garbage files give odd records (no sequence, features past the
    end), so refusals here are not findings; the checks are on what does come back."""
    seq = letters(rec)
    n = len(rec) if rec.seq is not None else 0
    with harness.rejects():
        rec.format("fasta")
    with harness.rejects():
        part = rec[n // 4: n - n // 4]
        harness.check(len(part) == n - n // 4 - n // 4, "Slicing a record gives the wrong length", check="record slice length",
                      expected=n - n // 4 - n // 4, got=len(part), priority=harness.MID)
    with harness.rejects():
        big, small, count = rec.upper(), rec.lower(), rec.count("A")
        if seq is not None and seq.isascii():
            harness.check(letters(big) == seq.upper() and letters(small) == seq.lower() and count == seq.count("A"),
                          "upper, lower or count of a record differ from the same operation on its letters", check="record case and count",
                          expected=(seq.upper()[:60], seq.count("A")), got=(letters(big)[:60], letters(small)[:60], count), priority=harness.MID)
            harness.check((big.id, len(big.features), big.letter_annotations) == (rec.id, len(rec.features), rec.letter_annotations),
                          "upper changes the annotation of a record", check="record case keeps annotation", expected=(rec.id, len(rec.features)),
                          got=(big.id, len(big.features)), priority=harness.MID)
    for f in rec.features[:8]:
        with harness.rejects():
            str(f.location), f.location.start, f.location.end, len(f)
            if seq is not None:
                piece = str(f.extract(rec.seq))
                got = letters(f.extract(rec))
                # On the reverse strand of RNA the record gives U and its sequence gives T: both are documented.
                rna = "RNA" in str(rec.annotations.get("molecule_type", ""))
                harness.check(got == piece or (rna and got is not None and as_dna(got) == as_dna(piece)), "A feature gives other letters from a record than from the sequence of the record",
                              check="feature extract from record", expected=piece[:80], got=str(got)[:80], why=WHY)
                here = len(f.location.parts) == 1 and f.location.ref is None and 0 <= f.location.start <= f.location.end <= n
                if here and f.location.strand != -1:
                    want = seq[int(f.location.start):int(f.location.end)]
                    harness.check(piece == want, "A feature does not give the letters between its start and its end", check="feature extract",
                                  expected=want[:80], got=piece[:80], why=WHY)
    if opt & 1 and seq is not None:
        with harness.rejects():
            rc = rec.reverse_complement()
            harness.check(len(rc) == n, "reverse_complement changes the length of a record", check="reverse complement length",
                          expected=n, got=len(rc))
    if opt & 2 and seq is not None:
        with harness.rejects():
            protein = letters(rec.translate())
            want = str(rec.seq.translate())
            harness.check(protein == want, "Translating a record gives another protein than translating its sequence", check="record translate",
                          expected=want[:80], got=str(protein)[:80], why=WHY)
    with harness.rejects():
        str(rec), repr(rec)
        for key in ("dbxrefs", "annotations", "letter_annotations"):
            repr(getattr(rec, key))


def test_one_input(data: bytes) -> None:
    got = filefuzz.split(data, FORMATS)
    if got is None:
        return
    fmt, opt, body = got
    promise = filefuzz.promises_too_much(fmt, body)
    if not promise and not filefuzz.plausible(fmt, body):
        return
    filefuzz.forget_parser_state()
    harness.feature("format", fmt)
    harness.note("format", fmt)
    harness.note("file", body[:300])
    harness.attach("input.bin", filefuzz.text(body))
    harness.code(f"records = list(SeqIO.parse('input.bin', {fmt!r}))", imports=["from Bio import SeqIO"])
    if promise:
        with harness.rejects():  # only a hang or a crash of Python is a finding
            parse(fmt, body)
        return
    with harness.rejects() as r:
        records = parse(fmt, body)
    if not r.ok or not records:
        return
    harness.feature("parsed", fmt, min(len(records), 3))
    for rec in records:
        use(rec, opt)

    out_fmt = WRITERS[(opt >> 2) % len(WRITERS)]
    harness.note("then written as", out_fmt)
    handle = io.BytesIO() if out_fmt in BINARY_OUT else io.StringIO()
    with harness.rejects() as w:
        SeqIO.write(records, handle, out_fmt)
    if w.ok:
        harness.feature("written", fmt, out_fmt)
        written = handle.getvalue()
        harness.code(f"SeqIO.write(records, 'out.{out_fmt}', {out_fmt!r})",
                     f"print(list(SeqIO.parse('out.{out_fmt}', {out_fmt!r})))")
        with harness.rejects() as rb:  # odd ids and letters from a damaged file may not survive the format
            back = parse(out_fmt, written if isinstance(written, bytes) else written.encode("latin-1", "replace"), limit=len(records))
        if not rb.ok:
            return
        want = [letters(rec) for rec in records]
        simple = all(s is not None and s.isascii() and s.isalpha() for s in want) and out_fmt != "qual"
        if simple and len(back) == len(records) and out_fmt not in ("phd", "sff"):  # those two store trimmed reads
            have = [letters(rec) for rec in back]
            if out_fmt in CASE_FOLDING:
                want, have = [s.upper() for s in want], [s.upper() if s else s for s in have]
            harness.check(have == want, f"Sequences read from {fmt} change when written as {out_fmt} and read back",
                          check=f"letters kept when written as {out_fmt}", expected=want, got=have, why=WHY)

    if opt & 128:
        with harness.rejects():
            SeqIO.to_dict(parse(fmt, body))
        if fmt in INDEXED:
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "f")
                with open(path, "wb") as fh:
                    fh.write(body)
                with harness.rejects():
                    idx = SeqIO.index(path, fmt)
                    try:
                        for key in list(idx)[:4]:
                            idx[key], idx.get_raw(key)
                    finally:
                        idx.close()
    filefuzz.check_parser_state()


def accepts(fmt, body):
    return bool(parse(fmt, body, limit=1))


def seeds():
    files = filefuzz.test_files("GenBank", "EMBL", "SwissProt", "Fasta", "Quality", "Abi", "Ace", "Phd", "Roche", "Nib",
                                "TwoBit", "SnapGene", "Xdna", "Gck", "NBRF", "IntelliGenetics", "SeqXML", "GFA", "PDB",
                                "Clustalw", "Stockholm", "Phylip", "Nexus", "MAF", "Mauve", "msf", "Emboss", "UniProt")
    return filefuzz.seeds(FORMATS, accepts, files, per_format=16)


def tokens():
    return harness.literals("Bio.GenBank.Scanner", "Bio.SeqIO.InsdcIO", "Bio.SeqIO.SwissIO", "Bio.SwissProt", "Bio.SeqIO.UniprotIO",
                            "Bio.SeqIO.PirIO", "Bio.SeqIO.AceIO", "Bio.Sequencing.Ace", "Bio.Sequencing.Phd", "Bio.SeqIO.PdbIO",
                            "Bio.SeqIO.GfaIO", "Bio.SeqIO.SeqXmlIO", "Bio.SeqIO.IgIO", "Bio.SeqIO.QualityIO", limit=1200)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, tokens=tokens, time_limit=5)
