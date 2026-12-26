#!/usr/bin/env python3
"""Fuzz Biotite's sequence file parsers with the bytes of a file.

Seeds are Biotite's own test files. A damaged file may be refused; checks run on files that are accepted:

1. Writing the parsed records and reading them again gives the same records.
2. The function that reads record by record gives the same records as the one that reads the whole file.
3. Every feature, record and field that the file lists can be read, replaced by itself and deleted.
"""

import io
import re

import btgen  # noqa: F401 - silences warnings
import filefuzz
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.sequence.io.clustal as clustal
    import biotite.sequence.io.fasta as fasta
    import biotite.sequence.io.fastq as fastq
    import biotite.sequence.io.genbank as gb
    import biotite.sequence.io.gff as gff
    import biotite.sequence.phylo as phylo

WHY = "A file that Biotite accepts must keep its content when it is processed and written again."
FORMATS = ["fasta", "a3m", "fastq", "genbank", "genpept", "multi", "gff", "clustal", "newick"]
SUFFIXES = {"fasta": [".fasta"], "a3m": [".a3m"], "fastq": [".fastq"], "genbank": [".gb"], "genpept": [".gp"], "multi": [".gp", ".gb"], "gff": [".gff3"], "clustal": [".aln"],
            "newick": ["newick_upgma.txt"]}


def text_of(file) -> str:
    buffer = io.StringIO()
    file.write(buffer)
    return buffer.getvalue()


def same(a, b, what):
    harness.check(a == b, f"{what} change when an accepted file is written and read again", check=f"{what} round trip", expected=a, got=b, why=WHY)


def load(fmt, handle):
    if fmt in ("fasta", "a3m"):
        return fasta.FastaFile.read(handle)
    if fmt == "fastq":
        return fastq.FastqFile.read(handle, offset=33)
    if fmt in ("genbank", "genpept"):
        return gb.GenBankFile.read(handle)
    if fmt == "multi":
        return list(gb.MultiFile.read(handle))
    if fmt == "gff":
        file = gff.GFFFile.read(handle)
        list(file)
        return file
    if fmt == "clustal":
        return clustal.ClustalFile.read(handle)
    return phylo.from_newick(handle.read())


def test_one_input(data: bytes) -> None:
    parts = filefuzz.split(data, FORMATS)
    if parts is None:
        return
    fmt, option, body = parts
    if not filefuzz.plain_text(body):
        return
    # like open() reads a text file; the rarer line separators, which only str.splitlines knows, are left out
    text = re.sub("[\x0b\x0c\x1c\x1d\x1e\x85]", " ", body.decode("latin-1").replace("\r\n", "\n").replace("\r", "\n"))
    harness.note("format", fmt)
    harness.attach(f"input.{fmt}", text)
    reader = {"fasta": "fasta.FastaFile.read(text)", "a3m": "fasta.FastaFile.read(text)", "fastq": "fastq.FastqFile.read(text, offset=33)", "genbank": "gb.GenBankFile.read(text)",
              "genpept": "gb.GenBankFile.read(text)", "multi": "list(gb.MultiFile.read(text))", "gff": "gff.GFFFile.read(text)", "clustal": "clustal.ClustalFile.read(text)",
              "newick": "phylo.from_newick(text.read())"}[fmt]
    harness.code(f"text = open('input.{fmt}', encoding='latin-1')", f"file = {reader}", "print(file)",
                 imports=["import biotite.sequence.io.clustal as clustal", "import biotite.sequence.io.fasta as fasta", "import biotite.sequence.io.fastq as fastq",
                          "import biotite.sequence.io.genbank as gb", "import biotite.sequence.io.gff as gff", "import biotite.sequence.phylo as phylo"])
    with harness.rejects() as r:
        file = load(fmt, io.StringIO(text))
    if not r.ok:
        return
    if fmt in ("fasta", "a3m"):
        items = list(file.items())
        again = fasta.FastaFile.read(io.StringIO(text_of(file)))
        same(items, list(again.items()), "FASTA records")
        streamed = [tuple(x) for x in fasta.FastaFile.read_iter(io.StringIO(text))]
        harness.check(streamed == items or any(line != line.lstrip() for line in text.split("\n")), "FastaFile.read_iter gives other records than FastaFile.read", check="FASTA read_iter", expected=items, got=streamed, why=WHY)
        with harness.rejects():
            fasta.get_sequences(file)
        with harness.rejects():
            (fasta.get_a3m_alignments if fmt == "a3m" else fasta.get_alignment)(file)
        if items and all(v.strip() for _, v in items):
            name = items[option % len(items)][0]
            harness.code(f"del file[{name!r}]")
            del file[name]
            left = [x for x in items if x[0] != name]
            harness.check(list(file.items()) == left, "Deleting a FASTA record changes other records", check="FASTA delete", expected=left, got=list(file.items()), why=WHY)
    elif fmt == "fastq":
        plain = lambda f: [(k, s, np.asarray(q).tolist()) for k, (s, q) in f]  # noqa: E731
        with harness.rejects() as r:
            items = plain(file.items())
        if r.ok:
            same(items, plain(fastq.FastqFile.read(io.StringIO(text_of(file)), offset=33).items()), "FASTQ records")
            streamed = plain(fastq.FastqFile.read_iter(io.StringIO(text), offset=33))
            harness.check(streamed == items, "FastqFile.read_iter gives other records than FastqFile.read", check="FASTQ read_iter", expected=items, got=streamed, why=WHY)
    elif fmt in ("genbank", "genpept"):
        genbank(file, option, "gp" if fmt == "genpept" else "gb")
    elif fmt == "multi":
        for k, f in enumerate(file[:4]):
            harness.code(f"file = list(gb.MultiFile.read(open('input.{fmt}', encoding='latin-1')))[{k}]")
            genbank(f, option, "gp")
    elif fmt == "gff":
        items = list(file)
        same(items, list(gff.GFFFile.read(io.StringIO(text_of(file)))), "GFF3 records")
        with harness.rejects() as r:
            gff.get_annotation(file)
        if items:
            i = option % len(items)
            harness.code(f"record = file[{i}]", f"file[{i}] = record")
            with harness.rejects() as r:
                file[i] = items[i]
            if r.ok and not set("\t\n\r%") & set(items[i].type):  # a feature type is a word, never text with a tab or a percent sign
                want = items[i]
                with harness.rejects() as r:
                    got = file[i]
                harness.check(r.ok, "A GFF3 record cannot be read any more after it is written", check="GFF3 record can be read again", expected=want, got=str(r.error), priority=harness.LOW,
                              why="The type of a feature is decoded when a file is read, but not encoded when it is written.")
                clean = lambda x: None if x is None or x.strip() == "." else x.strip()  # noqa: E731 - the writer strips the names, and "." means none
                harness.check((clean(want.seqid), clean(want.source), want.type.strip(), want.start, want.end, want.strand, want.phase, want.attributes)
                              == (got.seqid, got.source, got.type, got.start, got.end, got.strand, got.phase, got.attributes) or want.attributes != got.attributes and _odd(want),
                              "A GFF3 record changes when it is replaced by itself", check="GFF3 record replaced by itself", expected=want, got=got, why=WHY)
    elif fmt == "clustal":
        items = list(file.items())
        if len({len(v) for _, v in items}) == 1:
            with harness.rejects() as r:
                alignment = clustal.get_alignment(file)
            # a protein made only of letters that also name mixed bases (ARKVN) is read as DNA: the format does not name its alphabet
            letters = [set(v) - set("-") for v in alignment.get_gapped_sequences()] if r.ok else []
            unclear = any(x <= set("ACGTUNRYSWKMBDHVX") and not x <= set("ACGTUN") for x in letters)
            marks = any(not set(k) - set("*:.") for k, _ in items)  # a name like "*" makes a row look like the line of consensus marks
            if r.ok and not unclear and not marks:
                harness.code("alignment = clustal.get_alignment(file)", "new = clustal.ClustalFile()", "clustal.set_alignment(new, alignment, list(file))")
                new = clustal.ClustalFile()
                clustal.set_alignment(new, alignment, [k for k, _ in items])
                got = clustal.get_alignment(clustal.ClustalFile.read(io.StringIO(text_of(new))))
                same(alignment.get_gapped_sequences(), got.get_gapped_sequences(), "ClustalW alignments")
    else:
        again = phylo.from_newick(phylo.to_newick(file))
        a, b = np.asarray(phylo.get_leaf_distances(file)), np.asarray(phylo.get_leaf_distances(again))
        harness.check(a.shape == b.shape and np.allclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=True), "A tree changes when it is written as Newick text and read back", check="Newick round trip",
                      expected=a.tolist(), got=b.tolist(), why=WHY)


def _odd(record):
    """Attributes whose spaces at the end of the line cannot be kept."""
    return any(str(v[-1] if isinstance(v, list) else v).strip() != (v[-1] if isinstance(v, list) else v) for v in record.attributes.values())


def genbank(file, option, kind):
    ends = [i for i, line in enumerate(file.lines) if line.startswith("//")]
    if len(ends) > 1 or any(line for line in (file.lines[ends[0] + 1:] if ends else [])):
        return  # several records: those are for MultiFile
    fields = [file[i] for i in range(len(file))]
    again = gb.GenBankFile.read(io.StringIO(text_of(file)))
    same(fields, [again[i] for i in range(len(again))], "GenBank fields")
    with harness.rejects():
        gb.get_sequence(file, kind)
    with harness.rejects():
        gb.get_annotated_sequence(file, kind)
    for get in (gb.get_locus, gb.get_definition, gb.get_accession, gb.get_version, gb.get_gi, gb.get_db_link, gb.get_source):
        with harness.rejects():
            get(file)
    if fields:
        i = option % len(fields)
        harness.code("fields = [file[i] for i in range(len(file))]", f"del file[{i}]")
        del file[i]
        left = [file[j] for j in range(len(file))]
        harness.check(left == fields[:i] + fields[i + 1:], "Deleting a GenBank field changes other fields", check="GenBank delete", expected=[f.name for f in fields[:i] + fields[i + 1:]],
                      got=[f.name for f in left], why=WHY)


def seeds():
    return filefuzz.seeds(FORMATS, lambda fmt, body: load(fmt, io.StringIO(body.decode("latin-1"))), ("sequence", "data"), SUFFIXES)


def tokens():
    return harness.literals("biotite.sequence.io.genbank.annotation", "biotite.sequence.io.genbank.file", "biotite.sequence.io.genbank.metadata", "biotite.sequence.io.gff.file",
                            "biotite.sequence.io.clustal.file") + ["join(", "complement(", "order(", "..", "/note=\"", "##FASTA", "@", "+\n", ">", "\t.\t"]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds, tokens=tokens, time_limit=15)
