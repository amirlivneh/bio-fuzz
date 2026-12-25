#!/usr/bin/env python3
"""Fuzz Biotite's sequence files (FASTA, FASTQ, GenBank, GFF3, ClustalW) as round trips and against Biopython.

Each input is a set of records (names, sequences, qualities, features) and the options of the
writer. Checks:

1. What is written reads back unchanged, also after records were replaced, deleted or inserted.
2. Biopython reads the same records, qualities, features and locations from the file.
3. Biotite reads the same records from a file that Biopython wrote.
"""

import io
import os
import tempfile
from collections import OrderedDict

import btgen
import numpy as np
from Bio import AlignIO, SeqIO

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.sequence as seq
    import biotite.sequence.align as align
    import biotite.sequence.io as seqio
    import biotite.sequence.io.clustal as clustal
    import biotite.sequence.io.fasta as fasta
    import biotite.sequence.io.fastq as fastq
    import biotite.sequence.io.genbank as gb
    import biotite.sequence.io.gff as gff

IMPORTS = ["import io", "import numpy as np", "import biotite.sequence as seq", "import biotite.sequence.align as align", "import biotite.sequence.io.fasta as fasta",
           "import biotite.sequence.io.fastq as fastq", "import biotite.sequence.io.genbank as gb", "import biotite.sequence.io.gff as gff",
           "import biotite.sequence.io.clustal as clustal"]
WHY = "A file that is written and read again must hold the same data, and other programs must read the same data from it."
TMP = tempfile.mkdtemp(prefix="biotite-seq-")
Loc = seq.Location


def text_of(file) -> str:
    buffer = io.StringIO()
    file.write(buffer)
    return buffer.getvalue()


def names(p, n):
    out = []
    for i in range(n):
        base = p.pick(["seq", "sp|P1|X", "chr 1 with words", "a>b", "@x", "+", "s;t"])
        out.append(f"{base}{i}")
    return out


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    [fasta_file, fastq_file, genbank, genbank, gff_file, gff_file, clustal_file, by_suffix][p.int(0, 7)](p)


def edit(p, file, model, value):
    """Replace, delete and add records of a file that acts as a dictionary; the same on a plain dictionary."""
    for _ in range(p.int(0, 4)):
        key = p.pick(list(model) + ["new"])
        if p.bool() and key in model:
            harness.code(f"del file[{key!r}]")
            del file[key]
            del model[key]
        else:
            v, src = value()
            harness.code(f"file[{key!r}] = {src}")
            file[key] = v
            # a FASTA or FASTQ file moves a replaced record to its end
            model.pop(key, None)
            model[key] = v


def fasta_file(p):
    width = harness.setting("chars_per_line", p.pick([None, 80, 1, 7]), None)
    pool = p.pick([btgen.NUC, btgen.PROT, btgen.PROT_ALL])

    def value():
        v = btgen.letters(p, pool, 1, 20)
        return v, repr(v)

    model = OrderedDict((n, value()[0]) for n in names(p, p.int(1, 4)))
    harness.note("records", dict(model))
    harness.code(f"file = fasta.FastaFile(chars_per_line={width})", f"for name, text in {list(model.items())!r}: file[name] = text", imports=IMPORTS)
    file = fasta.FastaFile(chars_per_line=width)
    for k, v in model.items():
        file[k] = v
    edit(p, file, model, value)
    harness.check(list(file.items()) == list(model.items()), "A FastaFile holds other records than were set", check="FASTA edits", expected=list(model.items()), got=list(file.items()), why=WHY)
    if not model:
        return
    text = text_of(file)
    harness.code("text = str(file)", "print(text)", "print(list(fasta.FastaFile.read(io.StringIO(text)).items()))", "print(list(fasta.FastaFile.read_iter(io.StringIO(text))))")
    got = list(fasta.FastaFile.read(io.StringIO(text)).items())
    harness.check(got == list(model.items()), "FASTA records change when they are written and read back", check="FASTA round trip", expected=list(model.items()), got=got, why=WHY)
    got = [tuple(x) for x in fasta.FastaFile.read_iter(io.StringIO(text))]
    harness.check(got == list(model.items()), "FastaFile.read_iter gives other records than FastaFile.read", check="FASTA read_iter", expected=list(model.items()), got=got, why=WHY)
    bio = [(r.description, str(r.seq)) for r in SeqIO.parse(io.StringIO(text), "fasta")]
    harness.check(bio == list(model.items()), "Biopython reads other FASTA records than Biotite wrote", check="FASTA equals Biopython", expected=list(model.items()), got=bio, why=WHY)
    buffer = io.StringIO()
    fasta.FastaFile.write_iter(buffer, model.items(), chars_per_line=width)
    harness.check(buffer.getvalue() == text or list(fasta.FastaFile.read(io.StringIO(buffer.getvalue())).items()) == list(model.items()),
                  "FastaFile.write_iter writes other records than FastaFile.write", check="FASTA write_iter", expected=text, got=buffer.getvalue(), why=WHY)
    cls = seq.NucleotideSequence if pool == btgen.NUC else seq.ProteinSequence
    got = {k: str(v) for k, v in fasta.get_sequences(file, seq_type=cls).items()}
    harness.check(got == dict(model), "fasta.get_sequences gives other sequences than the file has", check="FASTA get_sequences", expected=dict(model), got=got, why=WHY)
    rna = harness.setting("as_rna", p.bool(), False)
    sequences = {k: cls(v) for k, v in model.items()}
    again = fasta.FastaFile()
    fasta.set_sequences(again, sequences, as_rna=rna)
    want = {k: v.replace("T", "U") if rna and cls is seq.NucleotideSequence else v for k, v in model.items()}
    harness.check(dict(again.items()) == want, "fasta.set_sequences writes other letters", check="FASTA set_sequences", expected=want, got=dict(again.items()), why=WHY)


def fastq_file(p):
    offset = p.pick([33, 64])
    width = harness.setting("chars_per_line", p.pick([None, 80, 1, 7]), None)

    def value():
        v = btgen.letters(p, "ACGTN", 1, 16)
        q = np.array([p.pick([0, 1, 31, 41, 62, p.int(0, 126 - offset)]) for _ in v])
        return (v, q), f"({v!r}, np.array({q.tolist()}))"

    model = OrderedDict((n, value()[0]) for n in names(p, p.int(1, 4)))
    plain = lambda items: [(k, s, np.asarray(q).tolist()) for k, (s, q) in items]  # noqa: E731
    harness.note("records", plain(model.items()))
    harness.code(f"file = fastq.FastqFile(offset={offset}, chars_per_line={width})", f"for name, text, scores in {plain(model.items())!r}: file[name] = (text, np.array(scores))",
                 imports=IMPORTS)
    file = fastq.FastqFile(offset=offset, chars_per_line=width)
    for k, v in model.items():
        file[k] = v
    edit(p, file, model, value)
    want = plain(model.items())
    harness.check(plain(file.items()) == want, "A FastqFile holds other records than were set", check="FASTQ edits", expected=want, got=plain(file.items()), why=WHY)
    if not model:
        return
    text = text_of(file)
    harness.code("text = str(file)", "print(text)", f"print(list(fastq.FastqFile.read(io.StringIO(text), offset={offset}).items()))")
    got = plain(fastq.FastqFile.read(io.StringIO(text), offset=offset).items())
    harness.check(got == want, "FASTQ records change when they are written and read back", check="FASTQ round trip", expected=want, got=got, why=WHY)
    got = plain(fastq.FastqFile.read_iter(io.StringIO(text), offset=offset))
    harness.check(got == want, "FastqFile.read_iter gives other records than FastqFile.read", check="FASTQ read_iter", expected=want, got=got, why=WHY)
    buffer = io.StringIO()
    fastq.FastqFile.write_iter(buffer, model.items(), offset=offset, chars_per_line=width)
    got = plain(fastq.FastqFile.read(io.StringIO(buffer.getvalue()), offset=offset).items())
    harness.check(got == want, "FastqFile.write_iter writes other records than FastqFile.write", check="FASTQ write_iter", expected=want, got=got, why=WHY)
    kind = "fastq" if offset == 33 else "fastq-illumina"
    bio = [(r.description, str(r.seq), r.letter_annotations["phred_quality"]) for r in SeqIO.parse(io.StringIO(text), kind)]
    harness.check(bio == want, "Biopython reads other FASTQ records than Biotite wrote", check="FASTQ equals Biopython", expected=want, got=bio, why=WHY)


# --------------------------------------------------------------------------- features

KEYS = ["gene", "CDS", "misc_feature", "regulatory", "exon"]
VALUES = ["abc", "two words", 'a "quoted" word', "x=y", "semi;colon", "a/b", "/slash", "50%", "tab\there", "1..5", "a,b", "a&b", "(x)", "  padded", ""]


def features(p, length, *, gff_rules):
    """Features as (key, sorted locations, qualifiers), without two equal ones."""
    out = []
    for n in range(p.int(0, 4)):
        locs, strand = [], Loc.Strand.REVERSE if p.int(0, 2) == 2 else Loc.Strand.FORWARD
        start = 1
        for _ in range(p.pick([1, 1, 2, 3])):
            if start > length:
                break
            first = p.int(start, length)
            last = p.int(first, min(length, first + 12))
            defect = Loc.Defect.NONE
            if not gff_rules and p.int(0, 4) == 4:
                defect = p.pick([Loc.Defect.BEYOND_LEFT, Loc.Defect.BEYOND_RIGHT, Loc.Defect.BEYOND_LEFT | Loc.Defect.BEYOND_RIGHT])
            locs.append(Loc(first, last, strand, defect))
            start = last + 2
        qual: dict[str, str | None] = {}
        if gff_rules:
            qual["ID"] = f"f{n}"
        for _ in range(p.int(0, 3)):
            key = p.pick(["note", "gene", "product", "db_xref", "codon_start"])
            value = p.pick(VALUES) if p.int(0, 1) else "".join(p.pick('ab ,;=%&"/\\.-:()') for _ in range(p.int(1, 8)))
            if p.int(0, 5) == 5:  # several values of one qualifier are one text with line breaks
                value += "\n" + p.pick(VALUES)
            qual[key] = value
        if not gff_rules and p.int(0, 3) == 3:
            qual["pseudo"] = None
        out.append(seq.Feature(p.pick(KEYS), locs, qual))
    return out


def feature_code(items):
    return "[" + ", ".join(f"seq.Feature({f.key!r}, [{', '.join(loc_code(x) for x in sorted(f.locs, key=lambda x: x.first))}], {f.qual!r})" for f in items) + "]"


def loc_code(x):
    defect = " | ".join(f"seq.Location.Defect.{d.name}" for d in Loc.Defect if d in x.defect and d.value) or "seq.Location.Defect.NONE"
    return f"seq.Location({x.first}, {x.last}, seq.Location.Strand.{x.strand.name}, {defect})"


def plain_features(items):
    return sorted((f.key, sorted((x.first, x.last, x.strand.name, x.defect.value) for x in f.locs), sorted((k, v or "") for k, v in f.qual.items())) for f in items)


def tidy(value):
    """GenBank text cannot hold every space or control character of a qualifier."""
    return None if value is None else "\n".join(" ".join(x.split()) for x in value.split("\n"))


def genbank(p):
    dna = btgen.letters(p, btgen.NUC, 1, 90)
    start = harness.setting("sequence_start", p.pick([1, 1, 5, 100]), 1)
    items = features(p, len(dna), gff_rules=False)
    items = [seq.Feature(f.key, [Loc(x.first + start - 1, x.last + start - 1, x.strand, x.defect) for x in f.locs], {k: tidy(v) for k, v in f.qual.items()}) for f in items]
    annotated = seq.AnnotatedSequence(seq.Annotation(items), seq.NucleotideSequence(dna), sequence_start=start)
    harness.note("features", feature_code(items))
    harness.code(f"annotated = seq.AnnotatedSequence(seq.Annotation({feature_code(items)}), seq.NucleotideSequence({dna!r}), sequence_start={start})", "file = gb.GenBankFile()",
                 f"gb.set_locus(file, gb.GenBankLocus('X1', {len(dna)}, 'DNA', False, 'BCT', '01-JAN-2000'))", "gb.set_annotated_sequence(file, annotated)", "text = str(file)", "print(text)",
                 "print(gb.get_annotated_sequence(gb.GenBankFile.read(io.StringIO(text))))", imports=IMPORTS)
    file = gb.GenBankFile()
    locus = gb.GenBankLocus("X1", len(dna), "DNA", p.bool(), "BCT", "01-JAN-2000")
    gb.set_locus(file, locus)
    gb.set_annotated_sequence(file, annotated)
    text = text_of(file)
    file = gb.GenBankFile.read(io.StringIO(text))
    harness.check(gb.get_locus(file) == locus, "The LOCUS line of a GenBank file changes when it is written and read back", check="GenBank locus", expected=locus, got=gb.get_locus(file), why=WHY)
    back = gb.get_annotated_sequence(file)
    harness.check(str(back.sequence) == dna and back.sequence_start == start, "The sequence of a GenBank file changes when it is written and read back", check="GenBank sequence",
                  expected=(dna, start), got=(str(back.sequence), back.sequence_start), why=WHY)
    want, got = plain_features(set(items)), plain_features(back.annotation)
    where = [(k, locs) for k, locs, _ in want]
    single = [x for f in items for x in f.locs if x.first == x.last and x.defect & Loc.Defect.BEYOND_RIGHT]
    if single:  # "<5" or ">5" for one base: checked apart, so that it does not hide anything else
        found = [x for f in back.annotation for x in f.locs if x.first == x.last and x.defect & Loc.Defect.BEYOND_RIGHT]
        harness.check(len(found) == len(single) or len(back.annotation) != len(set(items)), "A one-base location loses the mark that it goes on beyond the base",
                      check="GenBank one-base location", expected=single, got=found, why=WHY, priority=harness.MID)
        return
    harness.check([(k, locs) for k, locs, _ in got] == where or len(got) != len(want), "The location of a feature changes when a GenBank file is written and read back",
                  check="GenBank locations", expected=want, got=got, why=WHY)
    harness.check(got == want, "The features of a GenBank file change when it is written and read back", check="GenBank features", expected=want, got=got, why=WHY)
    if start != 1:
        return
    record = SeqIO.read(io.StringIO(text), "genbank")
    harness.check(str(record.seq) == dna, "Biopython reads another sequence from the GenBank file that Biotite writes", check="GenBank sequence equals Biopython", expected=dna,
                  got=str(record.seq), why=WHY)
    bio = sorted((f.type, sorted((int(x.start) + 1, int(x.end), "REVERSE" if x.strand == -1 else "FORWARD") for x in f.location.parts)) for f in record.features)
    mine = sorted((k, [x[:3] for x in locs]) for k, locs in where)
    harness.check(bio == mine, "Biopython reads other feature locations from the GenBank file that Biotite writes", check="GenBank locations equal Biopython", expected=mine, got=bio, why=WHY)
    # translation order: a feature's sequence is the same in both libraries
    for f in set(items):
        if len({x.strand for x in f.locs}) == 1:
            mine = str(annotated[f])
            same = [r for r in record.features if r.type == f.key and sorted((int(x.start) + 1, int(x.end)) for x in r.location.parts) == sorted((x.first, x.last) for x in f.locs)
                    and (r.location.strand == -1) == (next(iter(f.locs)).strand == Loc.Strand.REVERSE)]
            for r in same[:1]:
                harness.check(str(r.extract(record.seq)) == mine, "The sequence of a feature differs from Biopython's", check="feature sequence equals Biopython", expected=str(r.extract(record.seq)),
                              got=mine, why=WHY)


def gff_file(p):
    if p.bool():
        return gff_records(p)
    items = features(p, 60, gff_rules=True)
    stranded = harness.setting("is_stranded", p.int(0, 3) != 3, True)
    harness.code(f"annotation = seq.Annotation({feature_code(items)})", "file = gff.GFFFile()", f"gff.set_annotation(file, annotation, seqid='chr1', source='test', is_stranded={stranded})", "text = str(file)",
                 "print(text)", "print(gff.get_annotation(gff.GFFFile.read(io.StringIO(text))))", imports=IMPORTS)
    harness.note("features", feature_code(items))
    file = gff.GFFFile()
    gff.set_annotation(file, seq.Annotation(items), seqid="chr1", source="test", is_stranded=stranded)
    text = text_of(file)
    back = gff.get_annotation(gff.GFFFile.read(io.StringIO(text)))
    want = plain_features(items)
    if not stranded:
        want = sorted((k, [(a, b, "FORWARD", d) for a, b, _, d in locs], q) for k, locs, q in want)
    got = plain_features(back)
    trim = lambda items: [(k, locs, [(x, v.rstrip()) for x, v in q]) for k, locs, q in items]  # noqa: E731
    harness.check(trim(got) == trim(want), "The features of a GFF3 file change when it is written and read back", check="GFF3 features", expected=want, got=got, why=WHY)
    harness.check(got == want, "An attribute of a GFF3 file loses its trailing spaces", check="GFF3 trailing spaces", expected=want, got=got, why=WHY, priority=harness.LOW)
    for f in items:  # the phase says how many bases to skip to reach the next codon
        if f.key != "CDS":
            continue
        rows = [r for r in gff.GFFFile.read(io.StringIO(text)) if r.attributes.get("ID") == f.qual["ID"]]
        reverse = stranded and next(iter(f.locs)).strand == Loc.Strand.REVERSE
        done = 0
        for r in sorted(rows, key=lambda r: r.start, reverse=reverse):
            phase = -done % 3
            harness.check(r.phase == phase, "set_annotation writes the wrong phase of a coding sequence", check="GFF3 phase", expected=phase, got=r.phase, why=WHY)
            done += r.end - r.start + 1


def gff_records(p):
    def record():
        attributes: dict[str, str | list[str]] = {}
        for _ in range(p.int(0, 3)):
            v = p.pick([x for x in VALUES if x])
            attributes[p.pick(["ID", "Name", "Note", "a b", "x=y", "Al%ias"])] = [v, p.pick([x for x in VALUES if x])] if p.int(0, 3) == 3 else v
        first = p.int(1, 1000)
        return gff.GFFRecord(p.pick(["chr1", "a b", "x%y", "s;t", None]), p.pick(["src", "a=b", None]), p.pick(["gene", "CDS"]), first, first + p.int(0, 50),
                             p.pick([None, 0.0, 1.5, 1e-30, 100.0]), p.pick([None, Loc.Strand.FORWARD, Loc.Strand.REVERSE]), p.pick([None, 0, 1, 2]), attributes)

    model: list[gff.GFFRecord] = []
    file = gff.GFFFile()
    harness.code("Strand = seq.Location.Strand", "file = gff.GFFFile()", imports=IMPORTS)
    for _ in range(p.int(1, 6)):
        r, n = record(), len(model)
        src = repr(r).replace("<Strand.FORWARD: 1>", "Strand.FORWARD").replace("<Strand.REVERSE: 2>", "Strand.REVERSE").replace("GFFRecord", "gff.GFFRecord", 1)
        op = p.int(0, 4) if n else 0
        i = p.int(-n, n - 1) if n else 0
        if op == 0 or op == 4:
            harness.code(f"file.append({src})")
            file.append(r)
            model.append(r)
        elif op == 1:
            harness.code(f"file[{i}] = {src}")
            file[i] = r
            model[i] = r
        elif op == 2:
            harness.code(f"del file[{i}]")
            del file[i]
            del model[i]
        else:
            harness.code(f"file.insert({i % n}, {src})")
            file.insert(i % n, r)
            model.insert(i % n, r)
    if p.bool():
        harness.code("file.append_directive('species', 'x')")
        file.append_directive("species", "x")
    harness.code("print(str(file))", "print(list(gff.GFFFile.read(io.StringIO(str(file)))))")
    harness.check(list(file) == model, "A GFFFile holds other records than were set", check="GFF3 edits", expected=model, got=list(file), why=WHY)
    got = list(gff.GFFFile.read(io.StringIO(text_of(file))))
    harness.check(got == model, "GFF3 records change when they are written and read back", check="GFF3 record round trip", expected=model, got=got, why=WHY)


def clustal_file(p):
    pool, cls = p.pick([(btgen.NUC, seq.NucleotideSequence), (btgen.PROT, seq.ProteinSequence)])
    n, width = p.int(2, 4), p.pick([5, 60, 61, 130])
    rows = []
    for _ in range(n):
        row = list(btgen.letters(p, pool, width, width))
        for _ in range(p.int(0, 2)):
            i = p.int(0, width - 1)
            for j in range(i, min(width, i + p.pick([1, 3, 70]))):
                row[j] = "-"
        row[p.int(0, width - 1)] = pool[0]
        rows.append("".join(row))
    line = harness.setting("line_length", p.pick([60, 1, 10, 50]), 60)
    labels = [f"{p.pick(['s', 'long_name_', 'x|y'])}{i}" for i in range(n)]
    harness.code(f"alignment = align.Alignment.from_strings({rows!r}, seq.{cls.__name__})", "file = clustal.ClustalFile()", f"clustal.set_alignment(file, alignment, {labels!r}, line_length={line})",
                 "text = str(file)", "print(text)", f"print(clustal.get_alignment(clustal.ClustalFile.read(io.StringIO(text)), seq_type=seq.{cls.__name__}))", imports=IMPORTS)
    file = clustal.ClustalFile()
    clustal.set_alignment(file, align.Alignment.from_strings(rows, cls), labels, line_length=line)
    text = text_of(file)
    back = clustal.ClustalFile.read(io.StringIO(text))
    harness.check(dict(back.items()) == dict(zip(labels, rows)), "An alignment changes when it is written as a ClustalW file and read back", check="Clustal round trip",
                  expected=dict(zip(labels, rows)), got=dict(back.items()), why=WHY)
    got = clustal.get_alignment(back, seq_type=cls).get_gapped_sequences()
    harness.check(got == rows, "clustal.get_alignment gives another alignment than the file has", check="Clustal alignment", expected=rows, got=got, why=WHY)
    bio = {r.id: str(r.seq) for r in AlignIO.read(io.StringIO(text), "clustal")}
    harness.check(bio == dict(zip(labels, rows)), "Biopython reads another alignment from the ClustalW file that Biotite writes", check="Clustal equals Biopython",
                  expected=dict(zip(labels, rows)), got=bio, why=WHY)


def by_suffix(p):
    """load_sequence(s) and save_sequence(s) pick the format from the file name."""
    suffix = p.pick([".fasta", ".fa", ".fna", ".fastq", ".fq", ".gb", ".gbk", ".gp"])
    protein = suffix == ".gp" or (suffix in (".fasta", ".fa") and p.bool())
    text = btgen.letters(p, btgen.PROT if protein else btgen.NUC, 1, 70)
    cls = seq.ProteinSequence if protein else seq.NucleotideSequence
    harness.code("import biotite.sequence.io as seqio", f"seqio.save_sequence('x{suffix}', seq.{cls.__name__}({text!r}))", f"print(open('x{suffix}').read())", f"print(seqio.load_sequence('x{suffix}'))",
                 imports=IMPORTS)
    path = os.path.join(TMP, "x" + suffix)
    seqio.save_sequence(path, cls(text))
    got = str(seqio.load_sequence(path))
    harness.check(got == text, "A sequence changes when it is saved and loaded", check=f"save and load ({suffix})", expected=text, got=got, why=WHY)
    if suffix not in (".gb", ".gbk", ".gp"):
        many = {f"s{i}": cls(btgen.letters(p, btgen.PROT if protein else btgen.NUC, 1, 20)) for i in range(p.int(1, 3))}
        seqio.save_sequences(path, many)
        got = {k: str(v) for k, v in seqio.load_sequences(path).items()}
        want = {k: str(v) for k, v in many.items()}
        harness.code(f"seqio.save_sequences('x{suffix}', {{k: seq.{cls.__name__}(v) for k, v in {want!r}.items()}})", f"print(seqio.load_sequences('x{suffix}'))")
        harness.check(got == want, "Sequences change when they are saved and loaded", check=f"save and load several ({suffix})", expected=want, got=got, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(8))
