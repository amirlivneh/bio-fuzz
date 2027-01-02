#!/usr/bin/env python3
"""Fuzz scikit-bio's readers and writers of sequence files, with Biopython as the second reader and writer.

Each input is a small set of ordinary records with names, descriptions, qualities or features. Checks:

1. FASTA and FASTQ (every quality variant), with or without line wrapping: scikit-bio reads what Biopython wrote, and Biopython
   reads what scikit-bio wrote. Names, letters and qualities are the same.
2. GenBank and EMBL records of Biopython give the same letters and feature positions, also after scikit-bio wrote them again.
3. Alignments in FASTA, Stockholm, CLUSTAL and PHYLIP format keep names, letters and annotations.
4. GFF3 features written and read again keep positions, strand, phase and attributes.
"""

import io

from Bio import AlignIO, SeqIO
from Bio.Align import MultipleSeqAlignment
from Bio.Seq import Seq
from Bio.SeqFeature import AfterPosition, BeforePosition, CompoundLocation, Reference, SeqFeature, SimpleLocation
from Bio.SeqRecord import SeqRecord
from skgen import aligned, exact, ids, rng, sequence

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import skbio
    from skbio import DNA, RNA, Protein, TabularMSA
    from skbio.metadata import IntervalMetadata

IMPORTS = ["import io", "import skbio", "from skbio import DNA, RNA, Protein, TabularMSA", "from skbio.metadata import IntervalMetadata"]
WHY = "Sequences and annotations move between programs in these files. A changed letter, quality or position is carried into every later step."
CLASSES = {"DNA": DNA, "RNA": RNA, "Protein": Protein}
WORDS = ["kinase", "putative", "chain A", "homolog of yeast", "16S rRNA", "[Homo sapiens]", "len=42", "alpha/beta", "5'-end", "type II"]


def words(gen, low, high):
    return " ".join(str(gen.choice(WORDS)) for _ in range(int(gen.integers(low, high + 1))))


def names(p, gen, n):
    """Names as databases give them"""
    style = p.pick([lambda i: f"seq{i}", lambda i: f"NC_{i:06d}.1", lambda i: f"sp|P{i:05d}|ABC_HUMAN", lambda i: f"read:{i}:1101/1"])
    return [style(int(i)) for i in gen.choice(1000, n, replace=False)]


def plain_files(p, gen):
    """FASTA and FASTQ"""
    kind = p.pick(["DNA", "DNA", "RNA", "Protein"])
    fmt = p.pick(["fasta", "fasta", "fastq", "fastq", "fastq"])
    n = p.int(1, 5)
    labels = names(p, gen, n)
    letters = [sequence(gen, p.int(1, 150), kind, degenerate=p.pick([0, 0.1])) for _ in range(n)]
    about = [words(gen, 0, 3) for _ in range(n)]
    variant = p.pick(["illumina1.8", "sanger", "illumina1.3"])
    top = {"illumina1.8": 41, "sanger": 60, "illumina1.3": 41}[variant]  # the range that each variant documents
    quality = [gen.integers(0, top + 1, len(x)).tolist() for x in letters]
    records = [SeqRecord(Seq(s), id=i, name=i, description=f"{i} {a}".strip(), letter_annotations={"phred_quality": q} if fmt == "fastq" else {}) for s, i, a, q in zip(letters, labels, about, quality)]
    bio = {"illumina1.8": "fastq", "sanger": "fastq", "illumina1.3": "fastq-illumina"}[variant] if fmt == "fastq" else p.pick(["fasta", "fasta-2line"])
    options = {"variant": variant} if fmt == "fastq" else {}
    source = "".join(r.format(bio) for r in records)
    extra = "".join(f", {k}={v!r}" for k, v in options.items())
    harness.note("format", bio)
    harness.code(f"text = {source!r}", f"seqs = list(skbio.io.read(io.StringIO(text), format={fmt!r}, constructor={kind}{extra}))", "print([(s.metadata['id'], s.metadata['description'], str(s)) for s in seqs])", imports=IMPORTS)
    seqs = list(skbio.io.read(io.StringIO(source), format=fmt, constructor=CLASSES[kind], **options))
    exact([(s.metadata["id"], s.metadata["description"], str(s)) for s in seqs], list(zip(labels, about, letters)), f"scikit-bio reads other records from {fmt} than Biopython wrote", f"{fmt}: read", WHY)
    if fmt == "fastq":
        harness.code("print([s.positional_metadata['quality'].tolist() for s in seqs])")
        exact([s.positional_metadata["quality"].tolist() for s in seqs], quality, "scikit-bio reads other qualities than Biopython wrote", "fastq: qualities", WHY)
    else:
        options["max_width"] = harness.setting("max_width", p.pick([None, 60, 7]), None)
    more = "".join(f", {k}={v!r}" for k, v in options.items())
    harness.code("out = io.StringIO()", f"skbio.io.write((s for s in seqs), format={fmt!r}, into=out{more})", "print(repr(out.getvalue()))")
    out = io.StringIO()
    skbio.io.write((s for s in seqs), format=fmt, into=out, **options)
    again = list(SeqIO.parse(io.StringIO(out.getvalue()), "fasta" if fmt == "fasta" else bio))
    exact([(r.id, r.description, str(r.seq)) for r in again], [(r.id, r.description, str(r.seq)) for r in records], f"Biopython reads other records from the {fmt} file of scikit-bio", f"{fmt}: write", WHY)
    if fmt == "fastq":
        exact([r.letter_annotations["phred_quality"] for r in again], quality, "Biopython reads other qualities from the fastq file of scikit-bio", "fastq: written qualities", WHY)


def location(gen, length):
    strand = int(gen.choice([1, -1]))
    cuts = sorted(int(x) for x in gen.choice(length + 1, int(gen.choice([2, 2, 4, 6])), replace=False))
    parts = [SimpleLocation(a, b, strand) for a, b in zip(cuts[::2], cuts[1::2])]
    if gen.random() < 0.2:
        parts[0] = SimpleLocation(BeforePosition(int(parts[0].start)), parts[0].end, strand)
    if gen.random() < 0.2:
        parts[-1] = SimpleLocation(parts[-1].start, AfterPosition(int(parts[-1].end)), strand)
    return parts[0] if len(parts) == 1 else CompoundLocation(parts[::strand])  # Biopython lists the exons in the order of transcription


def described(features):
    """(type, strand, [(start, end)], [(starts before, ends after)]) of the features of Biopython"""
    out = []
    for f in features:
        parts = sorted(f.location.parts, key=lambda x: int(x.start))
        out.append((f.type, "+" if f.location.strand == 1 else "-", [(int(x.start), int(x.end)) for x in parts], [(isinstance(x.start, BeforePosition), isinstance(x.end, AfterPosition)) for x in parts]))
    return sorted(out)


def described_skbio(seq):
    return sorted((i.metadata["type"], i.metadata["strand"], list(i.bounds), list(i.fuzzy)) for i in seq.interval_metadata._intervals)


def flat_files(p, gen):
    """GenBank and EMBL"""
    fmt = p.pick(["genbank", "embl"])
    length = p.int(20, 260)
    letters = sequence(gen, length, "DNA", degenerate=p.pick([0, 0.05]))
    record = SeqRecord(Seq(letters), id="AB000001.2", name="AB000001", description=words(gen, 1, 6),
                       annotations={"molecule_type": "DNA", "topology": p.pick(["linear", "circular"]), "organism": "Homo sapiens", "taxonomy": ["Eukaryota", "Metazoa", "Chordata"], "date": "01-JAN-2020",
                                    "accessions": ["AB000001"], "data_file_division": "PRI"})
    for _ in range(p.int(0, 5)):
        kind = str(gen.choice(["gene", "CDS", "mRNA", "misc_feature"]))
        qualifiers = {"gene": [f"abc{int(gen.integers(100))}"], "note": [words(gen, 1, 8)]}
        if kind == "CDS":
            qualifiers["codon_start"] = [int(gen.integers(1, 4))]
        record.features.append(SeqFeature(location(gen, length), type=kind, qualifiers=qualifiers))
    papers = []
    for i in range(p.pick([0, 0, 1, 3])):
        paper = Reference()
        paper.authors, paper.title, paper.journal = f"Doe J.{i + 1}, Roe R.", f"Study {i + 1} of {words(gen, 1, 12)}", f"Nature {i + 1}:1-9(2020)."
        paper.location = [SimpleLocation(0, length)]
        papers.append(paper)
    if papers:
        record.annotations["references"] = papers
    source = record.format(fmt)
    want = described(record.features)
    notes = sorted(f.qualifiers["note"][0] for f in record.features)
    show = "print(str(seq), sorted((i.metadata['type'], i.metadata['strand'], list(i.bounds), list(i.fuzzy)) for i in seq.interval_metadata.query(metadata={})))"
    harness.code(f"text = {source!r}", f"seq = DNA.read(io.StringIO(text), format={fmt!r})", show, imports=IMPORTS)
    seq = DNA.read(io.StringIO(source), format=fmt)
    for how in ("read", "written and read again"):
        exact(str(seq), letters, f"a {fmt} record {how} has other letters", f"{fmt}: letters ({how})", WHY)
        exact(described_skbio(seq), want, f"a {fmt} record {how} has features at other positions", f"{fmt}: features ({how})", WHY)
        exact(sorted(i.metadata["note"].strip('"') for i in seq.interval_metadata._intervals), notes, f"a {fmt} record {how} has other notes", f"{fmt}: notes ({how})", WHY)
        exact((seq.metadata["LOCUS"]["locus_name"], seq.metadata["LOCUS"]["shape"], seq.metadata["VERSION"], seq.metadata["LOCUS"]["size"]), ("AB000001", record.annotations["topology"], "AB000001.2", length),
              f"a {fmt} record {how} has another name, version, shape or length", f"{fmt}: first line ({how})", WHY)
        if papers:
            got = [tuple(" ".join(r.get(k, "").split()).strip(' ";.') for k in ("AUTHORS", "TITLE", "JOURNAL")) for r in seq.metadata.get("REFERENCE", [])]
            harness.code("print(seq.metadata.get('REFERENCE'))")
            exact(got, [tuple(x.strip(".") for x in (r.authors, r.title, r.journal)) for r in papers], f"a {fmt} record {how} has other references", f"{fmt}: references ({how})", WHY)
        if how == "read":
            harness.code("out = io.StringIO()", f"seq.write(out, format={fmt!r})", f"seq = DNA.read(io.StringIO(out.getvalue()), format={fmt!r})", show)
            out = io.StringIO()
            seq.write(out, format=fmt)
            other = SeqIO.read(io.StringIO(out.getvalue()), fmt)
            exact((str(other.seq), described(other.features)), (letters, want), f"Biopython reads another record from the {fmt} file of scikit-bio", f"{fmt}: Biopython reads the file", WHY)
            seq = DNA.read(io.StringIO(out.getvalue()), format=fmt)


def alignment_files(p, gen):
    kind = p.pick(["DNA", "RNA", "Protein"])
    fmt = p.pick(["stockholm", "stockholm", "clustal", "phylip", "phylip", "fasta"])
    rows, columns = p.int(2, 6), p.int(2, 150)
    letters = aligned(gen, rows, columns, kind, gaps=0.05)
    labels = names(p, gen, rows)
    strict = True
    if fmt == "phylip":
        strict = harness.setting("strict", p.bool(), True)
        labels = [x.replace("|", "_").replace(":", "_")[:10] if strict else x for x in labels]
        if len(set(labels)) < rows:
            return
    bio = {"phylip": "phylip-sequential" if strict else None}.get(fmt, fmt)
    msa = MultipleSeqAlignment([SeqRecord(Seq(s), id=i, name=i, description="") for s, i in zip(letters, labels)])
    options = {} if strict else {"strict": False}
    extra = "".join(f", {k}={v!r}" for k, v in options.items())
    make = f"TabularMSA([{', '.join(f'{kind}({x!r})' for x in letters)}], index={labels!r})"
    if fmt == "fasta":
        make = f"TabularMSA([{', '.join(f'{kind}({x!r}, metadata={{{chr(39)}id{chr(39)}: {i!r}}})' for x, i in zip(letters, labels))}], minter='id')"
    if bio and p.bool():
        source = msa.format(bio) if hasattr(msa, "format") else format(msa, bio)
        harness.code(f"text = {source!r}", imports=IMPORTS)
        how = "that Biopython wrote"
    else:
        table = TabularMSA([CLASSES[kind](x, metadata={"id": i}) for x, i in zip(letters, labels)], minter="id")
        harness.code(f"msa = {make}", "out = io.StringIO()", f"msa.write(out, format={fmt!r}{', relaxed=True' if False else ''})", "text = out.getvalue()", imports=IMPORTS)
        out = io.StringIO()
        if fmt == "phylip" and max(map(len, labels)) > 10:
            return  # the writer documents a limit of ten letters
        table.write(out, format=fmt)
        source, how = out.getvalue(), "that scikit-bio wrote"
        if strict:
            other = AlignIO.read(io.StringIO(source), bio)
            exact([(r.id, str(r.seq)) for r in other], list(zip(labels, letters)), f"Biopython reads another alignment from the {fmt} file of scikit-bio", f"{fmt}: Biopython reads the alignment", WHY)
    if fmt == "phylip" and not strict:
        source = f"{rows} {columns}\n" + "".join(f"{i}  {x}\n" for i, x in zip(labels, letters))
        harness.code(f"text = {source!r}")
        how = "with long names"
    if fmt == "fasta":
        harness.code(f"msa = TabularMSA.read(io.StringIO(text), format='fasta', constructor={kind})", "msa.reassign_index(minter='id')")
        got = TabularMSA.read(io.StringIO(source), format="fasta", constructor=CLASSES[kind])
        got.reassign_index(minter="id")
    else:
        harness.code(f"msa = TabularMSA.read(io.StringIO(text), format={fmt!r}, constructor={kind}{extra})")
        got = TabularMSA.read(io.StringIO(source), format=fmt, constructor=CLASSES[kind], **options)
    harness.code("print([(str(i), str(s)) for i, s in zip(msa.index, msa)])")
    exact([(str(i), str(s)) for i, s in zip(got.index, got)], list(zip(labels, letters)), f"scikit-bio reads another alignment from the {fmt} file {how}", f"{fmt}: alignment", WHY)


def annotated_alignment(p, gen):
    """The four kinds of annotation of a Stockholm file"""
    rows, columns = p.int(2, 5), p.int(5, 90)
    letters, labels = aligned(gen, rows, columns, "RNA", gaps=0.05), ids(rows, "seq")
    about = {"ID": "UPSK", "DE": words(gen, 1, 5), "AU": "Doe J"}
    if p.bool():
        about["RN"] = [{"RM": str(10000 + i), "RT": words(gen, 1, 6), "RA": "Doe J, Roe R", "RL": f"Nature 2020;{i + 1}:1-9."} for i in range(p.int(1, 3))]
    trees = p.pick([None, None, "one", "named"])
    if trees:
        newick = "(" + ",".join(f"{x}:0.{i + 1}" for i, x in enumerate(labels)) + ");"
        about["NH"] = newick if trees == "one" else {f"tree{i + 1}": newick for i in range(p.int(1, 2))}
    fold = ["".join(gen.choice(list("<>.-"), columns)) for _ in range(rows + 1)]
    each = [{"AC": f"X{i:05d}", "DE": words(gen, 1, 3)} for i in range(rows)]
    seqs = [f"RNA({x!r}, metadata={m!r}, positional_metadata={{'SS': list({f!r})}})" for x, m, f in zip(letters, each, fold)]
    harness.code(f"msa = TabularMSA([{', '.join(seqs)}], metadata={about!r}, positional_metadata={{'SS_cons': list({fold[-1]!r})}}, index={labels!r})", "out = io.StringIO()", "msa.write(out, format='stockholm')",
                 "again = TabularMSA.read(io.StringIO(out.getvalue()), constructor=RNA)",
                 "print(dict(again.metadata), ''.join(again.positional_metadata['SS_cons']), [(str(s), s.metadata, ''.join(s.positional_metadata['SS'])) for s in again])", imports=IMPORTS)
    msa = TabularMSA([RNA(x, metadata=m, positional_metadata={"SS": list(f)}) for x, m, f in zip(letters, each, fold)], metadata=about, positional_metadata={"SS_cons": list(fold[-1])}, index=labels)
    out = io.StringIO()
    msa.write(out, format="stockholm")
    again = TabularMSA.read(io.StringIO(out.getvalue()), constructor=RNA)
    plain = {k: [dict(r) for r in v] if k == "RN" else v if isinstance(v, str) else dict(v) for k, v in again.metadata.items()}
    got = (plain, "".join(again.positional_metadata["SS_cons"]), [(str(s), {k: v for k, v in s.metadata.items() if k != "id"}, "".join(s.positional_metadata["SS"])) for s in again])
    exact(got, (about, fold[-1], list(zip(letters, each, fold))), "a written and read Stockholm alignment has other annotations", "stockholm: annotations", WHY)
    other = AlignIO.read(io.StringIO(out.getvalue()), "stockholm")
    exact(([str(r.seq) for r in other], other.column_annotations.get("secondary_structure")), (letters, fold[-1]), "Biopython reads another alignment from the Stockholm file of scikit-bio", "stockholm: Biopython reads the file", WHY)


def features(p, gen):
    """GFF3"""
    length, wanted = 500, []
    im = IntervalMetadata(length)
    harness.code(f"im = IntervalMetadata({length})", imports=IMPORTS)
    for i in range(p.int(1, 6)):
        a, b = sorted(int(x) for x in gen.choice(length, 2, replace=False))
        about = {"type": str(gen.choice(["gene", "CDS", "exon"])), "source": "Prodigal", "score": "12.5", "strand": str(gen.choice(["+", "-", "."])), "ID": f"f{i}", "Note": words(gen, 1, 3).replace("=", " ")}
        if about["type"] == "CDS":
            about["phase"] = int(gen.integers(0, 3))
        harness.code(f"im.add([({a}, {b})], metadata={about!r})")
        im.add([(a, b)], metadata=dict(about))
        wanted.append((a, b, sorted((k, str(v)) for k, v in about.items())))
    harness.code("out = io.StringIO()", "im.write(out, format='gff3', seq_id='chr1')", "again = IntervalMetadata.read(io.StringIO(out.getvalue()), format='gff3', seq_id='chr1')",
                 "print(sorted((*i.bounds[0], sorted((k.replace('db_xref', 'Dbxref'), str(v)) for k, v in i.metadata.items())) for i in again.query(metadata={})))")
    out = io.StringIO()
    im.write(out, format="gff3", seq_id="chr1")
    lines = [x.split("\t") for x in out.getvalue().splitlines() if x and not x.startswith("#")]
    exact(sorted((int(x[3]) - 1, int(x[4]), x[2], x[6]) for x in lines), sorted((a, b, dict(m)["type"], dict(m)["strand"]) for a, b, m in wanted), "the GFF3 file has features at other positions", "gff3: written positions", WHY)
    again = IntervalMetadata.read(io.StringIO(out.getvalue()), format="gff3", seq_id="chr1")
    rename = {"note": "Note"}
    got = sorted((*i.bounds[0], sorted((rename.get(k, k), str(v)) for k, v in i.metadata.items())) for i in again._intervals)
    exact(got, sorted(wanted), "features written to GFF3 and read again are different", "gff3: round trip", WHY)


def quality_file(p, gen):
    """FASTA with the qualities in a second file (QUAL)"""
    n = p.int(1, 5)
    labels, about = names(p, gen, n), [words(gen, 0, 3) for _ in range(n)]
    letters = [sequence(gen, p.int(1, 120), "DNA") for _ in range(n)]
    quality = [gen.integers(0, 94, len(x)).tolist() for x in letters]
    records = [SeqRecord(Seq(s), id=i, name=i, description=f"{i} {a}".strip(), letter_annotations={"phred_quality": q}) for s, i, a, q in zip(letters, labels, about, quality)]
    fasta, qual = ("".join(r.format(f) for r in records) for f in ("fasta", "qual"))
    harness.code(f"fasta, qual = {fasta!r}, {qual!r}", "seqs = list(skbio.io.read(io.StringIO(fasta), format='fasta', qual=io.StringIO(qual), constructor=DNA))",
                 "print([(s.metadata['id'], s.metadata['description'], str(s), s.positional_metadata['quality'].tolist()) for s in seqs])", imports=IMPORTS)
    seqs = list(skbio.io.read(io.StringIO(fasta), format="fasta", qual=io.StringIO(qual), constructor=DNA))
    want = list(zip(labels, about, letters, quality))
    exact([(s.metadata["id"], s.metadata["description"], str(s), s.positional_metadata["quality"].tolist()) for s in seqs], want, "FASTA and QUAL files give other records than Biopython wrote", "qual: read", WHY)
    width = harness.setting("max_width", p.pick([None, 60, 20]), None)
    harness.code("out, scores = io.StringIO(), io.StringIO()", f"skbio.io.write((s for s in seqs), format='fasta', into=out, qual=scores, max_width={width})", "print(out.getvalue(), scores.getvalue())")
    out, scores = io.StringIO(), io.StringIO()
    skbio.io.write((s for s in seqs), format="fasta", into=out, qual=scores, max_width=width)
    a, b = list(SeqIO.parse(io.StringIO(out.getvalue()), "fasta")), list(SeqIO.parse(io.StringIO(scores.getvalue()), "qual"))
    exact([(x.id, x.description, str(x.seq), y.id, y.letter_annotations["phred_quality"]) for x, y in zip(a, b)], [(r.id, r.description, str(r.seq), r.id, q) for r, q in zip(records, quality)],
          "Biopython reads other records from the FASTA and QUAL files of scikit-bio", "qual: write", WHY)


def spliced(p, gen):
    """GFF3 features with several parts and several values"""
    length, im, want = 500, IntervalMetadata(500), []
    harness.code(f"im = IntervalMetadata({length})", imports=IMPORTS)
    for i in range(p.int(1, 4)):
        cuts = sorted(int(x) for x in gen.choice(length, p.pick([2, 4, 6]), replace=False))
        bounds = list(zip(cuts[::2], cuts[1::2]))
        about = {"type": str(gen.choice(["gene", "mRNA"])), "source": "Prodigal", "strand": str(gen.choice(["+", "-"])), "ID": f"f{i}", "Alias": [f"a{i}", f"b{i}"]}
        harness.code(f"im.add({bounds}, metadata={about!r})")
        im.add(bounds, metadata=dict(about))
        want.append((about["type"], bounds[0][0] + 1, bounds[-1][1], about["strand"], f"Alias=a{i},b{i};ID=f{i}"))
        if len(bounds) > 1:
            want += [("exon" if about["type"] == "gene" else "mRNA", a + 1, b, about["strand"], f"Parent=f{i}") for a, b in bounds]
    parts = harness.setting("skip_subregion", p.pick([False, False, True]), True)
    if parts:
        want = [x for x in want if not x[-1].startswith("Parent")]
    out, owner = io.StringIO(), p.pick(["IntervalMetadata", "DNA"])
    if owner == "DNA":
        harness.code(f"im = DNA('A' * {length}, metadata={{'id': 'chr1'}}, interval_metadata=im)", "out = io.StringIO()", f"im.write(out, format='gff3', skip_subregion={parts})", "print(out.getvalue())")
        DNA("A" * length, metadata={"id": "chr1"}, interval_metadata=im).write(out, format="gff3", skip_subregion=parts)
    else:
        harness.code("out = io.StringIO()", f"im.write(out, format='gff3', seq_id='chr1', skip_subregion={parts})", "print(out.getvalue())")
        im.write(out, format="gff3", seq_id="chr1", skip_subregion=parts)
    lines = [x.split("\t") for x in out.getvalue().split("##FASTA")[0].splitlines() if x and not x.startswith("#")]
    exact(sorted((x[2], int(x[3]), int(x[4]), x[6], x[8]) for x in lines), sorted(want), "the GFF3 file has other parts of the features", f"gff3: features with several parts ({owner})", WHY)


MODES = [quality_file, spliced, plain_files, plain_files, flat_files, flat_files, alignment_files, alignment_files, annotated_alignment, features]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=16))
