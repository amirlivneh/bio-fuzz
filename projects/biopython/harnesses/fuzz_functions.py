#!/usr/bin/env python3
"""Fuzz public Biopython functions that no other target calls by name.

1. ``populations``: removing a population or a locus from a GenePop file gives the same genotypes as doing it in memory.
2. ``enzymes``: the relation of two restriction enzymes follows from their sites and cut positions.
3. ``hits``: ``QueryResult.absorb`` joins the alignments of a hit that is already there and appends a new hit.
4. ``phylogeny``: a tree and each of its clades keep names, lengths and order as ``PhyloXML`` objects.
5. ``domains``: a sequence feature keeps its place as a ``PhyloXML`` protein domain.
6. ``ambiguous``: an ambiguous codon has an amino acid exactly when all its codons have that amino acid.
7. ``stops``: ``list_ambiguous_codons`` adds exactly the ambiguous codons that stand for stop codons only.
8. ``short_readers``: the readers and converters of plain sequences (``SimpleFastaParser``, ``AlignIO.convert``, ``seq_count``, GenBank ``Iterator``) give what
   ``SeqIO`` gives for the same file.
9. ``quality``: a QUAL file keeps names and values for every line width and title function.
10. ``raw``: ``index_db`` over several files returns the text of each record, also when it may keep only one file open.
11. ``feature_sets``: ``get_features`` of a genome diagram selects by every comparison.
12. ``xml_sequence``: a record keeps its data as a ``PhyloXML`` sequence.
13. ``disordered``: an atom or residue without one of its alternatives keeps the others.
14. ``tables``: the printed codon table names the amino acid of every codon.
15. ``joined``: two alignments put side by side keep rows, annotations and columns.
16. ``positions``: every kind of inexact position is read from its text.
"""

import io
import itertools
import os
import shutil
import tempfile
import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import AlignIO, GenBank, Phylo, SeqIO
    from Bio.Align import Alignment
    from Bio.Data import CodonTable
    from Bio.Data.IUPACData import ambiguous_dna_values
    from Bio.Graphics import GenomeDiagram
    from Bio.PDB.Atom import Atom, DisorderedAtom
    from Bio.PDB.Residue import DisorderedResidue, Residue
    from Bio.Phylo import PhyloXML
    from Bio.PopGen import GenePop
    from Bio.PopGen.GenePop import FileParser
    from Bio.Restriction import AllEnzymes
    from Bio.SearchIO import HSP, Hit, HSPFragment, QueryResult
    from Bio.Seq import Seq
    from Bio.SeqFeature import AfterPosition, BeforePosition, OneOfPosition, Position, SeqFeature, SimpleLocation, UncertainPosition, UnknownPosition, WithinPosition
    from Bio.SeqIO.FastaIO import SimpleFastaParser
    from Bio.SeqIO.QualityIO import QualPhredWriter
    from Bio.SeqRecord import SeqRecord

warnings.filterwarnings("ignore")
WHY = "The function has one documented result for these data."
TMP = tempfile.mkdtemp(prefix="biofuzz-functions-")
ENZYMES = sorted(AllEnzymes, key=str)
LETTERS = {k: v for k, v in ambiguous_dna_values.items() if k != "X"}


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def genotypes(text):
    record = GenePop.read(io.StringIO(text))
    return record.loci_list, [[(name.strip(), [tuple(x) for x in alleles]) for name, alleles in population] for population in record.populations]


def mode_populations(p, gen):
    loci = [f"L{i}" for i in range(p.int(2, 5))]
    lines = ["title", *loci]
    for i in range(p.int(2, 4)):
        lines.append("Pop")
        for j in range(p.int(1, 4)):
            pairs = [f"{a:02d}{b:02d}" for a, b in gen.integers(1, 12, (len(loci), 2))]
            pairs = ["0000" if gen.random() < 0.1 else x for x in pairs]
            lines.append(f"i{i}x{j} , " + " ".join(pairs))
    text = "\n".join(lines) + "\n"
    names, populations = genotypes(text)
    kind = p.pick(["remove_population", "remove_locus_by_position", "remove_locus_by_name", "remove_loci_by_position", "remove_loci_by_name"])
    some = sorted({p.int(0, len(loci) - 1) for _ in range(p.int(1, len(loci) - 1))})
    if kind == "remove_population":
        argument = p.int(0, len(populations) - 1)
        want = (names, [x for i, x in enumerate(populations) if i != argument])
    else:
        gone = some if "loci" in kind else some[:1]
        argument = [loci[i] for i in gone] if "name" in kind else list(gone)
        argument = argument if "loci" in kind else argument[0]
        keep = [i for i in range(len(loci)) if i not in gone]
        want = ([names[i] for i in keep], [[(n, [a[i] for i in keep]) for n, a in x] for x in populations])
    source, target = os.path.join(TMP, "in.gen"), os.path.join(TMP, "out.gen")
    with open(source, "w") as handle:
        handle.write(text)
    harness.code("with open('in.gen', 'w') as handle:", f"    handle.write({text!r})", f"FileParser.read('in.gen').{kind}({argument!r}, 'out.gen')", "print(open('out.gen').read())", imports=["from Bio.PopGen.GenePop import FileParser"])
    record = FileParser.read(source)
    getattr(record, kind)(argument, target)
    with open(target) as handle:
        found = genotypes(handle.read())
    harness.check(found == want, f"GenePop FileParser: {kind} changes other genotypes than it should", check="genepop: file edit", expected=want, got=found, why="Population statistics are computed from the edited file.")


def mode_enzymes(p, gen):
    first = p.pick(ENZYMES)
    same = [e for e in ENZYMES if e.site == first.site]
    second = p.pick(same) if p.bool() else p.pick(ENZYMES)
    if first is second:
        raise harness.Skipped("one enzyme")
    harness.code(f"a, b = {first}, {second}", "print(a.elucidate(), b.elucidate())", "print(a.is_isoschizomer(b), a.is_equischizomer(b), a.is_neoschizomer(b))", imports=[f"from Bio.Restriction import {first}, {second}"])
    site, cut = first.site == second.site, first.elucidate() == second.elucidate()
    for a, b in ((first, second), (second, first)):
        found = [bool(a.is_isoschizomer(b)), bool(a.is_equischizomer(b)), bool(a.is_neoschizomer(b))]
        want = [site, site and cut, site and not cut]
        harness.check(found == want, "The relation of two enzymes does not follow from their sites and cuts", check="enzymes: relation", expected=want, got=found, why=WHY)


def mode_hits(p, gen):
    given = [(f"h{p.int(0, 4)}", p.int(1, 3)) for _ in range(p.int(1, 8))]
    harness.code("query = QueryResult([], 'q')", f"for name, count in {given}:", "    query.absorb(Hit([HSP([HSPFragment(name, 'q')]) for _ in range(count)]))", "found = [(hit.id, len(hit)) for hit in query]", "print(found)",
                 imports=["from Bio.SearchIO import HSP, Hit, HSPFragment, QueryResult"])
    query, want = QueryResult([], "q"), {}
    for name, count in given:
        query.absorb(Hit([HSP([HSPFragment(name, "q")]) for _ in range(count)]))
        want[name] = want.get(name, 0) + count
    found = [(hit.id, len(hit)) for hit in query]
    harness.check(found == list(want.items()), "QueryResult.absorb loses alignments of a hit", check="query: absorb", expected=list(want.items()), got=found, why=WHY)


def newick(p, names, depth=0):
    if depth > 3 or (depth and p.int(0, 2) == 0):
        name = f"t{len(names)}"
        names.append(name)
        return f"{name}:{p.int(1, 9)}"
    inner = f"n{p.int(0, 10**6)}" if p.bool() else ""
    return "(" + ",".join(newick(p, names, depth + 1) for _ in range(p.int(2, 3))) + f"){inner}:{p.int(1, 9)}"


def shape(clade):
    return clade.name, clade.branch_length, [shape(c) for c in clade.clades]


def mode_phylogeny(p, gen):
    text = newick(p, []) + ";"
    harness.code(f"tree = Phylo.read(io.StringIO({text!r}), 'newick')", "same = PhyloXML.Phylogeny.from_tree(tree)", "print(same)", "for clade in same.find_clades():", "    print(clade.to_phylogeny())",
                 imports=["import io", "from Bio import Phylo", "from Bio.Phylo import PhyloXML"])
    tree = Phylo.read(io.StringIO(text), "newick")
    want = shape(tree.root)
    same = PhyloXML.Phylogeny.from_tree(tree)
    harness.check(shape(same.root) == want and shape(tree.root) == want, "Phylogeny.from_tree changes the tree", check="phyloxml: from_tree", expected=want, got=shape(same.root), why=WHY)
    clades = list(same.find_clades())
    clade = clades[p.int(0, len(clades) - 1)]
    expected = shape(clade)
    got = shape(clade.to_phylogeny().root)
    harness.check(got == expected, "Clade.to_phylogeny changes the clade", check="phyloxml: to_phylogeny", expected=expected, got=got, why=WHY)
    out = io.StringIO()
    Phylo.write(clade.to_phylogeny(), out, "phyloxml")
    back = shape(Phylo.read(io.StringIO(out.getvalue()), "phyloxml").root)
    harness.check(back == expected, "A clade written as phyloXML reads back changed", check="phyloxml: clade file", expected=expected, got=back, why=WHY)


def mode_domains(p, gen):
    start = p.int(0, 500)
    end = start + p.int(1, 300)
    harness.code(f"feature = SeqFeature(SimpleLocation({start}, {end}), id='kinase')", "print(PhyloXML.ProteinDomain.from_seqfeature(feature).to_seqfeature())", imports=["from Bio.Phylo import PhyloXML", "from Bio.SeqFeature import SeqFeature, SimpleLocation"])
    feature = PhyloXML.ProteinDomain.from_seqfeature(SeqFeature(SimpleLocation(start, end), id="kinase")).to_seqfeature()
    found = (int(feature.location.start), int(feature.location.end), feature.id)
    harness.check(found == (start, end, "kinase"), "A feature changes as a protein domain", check="phyloxml: domain", expected=(start, end, "kinase"), got=found, why=WHY)


def mode_ambiguous(p, gen):
    table = p.pick(sorted(CodonTable.unambiguous_dna_by_id))
    codon = "".join(p.pick(sorted(LETTERS)) if p.bool() else p.pick("ACGT") for _ in range(3))
    plain = CodonTable.unambiguous_dna_by_id[table]
    codons = ["".join(x) for x in itertools.product(*(LETTERS[c] for c in codon))]
    if set(codons) & set(plain.stop_codons):
        raise harness.Skipped("stop codons")
    amino = {plain.forward_table[c] for c in codons}
    harness.code(f"print(CodonTable.ambiguous_dna_by_id[{table}].forward_table[{codon!r}])", imports=["from Bio.Data import CodonTable"])
    try:
        found = CodonTable.ambiguous_dna_by_id[table].forward_table[codon]
    except CodonTable.TranslationError:
        found = None
    if len(amino) == 1:
        harness.check(found == next(iter(amino)), "An ambiguous codon has another amino acid than all its codons", check="ambiguous codon", expected=next(iter(amino)), got=found, why=WHY)
    else:
        harness.check(found is None or found in "BZJX", "An ambiguous codon with several amino acids is read as one", check="ambiguous codon: several", expected=sorted(amino), got=found, why=WHY)


def mode_stops(p, gen):
    table = p.pick(sorted(CodonTable.unambiguous_dna_by_id))
    stops = CodonTable.unambiguous_dna_by_id[table].stop_codons
    harness.code(f"stops = CodonTable.unambiguous_dna_by_id[{table}].stop_codons", "print(CodonTable.list_ambiguous_codons(stops, ambiguous_dna_values))", imports=["from Bio.Data import CodonTable", "from Bio.Data.IUPACData import ambiguous_dna_values"])
    found = CodonTable.list_ambiguous_codons(list(stops), ambiguous_dna_values)
    for codon in found:
        codons = {"".join(x) for x in itertools.product(*(LETTERS[c] for c in codon))}
        harness.check(codons <= set(stops), "An ambiguous stop codon also stands for an amino acid", check="ambiguous stop codon", expected=sorted(stops), got=codon, why=WHY)
    for letters in itertools.product(sorted(LETTERS), repeat=3):
        codon = "".join(letters)
        if {"".join(x) for x in itertools.product(*(LETTERS[c] for c in codon))} <= set(stops):
            harness.check(codon in found, "An ambiguous stop codon is missing", check="ambiguous stop codon: missing", expected=codon, got=found, why=WHY)


WORDS = ["kinase", "putative", "chain A", "subunit 2", "[Homo sapiens]", "len=42"]


def records(p, gen, low=1, high=6, width=None):
    out = []
    for i in range(p.int(low, high)):
        letters = "".join(gen.choice(list("ACGT"), width or int(gen.integers(1, 140))))
        about = " ".join(gen.choice(WORDS, int(gen.integers(0, 4))))
        out.append(SeqRecord(Seq(letters), id=f"s{i}.1", name=f"s{i}", description=f"s{i}.1 {about}".strip()))
    return out


def same(found, want, summary, name, why="Another way to read the same file must give the same records."):
    harness.check(found == want, summary, check=name, expected=want, got=found, why=why)


def mode_short_readers(p, gen):
    how = p.pick(["fasta", "convert", "groups", "genbank"])
    made = records(p, gen, 2, 6, width=int(gen.integers(5, 130)) if how in ("convert", "groups") else None)
    harness.feature(how)
    if how == "genbank":
        for r in made:
            r.annotations["molecule_type"] = "DNA"
        text = "".join(r.format("genbank") for r in made)
        harness.code(f"text = {text!r}", "iterator = GenBank.Iterator(io.StringIO(text))", "print([iterator.__next__() for _ in range(3)])", imports=["import io", "from Bio import GenBank"])
        iterator = GenBank.Iterator(io.StringIO(text))
        found = [iterator.__next__() for _ in range(len(made) + 1)]
        same(found, [*(x + "//\n" for x in text.split("//\n")[:-1]), None], "GenBank.Iterator without a parser does not give the text of each record", "genbank iterator: text")
        whole = p.bool()
        harness.code(f"for record in GenBank.Iterator(io.StringIO(text), GenBank.{'FeatureParser' if whole else 'RecordParser'}()):", "    print(record.seq if hasattr(record, 'seq') else record.sequence)")
        iterator = GenBank.Iterator(io.StringIO(text), GenBank.FeatureParser() if whole else GenBank.RecordParser())
        same([(x.id, str(x.seq)) if whole else (x.version, x.sequence) for x in iterator], [(r.id, str(r.seq)) for r in made], "GenBank.Iterator with a parser gives other records", "genbank iterator: records")
        return
    text = "".join(r.format("fasta") for r in made)
    plain = [(r.description, str(r.seq)) for r in made]
    if how == "fasta":
        text = text.replace("\n>", p.pick(["\n>", "\n\n>"]))
        harness.code(f"text = {text!r}", "print(list(SimpleFastaParser(io.StringIO(text))))", imports=["import io", "from Bio.SeqIO.FastaIO import SimpleFastaParser"])
        same(list(SimpleFastaParser(io.StringIO(text))), plain, "SimpleFastaParser gives other titles or letters", "SimpleFastaParser")
    elif how == "convert":
        target = harness.setting("format", p.pick(["clustal", "phylip", "stockholm", "fasta", "maf"]), "clustal")
        harness.code(f"text = {text!r}", "out = io.StringIO()", f"print(AlignIO.convert(io.StringIO(text), 'fasta', out, {target!r}))", "print(out.getvalue())", imports=["import io", "from Bio import AlignIO"])
        out = io.StringIO()
        count = AlignIO.convert(io.StringIO(text), "fasta", out, target)
        back = AlignIO.read(io.StringIO(out.getvalue()), target)
        same((count, [(r.id, str(r.seq)) for r in back]), (1, [(r.id, str(r.seq)) for r in made]), f"AlignIO.convert to {target} changes the names or rows", "AlignIO.convert")
    else:
        size = p.int(2, 3)
        made = (made * size)[: size * p.int(1, 3)]
        text = "".join(r.format("fasta") for r in made)
        harness.code(f"text = {text!r}", f"print([[r.id for r in x] for x in AlignIO.parse(io.StringIO(text), 'fasta', seq_count={size})])", imports=["import io", "from Bio import AlignIO"])
        found = [[(r.id, str(r.seq)) for r in x] for x in AlignIO.parse(io.StringIO(text), "fasta", seq_count=size)]
        flat = [(r.id, str(r.seq)) for r in made]
        same(found, [flat[i : i + size] for i in range(0, len(flat), size)], "AlignIO.parse with seq_count gives other groups of sequences", "AlignIO.parse: seq_count")


def mode_quality(p, gen):
    made = records(p, gen)
    values = [gen.integers(0, 94, len(r)).tolist() for r in made]
    for r, v in zip(made, values):
        r.letter_annotations["phred_quality"] = v
    wrap = harness.setting("wrap", p.pick([60, 0, None, 1, 4, 5, 6, 10]), 60)
    titled = harness.setting("record2title", p.bool(), False)
    harness.code("out = io.StringIO()", f"record = SeqRecord(Seq({str(made[0].seq)!r}), id='s0.1', description='', letter_annotations={{'phred_quality': {values[0]}}})",
                 f"QualPhredWriter(out, wrap={wrap}, record2title={'lambda r: r.id' if titled else None}).write_file([record])", "print(out.getvalue())",
                 imports=["import io", "from Bio.Seq import Seq", "from Bio.SeqIO.QualityIO import QualPhredWriter", "from Bio.SeqRecord import SeqRecord"])
    out = io.StringIO()
    QualPhredWriter(out, wrap=wrap, record2title=(lambda r: r.id) if titled else None).write_file(made)
    back = list(SeqIO.parse(io.StringIO(out.getvalue()), "qual"))
    same([(r.description, r.letter_annotations["phred_quality"]) for r in back], [(r.id if titled else r.description, v) for r, v in zip(made, values)], "A QUAL file has other names or values than the records", "qual: line width")
    if wrap and wrap > 5:
        longest = max(len(x) for x in out.getvalue().splitlines() if x[:1] != ">")
        harness.check(longest <= wrap, "A line of the QUAL file is longer than the wrap option allows", check="qual: longest line", expected=wrap, got=longest, why=WHY)


def mode_raw(p, gen):
    fmt = harness.setting("format", p.pick(["fasta", "genbank", "qual", "fastq", "tab"]), "fasta")
    made = records(p, gen, 2, 8)
    for r in made:
        r.annotations["molecule_type"] = "DNA"
        r.letter_annotations["phred_quality"] = gen.integers(0, 94, len(r)).tolist()
    count = p.pick([1, 2, 3, 12])  # the index keeps at most ten files open
    made = records(p, gen, 12, 16) if count > 10 else made
    for r in made:
        r.annotations["molecule_type"] = "DNA"
        r.letter_annotations["phred_quality"] = gen.integers(0, 94, len(r)).tolist()
    names, texts = [], [r.format(fmt) for r in made]
    harness.code(f"texts = {texts!r}")
    for i in range(count):
        names.append(os.path.join(TMP, f"part{i}"))
        with open(names[-1], "w") as handle:
            handle.write("".join(texts[i::count]))
    harness.code(f"names = [f'part{{i}}' for i in range({count})]", "for i, name in enumerate(names):", "    with open(name, 'w') as handle:", f"        handle.write(''.join(texts[i::{count}]))",
                 f"index = SeqIO.index_db(':memory:', names, {fmt!r})", f"print([index.get_raw(name) for name in {[r.id for r in made]!r}])", imports=["from Bio import SeqIO"])
    index = SeqIO.index_db(":memory:", names, fmt)
    try:
        order = [int(i) for i in gen.permutation(len(made))]
        found = [(index.get_raw(made[i].id).decode(), str(index[made[i].id].seq) if fmt != "qual" else "") for i in order]
        same(found, [(texts[i], str(made[i].seq) if fmt != "qual" else "") for i in order], f"index_db gives another text or record ({fmt})", "index_db: several files", "A large file is read one record at a time through this index.")
    finally:
        index.close()


def mode_feature_sets(p, gen):
    features = GenomeDiagram.FeatureSet(name="set")
    given = [(str(gen.choice(["gene", "geneB", "CDS", "myCDS"])), int(gen.choice([1, -1]))) for _ in range(p.int(1, 8))]
    for kind, strand in given:
        features.add_feature(SeqFeature(SimpleLocation(0, 9, strand), type=kind), name=kind)
    attribute, value, how = p.pick([("name", "gene", None), ("name", "gene", "not"), ("name", "gene", "startswith"), ("name", "CDS", "like"), ("name", "^CDS", "like"), ("strand", -1, None), ("strand", 1, "not"), (None, None, None)])
    harness.code("features = GenomeDiagram.FeatureSet()", f"for kind, strand in {given}:", "    features.add_feature(SeqFeature(SimpleLocation(0, 9, strand), type=kind), name=kind)",
                 f"print([(x.name, x.strand) for x in features.get_features({attribute!r}, {value!r}, {how!r})])", imports=["from Bio.Graphics import GenomeDiagram", "from Bio.SeqFeature import SeqFeature, SimpleLocation"])
    test = {None: lambda x: x == value, "not": lambda x: x != value, "startswith": lambda x: x.startswith(value), "like": lambda x: value.strip("^") in x and (value[0] != "^" or x.startswith(value[1:]))}[how]
    want = [x for x in given if attribute is None or test(x[attribute == "strand"])]
    same([(x.name, x.strand) for x in features.get_features(attribute, value, how)], want, f"get_features selects other features (comparator {how})", "get_features", WHY)


def mode_xml_sequence(p, gen):
    record = records(p, gen, 1, 1)[0]
    molecule = p.pick(["DNA", "RNA", "protein", None])
    if molecule:
        record.annotations["molecule_type"] = molecule
    extra = {}
    if p.bool():
        extra["location"] = "chr1:1-20"
    if p.bool():
        extra["uri"] = {"value": "http://example.org/1", "desc": "entry", "type": "source"}
    if p.bool():
        extra["annotations"] = [{"ref": f"GO:{i:07d}", "source": "UniProt", "confidence": [0.5, "probability"],
                                 "properties": [{"value": "1200", "ref": "AFFY:expression", "applies_to": "annotation", "datatype": "xsd:double"}]} for i in range(p.int(1, 3))]
    record.annotations.update(extra)
    if p.bool():
        a = int(gen.integers(0, len(record)))
        record.features.append(SeqFeature(SimpleLocation(a, len(record)), id="BIR"))
    harness.code(f"record = SeqRecord(Seq({str(record.seq)!r}), id={record.id!r}, name={record.name!r}, description={record.description!r})", f"record.annotations.update({record.annotations!r})",
                 "back = PhyloXML.Sequence.from_seqrecord(record).to_seqrecord()", "print(back.id, back.name, back.description, back.seq, back.annotations)",
                 imports=["from Bio.Phylo import PhyloXML", "from Bio.Seq import Seq", "from Bio.SeqRecord import SeqRecord"])
    back = PhyloXML.Sequence.from_seqrecord(record).to_seqrecord()
    same((back.name, back.description, str(back.seq)), (record.name, record.description, str(record.seq)), "A record changes as a PhyloXML sequence", "xml sequence: names and letters", WHY)
    for key, value in extra.items():
        got = back.annotations.get(key)
        if isinstance(value, dict):
            got = {k: (got or {}).get(k) for k in value}
        elif isinstance(value, list):
            got = [{k: list(x.get(k) or []) if k == "confidence" else [{a: y.get(a) for a in value[0]["properties"][0]} for y in x.get(k) or []] if k == "properties" else x.get(k) for k in value[0]} for x in got or []]
        same(got, value, f"The annotation {key} changes as a PhyloXML sequence", f"xml sequence: {key}", WHY)
    same(back.id, record.id, "The id of a record changes as a PhyloXML sequence", "xml sequence: id", WHY)


def mode_disordered(p, gen):
    names = [str(x) for x in gen.permutation(list("ABCD"))[: p.int(2, 4)]]
    shares = [float(x) for x in gen.permutation([0.1, 0.2, 0.3, 0.4])[: len(names)]]
    gone = p.pick(names)
    left = [x for x in names if x != gone]
    if p.bool():
        atom = DisorderedAtom("CA")
        for name, share in zip(names, shares):
            atom.disordered_add(Atom("CA", np.zeros(3), 1.0, share, name, " CA ", 1, "C"))
        harness.code("atom = DisorderedAtom('CA')", f"for name, share in {list(zip(names, shares))}:", "    atom.disordered_add(Atom('CA', np.zeros(3), 1.0, share, name, ' CA ', 1, 'C'))", f"atom.disordered_remove({gone!r})",
                     "print(atom.disordered_get_id_list(), atom.get_altloc(), atom.get_occupancy())", imports=["import numpy as np", "from Bio.PDB.Atom import Atom, DisorderedAtom"])
        atom.disordered_remove(gone)
        same(sorted(atom.disordered_get_id_list()), sorted(left), "disordered_remove of an atom leaves other alternatives", "disordered atom: alternatives", WHY)
        harness.check(atom.get_altloc() in left, "The selected alternative of the atom is one that was removed", check="disordered atom: selected", expected=left, got=atom.get_altloc(), why=WHY)
    else:
        kinds = dict(zip(names, ["SER", "THR", "ALA", "GLY"]))
        residue = DisorderedResidue((" ", 1, " "))
        for name in names:
            residue.disordered_add(Residue((" ", 1, " "), kinds[name], " "))
        harness.code("residue = DisorderedResidue((' ', 1, ' '))", f"for name in {list(kinds.values())}:", "    residue.disordered_add(Residue((' ', 1, ' '), name, ' '))", f"residue.disordered_remove({kinds[gone]!r})",
                     "print(residue.disordered_get_id_list(), residue.get_resname())", imports=["from Bio.PDB.Residue import DisorderedResidue, Residue"])
        residue.disordered_remove(kinds[gone])
        want = sorted(kinds[x] for x in left)
        same(sorted(residue.disordered_get_id_list()), want, "disordered_remove of a residue leaves other alternatives", "disordered residue: alternatives", WHY)
        harness.check(residue.get_resname() in want, "The selected alternative of the residue is one that was removed", check="disordered residue: selected", expected=want, got=residue.get_resname(), why=WHY)


def mode_tables(p, gen):
    number, kind = p.pick(sorted(CodonTable.unambiguous_dna_by_id)), p.pick(["dna", "rna"])
    table = getattr(CodonTable, f"unambiguous_{kind}_by_id")[number]
    harness.code(f"print(CodonTable.unambiguous_{kind}_by_id[{number}])", imports=["from Bio.Data import CodonTable"])
    lines = [x.split("|") for x in str(table).splitlines() if x[2:3] == "|" and x[:1].strip()]
    bases, found = "TCAG" if kind == "dna" else "UCAG", {}
    for cells in lines:
        for cell in cells[1:5]:
            codon, *rest = cell.split() or [""]
            if len(codon) == 3 and set(codon) <= set(bases) and rest:
                found[codon] = (rest[0][:4] if rest[0].startswith("Stop") else rest[0][0], "(s)" in cell)
    want = {}
    for codon in map("".join, itertools.product(bases, repeat=3)):
        want[codon] = ("Stop" if codon in table.stop_codons else table.forward_table[codon], codon in table.start_codons and codon not in table.stop_codons)
    found = {k: (v[0], v[1] if k not in table.stop_codons else False) for k, v in found.items()}
    same(found, want, "The printed codon table gives another amino acid or start codon", "codon table: text", "People look up codons in this table.")


def mode_joined(p, gen):
    rows, parts = p.int(1, 4), []
    for _ in range(2):
        width = int(gen.integers(1, 30))
        text = ["".join(gen.choice(list("ACGT-"), width, p=[0.2, 0.2, 0.2, 0.2, 0.2])) for _ in range(rows - 1)] + ["".join(gen.choice(list("ACGT"), width))]
        sequences, coordinates = Alignment.parse_printed_alignment([x.encode() for x in text])
        part = Alignment([SeqRecord(Seq(x.decode()), id=f"s{i}", description="") for i, x in enumerate(sequences)], coordinates)
        part.annotations = {"tool": "test", "run": int(gen.integers(0, 2))}
        part.column_annotations = {"state": "".join(gen.choice(list("HE."), width)), "depth": [int(x) for x in gen.integers(0, 9, width)]}
        parts.append((text, part))
    (a, left), (b, right) = parts
    harness.note("left", a), harness.note("right", b)
    joined = left + right
    same([str(joined[i]) for i in range(rows)], [x + y for x, y in zip(a, b)], "Two alignments side by side have other rows", "joined: rows", WHY)
    same(joined.annotations, {k: v for k, v in left.annotations.items() if right.annotations[k] == v}, "Two alignments side by side keep other annotations than the common ones", "joined: annotations", WHY)
    same({k: list(v) for k, v in joined.column_annotations.items()}, {k: list(v) + list(right.column_annotations[k]) for k, v in left.column_annotations.items()}, "Two alignments side by side have other annotations of the columns", "joined: columns", WHY)
    total = len(a[0]) + len(b[0])
    pick = sorted(int(x) for x in gen.choice(total, int(gen.integers(1, total + 1)), replace=False))
    part = joined[:, pick]
    same([str(part[i]) for i in range(rows)], ["".join((x + y)[k] for k in pick) for x, y in zip(a, b)], "Chosen columns of an alignment have other letters", "columns: rows", WHY)
    same("".join(part.column_annotations["state"]), "".join(joined.column_annotations["state"][k] for k in pick), "Chosen columns of an alignment have the annotations of other columns", "columns: annotations", WHY)


def mode_positions(p, gen):
    numbers = sorted(int(x) for x in gen.choice(900, 3, replace=False) + 2)
    start = p.bool()
    move = -1 if start else 0
    a, b, c = (x + move for x in numbers)
    x, y, z = numbers
    pick = (min if start else max)((a, b, c))
    text, want = p.pick([("?", UnknownPosition()), (f"?{x}", UncertainPosition(a)), (f"<{x}", BeforePosition(a)), (f">{x}", AfterPosition(a)), (f"({x}.{y})", WithinPosition(a if start else b, a, b)),
                         (f"one-of({x},{y},{z})", OneOfPosition(pick, [a, b, c])), (str(x), a)])
    harness.code(f"position = Position.fromstring({text!r}, {move})", "print(repr(position))", imports=["from Bio.SeqFeature import Position"])
    got = Position.fromstring(text, move)
    shown = lambda v: (type(v).__name__ if isinstance(v, Position) and type(v).__name__ != "ExactPosition" else "exact", str(v) if isinstance(v, UnknownPosition) else int(v), str(v) if not isinstance(v, int) or "of" in str(v) or "." in str(v) else "")  # noqa: E731
    same(shown(got), shown(want), "A position is read as another position", "position: text", "Feature tables state inexact ends in this form.")


MODES = ["short_readers", "short_readers", "quality", "raw", "feature_sets", "xml_sequence", "disordered", "tables", "joined", "positions", "populations", "populations", "enzymes", "hits", "phylogeny", "phylogeny", "domains", "ambiguous", "stops"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
    shutil.rmtree(TMP, ignore_errors=True)
