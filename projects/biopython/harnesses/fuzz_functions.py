#!/usr/bin/env python3
"""Fuzz public Biopython functions that no other target calls by name.

1. ``populations``: removing a population or a locus from a GenePop file gives the same genotypes as doing it in memory.
2. ``enzymes``: the relation of two restriction enzymes follows from their sites and cut positions.
3. ``hits``: ``QueryResult.absorb`` joins the alignments of a hit that is already there and appends a new hit.
4. ``phylogeny``: a tree and each of its clades keep names, lengths and order as ``PhyloXML`` objects.
5. ``domains``: a sequence feature keeps its place as a ``PhyloXML`` protein domain.
6. ``ambiguous``: an ambiguous codon has an amino acid exactly when all its codons have that amino acid.
7. ``stops``: ``list_ambiguous_codons`` adds exactly the ambiguous codons that stand for stop codons only.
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
    from Bio import Phylo
    from Bio.Data import CodonTable
    from Bio.Data.IUPACData import ambiguous_dna_values
    from Bio.Phylo import PhyloXML
    from Bio.PopGen import GenePop
    from Bio.PopGen.GenePop import FileParser
    from Bio.Restriction import AllEnzymes
    from Bio.SearchIO import HSP, Hit, HSPFragment, QueryResult
    from Bio.SeqFeature import SeqFeature, SimpleLocation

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


MODES = ["populations", "populations", "enzymes", "hits", "phylogeny", "phylogeny", "domains", "ambiguous", "stops"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
    shutil.rmtree(TMP, ignore_errors=True)
