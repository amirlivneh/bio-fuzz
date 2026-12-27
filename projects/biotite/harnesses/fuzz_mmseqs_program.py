#!/usr/bin/env python3
"""Fuzz the MMseqs2 functions of Biotite with the real ``mmseqs`` program (the target ``mmseqs`` uses a stand-in).

1. ``nucleotides``: a search of DNA reads in a contig gives an alignment for each read, as ``get_alignments`` promises
   for every sequence type.
2. ``two places``: a domain that occurs twice in a protein. With ``alt_ali`` MMseqs2 reports both places, and
   ``get_alignments`` must keep the best one.
3. ``known query``: an MSA of a query that is itself in the searched database, as for any search of a UniProt protein in
   UniProt. ``get_msa_from_database`` must read it.
"""

import random
import shutil
import warnings

import btgen

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.application.mmseqs as mmseqs
    import biotite.sequence as seq

warnings.filterwarnings("ignore")
btgen.use_ccd()
IMPORTS = ["import biotite.application.mmseqs as mmseqs", "import biotite.sequence as seq"]
SUMMARY = {
    "nucleotides": "get_alignments fails for every search of nucleotide sequences",
    "two places": "get_alignments keeps the worst alignment when MMseqs2 finds a query at several places of a target",
    "known query": "get_msa_from_database cannot read an MSA when the searched database contains the query",
}
WHY = {
    "nucleotides": "MMseqs2 writes the sequences of a nucleotide search only with --search-type 3. get_alignments asks for the sequences without this option, and its caller cannot add it. create_database_from_sequences and search accept nucleotide sequences.",
    "two places": "The result has one entry for each pair of query and target. MMseqs2 lists the alignments of a pair from best to worst, so each later one replaces a better one. There is no warning. This needs the search option alt_ali.",
    "known query": "The query is the first sequence of the MSA and also a hit with the same name. The reader of the MSA stores sequences by name and stops at the second one. A search of a UniProt protein in a UniProt database always gives such an MSA.",
}
AMINO = "ACDEFGHIKLMNPQRSTVWY"


def change(rng, text, letters, rate):
    """Replace some letters of a sequence."""
    return "".join(rng.choice(letters) if rng.random() < rate else letter for letter in text)


def test_one_input(data: bytes) -> None:
    if shutil.which("mmseqs") is None:
        return  # project.yaml installs the program
    p = harness.Params(data)
    part = p.pick(list(SUMMARY))
    # sequences that MMseqs2 finds again need to look like real ones, so a seed draws all letters
    rng = random.Random(p.int(0, 10**6))
    size = p.int(80, 160)
    lines = ["app = mmseqs.MMseqsApp()"]
    if part == "nucleotides":
        contig = "".join(rng.choice("ACGT") for _ in range(2000))
        reads = {}
        for k in range(p.int(1, 3)):
            start = rng.randrange(2000 - 3 * size)
            reads[f"read{k + 1}"] = change(rng, contig[start:start + 3 * size], "ACGT", 0.02)
        lines += [
            f"reads = {{name: seq.NucleotideSequence(text) for name, text in {reads!r}.items()}}",
            f"contig = seq.NucleotideSequence({contig!r})",
            "queries = mmseqs.create_database_from_sequences(app, reads)",
            "targets = mmseqs.create_database_from_sequences(app, {'contig': contig})",
            "hits = app.search(queries, targets, a=True, threads=1, k=9, search_type=mmseqs.SearchType.NUCLEOTIDE).result()",
            "found = sorted(query for query, target in mmseqs.get_alignments(app, hits, seq.NucleotideSequence))",
            "expected = sorted(set(mmseqs.get_alignment_table(app, hits, ['query'])['query']))",
        ]
    elif part == "two places":
        domain = "".join(rng.choice(AMINO) for _ in range(size))
        linker = "".join(rng.choice(AMINO) for _ in range(40))
        copies = [change(rng, domain, AMINO, 0.03), change(rng, domain, AMINO, 0.25)]
        target = linker.join(copies if p.bool() else copies[::-1])
        lines += [
            f"queries = mmseqs.create_database_from_sequences(app, {{'domain': {domain!r}}})",
            f"targets = mmseqs.create_database_from_sequences(app, {{'protein': {target!r}}})",
            "hits = app.search(queries, targets, a=True, threads=1, prefilter_mode=2, alt_ali=3).result()",
            "table = mmseqs.get_alignment_table(app, hits, ['tstart', 'evalue'])",
            "alignment = mmseqs.get_alignments(app, hits)[('domain', 'protein')]",
            "found = int(alignment.trace[0, 1])  # where the alignment starts in the protein",
            "expected = min((float(evalue), int(start) - 1) for evalue, start in zip(table['evalue'], table['tstart']))[1]",
        ]
    else:
        query = "".join(rng.choice(AMINO) for _ in range(size))
        targets = {"P0CG47": query, **{f"P{k + 10000}": change(rng, query, AMINO, 0.15) for k in range(p.int(1, 4))}}
        lines += [
            f"queries = mmseqs.create_database_from_sequences(app, {{'P0CG47': {query!r}}})",
            f"targets = mmseqs.create_database_from_sequences(app, {targets!r})",
            "hits = app.search(queries, targets, a=True, threads=1, prefilter_mode=2).result()",
            "alignments = app.result_to_msa(hits, msa_format_mode=mmseqs.MSAFormatMode.A3M, threads=1).result()",
            "found = list(mmseqs.get_msa_from_database(app, alignments))",
            "expected = ['P0CG47']",
        ]
    harness.feature("mmseqs program", part)
    harness.code(*lines, imports=IMPORTS)
    space = {"mmseqs": mmseqs, "seq": seq}
    try:
        exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    except Exception as error:  # noqa: BLE001 -- each of these steps must work, and the check names the error
        if "hits" not in space:
            raise
        space["found"], space["expected"] = f"{type(error).__name__}: {error}", "a result"
    harness.check(space["found"] == space["expected"], SUMMARY[part], check=f"mmseqs program: {part}", expected=space["expected"], got=space["found"], why=WHY[part], priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(SUMMARY), per=4))
