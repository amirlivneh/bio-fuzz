#!/usr/bin/env python3
"""Fuzz the readers of search results with the output of Infernal, BLAST+ and EMBOSS for ordinary searches.

- Infernal ``cmsearch`` text and tables in ``Bio.SearchIO``: the start and end of a hit cut the found letters out of the
  sequence, as the documentation of ``Bio.SearchIO`` promises for every format.
- BLAST+ ``-outfmt 16`` (one XML file for all queries) in ``Bio.Blast``: every query is there,
  also a query without hits.
- EMBOSS ``needle`` in ``Bio.Align``: every alignment can be read, also one whose first line has a single letter.
"""

import io
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Align, Blast, SearchIO

warnings.filterwarnings("ignore")
IMPORTS = ["import io", "from Bio import Align, Blast, SearchIO"]
SUMMARY = {
    "infernal text": "Bio.SearchIO gives start positions that are one too high for Infernal text output",
    "infernal table": "Bio.SearchIO gives start positions that are one too high for Infernal tables",
    "blast xml2": "Bio.Blast drops queries when one BLAST+ XML file (-outfmt 16) has several queries",
    "blast xml2 without hits": "Bio.Blast cannot read a BLAST+ XML file (-outfmt 16) in which a query has no hits",
    "needle": "Bio.Align cannot read an EMBOSS needle alignment whose first line has one letter of a sequence",
}
WHY = {
    "infernal text": "The documentation of Bio.SearchIO says that positions count from zero and exclude the end, for all formats, so that they cut the hit out of the sequence. The Infernal parsers keep the first position of the file, which counts from one. Every hit loses its first letter without a warning.",
    "blast xml2": "BLAST+ writes one BlastOutput2 element for each query. At each new element the parser empties the list of finished results, so queries disappear without a warning. For many files only the last query is left.",
    "blast xml2 without hits": "BLAST+ writes <message>No hits found</message> for a query without hits, which is an ordinary result. The parser does not know this element and stops with a ValueError, so the results of all other queries are lost too. It knows the same message in the older format (-outfmt 5).",
    "needle": "The parser takes a line with equal start and end positions for a line on the reverse strand. The next line then fails with an AssertionError. The default output of needle for a short and a long protein can start like this.",
}
WHY["infernal table"] = WHY["infernal text"]
OTHER = str.maketrans("ACGT", "TGCA")
STATS = "<stat><Statistics><db-num>1</db-num><db-len>300000</db-len><hsp-len>19</hsp-len><eff-space>175188904</eff-space><kappa>0.46</kappa><lambda>1.28</lambda><entropy>0.85</entropy></Statistics></stat>"


def dna_of(p, length):
    """Give a random DNA sequence."""
    return "".join(p.pick("ACGT") for _ in range(length))


def infernal(p, table):
    """Write what cmsearch prints for hits of one model in one sequence."""
    genome = dna_of(p, 40) + dna_of(p, 50) * 6
    size = p.int(20, 60)
    hits = []
    for _ in range(p.int(1, 3)):
        start, strand = p.int(0, len(genome) - size), p.pick("+-")
        letters = genome[start:start + size]
        letters = letters if strand == "+" else letters.translate(OTHER)[::-1]
        first, last = (start + 1, start + size) if strand == "+" else (start + size, start + 1)
        hits.append((first, last, strand, letters))
    if table:
        text = "#target name         accession query name           accession mdl mdl from   mdl to seq from   seq to strand trunc pass   gc  bias  score   E-value inc description of target\n"
        text += "#------------------- --------- -------------------- --------- --- -------- -------- -------- -------- ------ ----- ---- ---- ----- ------ --------- --- ---------------------\n"
        for first, last, strand, _ in hits:
            text += f"chr1                 -         tRNA                 RF00005    cm {1:>8} {size:>8} {first:>8} {last:>8}      {strand}    no    1 0.51   0.0   71.8   1.1e-16 !   -\n"
        text += "#\n# Program:         cmsearch\n# Version:         1.1.5 (Sep 2023)\n# [ok]\n"
    else:
        text = "# cmsearch :: search CM(s) against a sequence database\n# INFERNAL 1.1.5 (Sep 2023)\n" + "# " + "- " * 36 + "\n# query CM file:                         tRNA.cm\n# target sequence database:              chr1.fa\n" + "# " + "- " * 36 + "\n\n"
        text += f"Query:       tRNA  [CLEN={size}]\nAccession:   RF00005\nDescription: tRNA\nHit scores:\n rank     E-value  score  bias  sequence start    end   mdl trunc   gc  description\n ----   --------- ------ -----  -------- ------ ------   --- ----- ----  -----------\n"
        for k, (first, last, strand, _) in enumerate(hits):
            text += f"  ({k + 1}) !   1.1e-16   71.8   0.0  chr1     {first:>6} {last:>6} {strand}  cm    no 0.51  -\n"
        text += "\n\nHit alignments:\n"
        for k, (first, last, strand, letters) in enumerate(hits):
            rna = letters.replace("T", "U")
            text += ">> chr1  \n rank     E-value  score  bias mdl mdl from   mdl to       seq from      seq to       acc trunc   gc\n ----   --------- ------ ----- --- -------- --------    ----------- -----------      ---- ----- ----\n"
            text += f"  ({k + 1}) !   1.1e-16   71.8   0.0  cm {1:>8} {size:>8} [] {first:>11} {last:>11} {strand} .. 1.00    no 0.51\n\n"
            text += f"{'':19}{'':{size}} NC\n{'':19}{':' * size} CS\n{'tRNA':>10} {1:>7} {rna.lower()} {size:<5}\n{'':19}{rna}\n{'chr1':>10} {first:>7} {rna} {last:<5}\n{'':19}{'*' * size} PP\n\n"
        text += "\n\nInternal CM pipeline statistics summary:\n----------------------------------------\n//\n[ok]\n"
    lines = [
        f"genome = {genome!r}",
        f"text = {text!r}",
        f"result = SearchIO.read(io.StringIO(text), {'infernal-tab' if table else 'infernal-text'!r})",
        "places = [(hsp.hit_start, hsp.hit_end, hsp.hit_strand) for hsp in result.hsps]",
        "found = [genome[start:end] for start, end, strand in places]",
        f"expected = {[genome[min(a, b) - 1:max(a, b)] for a, b, _, _ in hits]!r}",
    ]
    return text, lines


def blast(p, empty):
    """Write what BLAST+ writes with -outfmt 16, for several queries with hits or for one query without hits."""
    names, parts = [], []
    for k in range(1 if empty else p.int(1, 6)):
        names.append(f"read{k + 1}")
        hits = ""
        for j in range(0 if empty else p.int(1, 4)):
            dna = dna_of(p, 8) * p.int(4, 60)
            size, start = len(dna), p.int(1, 5000)
            hits += (
                f"<Hit><num>{j + 1}</num><description><HitDescr><id>contig{j + 1}</id><accession>contig{j + 1}</accession><title>contig</title></HitDescr></description><len>9000</len><hsps><Hsp><num>1</num><bit-score>{size * 1.8:.3f}</bit-score><score>{size}</score><evalue>1e-20</evalue><identity>{size}</identity>"
                f"<query-from>1</query-from><query-to>{size}</query-to><query-strand>Plus</query-strand><hit-from>{start}</hit-from><hit-to>{start + size - 1}</hit-to><hit-strand>Plus</hit-strand><align-len>{size}</align-len><gaps>0</gaps><qseq>{dna}</qseq><hseq>{dna}</hseq><midline>{'|' * size}</midline></Hsp></hsps></Hit>"
            )
        parts.append(
            '<BlastOutput2><report><Report><program>blastn</program><version>BLASTN 2.12.0+</version><reference>Zheng Zhang et al. (2000), J Comput Biol 2000; 7(1-2):203-14.</reference><search-target><Target><db>contigs</db></Target></search-target>'
            '<params><Parameters><expect>10</expect><sc-match>1</sc-match><sc-mismatch>-2</sc-mismatch><gap-open>0</gap-open><gap-extend>0</gap-extend><filter>L;m;</filter></Parameters></params>'
            f"<results><Results><search><Search><query-id>Query_{k + 1}</query-id><query-title>{names[-1]}</query-title><query-len>600</query-len><hits>{hits}</hits>{STATS}{'' if hits else '<message>No hits found</message>'}</Search></search></Results></results></Report></report></BlastOutput2>"
        )
    text = '<?xml version="1.0"?>\n<BlastXML2\n    xmlns="http://www.ncbi.nlm.nih.gov"\n    xmlns:xs="http://www.w3.org/2001/XMLSchema-instance"\n    xs:schemaLocation="http://www.ncbi.nlm.nih.gov http://www.ncbi.nlm.nih.gov/data_specs/schema_alt/NCBI_BlastOutput2.xsd"\n>\n'
    text += "\n".join(parts).replace("><", ">\n<") + "\n</BlastXML2>\n"
    lines = [f"text = {text.encode()!r}", "found = [record.query.description for record in Blast.parse(io.BytesIO(text))]", f"expected = {names!r}"]
    return text, lines


def needle(p):
    """Write what EMBOSS needle writes for a short and a long protein."""
    before, inside, after = p.int(40, 60), p.int(10, 80), p.int(0, 70)
    first = p.int(1, 3)
    before = max(0, 50 - first) if p.bool() else before
    query = "".join(p.pick("ACDEFGHIKLMNPQRSTVWY") for _ in range(inside))
    target = "".join(p.pick("ACDEFGHIKLMNPQRSTVWY") for _ in range(before + inside + after))
    if before >= 50:
        before = 49  # the program numbers a first line without letters in its own way
        target = target[:before + inside + after]
    rows = ["-" * before + query + "-" * (len(target) - before - inside), target]
    size = len(target)
    text = f"########################################\n# Program: needle\n# Align_format: srspair\n# Report_file: out.needle\n########################################\n\n#=======================================\n#\n# Aligned_sequences: 2\n# 1: SHORT\n# 2: LONG\n# Matrix: EBLOSUM62\n# Gap_penalty: 10.0\n# Extend_penalty: 0.5\n#\n# Length: {size}\n"
    same = sum(a == b for a, b in zip(*rows))
    gaps = size - inside
    text += f"# Identity:   {same:>5}/{size} ({100 * same / size:4.1f}%)\n# Similarity: {same:>5}/{size} ({100 * same / size:4.1f}%)\n# Gaps:       {gaps:>5}/{size} ({100 * gaps / size:4.1f}%)\n# Score: 40.5\n# \n#\n#=======================================\n\n"
    done = [0, 0]
    for k in range(0, size, 50):
        part = []
        for i, name in enumerate(("SHORT", "LONG")):
            row = rows[i][k:k + 50]
            count = len(row.replace("-", ""))
            start = done[i] + 1 if count else done[i]
            done[i] += count
            part.append(f"{name:<13}{start:>7} {row} {done[i]:>6}")
        marks = "".join("|" if a == b else " " for a, b in zip(rows[0][k:k + 50], rows[1][k:k + 50]))
        text += f"{part[0]}\n{'':21}{marks}\n{part[1]}\n\n"
    text += "\n#---------------------------------------\n#---------------------------------------\n"
    lines = [f"text = {text!r}", "alignment = Align.read(io.StringIO(text), 'emboss')", "found = [alignment[0], alignment[1]]", f"expected = {rows!r}"]
    return text, lines


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    part = p.pick(list(SUMMARY))
    if part.startswith("infernal"):
        text, lines = infernal(p, part == "infernal table")
    else:
        text, lines = needle(p) if part == "needle" else blast(p, part != "blast xml2")
    harness.feature("search outputs", part)
    harness.attach("output.xml" if part.startswith("blast") else "output.txt", text)
    harness.code(*lines, imports=IMPORTS)
    space = {"io": io, "Align": Align, "Blast": Blast, "SearchIO": SearchIO}
    try:
        exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    except (AssertionError, ValueError) as error:
        space["found"], space["expected"] = f"{type(error).__name__}: {error}", "the content of the file"
    harness.check(space["found"] == space["expected"], SUMMARY[part], check=f"search outputs: {part}", expected=space["expected"], got=space["found"], why=WHY[part], priority=harness.MID if part == "needle" else harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(SUMMARY), per=16))
