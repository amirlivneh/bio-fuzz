#!/usr/bin/env python3
"""Fuzz ``Bio.SeqIO`` with the headers of GenBank and EMBL entries as the databases write them.

Public entries have secondary accession numbers (J02459 replaces M17233 and three others), references to several ranges
(K03455) and names of several words in the lineage (FR798975). The harness writes the text of such an entry, reads it,
writes it with ``Bio.SeqIO`` and reads the result. The header must stay the same.
"""

import io
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import SeqIO

warnings.filterwarnings("ignore")
IMPORTS = ["import io", "from Bio import SeqIO"]
SUMMARY = {
    "accessions": "Bio.SeqIO writes only the first accession number of a record",
    "taxonomy": "Bio.SeqIO breaks a name of the lineage into two names when it writes an EMBL file",
    "references": "Bio.SeqIO drops the places of a reference that has several ranges",
}
WHY = {
    "accessions": "Papers and older databases cite the secondary numbers. The reader stores the list as \"accessions\", but the writer looks for \"accession\", so the numbers are lost without a warning.",
    "taxonomy": "The writer breaks the line inside a name such as \"Leishmania braziliensis species complex\". The databases break it after a semicolon.",
    "references": "The reader gives all ranges of a reference, and the writer keeps them only if there is one range. There is no warning.",
}
LINEAGE = ["Eukaryota", "Discoba", "Euglenozoa", "Kinetoplastea", "Metakinetoplastina", "Trypanosomatida", "Trypanosomatidae", "Leishmaniinae", "Leishmania", "Leishmania braziliensis species complex"]
BACTERIA = ["Bacteria", "Bacillati", "Bacillota", "Bacilli", "Bacillales", "Bacillaceae", "Bacillus", "Bacillus cereus group"]


def lines_of(items, first, rest, between, end, width):
    """Put items on lines that break only between two items, as the databases do."""
    lines = [first]
    for k, item in enumerate(items):
        word = item + (between if k < len(items) - 1 else end)
        if len(lines[-1]) + len(word) > width and lines[-1] not in (first, rest):
            lines[-1] = lines[-1].rstrip()
            lines.append(rest)
        lines[-1] += word + " "
    return "\n".join([*lines[:-1], lines[-1].rstrip()]) + "\n"


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    part = p.pick(list(SUMMARY))
    style = p.pick(["gb", "embl"])
    length = p.int(120, 400)
    dna = "".join(p.pick("ACGT") for _ in range(12)) * 40
    dna = dna[:length].lower()
    accessions = ["X56734"] + [f"{p.pick('MJKV')}{p.int(10000, 99999)}" for _ in range(p.int(1, 9) if part == "accessions" else 0)]
    accessions = list(dict.fromkeys(accessions))  # an entry lists each number once
    lineage = p.pick([LINEAGE, BACTERIA]) if part == "taxonomy" else ["Bacteria"]
    lineage = lineage[p.int(0, 3):]
    ranges = []
    for _ in range(p.int(1, 3) if part == "references" else 1):
        start = p.int(1, length - 20)
        ranges.append((start, start + p.int(1, 19)))
    if style == "gb":
        text = f"LOCUS       X56734                   {length:4d} bp    DNA     linear   BCT 19-NOV-1991\nDEFINITION  A test entry.\n"
        text += lines_of(accessions, "ACCESSION   ", " " * 12, "", "", 79) + "VERSION     X56734.1\nKEYWORDS    .\nSOURCE      Example\n  ORGANISM  Example\n"
        text += lines_of(lineage, " " * 12, " " * 12, ";", ".", 79)
        text += f"REFERENCE   1  (bases {'; '.join(f'{a} to {b}' for a, b in ranges)})\n  AUTHORS   Smith,J.\n  TITLE     A title\n  JOURNAL   Nature 1 (1), 1-2 (1991)\nFEATURES             Location/Qualifiers\nORIGIN\n"
        text += "".join(f"{k + 1:9d} {' '.join(dna[j:j + 10] for j in range(k, min(k + 60, length), 10))}\n" for k in range(0, length, 60)) + "//\n"
    else:
        text = f"ID   X56734; SV 1; linear; genomic DNA; STD; PRO; {length} BP.\nXX\n" + lines_of(accessions, "AC   ", "AC   ", ";", ";", 80) + "XX\nDE   A test entry\nXX\nKW   .\nXX\nOS   Example\n"
        text += lines_of(lineage, "OC   ", "OC   ", ";", ".", 80)
        text += f"XX\nRN   [1]\nRP   {', '.join(f'{a}-{b}' for a, b in ranges)}\nRA   Smith J.;\nRT   \"A title\";\nRL   Nature 1(1):1-2(1991).\nXX\n"
        text += f"SQ   Sequence {length} BP; {dna.count('a')} A; {dna.count('c')} C; {dna.count('g')} G; {dna.count('t')} T; 0 other;\n"
        text += "".join(f"     {' '.join(dna[j:j + 10] for j in range(k, min(k + 60, length), 10)):<65}{min(k + 60, length):>10}\n" for k in range(0, length, 60)) + "//\n"
    value = {"accessions": "{}.annotations['accessions']", "taxonomy": "{}.annotations['taxonomy']", "references": "[(int(place.start), int(place.end)) for place in {}.annotations['references'][0].location]"}[part]
    lines = [
        f"text = {text!r}",
        f"record = SeqIO.read(io.StringIO(text), {style!r})",
        "output = io.StringIO()",
        f"SeqIO.write(record, output, {style!r})",
        f"again = SeqIO.read(io.StringIO(output.getvalue()), {style!r})",
        f"expected = {value.format('record')}",
        f"found = {value.format('again')}",
    ]
    harness.feature("insdc headers", part, style)
    harness.attach(f"entry.{style}", text)
    harness.code(*lines, imports=IMPORTS)
    space = {"io": io, "SeqIO": SeqIO}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    found, read = space["found"], space["expected"]
    truth = {"accessions": accessions, "taxonomy": lineage, "references": [(a - 1, b) for a, b in ranges]}[part]
    harness.check(read == truth, f"Bio.SeqIO reads other {part} than the entry has", check=f"insdc headers: read {part}", expected=truth, got=read, priority=harness.HIGH)
    harness.check(str(space["again"].seq).lower() == dna, "Bio.SeqIO changes the sequence when it writes an entry", check="insdc headers: sequence", expected=dna, got=str(space["again"].seq), priority=harness.HIGH)
    harness.check(found == read, SUMMARY[part], check=f"insdc headers: {part}", expected=read, got=found, why=WHY[part], priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(SUMMARY), per=16))
