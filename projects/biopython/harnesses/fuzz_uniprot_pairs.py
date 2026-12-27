#!/usr/bin/env python3
"""Fuzz the two UniProt readers of ``Bio.SeqIO`` with one protein in both formats.

UniProt offers each entry as text (format ``swiss``) and as XML (format ``uniprot-xml``). A feature has an exact position, an
open end (``<1``), an unknown end (``?``), or a position in another isoform (``P12345-2:17``). Both readers must give the same
sequence and the same places. A feature of another isoform must name that isoform, because its number counts other letters.
"""

import io
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import SeqIO

warnings.filterwarnings("ignore")
KINDS = ["exact", "one residue", "open start", "open end", "unknown start", "unknown end", "isoform"]
XML = {"CHAIN": "chain", "VARIANT": "sequence variant", "CONFLICT": "sequence conflict", "HELIX": "helix", "SIGNAL": "signal peptide"}
WHY = "Both files describe the same protein. A feature at the wrong place marks another residue."


def end(name, number, status):
    return f'<{name} status="unknown"/>' if status == "unknown" else f'<{name} position="{number}"' + (f' status="{status}"/>' if status else "/>")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    length = p.int(20, 130)
    sequence = "".join(p.pick("ACDEFGHIKLMNPQRSTVWY") for _ in range(length))
    lines, tags, want, kinds = [], [], [], []
    for _ in range(p.int(1, 4)):
        kind, key = p.pick(KINDS), p.pick(sorted(XML))
        a = p.int(1, length - 1)
        b = a if kind == "one residue" else p.int(a + 1, length)
        a = 1 if kind == "open start" else a
        b = length if kind == "open end" else b
        isoform = f"P12345-{p.int(2, 9)}" if kind == "isoform" else ""
        left = {"open start": f"<{a}", "unknown start": "?"}.get(kind, str(a))
        right = {"open end": f">{b}", "unknown end": "?"}.get(kind, str(b))
        place = left if kind == "one residue" else f"{left}..{right}"
        lines.append(f'FT   {key:<16}{isoform + ":" if isoform else ""}{place}\nFT                   /note="Note"\n')
        begin = end("begin", a, {"open start": "less than", "unknown start": "unknown"}.get(kind, ""))
        stop = end("end", b, {"open end": "greater than", "unknown end": "unknown"}.get(kind, ""))
        inside = f'<position position="{a}"/>' if kind == "one residue" else begin + stop
        named = f' sequence="{isoform}"' if isoform else ""
        tags.append(f'<feature type="{XML[key]}" description="Note"><location{named}>{inside}</location></feature>')
        unknown = "UnknownPosition()"
        want.append((isoform or None, unknown if left == "?" else left.replace(str(a), str(a - 1)), unknown if right == "?" else right))
        kinds.append(kind)
    blocks = "".join("     " + " ".join(sequence[i + k : i + k + 10] for k in range(0, 60, 10)).rstrip() + "\n" for i in range(0, length, 60))
    text = (f"ID   TEST_HUMAN              Reviewed;         {length} AA.\nAC   P12345;\nDT   21-JUL-1986, integrated into UniProtKB/Swiss-Prot.\nDT   23-JAN-2007, sequence version 2.\nDT   28-JAN-2026, entry version 199.\n"
            f"DE   RecName: Full=Test protein;\nGN   Name=TEST;\nOS   Homo sapiens (Human).\nOC   Eukaryota; Metazoa.\nOX   NCBI_TaxID=9606;\nPE   1: Evidence at protein level;\n{''.join(lines)}"
            f"SQ   SEQUENCE   {length} AA;  11111 MW;  15E13666573BBBAE CRC64;\n{blocks}//\n")
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<uniprot xmlns="http://uniprot.org/uniprot">\n<entry dataset="Swiss-Prot" created="1986-07-21" modified="2026-01-28" version="199">\n<accession>P12345</accession>\n<name>TEST_HUMAN</name>\n'
           '<protein><recommendedName><fullName>Test protein</fullName></recommendedName></protein>\n<organism><name type="scientific">Homo sapiens</name><dbReference type="NCBI Taxonomy" id="9606"/></organism>\n'
           + "\n".join(tags) + f'\n<sequence length="{length}" mass="11111" checksum="15E13666573BBBAE" modified="2007-01-23" version="2">{sequence}</sequence>\n</entry>\n</uniprot>\n')
    harness.feature("uniprot pairs", sorted(set(kinds)))
    harness.attach("P12345.txt", text)
    harness.attach("P12345.xml", xml)
    form = p.pick(["swiss", "uniprot-xml"])
    opened = f"io.StringIO({text!r})" if form == "swiss" else f"io.BytesIO({xml!r}.encode())"
    harness.code(f"record = SeqIO.read({opened}, {form!r})", "found = [(f.location.ref, str(f.location.start), str(f.location.end)) for f in record.features]", f"expected = {want!r}  # isoform, start, end", imports=["import io", "from Bio import SeqIO"])
    record = SeqIO.read(io.StringIO(text) if form == "swiss" else io.BytesIO(xml.encode()), form)
    harness.check(str(record.seq) == sequence and record.id == "P12345", f"The {form} reader gives another sequence than the entry holds", check=f"uniprot pairs: {form} sequence", expected=sequence, got=str(record.seq), why=WHY, priority=harness.HIGH)
    got = [(f.location.ref, str(f.location.start), str(f.location.end)) for f in record.features]
    harness.check([g[1:] for g in got] == [w[1:] for w in want], f"The {form} reader gives a feature another place than the entry", check=f"uniprot pairs: {form} places", expected=want, got=got, why=WHY, priority=harness.HIGH)
    harness.check(got == want, f"The {form} reader puts a feature of another isoform on the canonical sequence", check=f"uniprot pairs: {form} isoform", expected=want, got=got, why=WHY, priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=12))
