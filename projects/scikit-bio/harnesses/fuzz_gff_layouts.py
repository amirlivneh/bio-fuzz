#!/usr/bin/env python3
"""Fuzz the GFF3 reader of scikit-bio with the layouts that annotation programs write.

NCBI adds ``#!`` lines, Ensembl separates genes with ``###``, Prokka appends the sequence after ``##FASTA``, MAKER and
AUGUSTUS end the attributes with a semicolon, and simple tools write ``.`` for a feature without attributes. A comma or a
semicolon in a note is written as ``%2C`` or ``%3B``. The reader must return the features that the file holds.
"""

import io

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio.metadata import IntervalMetadata

IMPORTS = ["import io", "from skbio.metadata import IntervalMetadata"]
WHY = "GFF3 is the standard format for genome annotations, so users read files of many programs."
NOTES = ["DNA polymerase III, alpha subunit", "similar to E. coli; partial", "Zn(2+) binding", "kinase", "50% identity", "bla=TEM-1"]
ESCAPES = str.maketrans({"%": "%25", ";": "%3B", "=": "%3D", "&": "%26", ",": "%2C"})


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    layout = p.pick(["plain", "notes", "trailing semicolon", "no attributes", "NCBI", "Ensembl", "Prokka"])
    lines, expected = ["##gff-version 3"], []
    if layout == "NCBI":
        lines += ["#!gff-spec-version 1.21", "#!processor NCBI annotwriter", "##sequence-region chr1 1 5000", "##species https://www.ncbi.nlm.nih.gov/Taxonomy/Browser/wwwtax.cgi?id=562"]
    elif layout != "plain":
        lines += ["##sequence-region chr1 1 5000"]
    start = 1
    for i in range(p.int(1, 5)):
        start += p.int(1, 200)
        end = start + 3 * p.int(1, 200) - 1
        kind, strand = p.pick(["gene", "CDS", "tRNA", "repeat_region"]), p.pick("+-")
        phase = p.pick("012") if kind == "CDS" else "."
        fields = {"ID": f"{kind}{i}", "product": p.pick(NOTES if layout == "notes" else ["kinase", "hypothetical protein"])}
        if layout == "no attributes" and p.bool():
            fields = {}
        text = ";".join(f"{k}={v.translate(ESCAPES)}" for k, v in fields.items()) or "."
        lines.append("\t".join(["chr1", p.pick(["Prodigal:2.6", "maker", "RefSeq"]), kind, str(start), str(end), p.pick([".", "0.98"]), strand, phase, text + (";" if layout == "trailing semicolon" else "")]))
        if layout == "Ensembl":
            lines.append("###")
        expected.append((start, end, kind, strand, fields))
    if layout == "Prokka":
        lines += ["##FASTA", ">chr1", "ACGTACGTAC" * 6, "ACGT"]
    text = "\n".join(lines) + "\n"
    harness.feature("gff layouts", layout, len(expected))
    harness.attach("annotation.gff3", text)
    code = [f"text = {text!r}", "annotation = IntervalMetadata.read(io.StringIO(text), format='gff3', seq_id='chr1')",
            "columns = ('source', 'type', 'score', 'strand', 'phase')",
            "features = [(i.bounds[0][0] + 1, i.bounds[0][1], i.metadata['type'], i.metadata['strand'], {k: v for k, v in i.metadata.items() if k not in columns}) for i in annotation._intervals]"]
    harness.code(*code, imports=IMPORTS)
    space = {"io": io, "IntervalMetadata": IntervalMetadata}
    check = f"gff layouts: {layout}"
    try:
        exec("\n".join(code), space)  # noqa: S102 -- source from the lines above
    except Exception as e:  # noqa: BLE001 -- the file is valid, so any error is a finding
        harness.check(False, f"scikit-bio cannot read a GFF3 file ({layout})", check=check, expected=expected, got=repr(e)[:200], why=WHY, priority=harness.HIGH)
    harness.check(space["features"] == expected, f"scikit-bio reads other features from a GFF3 file ({layout})", check=check, expected=expected, got=space["features"], why=WHY, priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(7, per=6))
