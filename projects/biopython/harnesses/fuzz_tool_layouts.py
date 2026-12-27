#!/usr/bin/env python3
"""Fuzz the alignment readers of Biopython with the layouts that other programs write.

Biopython's writers use one layout for each format, so reading its own files leaves the other layouts untested. HMMER and
Infernal wrap Stockholm files, RAxML and PhyML use relaxed PHYLIP names, PAUP interleaves Nexus matrices, and Clustal Omega
and MUSCLE have their own first lines. ``Bio.AlignIO`` and ``Bio.Align`` must read the names and rows that the file holds.
"""

import io
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Align, AlignIO

warnings.filterwarnings("ignore")
IMPORTS = ["import io", "from Bio import Align, AlignIO"]
WHY = "The user gets other sequences than the program wrote, or cannot read its file."
NAMES = ["seq1", "HBA_HUMAN", "P69905", "Mus_musculus", "sp|P02042|HBD", "contig_12", "AB001721.1", "t7"]


def blocks(rows, width):
    return [[row[i : i + width] for row in rows] for i in range(0, len(rows[0]), width)]


def tens(text):
    return " ".join(text[i : i + 10] for i in range(0, len(text), 10))


def stockholm(p, names, rows, width):
    column = p.bool()
    parts = []
    for block in blocks(rows, width):
        lines = [f"{n:<16} {r}" for n, r in zip(names, block)]
        parts.append("\n".join(lines + ([f"{'#=GC RF':<16} {'x' * len(block[0])}"] if column else [])))
    return "# STOCKHOLM 1.0\n\n" + "\n\n".join(parts) + "\n//\n"


def clustal(p, names, rows, width):
    first = p.pick(["CLUSTAL O(1.2.4) multiple sequence alignment", "CLUSTAL W (1.83) multiple sequence alignment", "MUSCLE (3.8) multiple sequence alignment", "CLUSTAL X (2.1) multiple sequence alignment"])
    counts, stars = p.bool(), p.bool()
    seen, parts = [0] * len(rows), []
    for block in blocks(rows, min(width, 60)):
        lines = []
        for i, (n, r) in enumerate(zip(names, block)):
            seen[i] += len(r.replace("-", ""))
            lines.append(f"{n:<20}{r}" + (f" {seen[i]}" if counts else ""))
        lines.append(" " * 20 + "".join("*" if len(set(c)) == 1 and c[0] != "-" else " " for c in zip(*block)) if stars else "")
        parts.append("\n".join(lines))
    return first + "\n\n\n" + "\n\n".join(parts) + "\n"


def phylip(p, names, rows, width):
    names = [n[:10] for n in names]
    groups = p.bool()
    parts = []
    for k, block in enumerate(blocks(rows, width)):
        parts.append("\n".join((f"{n:<10}" if k == 0 else "") + (tens(r) if groups else r) for n, r in zip(names, block)))
    return f" {len(rows)} {len(rows[0])}\n" + "\n\n".join(parts) + "\n"


def relaxed(p, names, rows, width):
    parts = ["\n".join((f"{n}  " if k == 0 else "") + r for n, r in zip(names, block)) for k, block in enumerate(blocks(rows, width))]
    return f"{len(rows)} {len(rows[0])}\n" + "\n\n".join(parts) + "\n"


def nexus(p, names, rows, width):
    parts = ["\n".join(f"{n:<16} {r}" for n, r in zip(names, block)) for block in blocks(rows, width)]
    wrapped = "interleave=yes " if len(parts) > 1 else ""
    return f"#NEXUS\nbegin data;\n  dimensions ntax={len(rows)} nchar={len(rows[0])};\n  format datatype=dna missing=? gap=- {wrapped};\n  matrix\n" + "\n\n".join(parts) + "\n;\nend;\n"


def fasta(p, names, rows, width):
    return "".join(f">{n}\n" + "\n".join(r[i : i + width] for i in range(0, len(r), width)) + "\n" for n, r in zip(names, rows))


# name: (the text, the format of AlignIO, the format of Bio.Align)
LAYOUTS = {
    "Stockholm": (stockholm, "stockholm", "stockholm"), "Clustal": (clustal, "clustal", "clustal"), "PHYLIP": (phylip, "phylip", "phylip"),
    "relaxed PHYLIP": (relaxed, "phylip-relaxed", ""), "Nexus": (nexus, "nexus", "nexus"), "FASTA": (fasta, "fasta", "fasta"),
}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    layout = p.pick(list(LAYOUTS))
    write, old, new = LAYOUTS[layout]
    n, columns, width, module = p.int(2, 5), p.int(20, 130), p.pick([50, 60, 200]), p.pick(["AlignIO", "Align"])
    if layout == "relaxed PHYLIP":
        module = "AlignIO"  # Bio.Align has only the strict format, with 10 letters for each name
    start = p.int(0, 7)
    names = (NAMES[start:] + NAMES[:start])[:n]
    rows = ["".join(p.pick("ACGTACGTACG-") for _ in range(columns)) for _ in range(n)]
    rows = ["A" + r[1:-1] + "C" for r in rows]  # every row has letters
    rows[0] = rows[0].replace("-", "G")  # no column has only gaps
    text = write(p, names, rows, width)
    names = [name[:10] for name in names] if layout == "PHYLIP" else names
    wrapped = columns > (min(width, 60) if layout == "Clustal" else width)
    whole = text
    if p.int(0, 3) == 3:  # editors and web forms often remove blank lines at the end of a file
        text = text.rstrip("\n") + "\n"
    stripped = text != whole
    harness.feature("tool layouts", layout, module, wrapped, stripped)
    harness.attach("alignment.txt", text)
    lines = [f"text = {text!r}", f"alignment = {module}.read(io.StringIO(text), {(old if module == 'AlignIO' else new)!r})"]
    lines.append("rows = [(r.id, str(r.seq)) for r in alignment]" if module == "AlignIO" else "rows = [(r.id, alignment[i]) for i, r in enumerate(alignment.sequences)]")
    harness.code(*lines, imports=IMPORTS)
    space = {"io": io, "Align": Align, "AlignIO": AlignIO}
    check = f"tool layouts: {module} reads {'wrapped ' if wrapped else ''}{layout}{' without a last blank line' if stripped else ''}"
    want = list(zip(names, rows))
    try:
        exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    except Exception as e:  # noqa: BLE001 -- the file is valid, so any error is a finding
        harness.check(False, f"Bio.{module} cannot read a {'wrapped ' if wrapped else ''}{layout} file", check=check, expected=want, got=repr(e)[:200], why=WHY, priority=harness.MID if stripped else harness.HIGH)
    harness.check(space["rows"] == want, f"Bio.{module} reads other rows from a {'wrapped ' if wrapped else ''}{layout} file", check=check, expected=want, got=space["rows"], why=WHY, priority=harness.MID if stripped else harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(LAYOUTS), per=12))
