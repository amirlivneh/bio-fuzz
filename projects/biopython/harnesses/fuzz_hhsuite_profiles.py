#!/usr/bin/env python3
"""Fuzz the readers of HH-suite results with alignments to profiles of protein families.

HHsearch writes lowercase letters and dots where a sequence has residues that its profile has no column for. Results
with Pfam families, or with any profile from ``hhmake -M 50``, often have such places. The harness writes a result file
in the layout of HH-suite 3 and compares the aligned sequences that ``Bio.SearchIO`` and ``Bio.Align`` read.
"""

import io
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Align, SearchIO

warnings.filterwarnings("ignore")
IMPORTS = ["import io", "from Bio import Align, SearchIO"]
SUMMARY = {
    "SearchIO insertions": "Bio.SearchIO loses parts of HH-suite alignments that have an insertion",
    "Align insertions": "Bio.Align cannot read HH-suite alignments that have an insertion",
    "Align query profile": "Bio.Align cannot read HH-suite results when the profile and the sequence of the query differ in length",
    "Align short header": "Bio.Align cannot read an HH-suite result when a hit has a name but no description",
    "complete": "The readers of HH-suite results give another alignment than the file has",
}
WHY = {
    "SearchIO insertions": "HH-suite writes the residues of an insertion in lowercase, and dots in the other rows. The reader takes only rows of uppercase letters and hyphens. It skips all other rows without a warning, so an alignment loses 80 columns at a time. If the numbers of skipped rows differ, or if no row is left, the reader fails.",
    "Align insertions": "HH-suite writes dots in the rows that have no residue at an insertion. The reader takes the dots for residues, so the sequence is too long for its own length and the reader stops.",
    "Align query profile": "The header line Match_columns gives the number of columns of the profile. The reader compares it with the length of the sequence. The two numbers are equal only if the profile has one column for each residue of this sequence, which is not so for a family alignment (hhmake -M 50).",
    "Align short header": "The reader expects a name and a description. HH-suite writes only the name if the alignment that made the profile has none, for example for sequences from a user's own file.",
    "complete": None,
}
LETTERS = "ACDEFGHIKLMNPQRSTVWY"


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    part = p.pick(list(SUMMARY))
    kinds = []
    while len(kinds) < p.int(20, 60) or sum(kind == "match" for kind in kinds) < 12:
        kinds += ["match"] * p.int(4, 30)
        kinds += [p.pick({"SearchIO insertions": ["hit insertion"], "Align insertions": ["hit insertion"], "Align query profile": ["query insertion", "query gap"]}.get(part, ["query gap", "hit gap"]))] * p.int(1, 6)
        if len(kinds) > 220:
            break
    # with a second row of text that has no insertion, the loss is silent
    kinds += ["match"] * p.int(90, 160) if part == "SearchIO insertions" else ["match"] * p.int(4, 12)
    rows = {"Q": "", "QC": "", "M": "", "TC": "", "T": ""}
    for kind in kinds:
        q, t = p.pick(LETTERS), p.pick(LETTERS)
        for row, letter in zip(rows, {
            "match": (q, q.lower(), "+", t.lower(), t),
            "query gap": ("-", "-", " ", t.lower(), t),
            "hit gap": (q, q.lower(), " ", "-", "-"),
            "hit insertion": (".", ".", " ", ".", t.lower()),
            "query insertion": (q.lower(), ".", " ", ".", "."),
        }[kind]):
            rows[row] += letter
    lengths = {row: sum(letter.isalpha() for letter in rows[row]) for row in rows}
    width, columns = 80, len(kinds)
    header = "PF00061.26" if part == "Align short header" else "PF00061.26 ; Lipocalin ; Lipocalin family"
    text = f"Query         protein1\nMatch_columns {lengths['QC']}\nNo_of_seqs    102 out of 154\nNeff          9.0\nSearched_HMMs 1\nDate          Sun Dec 27 04:14:00 2026\nCommand       hhsearch -i query.hhm -d families -o out.hhr\n\n"
    text += " No Hit                             Prob E-value P-value  Score    SS Cols Query HMM  Template HMM\n"
    text += f"  1 {header[:30]:<30} 99.2 6.7E-20 6.7E-20  111.3   0.0 {kinds.count('match'):>4}    1-{lengths['QC']:<4}    1-{lengths['TC']} ({lengths['TC']})\n\nNo 1\n>{header}\n"
    text += f"Probab=99.24  E-value=6.7e-20  Score=111.29  Aligned_cols={kinds.count('match')}  Identities=5%  Similarity=-0.027  Sum_probs=126.0  Template_Neff=7.300\n\n"
    done = dict.fromkeys(rows, 0)
    for k in range(0, columns, width):
        for row, name in (("Q", "Q protein1"), ("QC", "Q Consensus"), ("M", ""), ("TC", "T Consensus"), ("T", "T PF00061.26")):
            letters = rows[row][k:k + width]
            if row == "M":
                text += " " * 22 + letters + "\n"
                continue
            count = sum(letter.isalpha() for letter in letters)
            text += f"{name:<16} {done[row] + 1:>4} {letters} {done[row] + count:>4} ({lengths[row]})\n"
            done[row] += count
        text += f"{'Confidence':<22}{'9' * len(rows['Q'][k:k + width])}\n\n\n"
    text += "Done!\n"
    expected = [rows[row].replace(".", "-").upper() for row in "QT"]
    reader = "SearchIO" if part == "SearchIO insertions" or (part == "complete" and p.bool()) else "Align"
    lines = [f"text = {text!r}"]
    if reader == "SearchIO":
        lines += ["hsp = SearchIO.read(io.StringIO(text), 'hhsuite3-text')[0][0]", "found = [str(hsp.query.seq).upper().replace('.', '-'), str(hsp.hit.seq).upper().replace('.', '-')]"]
    else:
        lines += ["alignment = Align.read(io.StringIO(text), 'hhr')", "found = [alignment[1].upper(), alignment[0].upper()]"]
    lines.append(f"expected = {expected!r}")
    harness.feature("hhsuite profiles", part, reader, columns > width)
    harness.attach("out.hhr", text)
    harness.code(*lines, imports=IMPORTS)
    space = {"io": io, "Align": Align, "SearchIO": SearchIO}
    try:
        exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    except (ValueError, TypeError, RuntimeError) as error:
        space["found"], space["expected"] = f"{type(error).__name__}: {error}", expected
    harness.check(space["found"] == expected, SUMMARY[part], check=f"hhsuite profiles: {part}", expected=expected, got=space["found"], why=WHY[part], priority=harness.HIGH if part in ("SearchIO insertions", "complete") else harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(SUMMARY), per=16))
