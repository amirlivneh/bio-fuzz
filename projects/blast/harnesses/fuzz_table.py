#!/usr/bin/env python3
"""Fuzz the result table of the five BLAST+ search programs: every column against the sequences.

Each input is one search with drawn sequences and options. The table has the two aligned sequences of each hit, so every
other column can be calculated again: the places, the counts of letters and gaps, the percentages, the score, the reading
frames, the BTOP text, and the share of the query that the hit and all hits of its subject cover.
"""

import blastgen as bg

from biofuzz import harness

FIELDS = ("qseqid sseqid qlen slen qstart qend sstart send qseq sseq evalue bitscore score length pident nident mismatch positive gapopen gaps "
          "ppos qframe sframe frames btop qcovs qcovhsp").split()
WHY = "The table is the usual input of the next step of an analysis, which selects hits by these columns. A wrong value removes or keeps the wrong hits."


def btop(q: str, s: str) -> str:
    out, same = "", 0
    for a, b in zip(q, s):
        if a == b:
            same += 1
        else:
            out += (str(same) if same else "") + a + b
            same = 0
    return out + (str(same) if same else "")


def openings(text: str) -> int:
    return sum(1 for i, c in enumerate(text) if c == "-" and (i == 0 or text[i - 1] != "-"))


def gap_paid_twice(s: bg.Search, q: str, t: str, score: int, want: int) -> bool:
    """Whether the score is too low by exactly the cost to open one gap, in an alignment that has a gap of two or more letters.

    BLAST+ aligns to the left and to the right of a start point. In repeats, that point can lie inside a gap. Both sides then pay to
    open this gap, the parts become one gap, and the score is not corrected (Blast_PrelimEditBlockToGapEditScript in blast_gapalign.c).
    A real but minor bug: about 1 in 1,500 hits between simulated proteins with repeats, with a score 1 to 3 percent too low.
    """
    return not s.ungapped and want - score == s.scores[-2] and ("--" in q or "--" in t)


def frame(start: int, end: int, length: int) -> int:
    return (start - 1) % 3 + 1 if start < end else -((length - start) % 3 + 1)


def piece(text: str, start: int, end: int, codons: bool, code: int) -> str:
    """The part of a sequence between two places, as the alignment shows it."""
    part = text[start - 1:end] if start <= end else bg.reverse_complement(text[end - 1:start])
    return bg.translate(part, code) if codons else part


def unmasked(s: bg.Search) -> bool:
    """True when the score counts every letter: a masked letter of the query scores like an unknown one, but the table shows it."""
    if s.program == "blastn":
        return "-soft_masking" not in s.options
    return "yes" not in s.options and (s.program == "blastp" or "no" in s.options)


def expected(s: bg.Search, r: dict[str, str], group: list[dict[str, str]]) -> dict[str, object]:
    """The value of each column, from the aligned sequences and the input."""
    q, t = r["qseq"].upper(), r["sseq"].upper()
    query, subject = s.queries[r["qseqid"]], s.subjects[r["sseqid"]]
    qs, qe, ss, se = (int(r[k]) for k in ("qstart", "qend", "sstart", "send"))
    length, gaps = len(q), q.count("-") + t.count("-")
    same = sum(a == b for a, b in zip(q, t))
    opened = openings(q) + openings(t)
    out = {"qlen": len(query), "slen": len(subject), "length": length, "nident": same, "gaps": gaps, "gapopen": opened, "mismatch": length - same - gaps,
           "pident": 100 * same / length, "btop": btop(q, t)}
    if s.program == "blastn":
        if unmasked(s):
            out["score"] = same * s.scores[0] + (length - same - gaps) * s.scores[1] - opened * s.scores[2] - gaps * s.scores[3]
        positive = same
    else:
        table = bg.matrix(s.scores[0])
        pairs = [(a, b) for a, b in zip(q, t) if a != "-" and b != "-"]
        positive = sum(table[a, b] > 0 for a, b in pairs)
        if s.exact_scores and unmasked(s):
            out["score"] = int(sum(table[a, b] for a, b in pairs)) - opened * s.scores[1] - gaps * s.scores[2]
        if s.program in bg.QUERY_CODONS:
            out["qframe"] = frame(qs, qe, len(query))
        if s.program in bg.SUBJECT_CODONS:
            out["sframe"] = frame(ss, se, len(subject))
    out.update(positive=positive, ppos=100 * positive / length)
    out["qcovhsp"] = 100 * (abs(qe - qs) + 1) / len(query)
    covered = {i for g in group for i in range(min(int(g["qstart"]), int(g["qend"])), max(int(g["qstart"]), int(g["qend"])) + 1)}
    out["qcovs"] = 100 * len(covered) / len(query)
    return out


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return  # project.yaml installs the programs
    p = harness.Params(data)
    s = bg.draw(p)
    s.note()
    with bg.Folder() as folder:
        folder.fasta("query.fa", s.queries)
        folder.fasta("subject.fa", s.subjects)
        subject, prepare = ("-subject", "subject.fa"), []
        if s.subject_code != 1:  # with a FASTA file the score uses the standard code; same_search reports that
            subject = ("-db", "db")
            prepare = [["makeblastdb", "-in", "subject.fa", "-dbtype", "nucl", "-out", "db"]]
            if folder.run(*prepare[0]) is None:
                return
        text = folder.run(*bg.command(s, FIELDS, subject=subject))
        if text is None:
            return
        table = bg.rows(text, FIELDS)
        harness.feature("rows", s.program, min(len(table), 5), any("-" in r["qseq"] for r in table))
        groups = {}
        for r in table:
            groups.setdefault((r["qseqid"], r["sseqid"]), []).append(r)

        def check(row, column, want, ok):
            got = table[row][column]
            if not ok:
                bg.script(folder, *prepare, bg.command(s, [column], subject=subject))
                harness.code(f"value = done.stdout.splitlines()[{row}]", "print(value)")
            harness.check(ok, f"{s.program} reports a wrong {column}", check=f"table: {column}", expected=want, got=got, why=WHY)

        for k, r in enumerate(table):
            if bg.starts_with_gap(s, r["qseq"], r["sseq"]):
                continue  # one known bug, which would make most columns wrong
            harness.feature("hit", s.program, "-" in r["qseq"], int(r["sstart"]) > int(r["send"]), len(groups[r["qseqid"], r["sseqid"]]) > 1)
            for side, text, codons, code in (("q", s.queries[r["qseqid"]], s.program in bg.QUERY_CODONS, s.query_code),
                                             ("s", s.subjects[r["sseqid"]], s.program in bg.SUBJECT_CODONS, s.subject_code)):
                want = piece(text, int(r[side + "start"]), int(r[side + "end"]), codons, code)
                check(k, side + "seq", want, r[side + "seq"].replace("-", "").upper() == want)
            for column, want in expected(s, r, groups[r["qseqid"], r["sseqid"]]).items():
                if column in ("pident", "ppos"):  # with three and two decimals
                    check(k, column, f"{want:.3f}", abs(float(r[column]) - want) < (0.00051 if column == "pident" else 0.0051))
                elif column in ("qcovs", "qcovhsp"):  # whole numbers; half a percent is added, and a codon at the end may be cut
                    check(k, column, str(round(want)), abs(float(r[column]) - want) <= 1 + 300 / len(s.queries[r["qseqid"]]))
                elif column == "score":
                    check(k, column, str(want), int(r[column]) == want or gap_paid_twice(s, r["qseq"], r["sseq"], int(r[column]), want))
                else:
                    check(k, column, str(want), r[column] == str(want))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(bg.PROGRAMS), per=8))
