#!/usr/bin/env python3
"""Fuzz the readers of BLAST+ tables (``-outfmt 7``) with the columns and hits of everyday searches.

``Bio.Align`` (format ``tabular``) and ``Bio.SearchIO`` (format ``blast-tab``) read the same table. The harness makes an
alignment of a query with a database sequence, on either strand for BLASTN, and writes it as BLAST+ does: with the
default columns, with the trace (``btop``), with the sequences, with the coverage of the query, or with a query title
such as ``PREDICTED: Homo sapiens``. Each reader must give the names and the aligned positions of the table.
"""

import io
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Align, SearchIO

warnings.filterwarnings("ignore")
IMPORTS = ["import io", "from Bio import Align, SearchIO"]
LAYOUTS = ["trace", "default columns", "sequences", "query coverage", "title with a colon", "minus strand"]
COLUMNS = ["query acc.ver", "subject acc.ver", "% identity", "alignment length", "mismatches", "gap opens", "q. start", "q. end", "s. start", "s. end", "evalue", "bit score"]
COVERAGE = ["% query coverage per subject", "% query coverage per hsp"]
WHY = "This is the table that BLAST+ writes with -outfmt 7. NCBI's titles of predicted genes start with 'PREDICTED:', and half of the hits in a genome are on the minus strand."


def describe(query, subject):
    """The trace in BLAST's notation, the corners of the alignment, and the numbers of mismatches and gaps."""
    trace, corners, mismatches, gaps, run, before = "", [(0, 0)], 0, 0, 0, None
    for a, b in zip(query, subject):
        kind = "query gap" if a == "-" else "subject gap" if b == "-" else "pair"
        s, q = corners[-1]
        after = (s + (b != "-"), q + (a != "-"))
        if kind == before:
            corners[-1] = after
        else:
            corners.append(after)
            gaps += kind != "pair"
        before = kind
        if a == b:
            run += 1
        else:
            trace, run, mismatches = trace + (str(run) if run else "") + a + b, 0, mismatches + (kind == "pair")
    return trace + (str(run) if run else ""), corners, mismatches, gaps


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    layout, module = p.pick(LAYOUTS), p.pick(["Align", "SearchIO"])
    program = "BLASTN" if layout == "minus strand" else p.pick(["BLASTN", "BLASTP"])
    letters = "ACGT" if program == "BLASTN" else "ACDEFGHIKLMNPQRSTVWY"
    q_first, s_first, blocks = p.int(0, 40), p.int(0, 900), p.int(1, 4)
    query = subject = ""
    for k in range(blocks):
        if k and p.bool():
            query, subject = query + p.pick(letters), subject + p.pick(letters)  # most often a mismatch
        elif k:
            extra = "".join(p.pick(letters) for _ in range(p.int(1, 3)))
            query, subject = (query + extra, subject + "-" * len(extra)) if p.bool() else (query + "-" * len(extra), subject + extra)
        run = "".join(p.pick(letters) for _ in range(p.int(3, 12)))
        query, subject = query + run, subject + run
    trace, corners, mismatches, gaps = describe(query, subject)
    s_length, q_length = corners[-1]
    minus = layout == "minus strand"
    s_last = s_first + s_length
    title = p.pick(["PREDICTED: Homo sapiens kinase", "clone 12: insert"]) if layout == "title with a colon" else p.pick(["", "Homo sapiens kinase", "clone 12"])
    identity = 100 * sum(a == b for a, b in zip(query, subject)) / len(query)
    names, values = list(COLUMNS), ["NM_1.1", "NC_2.1", f"{identity:.3f}", len(query), mismatches, gaps, q_first + 1, q_first + q_length, *((s_last, s_first + 1) if minus else (s_first + 1, s_last)), "1e-30", "90.5"]
    if layout != "default columns":
        names, values = [*names, "BTOP"], [*values, trace]
    if layout == "sequences":
        names, values = [*names, "query seq", "subject seq"], [*values, query, subject]
    if layout == "query coverage":
        names, values = [*names, p.pick(COVERAGE)], [*values, p.int(20, 100)]
    table = f"# {program} 2.15.0+\n# Query: {f'NM_1.1 {title}'.strip()}\n# Database: nt\n# Fields: {', '.join(names)}\n# 1 hits found\n" + "\t".join(str(v) for v in values) + "\n# BLAST processed 1 queries\n"
    lines = [f"table = {table!r}"]
    if module == "SearchIO":
        lines += ["hit = next(SearchIO.parse(io.StringIO(table), 'blast-tab', comments=True)).hsps[0]", "found = (hit.query_id, hit.hit_id, hit.query_range, hit.hit_range, hit.hit_strand)"]
        want = ("NM_1.1", "NC_2.1", (q_first, q_first + q_length), (s_first, s_last), -1 if minus else 1)
        if program == "BLASTP":
            lines[-1] = "found = (hit.query_id, hit.hit_id, hit.query_range, hit.hit_range)"
            want = want[:4]
    elif layout == "default columns":
        lines += ["alignment = next(Align.parse(io.StringIO(table), 'tabular'))", "found = (alignment.query.id, alignment.target.id)"]
        want = ("NM_1.1", "NC_2.1")
    else:
        lines += [
            "alignment = next(Align.parse(io.StringIO(table), 'tabular'))",
            "# the corners of the alignment, as (position in the subject, position in the query)",
            "found = sorted((int(s), int(q)) for s, q in alignment.coordinates.T)",
        ]
        want = sorted((s_last - s if minus else s_first + s, q_first + q) for s, q in corners)
    lines.append(f"expected = {want!r}")
    harness.feature("blast tables", layout, module, program)
    harness.attach("table.txt", table)
    harness.code(*lines, imports=IMPORTS)
    space = {"io": io, "Align": Align, "SearchIO": SearchIO}
    check = f"blast tables: {module} {layout}"
    try:
        exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    except Exception as e:  # noqa: BLE001 -- the table is valid, so any error is a finding
        harness.check(False, f"Bio.{module} cannot read a BLAST+ table ({layout})", check=check, expected=want, got=repr(e)[:200], why=WHY, priority=harness.HIGH)
    harness.check(space["found"] == want, f"Bio.{module} reads other positions than a BLAST+ table gives ({layout})", check=check, expected=want, got=space["found"], why=WHY, priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(LAYOUTS), per=12))
