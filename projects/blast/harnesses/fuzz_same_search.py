#!/usr/bin/env python3
"""Fuzz BLAST+ searches that are asked in two ways and must find the same hits.

``one by one``: all queries in one run, or a run for each. ``order``: the subjects in another order. ``database``: a database made
by ``makeblastdb``, or the FASTA file. ``threads``: one thread, or several, in both ways to share the work. ``strands``: both strands in
one run, or a run for each. ``part of the query`` and ``part of the subject``: a part given by its places, or cut out before.
The size of the search space is fixed, so the E-values are the same too.
"""

import blastgen as bg

from biofuzz import harness

WAYS = ["one by one", "order", "database", "threads", "strands", "part of the query", "part of the subject"]
WHY = "Both calls ask for the same search. Hits that appear in only one of them are lost or made up without a warning."


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return
    p = harness.Params(data)
    way = p.pick(WAYS)
    s = bg.draw(p, [x for x in bg.PROGRAMS if x in bg.QUERY_DNA] if way == "strands" else bg.PROGRAMS)
    s.options += ["-searchsp", "10000000"]
    if way in ("one by one", "strands") and s.program in ("blastx", "tblastn", "tblastx") and (s.program == "tblastx" or "-ungapped" in s.options):
        # Without gaps, BLAST groups weak hits, and the rule uses the average length of all queries in the run. So the weak
        # hits of one query may change with the other queries, on purpose (CalculateLinkHSPCutoffs).
        s.options += ["-sum_stats", "false"]
    if way == "strands" and "-strand" in s.options:
        at = s.options.index("-strand")
        del s.options[at:at + 2]
    s.note()
    harness.note("compared", way)
    with bg.Folder() as folder:
        queries, subjects = dict(s.queries), dict(s.subjects)
        shift = [0, 0]
        first, second, extra = [], [], []
        if way.startswith("part"):
            name = list(queries if "query" in way else subjects)[0]
            text = (queries if "query" in way else subjects)[name]
            start = p.int(1, max(1, len(text) - 60))
            end = p.int(min(start + 59, len(text)), len(text))
            option = "-query_loc" if "query" in way else "-subject_loc"
            cut = {name: text[start - 1:end]}
            if "query" in way:
                queries, shift[0] = {name: text}, start - 1
            else:
                subjects, shift[1] = {name: text}, start - 1
            folder.fasta("part.fa", cut)
            extra = [option, f"{start}-{end}"]
        folder.fasta("query.fa", queries)
        folder.fasta("subject.fa", subjects)
        first = [bg.command(s, bg.HIT, *extra)]
        prepare = []
        if way == "one by one":
            for name, text in queries.items():
                second.append(bg.command(s, bg.HIT, query=folder.fasta(f"{name}.fa", {name: text})))
        elif way == "order":
            folder.fasta("other.fa", dict(sorted(subjects.items(), reverse=True)))
            second = [bg.command(s, bg.HIT, subject=("-subject", "other.fa"))]
        elif way in ("database", "threads"):
            prepare = ["makeblastdb", "-in", "subject.fa", "-dbtype", "nucl" if s.program in bg.SUBJECT_DNA else "prot", "-out", "db"]
            if folder.run(*prepare) is None:
                return
            database = bg.command(s, bg.HIT, subject=("-db", "db"))
            if way == "database":
                second = [database]
            else:
                mode = harness.setting("mt_mode", p.pick([0, 1]), 0)
                first, second = [database], [[*database, "-num_threads", str(p.int(2, 4)), "-mt_mode", str(mode)]]
        elif way == "strands":
            second = [bg.command(s, bg.HIT, "-strand", x) for x in ("plus", "minus")]
        elif "query" in way:
            second = [bg.command(s, bg.HIT, query="part.fa")]
        else:
            second = [bg.command(s, bg.HIT, subject=("-subject", "part.fa"))]
        found = []
        for commands in (first, second):
            texts = [folder.run(*c) for c in commands]
            if None in texts:
                return
            found.append([h for text in texts for h in bg.hits(text)])
        a, b = found
        if way.startswith("part"):
            b = [(*h[:2], h[2] + shift[0], h[3] + shift[0], h[4] + shift[1], h[5] + shift[1], *h[6:]) for h in b]
        harness.feature("way", way, s.program, min(len(a), 4))
        lost, new = bg.missing(b, a), bg.missing(a, b)
        if (lost or new) and s.program == "blastn" and way not in ("order", "database", "threads"):
            # blastn first scores a piece in blocks of four letters. Where the blocks start depends on the other queries and on the strand,
            # so a weak piece near the limit (27 bits) can get lost, on purpose (reduced_nucl_cutoff_score in blast_parameters.c).
            pieces = bg.pieces(folder, s, 40)
            if pieces is None:
                return
            lost, new = ([h for h in hs if bg.holds(h, pieces)] for hs in (lost, new))
        if lost or new:
            bg.script(folder, *([prepare] if prepare else []))
            harness.code("hits = []", f"for commands in {[first, second]!r}:",
                         "    outputs = [subprocess.run(c, capture_output=True, text=True).stdout for c in commands]",
                         "    hits.append(sorted(''.join(outputs).splitlines()))", "print(*hits, sep='\\n')")
        harness.check(not lost and not new, f"{s.program} finds other hits when the same search is asked in another way ({way})", check=f"same search: {way}" + (" (with -db_gencode)" if way == "database" and s.subject_code != 1 else ""),
                      expected=f"the same hits; only in the second way: {lost[:3]}", got=f"only in the first way: {new[:3]}", why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(WAYS), len(bg.PROGRAMS), per=2))
