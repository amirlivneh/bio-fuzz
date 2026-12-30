#!/usr/bin/env python3
"""Fuzz the options of BLAST+ that limit the reported hits, against the same search without them.

``-perc_identity``, ``-qcov_hsp_perc`` and ``-evalue``: every reported hit passes the limit, and the best hit of a pair of sequences is
reported when it passes. ``-max_hsps`` and ``-max_target_seqs``: the first hits of the full table, in the same order.
``-subject_besthit``: the best hit of each pair stays.
"""

import math

import blastgen as bg

from biofuzz import harness

LIMITS = ["qcov_hsp_perc", "perc_identity", "evalue", "max_hsps", "max_target_seqs", "subject_besthit"]
FIELDS = [*bg.HIT, "qlen", "evalue"]
WHY = "The option is there to select hits. A hit that is lost, or kept against the limit, changes the result without a warning."


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return
    p = harness.Params(data)
    limit = p.pick(LIMITS)
    programs = {"perc_identity": ["blastn"], "subject_besthit": ["blastn"], "max_hsps": ["blastn", "blastp"]}
    s = bg.draw(p, programs.get(limit, bg.PROGRAMS))
    if limit == "max_hsps" and s.ungapped:
        return  # these hits are ordered by the E-value of a group of hits, as in all translated searches
    s.options += ["-searchsp", "10000000"]
    if limit == "evalue" and (s.program == "tblastx" or s.ungapped):
        # Without gaps, BLAST groups hits and gives each the E-value of its group. A stricter limit drops weak members before the
        # grouping, so the E-values of the others change, on purpose. blastn and blastp cannot turn this off.
        if s.program in bg.QUERY_CODONS | bg.SUBJECT_CODONS:
            s.options += ["-sum_stats", "false"]
    elif limit in ("evalue", "subject_besthit"):
        # These options work on the quick first alignments. With a larger drop-off, these already have their final length and score.
        # A gap of 30 letters can cost more than the default of the final alignment (100 bits). Then only a chance hit between two pieces
        # joins them, and a stricter limit drops it, on purpose.
        s.options += ["-xdrop_gap", "1000", "-xdrop_gap_final", "1000"]
    value = {"qcov_hsp_perc": [50, 20, 80, 95], "perc_identity": [90, 80, 95, 100], "evalue": [1e-3, 1e-10, 1e-20], "max_hsps": [1, 2, 3],
             "max_target_seqs": [5, 6], "subject_besthit": [None]}[limit]
    value = p.pick(value)
    if "-evalue" in s.options:
        at = s.options.index("-evalue")
        del s.options[at:at + 2]
    s.note()
    option = [f"-{limit}", *([] if value is None else [str(value)])]
    harness.note("limit", " ".join(option))
    with bg.Folder() as folder:
        folder.fasta("query.fa", s.queries)
        folder.fasta("subject.fa", s.subjects)
        fields = [*FIELDS, "qseq", "sseq"] if limit == "subject_besthit" else FIELDS
        commands = [bg.command(s, fields), bg.command(s, fields, *option)]
        texts = [folder.run(*c) for c in commands]
        if None in texts:
            return
        full, part = ([dict(r, hit=h) for r, h in zip(bg.rows(t, fields), bg.hits("\n".join("\t".join(x.split("\t")[:9]) for x in t.splitlines())))] for t in texts)
        harness.feature("limit", limit, value, s.program, min(len(full), 4), len(full) - len(part) > 0)

        def margin(r):
            """How far a hit is above the limit, and how much of that BLAST+ may round away."""
            if limit == "perc_identity":
                return 100 * int(r["nident"]) / int(r["length"]) - value, 1e-6
            if limit == "evalue":
                return value - float(r["evalue"]), value * 0.01
            # In a translated query, the length is that of the reading frame, which can be up to four letters shorter.
            covered = abs(int(r["qend"]) - int(r["qstart"])) + 1
            return 100 * covered / int(r["qlen"]) - value, 0.51 + (400 / int(r["qlen"]) if s.program in bg.QUERY_CODONS else 0)

        def check(ok, summary, name, want, got):
            if not ok:
                bg.script(folder, *commands[:1])
                harness.code("print(done.stdout)", f"done = subprocess.run({commands[1]!r}, capture_output=True, text=True)", "print(done.stdout)")
            harness.check(ok, summary, check=f"{limit}: {name}", expected=want, got=got, why=WHY)

        pairs = {}
        for r in full:
            pairs.setdefault((r["qseqid"], r["sseqid"]), []).append(r)
        reported = {r["hit"] for r in part}
        if limit in ("perc_identity", "qcov_hsp_perc", "evalue"):
            low = [r["hit"] for r in part if margin(r)[0] < -margin(r)[1]]
            check(not low, f"{s.program} reports hits below -{limit}", "reports a hit below the limit", f"no hit below {value}", low[:3])
            best = [max(rs, key=lambda r: int(r["score"])) for rs in pairs.values()]
            lost = [h for h in (r["hit"] for r in best if margin(r)[0] > margin(r)[1]) if bg.missing([h], list(reported))]
            if limit == "evalue" and (not s.exact_scores or s.ungapped and "-sum_stats" not in s.options):
                return  # a first look with the plain matrix already drops weak hits, and the final E-value uses another one or a group
            if lost and limit == "evalue" and "-xdrop_gap" in s.options:
                # The limit also sets the score that a first piece without gaps needs, so a hit made of weak pieces gets lost, on purpose
                # (MIN of gap_trigger and cutoff_score_max in blast_parameters.c). A piece that passes the limit by itself always counts.
                # The factor 0.8 allows for the other statistics of alignments with gaps.
                pieces = bg.pieces(folder, s, math.log2(1e7 / value) / 0.8)
                if pieces is None:
                    return
                score = {}
                for r in part:
                    score[r["hit"][:2]] = max(score.get(r["hit"][:2], 0), r["hit"][6])
                lost = [h for h in lost if score.get(h[:2], 0) < h[6] and bg.holds(h, pieces)]
                if lost:
                    # With the large drop-off, the first alignment can run on into another repeat. It then covers the pieces of a better hit,
                    # and BLAST+ skips these (BlastIntervalTreeContainsHSP in blast_gapalign.c). So the default drop-offs must lose the hit too.
                    default = bg.Search(s.program, {}, {}, bg.without_drop_offs(s))
                    texts = [folder.run(*bg.command(default, bg.HIT, *extra)) for extra in ([], option)]
                    if None in texts:
                        return
                    before, after = ({h[:2]: h[6] for h in sorted(bg.hits(t), key=lambda h: h[6])} for t in texts)
                    lost = [h for h in lost if after.get(h[:2], 0) < before.get(h[:2], 0)]
            check(not lost, f"{s.program} loses a hit that passes -{limit}", "loses a hit above the limit", lost[:3], "not reported")
        elif limit == "max_hsps":
            # hits with the same score can take each other's place
            want = sorted((*k, r["hit"][6]) for k, rs in pairs.items() for r in rs[:value])
            got = sorted((*h[:2], h[6]) for h in reported)
            check(want == got, f"{s.program} does not report the first hits with -max_hsps", "first hits", want[:6], got[:6])
        elif limit == "max_target_seqs":
            seen, want = {}, []
            for r in full:
                names = seen.setdefault(r["qseqid"], [])
                if r["sseqid"] not in names:
                    names.append(r["sseqid"])
                if names.index(r["sseqid"]) < value:
                    want.append(r["hit"])
            if not s.exact_scores:
                # BLAST+ gives every pair of proteins its own matrix, but not to a subject whose quick first E-value is over five times the
                # limit so far. Such a subject can be better than a reported one, on purpose (EVALUE_STRETCH in redo_alignment.c).
                got = {(h[0], h[1]) for h in reported}
                count = {q: min(len(names), value) for q, names in seen.items()}
                check(reported <= {r["hit"] for r in full},
                      f"{s.program} reports other hits with -max_target_seqs", "same hits", "hits of the full table", sorted(reported)[:6])
                check(count == {q: sum(g[0] == q for g in got) for q in seen},
                      f"{s.program} reports too few or too many subjects with -max_target_seqs", "number of subjects", count, sorted(got)[:6])
                return
            ties = any(a["evalue"] == b["evalue"] and a["qseqid"] == b["qseqid"] and a["sseqid"] != b["sseqid"] for a, b in zip(full, full[1:]))
            check(ties or set(want) == reported, f"{s.program} does not keep the best subjects with -max_target_seqs", "best subjects", want[:6], sorted(reported)[:6])
        else:
            best = [max(rs, key=lambda r: int(r["score"])) for rs in pairs.values()]
            best = [r for r in best if float(r["evalue"]) < 1e-3]  # chance hits lose their place to others
            best = [r for r in best if bg.found_at_once(s, r["qseq"], r["sseq"])]
            lost = [r for r in best if bg.missing([r["hit"]], list(reported))]
            if lost:
                scores = bg.piece_scores(folder, s)
                better = bg.exact_hits(folder, s) if "-task" not in s.options else []
                if scores is None or better is None:
                    return
                lost = [r for r in lost if bg.found_at_once(s, r["qseq"], r["sseq"], bg.best_piece(r["hit"], scores, r["qseq"], r["sseq"]))]
                # Of two equal hits that share a place, either one can be the best.
                lost = [r["hit"] for r in lost if not any(bg.inside(r["hit"], b) for b in better) and not any(bg.share_place(r["hit"], g) for g in reported)]
            check(not lost, "blastn loses the best hit with -subject_besthit", "loses the best hit", lost[:3], "not reported")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(LIMITS), len(bg.PROGRAMS), per=2))
