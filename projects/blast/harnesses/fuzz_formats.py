#!/usr/bin/env python3
"""Fuzz the output formats of BLAST+: one search must give the same hits in each of them.

The table (format 6) is compared with comma-separated values (10), the table with comments (7), the two XML formats (5 and
16), JSON (15), SAM (17, blastn only), the text report (0), and the table that ``blast_formatter`` makes from a saved archive (11).
"""

import json
import re
import xml.etree.ElementTree as ET

import blastgen as bg

from biofuzz import harness

FORMATS = ["5", "0", "7", "10", "15", "16", "11", "17", "lines", "order"]
FIELDS = [*bg.HIT, "gaps", "qseq", "sseq"]
WHY = "Users choose a format for the program that reads it. The hits must not depend on that choice."
SPACES = re.compile(r' xmlns(:\w+)?="[^"]*"| \w+:schemaLocation="[^"]*"')


def _hsp(hsp, name):
    return hsp.findtext(name) if hsp.find(name) is not None else hsp.findtext("Hsp_" + name)


def xml_hits(text: str, version: int) -> list[tuple]:
    root, out = ET.fromstring(SPACES.sub("", text)), []
    for search in root.iter("Iteration" if version == 1 else "Search"):
        query = search.findtext("Iteration_query-def" if version == 1 else "query-title")
        for hit in search.iter("Hit"):
            subject = hit.findtext("Hit_def" if version == 1 else ".//title")
            for h in hit.iter("Hsp"):
                get = lambda name: _hsp(h, name)  # noqa: E731
                out.append((query, subject, *(int(get(n)) for n in ("query-from", "query-to", "hit-from", "hit-to", "score", "identity", "align-len")),
                            int(get("gaps") or 0), get("qseq"), get("hseq")))
    return out


def json_hits(text: str) -> list[tuple]:
    out = []
    for report in json.loads(text)["BlastOutput2"]:
        results = report["report"]["results"]
        searches = results.get("bl2seq") or [results["search"]]
        for search in searches:
            for hit in search.get("hits", []):
                for h in hit["hsps"]:
                    out.append((search["query_title"], hit["description"][0]["title"], *(h[n] for n in ("query_from", "query_to", "hit_from", "hit_to")),
                                h["score"], h["identity"], h["align_len"], h["gaps"], h["qseq"], h["hseq"]))
    return out


def places(program: str, hit: tuple, kind: str) -> tuple:
    """A hit as a format spells it: XML and JSON give a DNA place that was translated from low to high, with the frame apart."""
    q1, q2, s1, s2 = hit[2:6]
    if kind in ("xml", "json"):
        q1, q2, s1, s2 = *sorted((q1, q2)), *sorted((s1, s2))
    return (*hit[:2], q1, q2, s1, s2, *hit[6:10], hit[10].upper(), hit[11].upper())  # small letters are masked ones


def report_hits(text: str) -> list[tuple]:
    """The aligned letters and their places in the text report, whatever the length of its lines."""
    out, names, now = [], ["", ""], None
    for line in text.splitlines():
        if m := re.match(r"(Query=|>)\s*(\S+)", line):
            names[m[1] == ">"] = m[2]
        elif " Score =" in line:
            now = [*names, int(re.search(r"\((\d+)\)", line)[1]), None, None, None, None, "", ""]
            out.append(now)
        elif (m := re.match(r"(Query|Sbjct)\s+(\d+)?\s+(\S+)\s*(\d+)?\s*$", line)) and now:
            side = m[1] == "Sbjct"
            first, last = 3 + 2 * side, 4 + 2 * side
            if m[2] and m[4]:  # a line of gaps has no places
                now[first] = int(m[2]) if now[first] is None else now[first]
                now[last] = int(m[4])
            now[7 + side] += m[3]
    return [tuple(h) for h in out]


# -sorthsps; 0 is the E-value. The key of a hit of the report: query, subject, score, places in the query, places in the subject, letters.
SORTED = {"0": None, "1": lambda h: -h[2], "2": lambda h: min(h[3:5]), "4": lambda h: min(h[5:7])}


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return
    p = harness.Params(data)
    number = p.pick(FORMATS)
    s = bg.draw(p, ["blastn"] if number == "17" else bg.PROGRAMS)
    s.note()
    harness.note("format", number)
    with bg.Folder() as folder:
        folder.fasta("query.fa", s.queries)
        folder.fasta("subject.fa", s.subjects)
        table_command = bg.command(s, FIELDS)
        text = folder.run(*table_command)
        if text is None:
            return
        table = [(*h[:9], int(line.split("\t")[9]), *line.split("\t")[10:]) for h, line in
                 zip(bg.hits("\n".join("\t".join(line.split("\t")[:9]) for line in text.splitlines())), text.splitlines())]
        if any(bg.starts_with_gap(s, *h[10:12]) for h in table):
            return  # one known bug; fuzz_table.py reports it
        harness.feature("format", number, s.program, s.ungapped, min(len(table), 4))
        if number == "lines":
            width = p.pick([60, 10, 100, 1000])
            report = [*bg.command(s, [], outfmt="0"), "-line_length", str(width)]
            result = folder.run(*report)
            want = sorted((h[0], h[1], h[6], *h[2:6], h[10].upper(), h[11].upper()) for h in table)
            got = sorted((*h[:7], h[7].upper(), h[8].upper()) for h in report_hits(result or ""))
            if want != got:
                bg.script(folder, table_command, report)
                harness.code("print(done.stdout)")
            harness.check(want == got, f"The text report of {s.program} does not show the alignments of the table", check="format 0: alignments", expected=[h for h in want if h not in got][:3], got=[h for h in got if h not in want][:3], why=WHY)
            return
        if number == "order":
            how = p.pick(list(SORTED))
            report = [*bg.command(s, [], outfmt="0"), "-sorthsps", how]
            got = report_hits(folder.run(*report) or "")
            key = SORTED[how]
            ok = sorted(h[2] for h in got) == sorted(h[6] for h in table)
            for a, b in zip(got, got[1:]):
                ok = ok and (key is None or a[:2] != b[:2] or key(a) <= key(b) + 1e-9)
            if not ok:
                bg.script(folder, table_command, report)
                harness.code("print(done.stdout)")
            harness.check(ok, f"{s.program} -sorthsps {how} loses a hit or gives the wrong order", check=f"format 0: -sorthsps {how}", expected="the same hits in the new order", got=[h[:7] for h in got][:6], why=WHY)
            return
        other = bg.command(s, FIELDS if number in ("7", "10") else [], outfmt=number)
        commands = [table_command, other]
        if number == "11":
            other = [*other, "-out", "search.asn"]
            commands = [table_command, other, ["blast_formatter", "-archive", "search.asn", "-outfmt", " ".join(["6", *FIELDS])]]
            if folder.run(*other) is None:
                return
        result = folder.run(*commands[-1])
        if result is None:
            result = "no result"

        def compare(want, got):
            ok = want == got
            if not ok:
                bg.script(folder, *commands)
                harness.code("print(done.stdout)")
                want, got = [h for h in want if h not in got][:3], [h for h in got if h not in want][:3]
            harness.check(ok, f"Format {number} of {s.program} does not give the hits of the table", check=f"format {number}" + (" (ungapped)" if s.ungapped or s.program == "tblastx" else ""), expected=want, got=got, why=WHY)

        if number in ("7", "10", "11"):
            lines = [x for x in result.splitlines() if not x.startswith("#")]
            compare(text.splitlines(), [x.replace(",", "\t") for x in lines] if number == "10" else lines)
        elif number in ("5", "16", "15"):
            kind = "json" if number == "15" else "xml"
            found = json_hits(result) if number == "15" else xml_hits(result, 1 if number == "5" else 2)
            # format 5 writes X for the masked letters of the query, so its query text is left out
            keep = [i for i in range(len(FIELDS)) if number != "5" or FIELDS[i] != "qseq"]
            compare(*(sorted(tuple(places(s.program, h, kind)[i] for i in keep) for h in x) for x in (table, found)))
        elif number == "0":
            compare(sorted((h[7], h[8]) for h in table), sorted((int(a), int(b)) for a, b in re.findall(r"Identities = (\d+)/(\d+)", result)))
        else:
            found = []
            for line in result.splitlines():
                if line.startswith("@"):
                    continue
                f = line.split("\t")
                if int(f[1]) & 4:
                    continue
                cigar = [(int(n), op) for n, op in re.findall(r"(\d+)([MIDNSHP=X])", f[5])]
                score = next((int(x[5:]) for x in f[11:] if x.startswith("AS:i:")), None)
                sides = sorted((sum(n for n, op in cigar if op in "MI=X"), sum(n for n, op in cigar if op in "MD=X")))
                found.append((*sides, sum(n for n, op in cigar if op in "ID"), score))
            compare(sorted((*sorted((h[3] - h[2] + 1, abs(h[5] - h[4]) + 1)), h[9], h[6]) for h in table), sorted(found))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(FORMATS), len(bg.PROGRAMS), per=2))
