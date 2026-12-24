#!/usr/bin/env python3
"""Fuzz ``Bio.Blast.NCBIXML``, the older reader of BLAST XML results, against ``Bio.Blast.parse``.

Biopython has two readers for the same BLAST XML files. ``NCBIXML`` is the older one and many
scripts still use it. Each input is a BLAST XML file that starts from one of Biopython's test
files. For a file that ``NCBIXML`` accepts:

1. ``NCBIXML.read`` returns the only record of a file with one record, and refuses a file with no
   record or with several.
2. Every record has one description per hit; the description shows the score and the E-value of the
   first alignment of its hit; the text forms of records, hits and alignments are built without an
   error.
3. When ``Bio.Blast.parse`` accepts the file too, and the file has every field once, both readers
   give the same queries, the same hits in the same order, and the same score, bit score, E-value,
   identities, gaps and length for every alignment.
"""

import io
import re

import filefuzz
from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Blast
    from Bio.Blast import NCBIXML

FORMATS = ["parse", "read"]
WHY = ("BLAST results decide which genes and proteins are called related. Two readers of one file that give different hits or scores "
       "lead two scripts to different conclusions from the same search.")
BLOCK = re.compile(rb"<(?:Hsp|Hit|HitDescr|Iteration|Search|BlastOutput2|Report|Statistics|Parameters)>")
FIELD = re.compile(rb"<([A-Za-z_][\w-]*)>[^<]*</")


def old_records(body, limit=4):
    # The whole file is read: a generator of NCBIXML.parse that is dropped early raises while it is closed.
    return [record for n, record in enumerate(NCBIXML.parse(io.BytesIO(body))) if n < limit]


def old_summary(records):
    out = []
    for record in records:
        hits = []
        for alignment in record.alignments:
            hits.append((alignment.hit_id, alignment.length,
                         [(h.score, h.bits, h.expect, h.identities, h.gaps, h.align_length) for h in alignment.hsps]))
        out.append((record.query_id, record.query, record.query_letters, hits))
    return out


def new_summary(body, limit=4):
    out = []
    for record in Blast.parse(io.BytesIO(body)):
        hits = []
        for hit in record:
            hsps = []
            for a in hit:
                notes = a.annotations
                hsps.append((a.score, notes.get("bit score"), notes.get("evalue"), notes.get("identity"), notes.get("gaps"),
                             a.shape[1] if a.coordinates is not None else None))
            hits.append((hit.target.id, len(hit.target.seq), hsps))
        out.append((record.query.id, record.query.description, len(record.query.seq), hits))
        if len(out) >= limit:
            break
    return out


def every_field_once(body: bytes) -> bool:
    """True when no block of the file repeats a field.

    A damaged file can hold a field twice in one block. The two readers then keep different copies,
    and no copy is the right one, so such a file is not compared.
    """
    for block in BLOCK.split(body):
        names = FIELD.findall(block)
        if len(names) != len(set(names)):
            return False
    return True


def same_number(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a == b or abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def test_one_input(data: bytes) -> None:
    got = filefuzz.split(data, FORMATS)
    if got is None:
        return
    how, opt, body = got
    harness.note("file", body[:300])
    harness.attach("input.xml", filefuzz.text(body))
    harness.code("for record in NCBIXML.parse(open('input.xml', 'rb')):",
                 "    print(record.query_id, [(a.hit_id, [(h.score, h.expect) for h in a.hsps]) for a in record.alignments])",
                 "for record in Blast.parse('input.xml'):",
                 "    print(record.query.id, [(hit.target.id, [(a.score, a.annotations['evalue']) for a in hit]) for hit in record])",
                 imports=["from Bio import Blast", "from Bio.Blast import NCBIXML"])
    with harness.rejects() as r:
        records = old_records(body)
        before = old_summary(records)
    if not r.ok or not records:
        return
    if how == "read":
        with harness.rejects() as r:
            total = len(old_records(body, limit=3))
        if not r.ok:
            return
        with harness.rejects(ValueError) as r:
            one = NCBIXML.read(io.BytesIO(body))
        harness.check(r.ok == (total == 1), "NCBIXML.read accepts a file with several records, or refuses a file with one record",
                      check="read wants exactly one record", expected=f"{total} record(s) in the file", got="a record" if r.ok else str(r.error)[:120], why=WHY)
        if r.ok:
            harness.check(old_summary([one]) == before[:1], "NCBIXML.read returns another record than NCBIXML.parse", check="read equals parse",
                          expected=before[:1], got=old_summary([one]), why=WHY)
    clean = every_field_once(body)
    for record in records:
        harness.check(len(record.descriptions) == len(record.alignments), "A record has another number of descriptions than hits",
                      check="one description per hit", expected=len(record.alignments), got=len(record.descriptions), why=WHY)
        for description, alignment in zip(record.descriptions, record.alignments):
            first = alignment.hsps[0] if alignment.hsps else None
            # A damaged file can lack the score of the first alignment; the description then shows a later one.
            if clean and first is not None and first.score is not None and first.expect is not None:
                harness.check(same_number(description.score, first.score) and same_number(description.e, first.expect),
                              "The description of a hit shows another score or E-value than the first alignment of the hit",
                              check="description shows the first alignment", expected=(first.score, first.expect),
                              got=(description.score, description.e), why=WHY)
    if opt % 4 == 0:
        with harness.rejects(strict=True):
            for record in records[:1]:
                for name in ("application", "version", "database", "expect", "matrix", "sc_match", "sc_mismatch", "gap_penalties",
                             "num_letters_in_database", "effective_search_space", "ka_params", "filter"):
                    getattr(record, name, None)
    if clean:
        compare_readers(body, before)
    # Last, so that an error here does not hide the comparisons above.
    for record in records:
        for description, alignment in zip(record.descriptions, record.alignments):
            with harness.rejects(strict=True):
                str(alignment)
                for hsp in alignment.hsps[:3]:
                    str(hsp)
                str(description)


def compare_readers(body, before):
    """The other reader, on files that hold every field once."""
    with harness.rejects() as r:
        complete = len(old_records(body, limit=5)) <= 4
        after = new_summary(body)
    if not r.ok or not complete:
        return
    harness.check([(q[0], [h[0] for h in q[3]]) for q in before] == [(q[0], [h[0] for h in q[3]]) for q in after],
                  "NCBIXML and Bio.Blast.parse read different queries or hits from one BLAST XML file", check="same queries and hits",
                  expected=[(q[0], [h[0] for h in q[3]]) for q in after][:2], got=[(q[0], [h[0] for h in q[3]]) for q in before][:2], why=WHY)
    for old_query, new_query in zip(before, after):
        for (name, old_length, old_hsps), (_, new_length, new_hsps) in zip(old_query[3], new_query[3]):
            harness.check(len(old_hsps) == len(new_hsps), "NCBIXML and Bio.Blast.parse read another number of alignments for a hit",
                          check="same number of alignments", expected=len(new_hsps), got=len(old_hsps), why=WHY)
            for old_hsp, new_hsp in zip(old_hsps, new_hsps):
                harness.check(all(same_number(a, b) for a, b in zip(old_hsp[:3], new_hsp[:3])),
                              "NCBIXML and Bio.Blast.parse read another score, bit score or E-value for an alignment", check="same scores",
                              expected=new_hsp[:3], got=old_hsp[:3], why=WHY)
                if None not in old_hsp[3:] and None not in new_hsp[3:]:
                    harness.check(old_hsp[3:] == new_hsp[3:], "NCBIXML and Bio.Blast.parse read other identities, gaps or length for an alignment",
                                  check="same identities, gaps and length", expected=new_hsp[3:], got=old_hsp[3:], why=WHY)


def accepts(fmt, body):
    return bool(old_records(body, limit=1))


def keep_first(body: bytes, tag: bytes, count: int) -> bytes:
    """``body`` without the ``<tag>`` blocks after the first ``count`` ones of each parent block."""
    pattern = re.compile(rb"<" + tag + rb">.*?</" + tag + rb">\s*", re.S)
    out, last, kept, parent_end = [], 0, 0, -1
    for m in pattern.finditer(body):
        between = body[last: m.start()]
        if between.strip():  # text between two blocks: a new parent starts
            kept = 0
        out.append(between)
        if kept < count:
            out.append(m.group(0))
        kept += 1
        last = m.end()
    out.append(body[last:])
    return b"".join(out)


def small_files():
    """Biopython's BLAST XML test files, cut to a few hits and alignments so that each one stays a whole file."""
    root = harness.upstream("Tests", "Blast")
    if root is None:
        return []
    out = []
    for path in sorted(root.glob("*.xml"), key=lambda q: (q.stat().st_size, q.name)):
        body = path.read_bytes()
        if len(body) > 4_000_000:
            continue
        for tag, count in ((b"Hsp", 2), (b"Hit", 3), (b"Iteration", 2), (b"BlastOutput2", 2), (b"Hit", 1), (b"Hsp", 1), (b"Iteration", 1)):
            if len(body) > 6000:
                body = keep_first(body, tag, count)
        if len(body) <= 16000:  # max_len of the target in project.yaml, less the two option bytes
            out.append((path.name, body))
    return out


def seeds():
    return filefuzz.seeds(FORMATS, accepts, small_files(), per_format=80)


def tokens():
    return harness.literals("Bio.Blast.NCBIXML", limit=1200)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds, tokens=tokens, time_limit=5)
