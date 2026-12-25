#!/usr/bin/env python3
"""Fuzz ``Bio.Blast``: BLAST result files read, written by Biopython and read again.

``searchio`` only reads BLAST XML. ``Bio.Blast`` also writes it, in both NCBI layouts (``XML`` and
``XML2``), and its records are lists of hits that hold alignments. Each input is a BLAST XML file
that starts from one of Biopython's test files. For a complete file that BLAST could have written
(``filefuzz.complete_blast``):

1. Written as XML or XML2 and read back, it has the same queries, the same hits in the same order,
   and the same number of alignments, scores and coordinates for each hit.
2. A hit is found under its name (``record[name]``), ``keys()`` lists the hits in order, and
   slices of records and hits hold the same items as the lists.
3. The text forms of the records, hits and alignments are built without an error.
"""

import io

import filefuzz
from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import numpy as np

    from Bio import Blast

FORMATS = ["XML", "XML2"]
WHY = ("BLAST results decide which genes and proteins are called related. A hit, score or coordinate that changes when results are "
       "saved and loaded changes that call.")


def load(body, limit=4):
    records = Blast.parse(io.BytesIO(body))
    out = []
    for record in records:
        out.append(record)
        if len(out) >= limit:
            break
    return records, out


def summary(found):
    out = []
    for record in found:
        hits = []
        for hit in record:
            hits.append((hit.target.id, [(a.score, a.coordinates.tolist() if isinstance(a.coordinates, np.ndarray) else None) for a in hit]))
        out.append((getattr(record.query, "id", None), hits))
    return out


def test_one_input(data: bytes) -> None:
    got = filefuzz.split(data, FORMATS)
    if got is None:
        return
    fmt, opt, body = got
    harness.note("written as", fmt)
    harness.note("file", body[:300])
    harness.attach("input.xml", filefuzz.text(body))
    harness.code("records = Blast.parse('input.xml')", "stream = io.BytesIO()", f"Blast.write(records, stream, fmt={fmt!r})", "stream.seek(0)",
                 "for record in Blast.parse(stream):", "    print(record.query.id, [(hit.target.id, len(hit)) for hit in record])",
                 imports=["import io", "from Bio import Blast"])
    if not filefuzz.complete_blast(body):  # not a file that BLAST writes: refusing it is right, whatever the error
        with harness.rejects():
            load(body)
        return
    with harness.rejects() as r:
        records, found = load(body)
        before = summary(found)
    if not r.ok or not found:
        return
    harness.feature("parsed", fmt, min(len(found), 3), min(sum(len(rec) for rec in found), 4))
    for record in found[:2]:
        names = [hit.target.id for hit in record]
        with harness.rejects() as r:
            keys = list(record.keys())
        if r.ok and len(set(names)) == len(names):
            harness.check(keys == names, "keys() of a BLAST record does not list its hits in order", check="keys list the hits", expected=names, got=keys,
                          priority=harness.MID, why=WHY)
            for name in names[:3]:
                harness.check(record[name].target.id == name, "A BLAST hit is not found under its own name", check="hit found by name", got=name, why=WHY)
        a, b = opt % (len(names) + 1), (opt >> 3) % (len(names) + 1)
        with harness.rejects() as r:
            part = [hit.target.id for hit in record[min(a, b):max(a, b)]]
        if r.ok:
            harness.check(part == names[min(a, b):max(a, b)], "A slice of a BLAST record holds other hits than the same slice of the list",
                          check="record slice", expected=names[min(a, b):max(a, b)], got=part, why=WHY)
        with harness.rejects():
            str(record), repr(record)
            for hit in record[:2]:
                str(hit), repr(hit), hit[:1]
                for alignment in hit[:2]:
                    str(alignment), alignment.annotations, alignment.target, alignment.query
    with harness.rejects():
        str(records), repr(records), records.program, records.version, records.db, records.param
    stream = io.BytesIO()
    try:
        with harness.rejects(strict=True) as r:
            source = Blast.parse(io.BytesIO(body))
            Blast.write(source, stream, fmt=fmt)
    except KeyError as e:
        if e.args and isinstance(e.args[0], str):
            return  # a damaged file without a statistic or parameter that every BLAST run reports
        raise
    except UnicodeDecodeError:
        return  # a damaged file with bytes that are not letters in a sequence
    if not r.ok:
        return
    with harness.rejects(strict=True) as r:
        _, back = load(stream.getvalue())
        after = summary(back)
    if not r.ok:
        return
    with harness.rejects() as r:  # the whole file must be readable for the comparison to be fair
        complete = len(list(Blast.parse(io.BytesIO(body)))) >= len(found)
    if r.ok and complete:
        harness.check([q for q, _ in after] == [q for q, _ in before] and [[h for h, _ in hs] for _, hs in after] == [[h for h, _ in hs] for _, hs in before],
                      f"Queries or hits change when BLAST results are written as {fmt} and read back", check=f"queries and hits kept in {fmt}",
                      expected=[(q, [h for h, _ in hs]) for q, hs in before][:3], got=[(q, [h for h, _ in hs]) for q, hs in after][:3], why=WHY)
        harness.check(after == before, f"Scores or coordinates of alignments change when BLAST results are written as {fmt} and read back",
                      check=f"alignments kept in {fmt}", expected=before[:1], got=after[:1], why=WHY)


def accepts(fmt, body):
    return bool(load(body, limit=1)[1])


def seeds():
    return filefuzz.seeds(FORMATS, accepts, filefuzz.small_blast_files(), per_format=80)


def tokens():
    return harness.literals("Bio.Blast._parser", "Bio.Blast._writers", limit=1200)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, tokens=tokens, time_limit=5)
