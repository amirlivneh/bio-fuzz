#!/usr/bin/env python3
"""Fuzz Boltz's MSA parsers (A3M and CSV) against a reference parser.

Each input builds a multiple sequence alignment: a query row, then hit rows with gaps (``-``),
insertions (lowercase), duplicates, unknown residues (X, B, Z, U, O, J), comments, blank lines and
UniRef headers with taxonomy. It sets ``max_seqs`` and whether the file is gzipped, then checks:

1. ``parse_a3m`` (plain and .gz) gives exactly the residues, deletion counts and sequence table that
   the A3M format defines (a lowercase run before a residue is a deletion of that length).
2. ``parse_csv`` on the same rows gives the same MSA, and taxonomy keys come through.
3. ``max_seqs`` limits the number of sequences and never drops the query.
"""

import gzip
import tempfile
from pathlib import Path

from biofuzz import harness

with harness.instrumented_imports("boltz"):
    from boltz.data import const
    from boltz.data.parse.a3m import parse_a3m
    from boltz.data.parse.csv import parse_csv

import pandas as pd  # noqa: E402

AA = "ARNDCEQGHILKMFPSTWYV"
RARE = "XBZUOJ"


def reference(rows, max_seqs):
    """Parse rows per the A3M definition; deduplicate the way Boltz does (gaps removed, case folded)."""
    seen, seqs, res, dels = set(), [], [], []
    for taxon, line in rows:
        key = line.replace("-", "").upper()
        if key in seen:
            continue
        seen.add(key)
        r, d, count = [], [], 0
        for c in line:
            if c.islower():
                count += 1
                continue
            r.append(const.token_ids[const.prot_letter_to_token[c]])
            if count:
                d.append((len(r) - 1, count))
                count = 0
        seqs.append((len(seqs), taxon, len(res), len(res) + len(r), len(dels), len(dels) + len(d)))
        res.extend(r)
        dels.extend(d)
        if max_seqs is not None and len(seqs) >= max_seqs:
            break
    return seqs, res, dels


def as_lists(msa):
    return [[tuple(int(v) for v in s) for s in msa.sequences], [int(r["res_type"]) for r in msa.residues],
            [(int(d["res_idx"]), int(d["deletion"])) for d in msa.deletions]]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    L = p.int(1, 30)
    query = "".join(p.pick(AA + (RARE if p.int(0, 5) == 0 else "")) for _ in range(L))
    rows = [(-1, query)]
    for _ in range(p.int(0, 8)):
        if p.int(0, 4) == 0:
            rows.append((-1, p.pick([r for _, r in rows])))  # duplicate
            continue
        line = []
        for c in query:
            k = p.int(0, 9)
            if k == 0:
                line.append("-")
            elif k == 1:
                line.append(p.pick(AA + RARE))
            else:
                line.append(c)
            if p.int(0, 6) == 0:
                line.append("".join(p.pick(AA + "x").lower() for _ in range(p.pick([1, 2, p.int(1, 300)]))))
        rows.append((p.pick([-1, p.int(1, 99999)]), "".join(line)))
    max_seqs = p.pick([None, None, 1, p.int(1, 10)])
    gz = p.bool()

    text = []
    for i, (taxon, line) in enumerate(rows):
        if p.int(0, 5) == 0:
            text.append(p.pick(["", "#comment", "   "]))
        text.append(f">UniRef100_U{i} n=1" if taxon != -1 else f">hit{i} desc")
        text.append(line)
    a3m = "\n".join(text) + "\n"
    taxonomy = {f"U{i}": t for i, (t, _) in enumerate(rows) if t != -1}
    harness.note("a3m", a3m)
    harness.note("settings", dict(max_seqs=max_seqs, gzip=gz))
    harness.code(
        f"Path('msa.a3m').write_text({a3m!r})",
        f"msa = parse_a3m(Path('msa.a3m'), taxonomy={taxonomy!r}, max_seqs={max_seqs!r})",
        "print(msa.sequences, msa.residues, msa.deletions)",
        imports=["from pathlib import Path", "from boltz.data.parse.a3m import parse_a3m"],
    )

    want = list(reference(rows, max_seqs))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / ("msa.a3m.gz" if gz else "msa.a3m")
        if gz:
            with gzip.open(path, "wt") as f:
                f.write(a3m)
        else:
            path.write_text(a3m)
        got = as_lists(parse_a3m(path, taxonomy, max_seqs))
        harness.check(
            got == want,
            "parse_a3m reads the alignment differently from the A3M format: residues, insertion counts or the "
            "sequence table are wrong",
            check="A3M parse matches reference", expected=want, got=got,
            why="The MSA is the main evolutionary input to Boltz's structure prediction; misread residues or "
                "deletion counts silently change the prediction.")
        harness.check(not want[0] or got[0][0][0] == 0, "parse_a3m drops the query sequence",
                      check="query kept", got=got[0][:1])

        csv = Path(d) / "msa.csv"
        pd.DataFrame({"key": [t if t != -1 else "" for t, _ in rows], "sequence": [r for _, r in rows]}).to_csv(csv, index=False)
        harness.note("csv", csv.read_text())
        got_csv = as_lists(parse_csv(csv, max_seqs))
        harness.check(got_csv == want,
                      "parse_csv reads the same alignment differently from parse_a3m", priority=harness.MID,
                      check="CSV parse matches A3M", expected=want, got=got_csv)


if __name__ == "__main__":
    harness.run(test_one_input)
