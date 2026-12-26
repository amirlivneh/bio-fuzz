#!/usr/bin/env python3
"""Fuzz the objects that hold the results of a sequence search in Biopython (``Bio.SearchIO``).

Scripts read a BLAST or BLAT result, drop the hits they do not want, sort the rest, and look hits up by id.
Each input builds a small result and does the same steps on a plain Python list.

- ``result``: a BLAST table where a hit can have several ids (identical sequences share one entry). Hits are
  removed, added again, filtered, sliced and sorted. Copies stay in use next to the result they come from.
- ``match``: one match in several blocks, as BLAT and Exonerate report for a gene with introns, on either strand.
- ``block``: one alignment block, sliced by column.

1. A result holds the hits that the list holds, in the same order, with the same matches.
2. A hit is found under each of its ids. A removed hit is found under none of them.
3. A change to a filtered copy leaves the original alone, and the other way round.
4. Starts, ends, sizes and gaps between blocks agree with the block coordinates.
5. A slice of a block holds the columns that slicing the texts gives.
"""

import io

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import SearchIO
    from Bio.SearchIO import HSP, HSPFragment

FIELDS = "qseqid sallseqid pident length qstart qend sstart send evalue bitscore"
WHY = "A script that filters search results by id keeps or loses the wrong homologs."
COPIES = ["hit_filter()", "hsp_filter()", "slicing", "hit_map()", "hsp_map()", "a sorted copy", "a change to another result"]
IMPORTS = ["import io", "from Bio import SearchIO"]


class Copy:
    """A query result, its name in the script, and the hits that it must hold: (ids, scores of the matches)."""

    def __init__(self, name, q, hits):
        self.name, self.q, self.hits = name, q, hits


def table(p):
    """Hits as (ids, [bit scores]), and the BLAST table that lists them."""
    hits, rows, n = [], [], 0
    for i in range(p.int(1, 6)):
        ids = [f"sp{i}"] + [f"sp{i}.{j}" for j in range(p.pick([0, 1, 2, 3]))]
        scores = []
        for _ in range(p.int(1, 3)):
            n += 1
            start, size, score = p.int(1, 200), p.int(10, 90), float(p.int(40, 400))
            scores.append(score)
            rows.append(f"query1\t{';'.join(ids)}\t90.00\t{size}\t{n}\t{n + size - 1}\t{start}\t{start + size - 1}\t1e-{p.int(5, 60)}\t{score:.1f}")
        hits.append((tuple(ids), scores))
    return hits, "\n".join(rows) + "\n"


def agree(c, every, what):
    """Compare one result with its list. `every` is every hit that was ever in the table."""
    keys = [ids[0] for ids, _ in c.hits]
    cause = "del" if what.startswith("del") else "a copy" if what in COPIES else what  # one name for each bug
    harness.check([h.id for h in c.q] == keys and len(c.q) == len(keys) and c.q.hit_keys == keys, f"A search result holds the wrong hits after {what}",
                  check=f"hits after {what}", expected=keys, got=[h.id for h in c.q], why=WHY, priority=harness.HIGH)
    harness.check([[s.bitscore for s in h] for h in c.q] == [s for _, s in c.hits], f"A hit holds the wrong matches after {what}",
                  check=f"matches after {what}", expected=[s for _, s in c.hits], got=[[s.bitscore for s in h] for h in c.q], why=WHY, priority=harness.HIGH)
    for ids, _ in c.hits:
        for name in ids:
            with harness.rejects(KeyError) as r:
                found = c.q[name].id
            if not r.ok or found != ids[0] or name not in c.q or c.q.index(name) != keys.index(ids[0]):
                harness.code(f"found = {name!r} in {c.name}")
                harness.check(False, f"A hit is no longer found under one of its ids after {what}", check=f"other ids after {cause}",
                              expected=True, got=name in c.q, why=WHY, priority=harness.MID)
    for ids in every:
        if ids[0] in keys:
            continue
        for name in ids:
            if name in c.q:
                harness.code(f"found = {name!r} in {c.name}")
                harness.check(False, f"A result still claims to hold a hit that {what} removed", check=f"other ids after {cause}",
                              expected=False, got=True, priority=harness.MID,
                              why="The test `id in result` says yes, and reading that hit then fails with a KeyError.")


def remove(p, c):
    """Remove one hit or a range of hits. Returns what was done and the hits taken out by pop()."""
    i = p.int(0, len(c.hits) - 1)
    ids = c.hits[i][0]
    how = p.pick(["pop index", "pop id", "del id", "del index", "del slice"])
    key = p.pick(ids) if how.endswith("id") else i - len(c.hits) * p.bool()
    other = how.endswith("id") and key != ids[0]
    what = {"pop": "pop()", "del": "del"}[how[:3]] + (" by another id" if other else "")
    harness.feature("remove", how, other, len(ids))
    if how == "del slice":
        j = p.int(i, len(c.hits))
        harness.code(f"del {c.name}[{i}:{j}]")
        del c.q[i:j]
        del c.hits[i:j]
        return what, None
    if how[:3] == "del":
        harness.code(f"del {c.name}[{key!r}]")
        del c.q[key]
        c.hits.pop(i)
        return what, None
    harness.code(f"hit = {c.name}.pop({key!r})")
    hit = c.q.pop(key)
    harness.check(hit.id == ids[0], "pop() of a search result returns another hit", check="pop returns the hit", expected=ids[0], got=hit.id, why=WHY,
                  priority=harness.HIGH)
    return what, (hit, c.hits.pop(i))


def derive(p, c, name):
    """A new result made from this one, with the list that it must hold."""
    how = p.pick(["hit_filter", "hsp_filter", "slice", "hit_map", "hsp_map", "sort"])
    harness.feature("derive", how)
    if how == "hit_filter":
        least = p.int(1, 3)
        harness.code(f"{name} = {c.name}.hit_filter(lambda hit: len(hit) >= {least})")
        return how + "()", Copy(name, c.q.hit_filter(lambda hit: len(hit) >= least), [h for h in c.hits if len(h[1]) >= least])
    if how == "hsp_filter":
        least = p.int(40, 400)
        harness.code(f"{name} = {c.name}.hsp_filter(lambda hsp: hsp.bitscore >= {least})")
        kept = [(ids, [s for s in scores if s >= least]) for ids, scores in c.hits]
        return how + "()", Copy(name, c.q.hsp_filter(lambda hsp: hsp.bitscore >= least), [h for h in kept if h[1]])
    if how == "slice":
        i, step = p.int(0, len(c.hits)), p.pick([1, 1, 2, -1])
        key = slice(i, None, step)
        harness.code(f"{name} = {c.name}[{i}::{step}]")
        return "slicing", Copy(name, c.q[key], c.hits[key])
    if how == "hit_map":
        harness.code(f"{name} = {c.name}.hit_map(lambda hit: hit[:1])  # the first match of each hit")
        return how + "()", Copy(name, c.q.hit_map(lambda hit: hit[:1]), [(ids, s[:1]) for ids, s in c.hits])
    if how == "hsp_map":
        harness.code(f"{name} = {c.name}.hsp_map(lambda hsp: hsp)")
        return how + "()", Copy(name, c.q.hsp_map(lambda hsp: hsp), list(c.hits))
    reverse = p.bool()
    harness.code(f"{name} = {c.name}.sort(key=lambda hit: hit[0].bitscore, reverse={reverse}, in_place=False)")
    return "a sorted copy", Copy(name, c.q.sort(key=lambda hit: hit[0].bitscore, reverse=reverse, in_place=False),
                                 sorted(c.hits, key=lambda h: h[1][0], reverse=reverse))


def test_result(p):
    hits, text = table(p)
    every = [ids for ids, _ in hits]
    harness.note("ids of each hit", every)
    harness.code(f"table = {text!r}\nresult = SearchIO.read(io.StringIO(table), 'blast-tab', fields={FIELDS!r})", imports=IMPORTS)
    copies = [Copy("result", SearchIO.read(io.StringIO(text), "blast-tab", fields=FIELDS), hits)]
    agree(copies[0], every, "reading")
    for step in range(p.int(1, 5)):
        c = p.pick(copies)
        if not c.hits:
            continue
        op = p.pick(["remove", "remove", "derive", "derive", "sort"])
        out = None
        if op == "remove":
            what, out = remove(p, c)
        elif op == "derive":
            what, new = derive(p, c, f"copy{step}")
            copies.append(new)
            agree(new, every, what)
        else:
            what, reverse = "sort()", p.bool()
            harness.code(f"{c.name}.sort(key=lambda hit: hit[0].bitscore, reverse={reverse})")
            c.q.sort(key=lambda hit: hit[0].bitscore, reverse=reverse)
            c.hits.sort(key=lambda h: h[1][0], reverse=reverse)
        agree(c, every, what)
        for other in copies:
            if other is not c:
                agree(other, every, "a change to another result")
        if out and p.bool():
            harness.code(f"{c.name}.append(hit)")
            c.q.append(out[0])
            c.hits.append(out[1])
            agree(c, every, "append()")


def test_match(p):
    """Blocks in the order of the query. On the reverse strand, the hit coordinates go down."""
    n, reverse = p.int(1, 6), p.bool()
    q, h, blocks = p.int(0, 50), p.int(0, 500), []
    for _ in range(n):
        size = p.int(3, 60)
        blocks.append([q, q + size, h, h + size])
        q, h = q + size + p.pick([0, 0, 1, 7]), h + size + p.int(1, 900)
    if reverse:
        end = h + 10
        for b in blocks:
            b[2:] = end - b[3], end - b[2]
    harness.feature("match", n, reverse)
    harness.code("from Bio.SearchIO import HSP, HSPFragment\n"
                 f"blocks = {blocks}  # query start and end, hit start and end\nfragments = []\nfor block in blocks:\n    f = HSPFragment('gene', 'read')\n"
                 "    f.query_start, f.query_end, f.hit_start, f.hit_end = block\n"
                 f"    f.query_strand, f.hit_strand = 1, {-1 if reverse else 1}\n    fragments.append(f)\nmatch = HSP(fragments)")
    fragments = []
    for b in blocks:
        f = HSPFragment("gene", "read")
        f.query_start, f.query_end, f.hit_start, f.hit_end = b
        f.query_strand, f.hit_strand = 1, -1 if reverse else 1
        fragments.append(f)
    i = p.int(0, n - 1)
    j = p.int(i + 1, n)
    match, blocks = HSP(fragments)[i:j], blocks[i:j]
    harness.code(f"match = match[{i}:{j}]")
    want = {}
    for side, at in (("query", 0), ("hit", 2)):
        spans = [(b[at], b[at + 1]) for b in blocks]
        low, high = min(s for s, _ in spans), max(e for _, e in spans)
        order = [sorted([a, b]) for a, b in zip(spans, spans[1:])]
        gaps = [(a[1], b[0]) for a, b in order]
        want |= {f"{side}_start": low, f"{side}_end": high, f"{side}_range": (low, high), f"{side}_span": high - low, f"{side}_range_all": spans,
                 f"{side}_span_all": [e - s for s, e in spans], f"{side}_inter_ranges": gaps, f"{side}_inter_spans": [b - a for a, b in gaps]}
    want["is_fragmented"] = len(blocks) > 1
    for name, value in want.items():
        got = getattr(match, name)
        if got != value:
            harness.code(f"value = match.{name}")
        harness.check(got == value, f"`{name}` of a match with several blocks disagrees with the blocks", check=f"match: {name}", expected=value, got=got,
                      why="These coordinates place exons and introns on the genome.", priority=harness.HIGH)


def test_block(p):
    n = p.int(2, 40)
    query, hit = ("".join(p.pick("ACGT-" if p.int(0, 5) == 0 else "ACGT") for _ in range(n)) for _ in range(2))
    marks = "".join("|" if a == b else " " for a, b in zip(query, hit))
    i = p.int(0, n - 1)
    j = p.int(i + 1, n)
    harness.feature("block", n > 20)
    harness.code("from Bio.SearchIO import HSPFragment\n"
                 f"block = HSPFragment('gene', 'read', hit={hit!r}, query={query!r}, molecule_type='DNA')\nblock.aln_annotation['similarity'] = {marks!r}\n"
                 f"block.query_strand, block.hit_strand = 1, -1\npart = block[{i}:{j}]\n"
                 "value = [str(part.query.seq), str(part.hit.seq), part.aln_annotation['similarity'], part.aln_span, part.query_strand, part.hit_strand, "
                 "part.hit_id, part.query_id]")
    block = HSPFragment("gene", "read", hit=hit, query=query, molecule_type="DNA")
    block.aln_annotation["similarity"] = marks
    block.query_strand, block.hit_strand = 1, -1
    part = block[i:j]
    got = [str(part.query.seq), str(part.hit.seq), part.aln_annotation["similarity"], part.aln_span, part.query_strand, part.hit_strand, part.hit_id, part.query_id]
    want = [query[i:j], hit[i:j], marks[i:j], j - i, 1, -1, "gene", "read"]
    harness.check(got == want, "A slice of an alignment block holds other columns or labels than the block", check="block: slice", expected=want, got=got,
                  why=WHY, priority=harness.HIGH)
    rows = [str(r.seq) for r in part.aln]
    harness.check(rows == want[:2], "The alignment of a sliced block differs from its rows", check="block: aln", expected=want[:2], got=rows, why=WHY)


MODES = [test_result, test_result, test_match, test_block]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    p.pick(MODES)(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES)))
