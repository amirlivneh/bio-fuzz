#!/usr/bin/env python3
"""Fuzz variants whose ends are not known exactly, such as the exon deletion ``c.(10+1_11-1)_(20+1_21-1)del``.

Tests that count copies of exons report such ranges: the end of the deletion lies between two known positions. Each input
is a gene and a range on the genome or the transcript, with question marks for limits that nobody knows. Checks:

1. Each known limit is converted to the position that it has on the other sequence, on both strands.
2. Unknown limits stay unknown and stay on the right side.
3. The way back gives the first name.
4. The parser writes each name as it was.
"""

import re

import hgvsgen as g

from biofuzz import harness

with harness.instrumented_imports("hgvs"):
    import hgvs.assemblymapper  # noqa: F401
    from hgvs.parsers import Parser
    from hgvs.variantmapper import VariantMapper

LocalData = g.provider()
parse = Parser().parse
WHY = "Reports of deleted and duplicated exons use these names. A wrong limit changes which exons are affected."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gene = g.draw_gene(p)
    low, high = min(e[2] for e in gene.exons) + 1, max(e[3] for e in gene.exons)
    style = p.pick(["exon", "positions"])
    if style == "exon" and len(gene.exons) > 2:  # the usual report: the ends lie in the introns around some exons
        rows = sorted([e[2], e[3]] for e in gene.exons)
        i = p.int(1, len(rows) - 2)
        j = p.int(i, len(rows) - 2)
        spots = [rows[i - 1][1] + 1, rows[i][0], rows[j][1] + 1, rows[j + 1][0]]
    else:
        spots = sorted(p.int(low, high) for _ in range(4))
    if not spots[0] < spots[1] < spots[2] < spots[3]:
        return
    if any(gene.middle(x) for x in spots):
        return  # the mapping target checks this number
    unknown = p.pick(["none", "none", "outer", "first", "last"])
    if unknown in ("outer", "first"):
        spots[0] = None
    if unknown in ("outer", "last"):
        spots[3] = None
    edit = p.pick(["del", "dup"])
    t = p.pick([gene.type, "n"])

    def text(ac, kind, limits):
        a, b, c, d = ["?" if x is None else x for x in limits]
        return f"{ac}:{kind}.({a}_{b})_({c}_{d}){edit}"

    on_tx = [None if x is None else gene.named(x, t) for x in (spots if gene.strand == 1 else spots[::-1])]
    text_g, text_t = text(g.CHROM, "g", spots), text(gene.ac, t, on_tx)
    source = g.setup(LocalData, gene)
    harness.note("variant", f"{text_g} is {text_t}")
    harness.code("mapper = VariantMapper(data)")
    mapper = VariantMapper(source)
    harness.feature("range", unknown, gene.strand, t, style)
    for name in (text_g, text_t):
        got = str(parse(name))
        harness.check(got == name, f"The parser writes {name} as {got}", check="ranges: read and write", expected=name, got=got, why=WHY)
    ways = ((f"g_to_{t}", text_g, text_t, [gene.ac]), (f"{t}_to_g", text_t, text_g, [g.CHROM]))
    for method, source_name, want, args in ways[:: p.pick([1, -1])]:
        harness.code(f"result = str(mapper.{method}(parse({source_name!r}), {args[0]!r}))", "print(result)")
        got = str(getattr(mapper, method)(parse(source_name), *args))
        cause = f"ranges: {method}"
        # The two halves change places when their limits have the same nearest base, with or without a question mark.
        if got != want and re.sub(r"(\(.*?\))_(\(.*?\))", r"\2_\1", got) == want:
            cause = "ranges: order of the limits next to a question mark"
        elif got != want and {low, high} & set(spots):
            cause = "ranges: limit at an end of the transcript"
        harness.check(got == want, f"{method} turns {source_name} into {got}", check=cause, expected=want, got=got, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
