#!/usr/bin/env python3
"""Fuzz conversions for transcripts that differ from the genome: gaps and mismatches in the alignment.

About one RefSeq transcript in thirty has such a place. Each input is a small gene with one difference in most exons
(bases that only the genome has, bases that only the transcript has, or another letter) and a variant in an exon. Checks:

1. A variant that does not touch a difference has the position that the alignment gives, also behind the difference, and
   the way back gives the first name.
2. A deletion or replacement over a gap gives the altered transcript: the bases before it, the new letters, the bases after it.
3. The deleted letters in the result come from the sequence that the result is about.
"""

import hgvsgen as g

from biofuzz import harness

with harness.instrumented_imports("hgvs"):
    import hgvs.assemblymapper  # noqa: F401
    from hgvs.parsers import Parser
    from hgvs.variantmapper import VariantMapper

LocalData = g.provider()
parse = Parser().parse
WHY = "The converted name describes another place or another change, so a report names the wrong variant."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gene = g.draw_gene(p, gaps=True)
    if all(e[4].count("=") == 1 for e in gene.exons):
        return
    exon = p.pick([e for e in gene.exons if e[4].count("=") > 1])
    low, high = exon[2], exon[3]
    # The genome positions around the difference
    known = [(n, x) for n, x in enumerate(gene.places[exon[0]: exon[1]], exon[0] + 1) if x is not None]
    breaks = [x for (n, x), (m, y) in zip(known, known[1:]) if m - n != 1 or abs(y - x) != 1]
    around = breaks[0] if breaks else p.int(low + 1, high)
    first, last, kind, alt = g.draw_edit(p, gene.genome, p.pick([around + p.int(-14, 8), p.int(low + 2, high - 1)]), kinds=("sub", "del", "ins", "delins", "dup", "inv"))
    if not low + 1 < first <= last < high:
        return
    edit = g.edited(gene.genome, first, last, kind, alt)
    ref = gene.genome[first - 1: last]
    text_g = g.write(g.CHROM, "g", first, last, kind, alt, ref)
    t = p.pick([gene.type, "n"])
    source = g.setup(LocalData, gene)
    harness.note("alignment", ", ".join(e[4] for e in gene.exons))
    harness.note("variant", text_g)
    harness.code("mapper = VariantMapper(data)", f"result = str(mapper.g_to_{t}(parse({text_g!r}), {gene.ac!r}))", "print(result)")
    mapper = VariantMapper(source)

    at = {x: n for n, x in enumerate(gene.places, 1) if x is not None}
    s = gene.strand
    touched = range(first - 1, last + 2)
    clear = all(x in at for x in touched) and abs(at[last + 1] - at[first - 1]) == last + 2 - first
    covers = first in at and last in at and first - 1 in at and last + 1 in at and abs(at[first] - at[first - 1]) == 1 == abs(at[last + 1] - at[last])
    harness.feature("gap", clear, covers, kind)
    flipped = g.complement(alt) if s == -1 else alt
    if clear:
        a, b = sorted((at[first], at[last]))
        want = g.write(gene.ac, t, gene.number(a, t), gene.number(b, t), kind, flipped, gene.seq[a - 1: b])
        got = str(getattr(mapper, f"g_to_{t}")(parse(text_g), gene.ac))
        same_letters = gene.seq[a - 1: b] == (g.complement(ref) if s == -1 else ref)
        if kind in ("sub", "delins") and gene.seq[a - 1: b] == flipped:  # the variant gives the letters of the transcript
            want = g.write(gene.ac, t, gene.number(a, t), gene.number(b, t), "=", "")
        harness.check(got == want, f"g_to_{t} gives {text_g} the wrong name {got}", check=f"gaps: g_to_{t}, clear of the gap", expected=want, got=got, why=WHY)
        if same_letters:
            harness.code(f"result = str(mapper.{t}_to_g(parse({want!r}), {g.CHROM!r}))", "print(result)")
            back = str(getattr(mapper, f"{t}_to_g")(parse(want), g.CHROM))
            harness.check(back == text_g, f"{t}_to_g gives {want} the wrong name {back}", check=f"gaps: {t}_to_g, clear of the gap", expected=text_g, got=back, why=WHY)
        return
    if not covers or kind not in ("del", "delins") or edit[1] - edit[0] < 2:
        # hgvs may write a variant beside or inside a gap in more than one way, so this is only about names that can be read
        if kind != "inv" and all(1 <= x < len(gene.genome) for x in (first, last)):
            got = str(getattr(mapper, f"g_to_{t}")(parse(text_g), gene.ac))
            harness.check(got.endswith("delins") or g._NAME.match(got), f"g_to_{t} turns {text_g}, which is beside a gap of the alignment, into {got}", check="gaps: name of a variant beside the gap", got=got,
                          why="No other program can read the name.")
        return
    a, b = sorted((at[first], at[last]))
    if t == "c" and any(a <= x < b for x in gene.cds):
        return  # c. numbers have no 0, and hgvs counts over it, but few variants cover both a gap and the start or stop codon
    want_seq = gene.seq[: a - 1] + flipped + gene.seq[b:]
    # hgvs may keep a base that only the genome has when the variant ends next to it, so only variants with room count
    got = str(getattr(mapper, f"g_to_{t}")(parse(text_g), gene.ac))
    empty = got.endswith("delins")  # "delins" without the new letters, meant as a deletion
    v = g.read(got[:-3] if empty else got)
    got_seq = g.spliced(gene.seq, g.edited(gene.seq, gene.index(v.start, t), gene.index(v.end, t), v.kind, v.alt))
    best = g.described(gene.seq, g.smallest(gene.seq, (a - 1, b, flipped)))
    want = g.write(gene.ac, t, gene.number(best[0], t), gene.number(best[1], t), best[2], best[3], gene.seq[best[0] - 1: best[1]])
    harness.check(got_seq == want_seq, f"g_to_{t} turns {text_g}, which covers a gap of the alignment, into {got}", check=f"gaps: variant over the gap ({kind})",
                  expected=want, got=got, why=WHY)
    harness.check(not empty, f"g_to_{t} writes the deletion {text_g} as {got}, which is not a valid name", check="gaps: name of a deletion over the gap", expected=want, got=got,
                  why="No other program can read the name, and hgvs's own parser refuses it.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
