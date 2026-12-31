#!/usr/bin/env python3
"""Fuzz the conversion of variants between the genome (g.), a transcript (n.) and its coding sequence (c.).

Each input is a small gene without alignment gaps and a variant anywhere on it: in an exon, an intron, an untranslated
region, over a splice site or next to the gene. It is converted with VariantMapper or AssemblyMapper. Checks:

1. The positions of the converted name are those that the nomenclature gives, for both strands.
2. The converted name describes the same altered genome.
3. The way back gives the first name, and the way through n. gives the same result as the direct way.
4. AssemblyMapper returns the most 3' name on the sequence of the result.
"""

import hgvsgen as g

from biofuzz import harness

with harness.instrumented_imports("hgvs"):
    import hgvs
    from hgvs.assemblymapper import AssemblyMapper
    from hgvs.parsers import Parser
    from hgvs.variantmapper import VariantMapper

LocalData = g.provider()
parse = Parser().parse
WHY = "The converted name describes another place or another change, so a report names the wrong variant."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gene = g.draw_gene(p)
    low, high = min(e[2] for e in gene.exons), max(e[3] for e in gene.exons)
    strict = harness.setting("strict_bounds", p.pick([True, True, False]), True)
    around = p.pick(["anywhere", "edge", "exon"])
    if around == "anywhere":
        start = p.int(low + 1, high) if strict else p.int(20, len(gene.genome) - 20)
    elif around == "edge":
        start = p.pick([x for e in gene.exons for x in (e[2] + 1, e[3])]) + p.int(-3, 3)
    else:
        e = p.pick(gene.exons)
        start = p.int(e[2] + 1, e[3])
    if strict:
        start = min(max(start, low + 1), high)
    first, last, kind, alt = g.draw_edit(p, gene.genome, start)
    if strict and not low < first <= last <= high:
        return
    outside = first <= low or last > high
    edit = g.edited(gene.genome, first, last, kind, alt)
    if outside and g.spliced(gene.genome, edit) == gene.genome:
        return  # nobody names the unchanged sequence next to a transcript; hgvs cannot read its letters there
    text_g = g.write(g.CHROM, "g", first, last, kind, alt, gene.genome[first - 1: last])
    t = p.pick([gene.type, "n", gene.type])
    mapper_name = harness.setting("mapper", p.pick(["VariantMapper", "AssemblyMapper"]), "VariantMapper")
    options = {k: v for k, v, d in (("replace_reference", p.pick([True, True, False]), True), ("prevalidation_level", p.pick(["EXTRINSIC", "INTRINSIC", None]), "EXTRINSIC")) if harness.setting(k, v, d) != d}
    assembly = mapper_name == "AssemblyMapper"
    source = g.setup(LocalData, gene)
    if not strict:
        harness.code("hgvs.global_config.mapping.strict_bounds = False")
    harness.code(f"mapper = {mapper_name}({', '.join(['data', *(f'{k}={v!r}' for k, v in options.items())])})")
    harness.note("variant", text_g)
    hgvs.global_config.mapping.strict_bounds = strict
    try:
        mapper = (AssemblyMapper if assembly else VariantMapper)(source, **options)

        def convert(method, text, *args):
            """mapper.g_to_c(text, transcript), with the line for the script"""
            harness.code(f"result = str(mapper.{method}(parse({', '.join([repr(text) + ')', *map(repr, args)])}))", "print(result)")
            return str(getattr(mapper, method)(parse(text), *args))

        back_args = [] if assembly else [g.CHROM]
        a, b = (first, last) if gene.strand == 1 else (last, first)
        number_a, number_b = gene.named(a, t), gene.named(b, t)
        flipped = g.complement(alt) if gene.strand == -1 else alt
        ref = gene.genome[first - 1: last]
        expected = g.write(gene.ac, t, number_a, number_b, kind, flipped, g.complement(ref) if gene.strand == -1 else ref)
        middle = gene.middle(first) or gene.middle(last)
        exonic = "+" not in number_a[1:] + number_b[1:] and "-" not in number_a[1:] + number_b[1:]
        inside = [e for e in gene.exons if e[2] < first and last <= e[3]]
        harness.feature("place", exonic, bool(inside), t, kind)

        got = convert(f"g_to_{t}", text_g, gene.ac)
        harness.check(gene.same(got, edit), f"g_to_{t} turns {text_g} into another variant, {got}", check=f"g_to_{t}: same variant", expected=expected, got=got, why=WHY)
        if not assembly and outside and gene.strand == -1:
            pass  # hgvs says that it moves such a variant to the 5' side first
        elif not assembly:
            check = "middle of an intron" if middle and got != expected and gene.strand == -1 else f"g_to_{t}: name"
            harness.check(got == expected, f"g_to_{t} gives {text_g} the wrong name {got}", check=check, expected=expected, got=got,
                          why="The nomenclature gives each position one number. Another number for the same position looks like another variant in a database." if check.startswith("middle") else WHY)
        elif inside and exonic and kind not in ("=",) and low < first and last < high:
            e = inside[0]
            on_tx = gene.on_transcript(got)
            best = g.smallest(gene.seq, gene.on_transcript(expected), 3, e[0], e[1])
            if best[0] > e[0] and best[1] < e[1] and g.described(gene.seq, best)[2] != "=" and g.described(gene.seq, best)[0] > e[0]:
                x, y, what, letters = g.described(gene.seq, best)
                harness.check(g.smallest(gene.seq, on_tx, 3, e[0], e[1]) == best and g.read(got).kind == what,
                              f"AssemblyMapper.g_to_{t} does not return the most 3' name of {text_g}", check="AssemblyMapper: most 3' name on the transcript",
                              expected=g.write(gene.ac, t, gene.number(x, t), gene.number(y, t), what, letters, gene.seq[x - 1: y]), got=got, why="Two reports of one variant then have different names.")

        if gene.between_exons(got):
            back = convert(f"{t}_to_g", got, *back_args)
            harness.check(gene.same(back, edit), f"{t}_to_g turns the insertion {got} between two exons into {back}, which removes the intron", check="insertion between two exons",
                          expected=text_g, got=back, why="A few inserted bases become the loss of a whole intron on the genome.")
            return
        back = convert(f"{t}_to_g", got if assembly else expected, *back_args)
        harness.check(gene.same(back, edit), f"{t}_to_g turns {got if assembly else expected} into another variant, {back}", check=f"{t}_to_g: same variant", expected=text_g, got=back, why=WHY)
        if not assembly:
            harness.check(back == text_g, f"{t}_to_g gives {expected} the wrong name {back}", check=f"{t}_to_g: name", expected=text_g, got=back, why=WHY)
        else:
            best = g.smallest(gene.genome, edit)
            want = g.described(gene.genome, best)
            if want[2] != "=" and kind != "=":
                want_text = g.write(g.CHROM, "g", *want, gene.genome[want[0] - 1: want[1]])
                harness.check(back == want_text, f"AssemblyMapper.{t}_to_g does not return the most 3' name", check="AssemblyMapper: most 3' name on the genome",
                              expected=want_text, got=back, why="Two reports of one variant then have different names.")

        if t == "c" or gene.type == "c":
            other = "n" if t == "c" else "c"
            text_t = got if assembly else expected
            v = g.read(text_t)

            def number(token):
                digits, offset = (token, "") if token[1:].isdigit() or token.isdigit() else (token[: max(token.rfind("+"), token.rfind("-"))], token[max(token.rfind("+"), token.rfind("-")):])
                return gene.number(gene.index(digits, t), other) + offset

            want = g.write(gene.ac, other, number(v.start), number(v.end), v.kind, v.alt, v.ref)
            crossed = convert(f"{t}_to_{other}", text_t)
            harness.check(gene.same(crossed, edit), f"{t}_to_{other} turns {text_t} into another variant, {crossed}", check=f"{t}_to_{other}: same variant", expected=want, got=crossed, why=WHY)
            if not assembly:
                harness.check(crossed == want, f"{t}_to_{other} gives {text_t} the wrong name", check=f"{t}_to_{other}: name", expected=want, got=crossed, why=WHY)
    finally:
        hgvs.global_config.mapping.strict_bounds = True


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
