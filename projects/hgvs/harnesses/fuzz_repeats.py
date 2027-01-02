#!/usr/bin/env python3
"""Fuzz the text display of a variant (``PrettyPrint``) around tandem repeats, such as the CAG repeat of Huntington's disease.

Each input is a gene with a tandem repeat and a variant that adds or removes copies. Checks:

1. The line ``ref>alt``, for example ``CAG[17]>CAG[42]``, written out in letters, is the change of the variant.
2. The names in the display are those of AssemblyMapper.
3. The rows with the sequence have the letters of the chromosome.
4. Other variants, in any exon and also in a transcript that differs from the genome, can be displayed from each of their names.
5. ``full_house`` gives the names of AssemblyMapper, and ``format_sequence`` shows the letters of the sequence.
"""

import re

import hgvsgen as g

from biofuzz import harness

with harness.instrumented_imports("hgvs"):
    from hgvs.assemblymapper import AssemblyMapper
    from hgvs.parsers import Parser
    from hgvs.pretty.prettyprint import PrettyPrint
    from hgvs.utils import context

LocalData = g.provider()
parse = Parser().parse
WHY = "The number of copies decides the diagnosis of repeat diseases, and people read it from this display."


def expand(text):
    return re.sub(r"([ACGT]+)\[(\d+)\]", lambda m: m.group(1) * int(m.group(2)), text)


def others(p):
    """Variants of every kind, from the name on the genome or on the transcript"""
    gene = g.draw_gene(p, gaps=p.bool())
    exon = p.pick(gene.exons)
    first, last, kind, alt = g.draw_edit(p, gene.genome, p.int(exon[2] + 2, exon[3] - 2), 8, ("sub", "del", "ins", "dup", "delins", "="))
    if first <= exon[2] + 1 or last >= exon[3]:
        return
    edit = g.edited(gene.genome, first, last, kind, alt)
    if kind != "=" and (g.smallest(gene.genome, edit, 5)[0] < 21 or g.smallest(gene.genome, edit, 3)[1] > len(gene.genome) - 21):
        return
    text = g.write(g.CHROM, "g", first, last, kind, alt, gene.genome[first - 1: last])
    source = g.setup(LocalData, gene)
    harness.note("variant", text)
    mapper = AssemblyMapper(source)
    how = p.pick(["display", "display", "names", "sequence"])
    harness.code("mapper = AssemblyMapper(data)", f"variant = parse({text!r})")
    harness.feature("others", how, kind)
    plain = all(e[4].count("=") == 1 for e in gene.exons)
    if how == "sequence":
        size, low = p.pick([3, 10, 5]), p.int(0, 30)
        high = p.int(low + 1, len(gene.seq))
        harness.code("from hgvs.utils import context", f"print(''.join(context.format_sequence({gene.seq!r}, {low}, {high}, {size})))")
        rows = [x for x in context.format_sequence(gene.seq, low, high, size) if re.match(r" *\d+ : ", x)]
        got = "".join(re.sub(r"[^ACGT]", "", x.split(" : ")[1]) for x in rows)
        harness.check(got == gene.seq[low:high], "format_sequence shows other letters than the sequence", check="format_sequence: letters", expected=gene.seq[low:high], got=got, why=WHY)
        firsts = [int(x.split(" : ")[0]) for x in rows]
        at, want = low, []
        for x in rows:
            want.append(at + 1)
            at += len(re.sub(r"[^ACGT]", "", x.split(" : ")[1]))
        harness.check(firsts == want, "format_sequence shows wrong numbers of the lines", check="format_sequence: numbers", expected=want, got=firsts, why=WHY)
        return
    if gene.type == "n":
        return  # the display of these transcripts has a check of its own
    if how == "names":
        if not plain or kind == "=":
            return
        name = mapper.g_to_c(parse(text), gene.ac)
        given = p.pick([(text, gene.ac), (str(name), None), (str(mapper.c_to_n(name)), None)])
        harness.code("from hgvs.utils import context", f"found = context.full_house(mapper, parse({given[0]!r}), {given[1]!r})", "print({k: str(v) for k, v in found.items()})")
        found = {k: str(v) for k, v in context.full_house(mapper, parse(given[0]), given[1]).items()}
        want = {"g": text if given[1] else str(mapper.c_to_g(name)), "c": str(mapper.g_to_c(parse(text), gene.ac)), "n": str(mapper.c_to_n(name)), "p": str(mapper.c_to_p(name))}
        harness.check(found == want, f"full_house gives other names than AssemblyMapper for {given[0]}", check="full_house", expected=want, got=found, why=WHY)
        return
    options = {k: v for k, v, d in (("use_color", p.bool(), False), ("show_legend", p.bool(), True), ("infer_hgvs_c", p.bool(), True), ("show_reverse_strand", p.bool(), False), ("reverse_display", p.bool(), True)) if harness.setting(k, v, d) != d}
    shown_from = p.pick(["g", "g alone", "c"]) if plain and kind != "=" else p.pick(["g", "g alone"])
    given = (str(mapper.g_to_c(parse(text), gene.ac)), None) if shown_from == "c" else (text, gene.ac if shown_from == "g" else None)
    harness.setting("display of", shown_from, "g")
    harness.code("from hgvs.pretty.prettyprint import PrettyPrint", f"display = PrettyPrint(data, mapper{''.join(f', {k}={v}' for k, v in options.items())})", f"print(display.display(parse({given[0]!r}), {given[1]!r}))")
    shown = re.sub("\x1b\\[[0-9;]*m", "", PrettyPrint(source, mapper, **options).display(parse(given[0]), given[1]))
    lines = shown.split()
    if shown_from != "c":
        harness.check(text in lines, f"The display has another name for {text}", check="display: name on the genome", expected=text, got=lines[:8], why=WHY)
    if shown_from != "g alone" or options.get("infer_hgvs_c", True):
        want = given[0] if shown_from == "c" else str(mapper.g_to_c(parse(text), gene.ac))
        harness.check(want in lines, f"The display has another name for {text}", check="display: name", expected=want, got=lines[:8], why=WHY)
    got = next((m.group(1) for m in re.finditer(r"^seq\s*->\s*: ?([ACGT]+)\s*$", shown, re.M)), None)
    if got and (gene.strand == 1 or not options.get("reverse_display", True)):
        harness.check(got in gene.genome, "The display shows letters that the chromosome does not have", check="display: sequence", got=got, why=WHY)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    if p.int(0, 2) == 2:
        others(p)
        return
    gene = g.draw_gene(p)
    unit = "".join(p.pick("ACGT") for _ in range(p.pick([3, 1, 2, 4, 5])))
    # Replace a part of an exon with the repeat; the coding sequence stays valid when it is not touched
    rows = [e for e in gene.exons if e[3] - e[2] >= 2 * len(unit) + 4]
    if not rows:
        return
    e = p.pick(rows)
    count = p.int(2, min((e[3] - e[2] - 2) // len(unit), 12))
    at = p.int(e[2] + 1, e[3] - count * len(unit) - 1)
    block = unit * count
    offset = (e[0] + at - e[2]) if gene.strand == 1 else (e[0] + e[3] - at - len(block))
    if gene.cds[0] is not None and not (offset >= gene.cds[1] or offset + len(block) <= gene.cds[0]):
        return
    gene.genome = gene.genome[:at] + block + gene.genome[at + len(block):]
    gene.seq = gene.seq[:offset] + (block if gene.strand == 1 else g.complement(block)) + gene.seq[offset + len(block):]
    copies = p.int(1, 6)
    kind = p.pick(["ins", "del"])
    if kind == "del":
        copies = min(copies, count)
        first, last, alt = at + 1, at + copies * len(unit), ""
    else:
        first, last, alt = at, at + 1, unit * copies
    text = g.write(g.CHROM, "g", first, last, kind, alt)
    options = {k: v for k, v, d in (("padding_left", p.pick([20, 5]), 20), ("padding_right", p.pick([20, 5]), 20), ("show_reverse_strand", p.bool(), False), ("reverse_display", p.pick([True, False]), True), ("all", p.bool(), False)) if harness.setting(k, v, d) != d}
    edit = g.edited(gene.genome, first, last, kind, alt)
    left, right = g.smallest(gene.genome, edit, 5), g.smallest(gene.genome, edit, 3)
    if left[0] < 21 or right[1] > len(gene.genome) - 21:
        return  # the display would reach over an end of the chromosome
    source = g.setup(LocalData, gene)
    harness.note("variant", f"{text}, {copies} copies of {unit} {'less' if kind == 'del' else 'more'} than {count}")
    harness.code("mapper = AssemblyMapper(data)", f"display = PrettyPrint(data, mapper{''.join(f', {k}={v}' for k, v in options.items())})",
                 f"result = display.display(parse({text!r}), {gene.ac!r})", "print(result)", imports=["from hgvs.pretty.prettyprint import PrettyPrint"])
    mapper = AssemblyMapper(source)
    try:
        shown = PrettyPrint(source, mapper, **options).display(parse(text), gene.ac)
    except TypeError as e:
        # The offset of a place in an intron is None. It is compared in several lines, and all of them are one finding.
        harness.check(gene.type == "c" or "NoneType" not in str(e), f"PrettyPrint cannot show a variant of the non-coding transcript {gene.ac}: TypeError", check="display: non-coding transcript",
                      got=f"TypeError: {e}", why="Nobody can look at the variants of this transcript, because the display ends with an error.")
        raise
    want = g.spliced(gene.genome, edit)
    lines = dict(re.findall(r"^(\S+) *: ?(.*)$", shown, re.M))
    change = lines.get("ref>alt")
    if change:
        old, new = map(expand, change.split(">"))
        start, end = left[0], right[1]
        harness.check(old == gene.genome[start:end], f"The display writes the reference of {text} as {change}", check="repeats: reference", expected=gene.genome[start:end], got=change, why=WHY)
        harness.check(gene.genome[:start] + new + gene.genome[end:] == want, f"The display writes the change of {text} as {change}", check="repeats: change", expected=want[start: len(want) - (len(gene.genome) - end)], got=change, why=WHY)
    name = str(mapper.g_to_t(parse(text), gene.ac))
    got = lines.get("hgvs_" + gene.type)
    harness.check(got == name, f"The display has another name for {text}", check="display: name", expected=name, got=got, why=WHY)
    for row, sequence in (("seq", gene.genome),):
        got = next((m.group(1) for m in re.finditer(rf"^{row}\s*->?\s*: ?([ACGT]+)", shown, re.M)), None)
        if got and not (gene.strand == -1 and options.get("reverse_display", True)):
            harness.check(got in sequence, "The display shows letters that the chromosome does not have", check="display: sequence", got=got, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
