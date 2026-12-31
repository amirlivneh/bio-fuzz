#!/usr/bin/env python3
"""Fuzz the text display of a variant (``PrettyPrint``) around tandem repeats, such as the CAG repeat of Huntington's disease.

Each input is a gene with a tandem repeat and a variant that adds or removes copies. Checks:

1. The line ``ref>alt``, for example ``CAG[17]>CAG[42]``, written out in letters, is the change of the variant.
2. The names in the display are those of AssemblyMapper.
3. The rows with the sequence have the letters of the chromosome.
"""

import re

import hgvsgen as g

from biofuzz import harness

with harness.instrumented_imports("hgvs"):
    from hgvs.assemblymapper import AssemblyMapper
    from hgvs.parsers import Parser
    from hgvs.pretty.prettyprint import PrettyPrint

LocalData = g.provider()
parse = Parser().parse
WHY = "The number of copies decides the diagnosis of repeat diseases, and people read it from this display."


def expand(text):
    return re.sub(r"([ACGT]+)\[(\d+)\]", lambda m: m.group(1) * int(m.group(2)), text)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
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
        # A check and not a crash: while fuzzing, Atheris turns `x > 0` into `0 < x`, so the message, which is part of the
        # signature of a crash, differs from the one of a replay, and bio-fuzz would drop the finding as not reproducible.
        harness.check(gene.type == "c", f"PrettyPrint cannot show a variant of the non-coding transcript {gene.ac}: TypeError", check="display: non-coding transcript",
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
