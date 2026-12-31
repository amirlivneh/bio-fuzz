#!/usr/bin/env python3
"""Fuzz hgvs's Normalizer: one variant, written in several ways, has one recommended name.

Each input is a small gene and an exonic or genomic variant with the settings of the normalizer: the direction, whether a
variant may move over an exon boundary, and the size of the window. Checks:

1. The normalized name describes the same altered sequence.
2. It is the name that the nomenclature asks for: the shortest edit, moved as far as possible in the 3' direction (or 5'),
   with duplications and inversions named as such. The expected name comes from a plain search in hgvsgen.py.
3. A second, longer or shifted way to write the same variant gives the same name, and so does the normalized name itself.
4. The deleted letters that the result stores are those of the reference.
"""

import hgvsgen as g

from biofuzz import harness

with harness.instrumented_imports("hgvs"):
    import hgvs
    import hgvs.assemblymapper  # noqa: F401
    from hgvs.exceptions import HGVSInvalidVariantError, HGVSUnsupportedOperationError
    from hgvs.normalizer import Normalizer
    from hgvs.parsers import Parser

LocalData = g.provider()
parse = Parser().parse
WHY = "Laboratories compare variants by their normalized names. A wrong name hides that two patients have the same variant."


def other_way(p, seq, edit, low, high):
    """The same altered sequence, written with some unchanged letters on both sides."""
    start, end, alt = edit
    left, right = min(p.int(0, 3), start - low), min(p.int(0, 3), high - end)
    if not (left or right):
        return None
    old, new = seq[start - left: end + right], seq[start - left: start] + alt + seq[end: end + right]
    if len(old) == len(new) == 1:
        return start - left + 1, end + right, "sub", new
    return (start - left + 1, end + right, "delins", new) if old and new else None


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gene = g.draw_gene(p)
    kind = p.pick([gene.type, "g", gene.type, "n"])
    direction = harness.setting("shuffle_direction", p.pick([3, 3, 5]), 3)
    cross = harness.setting("cross_boundaries", p.pick([False, False, True]), False)
    window = harness.setting("window_size", p.pick([20, 20, 1, 3, 50]), 20)
    seq = gene.genome if kind == "g" else gene.seq
    first, last, edit_kind, alt = g.draw_edit(p, seq, p.int(1, len(seq)), longest=p.pick([12, 4, 30]))
    low, high = 0, len(seq)
    if kind != "g" and not cross:
        inside = [e for e in gene.exons if e[0] < first and last <= e[1]]
        if not inside:
            return  # hgvs documents that it does not normalize over a boundary
        low, high = inside[0][0], inside[0][1]
    edit = g.edited(seq, first, last, edit_kind, alt)
    ac = g.CHROM if kind == "g" else gene.ac

    def number(i):
        return i if kind == "g" else gene.number(i, kind)

    def name(v):
        return g.write(ac, kind, number(v[0]), number(v[1]), v[2], v[3], seq[v[0] - 1: v[1]])

    text = name((first, last, edit_kind, alt))
    source = g.setup(LocalData, gene)
    harness.note("variant", text)
    if window != 20:
        harness.code(f"hgvs.global_config.normalizer.window_size = {window}")
    options = {k: v for k, v, d in (("shuffle_direction", direction, 3), ("cross_boundaries", cross, False)) if v != d}
    harness.code(f"normalizer = Normalizer({', '.join(['data', *(f'{k}={v}' for k, v in options.items())])})",
                 f"result = str(normalizer.normalize(parse({text!r})))", "print(result)")
    hgvs.global_config.normalizer.window_size = window
    try:
        normalizer = Normalizer(source, **options)

        def normalize(t):
            # The 5' direction refuses an insertion that is longer than the rest of the sequence
            near_end = direction == 5 and edit_kind in ("ins", "delins") and last + len(alt) >= len(seq)
            with harness.rejects(HGVSUnsupportedOperationError, *([HGVSInvalidVariantError] if near_end else [])):
                return normalizer.normalize(parse(t))

        result = normalize(text)
        if result is None:
            return
        got = str(result)
        want = g.smallest(seq, edit, direction, low, high)
        expected = g.described(seq, want, direction)
        harness.feature("normalized", expected[2], direction, kind)
        altered = g.spliced(seq, edit)

        def sequence_of(t):
            v = g.read(t)
            where = (int(v.start), int(v.end)) if kind == "g" else (gene.index(v.start, kind), gene.index(v.end, kind))
            return g.spliced(seq, g.edited(seq, *where, v.kind, v.alt))

        harness.check(sequence_of(got) == altered, f"Normalization changes the variant {text}", check="normalize: same variant",
                      expected=name(expected), got=got, why="The normalized name describes another change of the sequence, so a report names a variant that the patient does not have.")
        # At the ends of the sequence or the exon there is no letter to name on one side.
        edge = want[0] <= low or want[1] >= high or expected[0] <= low or expected[1] > high
        if edge or edit_kind == "=" or expected[2] == "=":
            return
        harness.check(got == name(expected), f"The normalized name of {text} is not the recommended one", check=f"normalize: {expected[2]}",
                      expected=name(expected), got=got, why=WHY)
        ref = getattr(result.posedit.edit, "ref", None)
        if expected[2] in ("del", "sub", "delins", "dup", "inv"):
            harness.check(ref == seq[expected[0] - 1: expected[1]], f"The normalized {got} stores the wrong reference letters", check="normalize: reference letters",
                          expected=seq[expected[0] - 1: expected[1]], got=ref, why="Programs read the deleted letters from the result.")
        again = str(normalize(got) or got)
        harness.check(again == got, f"Normalizing {got} again gives another name", check="normalize: twice", expected=got, got=again, why=WHY)
        second = other_way(p, seq, edit, low, high)
        if second:
            harness.code(f"result = str(normalizer.normalize(parse({name(second)!r})))", "print(result)")
            other = str(normalize(name(second)) or got)
            harness.check(other == got, f"{text} and {name(second)} are one variant and get different names", check="normalize: another way to write it",
                          expected=got, got=other, why=WHY)
    finally:
        hgvs.global_config.normalizer.window_size = 20


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
