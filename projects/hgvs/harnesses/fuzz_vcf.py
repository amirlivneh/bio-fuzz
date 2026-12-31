#!/usr/bin/env python3
"""Fuzz Babelfish, the conversion between variant names and the records of a VCF file.

Each input is a small chromosome and a variant with the settings of Babelfish: symbolic alleles such as <DEL> from a
certain length on, the VCF version and the way to write the chromosome. Checks:

1. The record (POS, REF, ALT, END, SVLEN) gives the same altered chromosome as the name, and REF has the letters at POS.
2. Records are at the leftmost place, as the VCF rules ask.
3. Reading the record gives the normalized name of the variant.
4. A symbolic allele, the explicit one and the record of another program for the same variant are read as one name.
"""

import random

import hgvsgen as g

from biofuzz import harness

with harness.instrumented_imports("hgvs"):
    import hgvs.assemblymapper  # noqa: F401
    from hgvs.exceptions import HGVSInvalidVariantError
    from hgvs.extras.babelfish import Babelfish
    from hgvs.parsers import Parser

LocalData = g.provider()
parse = Parser().parse
WHY = "Pipelines exchange variants as VCF records. A wrong record is another variant."


class NothingRefused(Exception):
    """Stands for no error: away from the ends of the chromosome, every variant has a record."""


def altered(genome, position, ref, alt, end):
    """The chromosome after a VCF record."""
    if alt in ("<DEL>", "<DUP>", "<INV>"):
        old = genome[position: end]
        return genome[:position] + {"<DEL>": "", "<DUP>": old * 2, "<INV>": g.complement(old)}[alt] + genome[end:]
    return genome[: position - 1] + (ref if alt == "." else alt) + genome[position - 1 + len(ref):]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gen = random.Random(p.int(0, 65535))
    genome = g.letters(gen, p.int(60, 260))
    where = p.pick(["anywhere", "anywhere", "start", "end"])
    start = {"anywhere": p.int(2, len(genome) - 1), "start": p.int(1, 4), "end": len(genome) - p.int(0, 4)}[where]
    first, last, kind, alt = g.draw_edit(p, genome, start, longest=p.pick([12, 40, 3]))
    if last - first + 1 > len(genome) - 2:
        return
    edit = g.edited(genome, first, last, kind, alt)
    options = {}
    if p.bool():
        options["symbolic_alt_min_length"] = p.pick([5, 1, 10, 20])
        if p.bool():
            options["normalize_max_length"] = options["symbolic_alt_min_length"] + p.pick([0, 5, 15])
    if p.bool():
        options["vcf_version"] = p.pick(["4.4", "4.2", "4.3"])
    if p.bool():
        options["chrom_style"] = "accession"
    for k, d in (("symbolic_alt_min_length", None), ("normalize_max_length", None), ("vcf_version", "4.3"), ("chrom_style", "name")):
        harness.setting(k, options.get(k, d), d)
    text = g.write(g.CHROM, "g", first, last, kind, alt, genome[first - 1: last])
    source = LocalData({g.CHROM: genome}, {})
    harness.code(g.PROVIDER, "", "", f"data = LocalData({{{g.CHROM!r}: {genome!r}}}, {{}})", "parse = Parser().parse", imports=[*g.IMPORTS, "from hgvs.extras.babelfish import Babelfish"])
    harness.code(f"fish = Babelfish({', '.join(['data', repr('GRCh38'), *(f'{k}={v!r}' for k, v in options.items())])})",
                 f"record = fish.hgvs_to_vcf_coordinate(parse({text!r}))", "print(record)")
    harness.note("variant", f"{text} on a chromosome of {len(genome)} bases")
    fish = Babelfish(source, "GRCh38", **options)
    # Refused with a message: a long insertion next to an end of the chromosome, and a symbolic allele at its first base
    near_end = min(first, len(genome) - last) <= max(len(alt), 25)
    refused = harness.rejects(*((HGVSInvalidVariantError, ValueError) if near_end else (NothingRefused,)))
    with refused:
        record = fish.hgvs_to_vcf_coordinate(parse(text))
    if not refused.ok:
        return
    info = fish.vcf_info(record)
    chrom = fish.vcf_chrom(record)
    shown = f"{chrom} {record.position} {record.ref} {record.alt} {info or ''}".strip()
    harness.note("record", shown)
    small = g.smallest(genome, edit, 5)
    same = "same variant"
    harness.check(altered(genome, record.position, record.ref, record.alt, record.end) == g.spliced(genome, edit), f"The VCF record of {text} is another variant: {shown}",
                  check=f"vcf: {same}", got=shown, why=WHY)
    harness.check(genome[record.position - 1: record.position - 1 + len(record.ref)] == record.ref, f"REF of {shown} is not the sequence at POS", check="vcf: REF",
                  expected=genome[record.position - 1: record.position - 1 + len(record.ref)], got=record.ref, why="Every VCF tool refuses such a record.")
    if info:
        length = record.end - record.position
        version = tuple(int(x) for x in options.get("vcf_version", "4.3").split("."))
        want = {"SVTYPE": record.alt[1:-1], "SVLEN": -length if record.alt == "<DEL>" and version < (4, 4) else length, "END": record.end}
        harness.check(info == want, f"INFO of {shown} does not follow VCF {version}", check="vcf: INFO", expected=want, got=info, why=WHY)
    changes = small[0] != small[1] or bool(small[2])
    big = options.get("normalize_max_length")
    normal = big is None or (kind not in ("del", "dup", "inv") or last - first + 1 < big)
    pure = bool(small[2]) != (small[0] != small[1])
    if changes and normal and kind != "=" and pure and small[0] > 0:
        harness.check(record.position == small[0], f"The VCF record of {text} is not at the leftmost place", check="vcf: leftmost place", expected=small[0], got=record.position,
                      why="Programs compare records by their position, so the same variant at another place is not found.")
    harness.feature("record", record.alt[:1] == "<", kind, normal)
    if not changes or kind == "=":
        return
    args = dict(svlen=info["SVLEN"]) if info and p.bool() else dict(end=info["END"]) if info else {}
    call = f"fish.vcf_to_g_hgvs({', '.join([repr(chrom), str(record.position), repr(record.ref), repr(record.alt), *(f'{k}={v}' for k, v in args.items())])})"
    harness.code(f"result = str({call})", "print(result)")
    with refused:
        back = str(fish.vcf_to_g_hgvs(chrom, record.position, record.ref, record.alt, **args))
    if not refused.ok:
        return
    harness.check(g.spliced(genome, _edit(genome, back)) == g.spliced(genome, edit), f"Reading the record {shown} gives another variant, {back}", check="vcf: read, same variant", expected=text, got=back, why=WHY)
    best = g.smallest(genome, edit)
    if not normal or big is not None or best[0] < 1 or best[1] >= len(genome):
        return
    want = g.write(g.CHROM, "g", *g.described(genome, best), genome[best[0]: best[1]])
    harness.check(back == want, f"Reading the record {shown} does not give the normalized name", check="vcf: read, name", expected=want, got=back, why="One variant then has two names.")
    # The record that another program could write: more letters on both sides
    left, right = min(p.int(1, 4), best[0]), min(p.int(0, 4), len(genome) - best[1])
    a, b = best[0] - left, best[1] + right
    other = (a + 1, genome[a:b], genome[a: best[0]] + best[2] + genome[best[1]: b])
    harness.code(f"result = str(fish.vcf_to_g_hgvs({chrom!r}, {', '.join(map(repr, other))}))", "print(result)")
    with refused:
        second = str(fish.vcf_to_g_hgvs(chrom, *other))
    if not refused.ok:
        return
    harness.check(second == want, f"The record {other} is read as {second}", check="vcf: read, longer record", expected=want, got=second, why="One variant then has two names.")


def _edit(genome, name):
    v = g.read(name)
    return g.edited(genome, int(v.start), int(v.end), v.kind, v.alt)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
