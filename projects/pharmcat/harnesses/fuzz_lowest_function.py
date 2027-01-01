#!/usr/bin/env python3
"""Fuzz the DPYD and RYR1 results, the two genes PharmCAT calls by the function of single variants, not by a star allele.

The sample holds known variants on each strand, phased or unphased. Following Gene Definition Exceptions, the dose depends on the
two variants with the lowest function (per strand when the data is phased, the two lowest found when it is not; for RYR1 the
variants associated with malignant hyperthermia come first). HapB3 is read from its intronic variant, and from the exonic one only
when the intronic one is missing. The activity score and the phenotype of the report must follow.
"""

import functools
import random

import pharmgen as pg

from biofuzz import harness

WHY = ("The DPYD activity score sets the fluorouracil dose, and the RYR1 phenotype says whether anaesthesia is safe. "
       "A wrong value here is a wrong dose for the patient.")
HAPB3 = "c.1129-5923C>G, c.1236G>A (HapB3)"
INTRONIC = "c.1129-5923C>G"  # the intronic variant alone
INTRON, EXON = 97579893, 97573863  # rs75017182 and rs56038477, the two positions of HapB3
PHASING = ["phased", "unphased", "homozygous"]


def _places(name: str) -> list[str]:
    """How the VCF file can leave out a position of HapB3."""
    return ["all", "all", "without the intron", "without the exon", "exon only"] if name == "DPYD" else ["all"]


def _variants(p: harness.Params, g: pg.Gene, count: int) -> list[str]:
    """Named alleles on one strand, each at a position of its own."""
    names = [n for n in g.alleles if n != g.reference]
    spots = _defined(g.name)
    chosen: list[str] = []
    for _ in range(count):
        name = names[p.int(0, len(names) - 1)]
        if all(set(spots[name]).isdisjoint(spots[other]) for other in chosen):
            chosen.append(name)
    return chosen


@functools.cache
def _defined(gene: str) -> dict:
    """For each named allele of the gene, the base it has at each of its positions."""
    g = pg.gene(gene)
    return {name: {g.loci[i].pos: min(g.bases(name, i)) for i, cell in enumerate(cells) if cell is not None}
            for name, cells in g.alleles.items()}


def test_one_input(data: bytes) -> None:
    if not pg.installed():
        return
    p = harness.Params(data)
    name = p.pick(pg.LOWEST_FUNCTION)
    g = pg.gene(name)
    book = pg.phenotype(name)
    rng = random.Random(p.int(0, 2**32 - 1))
    strands = [_variants(p, g, p.int(0, 2)) for _ in range(2)]
    phasing = harness.setting("phasing", p.pick(PHASING), "unphased")
    if phasing == "homozygous":
        strands[1] = strands[0]
    places = harness.setting("HapB3 positions", p.pick(_places(name)), "all")
    if places != "all" and p.bool():  # a sample that has HapB3
        strands[rng.randrange(2)] = [HAPB3]
    left_out = {"all": set(), "without the intron": {INTRON}, "without the exon": {EXON}, "exon only": set()}[places]
    if places == "exon only":  # the exonic variant without the intronic one, which the documentation calls conflicting
        strands = [[x for x in s if x != HAPB3] for s in strands]
        strands[rng.randrange(2)].append(HAPB3)

    # The lines of the file: the positions of the drawn variants and some others. A real file holds a part of the positions, and
    # the whole gene costs PharmCAT seconds (319 positions for RYR1).
    needed = {pos for strand in strands for n in strand for pos in _defined(name)[n]}
    size = harness.setting("positions in the file", p.pick([10, 25, 50]), 25)
    kept = (needed | set(rng.sample([x.pos for x in g.loci], size))) - left_out
    sites = []
    for i, locus in enumerate(g.loci):
        if locus.pos not in kept:
            continue
        bases = []
        for strand in strands:
            here = [n for n in strand if locus.pos in _defined(name)[n]]
            bases.append(_defined(name)[here[0]][locus.pos] if here else locus.ref)
        if places == "exon only" and locus.pos == INTRON:
            bases = [locus.ref, locus.ref]
        used = tuple(sorted(set(bases) - {locus.ref}))
        sites.append(pg.Site(name, locus, used, bases[0], bases[1], phasing == "phased"))

    # What the two strands hold, by the rules of the documentation. HapB3 is read from the intronic variant, and from the exonic
    # one only when the intronic one is missing, so "exon only" (the exonic variant alone) is not HapB3. The file then shows the
    # reference at the intronic position, so the variant that has only this position is not in the sample either. A file without
    # the intronic position says nothing about that variant.
    unseen = {"exon only": {HAPB3, INTRONIC}, "without the intron": {INTRONIC}}.get(places, set())
    found = [[x for x in s if x not in unseen] for s in strands]

    harness.note(f"{name} strands", " / ".join(" + ".join(s) or "Reference" for s in found))
    harness.feature("drawn", name, phasing, places, tuple(len(s) for s in found))
    want = _expected(name, book, found, phasing)
    if p.bool():  # another gene in the same file must not matter
        sites += pg.draw_gene(p, harness.setting("other gene", p.pick(["TPMT", "CYP2C9", "NUDT15", "CYP2B6"]), "none"))
    with pg.Run({"sample.vcf": pg.vcf(sites)}) as run:
        try:
            run.pharmcat("-matcher", "-vcf", "sample.vcf", "-phenotyper", "-reporter", "-reporterJson")
        except pg.Failure as e:
            pg.crash(run, e, "a VCF file")
        report = run.read("report.json")
        dips = report["genes"][name]["recommendationDiplotypes"]
        got = (tuple(sorted({x for d in dips for x in d["phenotypes"]})), dips[0]["activityScore"] if name == "DPYD" else None)

        def check(ok, what, expected, found):
            if not ok:
                run.script()
                harness.code(f"dip = json.load(open('out.report.json'))['genes'][{name!r}]['recommendationDiplotypes'][0]",
                             "print(dip['phenotypes'], dip['activityScore'])")
            harness.check(ok, f"PharmCAT reports another {name} {what} than its documentation describes", check=f"lowest function: {what}",
                          expected=expected, got=found, why=WHY)

        check(got[0] in {w[0] for w in want}, "phenotype", sorted({w[0] for w in want}), got[0])
        if name == "DPYD":
            check(got[1] in {w[1] for w in want}, "activity score", sorted({w[1] for w in want}), got[1])


def _expected(name: str, book: dict, found: list, phasing: str) -> set:
    """Every (phenotype, activity score) that the documented rule allows for these variants."""
    records = {frozenset(r["diplotypekey"].items()): r for r in book["diplotypes"]}
    pairs = set()
    if phasing == "phased" or _effectively_phased(found):
        for one in _lowest(name, book, found[0]):
            for two in _lowest(name, book, found[1]):
                pairs.add(tuple(sorted([one, two])))
    else:
        every = [x for strand in found for x in strand] or ["Reference"]
        every += ["Reference"] * (2 - len(every))
        order = sorted(every, key=lambda n: _rank(name, book, n))
        worst = _rank(name, book, order[1])
        for one in range(len(order)):
            for two in range(one + 1, len(order)):
                if _rank(name, book, order[two]) <= worst:
                    pairs.add(tuple(sorted([order[one], order[two]])))
    out = set()
    for pair in pairs:
        key: dict = {}
        for n in pair:
            key[n] = key.get(n, 0) + 1
        record = records.get(frozenset(key.items()))
        if record is None:
            raise KeyError(f"PharmCAT's phenotype file has no pair {pair}")
        out.add(((record["phenotype"],), record["activityScore"]))
    return out


def _effectively_phased(found: list) -> bool:
    """Unphased data that is the same on both strands, or differs at one position only (the documentation's wording)."""
    one, two = (sorted(s) for s in found)
    return one == two or len(set(one) ^ set(two)) <= 1


def _rank(name: str, book: dict, allele: str) -> float:
    if name == "DPYD":
        return float(book["activityValues"][allele])
    return 0.0 if "Malignant" in book["haplotypes"][allele] else 1.0


def _lowest(name: str, book: dict, strand: list) -> list:
    """The variants of one strand that the dose is taken from: those with the lowest function."""
    here = strand or ["Reference"]
    best = min(_rank(name, book, n) for n in here)
    return [n for n in here if _rank(name, book, n) == best]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(20, per=4))
