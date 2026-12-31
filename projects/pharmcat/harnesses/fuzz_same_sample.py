#!/usr/bin/env python3
"""Fuzz ways of writing down the same patient: the result must not depend on them.

The same genotypes are written with the genes in another order, with the two strands of phased data swapped, with every ALT allele
of the definition listed, next to a second patient in the same file, or without the other gene. PharmCAT must call the same diplotypes. Running the three
steps one after another (``-matcher``, then ``-phenotyper -pi``, then ``-reporter -ri``) must give the report of one single run.
"""

import pharmgen as pg

from biofuzz import harness

WHY = "Two laboratories write the same genotypes differently. A result that depends on the writing is wrong for one of them."
WAYS = ["gene order", "swapped strands", "every ALT allele", "another patient in the file", "step by step", "one gene alone"]


def _calls(run: pg.Run, name: str = "out") -> dict:
    return {gene: sorted((d["name"], d["score"]) for d in r["diplotypes"]) for gene, r in run.matches(name).items()}


def _results(report: dict) -> dict:
    return {gene: sorted((d["label"], tuple(d["phenotypes"]), d["activityScore"], tuple(d["lookupKey"])) for d in r["recommendationDiplotypes"])
            for gene, r in report["genes"].items()}


def test_one_input(data: bytes) -> None:
    if not pg.installed():
        return
    p = harness.Params(data)
    way = harness.setting("written", p.pick(WAYS), "gene order")
    names = [g for g in pg.genes() if g not in pg.LOWEST_FUNCTION]  # these two have their own target and hundreds of positions
    chosen = list(dict.fromkeys(names[p.int(0, len(names) - 1)] for _ in range(p.int(1, 2))))
    phasing = "phased" if way == "swapped strands" else None
    samples = {g: pg.draw_gene(p, g, phasing=phasing, copies=1 if pg.gene(g).loci[0].chrom == "chrX" and p.bool() else 2) for g in chosen}
    sites = sorted((s for sample in samples.values() for s in sample), key=lambda s: (s.locus.chrom, s.locus.pos))
    harness.feature("way", way, len(chosen))

    other = sites
    if way == "swapped strands":
        other = [s if s.b is None else pg.replace(s, a=s.b, b=s.a) for s in sites]
    elif way == "every ALT allele":
        other = [pg.replace(s, alts=tuple(s.locus.alts)) for s in sites]
    elif way == "gene order":  # the chromosomes in another order; the positions on each stay sorted
        chroms = sorted({s.locus.chrom for s in sites}, reverse=True)
        other = sorted(sites, key=lambda s: (chroms.index(s.locus.chrom), s.locus.pos))
    elif way == "one gene alone":
        other = [s for s in sites if s.gene == chosen[0]]

    if way == "another patient in the file":
        second = [pg.replace(s, b=None if s.b is None else s.a) for s in sites]
        files = {"one.vcf": pg.vcf(sites), "two.vcf": pg.vcf(second, sites, names=["Other", "S1"])}
        commands = [["-matcher", "-vcf", "one.vcf"], ["-matcher", "-vcf", "two.vcf", "-s", "S1"]]
    else:
        files = {"one.vcf": pg.vcf(sites), "two.vcf": pg.vcf(other)}
        commands = [["-matcher", "-vcf", "one.vcf"], ["-matcher", "-vcf", "two.vcf"]]

    with pg.Run(files) as run:
        try:
            if way == "step by step":
                run.pharmcat("-matcher", "-vcf", "one.vcf", "-phenotyper", "-reporter", "-reporterJson", name="whole")
                run.pharmcat("-matcher", "-vcf", "one.vcf", name="step1")
                run.pharmcat("-phenotyper", "-pi", "step1.match.json", name="step2")
                run.pharmcat("-reporter", "-ri", "step2.phenotype.json", "-reporterJson", name="step3")
                whole, last = run.read("report.json", "whole"), run.read("report.json", "step3")
                want, got = (_results(whole), pg.reported(whole)), (_results(last), pg.reported(last))
            else:
                run.pharmcat(*commands[0], name="one")
                run.pharmcat(*commands[1], name="two")
                want, got = _calls(run, "one"), _calls(run, "two")
                if way == "one gene alone":
                    want, got = want[chosen[0]], got[chosen[0]]
        except pg.Failure as e:
            pg.crash(run, e, "a VCF file")
        if want != got:
            run.script()
            if way == "step by step":
                harness.code("value = [json.load(open(f'{n}.report.json', encoding='utf-8'))['genes'] for n in ('whole', 'step3')]")
            else:
                harness.code("value = [{r['gene']: [d['name'] for d in r['diplotypes']] for r in json.load(open(f'{n}.match.json'))['results']} for n in ('one', 'two')]")
            harness.code("print(*value, sep='\\n')")
        harness.check(want == got, f"PharmCAT gives another result for the same patient written with {way}", check=f"same sample: {way}",
                      expected=want, got=got, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(20, per=4))
