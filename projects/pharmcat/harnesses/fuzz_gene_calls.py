#!/usr/bin/env python3
"""Fuzz PharmCAT's gene calls: the two named alleles (such as CYP2C19 *2/*17) that it finds in a VCF file.

An independent caller in Python follows the rules of the documentation and must find the same diplotypes with the same scores, for all
possible ones (``-ma``) and for the best ones (the default). The sample is phased, unphased or in phase sets, and positions can be missing.
"""

import pharmgen as pg

from biofuzz import harness

WHY = "The drug recommendations in the report are looked up with this call. A wrong call can give a patient the wrong drug or dose."


def test_one_input(data: bytes) -> None:
    if not pg.installed():
        return
    p = harness.Params(data)
    names = [g for g in pg.genes() if g not in pg.LOWEST_FUNCTION]
    chosen = list(dict.fromkeys(names[p.int(0, len(names) - 1)] for _ in range(p.int(1, 3))))
    every = harness.setting("-ma", p.pick([False, True]), False)
    samples = {}
    for name in chosen:
        samples[name] = pg.draw_gene(p, name, copies=1 if pg.gene(name).loci[0].chrom == "chrX" and p.bool() else 2)
    sites = sorted((s for sample in samples.values() for s in sample), key=lambda s: (s.locus.chrom, s.locus.pos))
    with pg.Run({"sample.vcf": pg.vcf(sites)}) as run:
        try:
            run.pharmcat("-matcher", *(["-ma"] if every else []), "-vcf", "sample.vcf")
        except pg.Failure as e:
            pg.crash(run, e, "a VCF file")
        results = run.matches()
        for name in chosen:
            low, high = (pg.alike(name, pg.diplotypes(samples[name], per_sample=x)) for x in (False, True))
            got = pg.named(results[name])
            want = {k: (min(low[k]), max(high[k])) for k in low}
            picks = {pick for listed, pick in pg.priorities(name) if listed <= set(want)} if len(want) > 1 else set()
            picked = bool(picks) and not pg.effectively_phased(samples[name])
            if picked:
                want = {k: v for k, v in want.items() if k in picks}
            elif want and not every and not (pg.priorities(name) and not pg.effectively_phased(samples[name])):
                # the best score; a diplotype may be missing only when another one can have a better score
                top = max((s for _, s in got), default=0)
                want = {k: v for k, v in want.items() if v[1] >= max(v[0] for v in want.values()) and (v[0] >= top or k in {x for x, _ in got})}
            harness.feature("call", name, min(len(want), 4), every)

            def check(ok, what, expected, found, gene=name):
                if not ok:
                    run.script()
                    harness.code("calls = {r['gene']: r['diplotypes'] for r in json.load(open('out.match.json'))['results']}",
                                 f"value = sorted(d['name'] for d in calls[{gene!r}])", "print(value)")
                harness.check(ok, f"PharmCAT calls another {gene} diplotype than its documentation describes", check=f"gene call: {what}",
                              expected=expected, got=found, why=WHY)

            def text(keys):
                return sorted("/".join(k) for k in keys)

            names = {k for k, _ in got}
            check(len(names) == 1 and names <= set(want) if picked else names == set(want), "diplotypes", text(want), text(k for k, _ in got))
            check(all(want[k][0] <= s <= want[k][1] for k, s in got), "score", {"/".join(k): list(v) for k, v in want.items()}, {"/".join(k): s for k, s in got})


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(20, per=4))
