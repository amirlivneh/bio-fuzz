#!/usr/bin/env python3
"""Fuzz the drug recommendations that PharmCAT puts in its report for gene results from another tool (an "outside call").

For every drug, an independent lookup in PharmCAT's own guidance data follows the documented method (Matching Recommendations):
the gene result of a diplotype, phenotype or activity score, then the recommendations written for it. A recommendation written
for a whole diplotype wins over one written for a gene result. The report must hold exactly those recommendations.
"""

import pharmgen as pg

from biofuzz import harness

WHY = "The report tells the prescriber what to do with the drug. A missing or extra recommendation changes the patient's treatment."
WAYS = ["diplotype", "phenotype", "activity score", "diplotype and phenotype"]
SHORT = {"Poor Metabolizer": "PM", "Intermediate Metabolizer": "IM", "Normal Metabolizer": "EM", "Ultrarapid Metabolizer": "UM"}
SPELLINGS = ["as in the list", "as in the list", "as in the list", "lower case", "British", "short"]


def _spell(p: harness.Params, phenotype: str) -> str:
    """The documentation: spelling and capitals are normalized, and common abbreviations are translated."""
    how = harness.setting("phenotype written", p.pick(SPELLINGS), "as in the list")
    if how == "lower case":
        return phenotype.lower()
    if how == "British":
        return phenotype.replace("Metabolizer", "metaboliser")
    return SHORT.get(phenotype, phenotype) if how == "short" else phenotype


def _call(p: harness.Params, gene: str) -> tuple:
    """One line of the outside call file, what it means, and the name of the check for it."""
    if gene in pg.HLA_GENES:
        known = pg.hla_alleles(gene)
        names = [p.pick([*known, "*07:02" if gene == "HLA-B" else "*02:01"]) for _ in range(2)]
        call = pg.hla_call(gene, names)
        if p.int(0, 3) < 3:
            return f"{gene}\t{'/'.join(names)}", call, "gene result"
        call.keys = [p.pick([k for k in call.keys if "15:11" not in k])]
        return f"{gene}\t{'/'.join(names)}\t{call.keys[0]}", call, "gene result: HLA diplotype with its phenotype"
    records = pg.phenotype(gene)["diplotypes"] if gene in pg.scored_genes() else []
    if not records:  # a gene with recommendations for its variants, not for a gene result, such as VKORC1
        known = sorted(pg.gene(gene).alleles)
        names = [known[p.int(0, len(known) - 1)] for _ in range(2)]
        return f"{gene}\t{'/'.join(names)}", pg.Call(gene, [], {n: names.count(n) for n in names}), ""
    scored = gene in pg.ACTIVITY_SCORE_GENES
    way = harness.setting(f"{gene} given as", p.pick([w for w in WAYS if scored or w != "activity score"]), "diplotype")
    record = records[p.int(0, len(records) - 1)]
    names = [n for n, count in record["diplotypekey"].items() for _ in range(count)]
    call = pg.diplotype_call(gene, record)
    if gene == "CYP2D6":  # "x5" is written "x\u22653" in the list, and PharmCAT translates it
        names = [n.replace("\u22653", str(p.int(3, 6))) for n in names]
    if way == "diplotype":
        return f"{gene}\t{'/'.join(names)}", call, "gene result"
    if way == "activity score":
        name = "gene result: DPYD or RYR1 without a diplotype" if gene in pg.LOWEST_FUNCTION else "gene result"
        return f"{gene}\t\t\t{record['lookupkey']}", pg.Call(gene, [record["lookupkey"]]), name
    phenotype = record["phenotype"]
    if scored:  # the activity scores of the phenotype
        call.keys = sorted({r["lookupkey"] for r in records if r["phenotype"] == phenotype})
    text = _spell(p, phenotype)
    name = "gene result" if text == phenotype else "gene result: spelling of the phenotype"
    if way == "phenotype":
        if gene in pg.LOWEST_FUNCTION:
            name = "gene result: DPYD or RYR1 without a diplotype"
        return f"{gene}\t\t{text}", pg.Call(gene, call.keys), name
    call.exact = [record["lookupkey"]]
    return f"{gene}\t{'/'.join(names)}\t{text}", call, name


def test_one_input(data: bytes) -> None:
    if not pg.installed():
        return
    p = harness.Params(data)
    names = sorted(pg.report_genes())
    chosen = list(dict.fromkeys(names[p.int(0, len(names) - 1)] for _ in range(p.int(1, 3))))
    lines, calls, checks = [], {}, {}
    for gene in chosen:
        line, calls[gene], checks[gene] = _call(p, gene)
        lines.append(line)
    text = "\n".join(lines) + "\n"
    harness.note("outside calls", text.replace("\t", " <tab> ").replace("\n", " | "))
    harness.feature("genes", len(chosen), tuple(g in pg.ACTIVITY_SCORE_GENES or g in pg.HLA_GENES for g in chosen))
    with pg.Run({"calls.tsv": text}) as run:
        try:
            run.pharmcat("-phenotyper", "-reporter", "-reporterJson", "-po", "calls.tsv")
        except pg.Failure as e:
            pg.crash(run, e, "an outside call file")
        report = run.read("report.json")

        def show(what: str) -> None:
            run.script()
            harness.code("report = json.load(open('out.report.json', encoding='utf-8'))", f"value = {what}", "print(value)")

        for gene, call in calls.items():
            if not checks[gene]:
                continue
            found = sorted({k for d in report["genes"][gene]["recommendationDiplotypes"] for k in d["lookupKey"]})
            if found == call.exact:  # DPYD, RYR1 and CYP2D6 with copies: the score of the diplotype, which agrees with the phenotype
                call.keys = call.exact
            keys = sorted(set(call.keys))
            if gene in pg.HLA_GENES:  # an allele that PharmCAT does not look for matters only where a recommendation needs it, below
                keys = [k for k in keys if k in found or "with its" in checks[gene]]
                found = [k for k in found if k in keys or k not in pg.hla_call(gene, list(call.alleles)).keys]
            if keys != found:
                show(f"sorted({{k for d in report['genes'][{gene!r}]['recommendationDiplotypes'] for k in d['lookupKey']}})")
            harness.check(keys == found, f"PharmCAT looks up recommendations for another {gene} result than the outside call gives",
                          check=checks[gene], expected=keys, got=found, why=WHY)

        want, got = pg.recommendations(calls), pg.reported(report)
        for source in sorted(set(want) | set(got)):
            for drug in sorted(set(want.get(source, {})) | set(got.get(source, {}))):
                a, b = want.get(source, {}).get(drug, set()), got.get(source, {}).get(drug, set())
                if a != b:
                    show(f"sorted(json.dumps(a['lookupKey'], sort_keys=True) for g in report['drugs'][{source!r}][{drug!r}]['guidelines'] for a in g['annotations'])")
                missing = " for HLA-B *15:11" if a > b and all("*15:11" in x[2] for x in a - b) else ""
                harness.check(a == b, f"PharmCAT's {source} for {drug} differs from the guidance data for these gene results",
                              check=f"recommendations{missing}", expected=sorted(x[2] for x in a), got=sorted(x[2] for x in b), why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(20, per=4))
