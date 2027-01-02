#!/usr/bin/env python3
"""Fuzz what PharmCAT writes for people and laboratories: the HTML and TSV reports, batch runs and allele frequencies.

One run writes the same results in three formats, so the JSON report is the reference for the two others:

1. The TSV report has one row per called gene, with the diplotypes, phenotypes, scores and lookup columns of the JSON report.
2. The HTML report shows the same genotypes in Section I and the same recommendations for the same drugs in Section II.
3. BatchPharmCAT gives every patient of a file the result that PharmCAT gives for this patient alone.
4. MergeCalls puts the rows of all patients into one table.
5. CalcAlleleFrequencies counts the diplotypes, alleles and phenotypes of this table, also per group of patients.
"""

import html
import json
import re
import zipfile
from collections import Counter

import pharmgen as pg

from biofuzz import harness

WHY = "Doctors read the HTML report and laboratories load the TSV files. A value that differs from the JSON report is a wrong result for a patient."
WHY_MANY = "Studies of many patients use these programs. A wrong count or a result given to another patient changes the study."
NAMES = ["Gene", "Source Diplotype", "Phenotype", "Activity Score", "Haplotype 1", "Haplotype 1 Function", "Haplotype 1 Activity Value",
         "Haplotype 2", "Haplotype 2 Function", "Haplotype 2 Activity Value", "Outside Call", "Match Score", "Missing positions",
         "Recommendation Lookup Diplotype", "Recommendation Lookup Phenotype", "Recommendation Lookup Activity Score"]


def check(run, cond, summary, check, code, expected, got, why=WHY):
    if not cond:
        run.script()
        harness.code(*code)
    harness.check(cond, summary, check=check, expected=expected, got=got, why=why)


def rows(text: str) -> list[dict]:
    lines = text.splitlines()[1:]  # the first line is the version
    head = lines[0].split("\t")
    return [dict(zip(head, [*line.split("\t"), *[""] * len(head)])) for line in lines[1:] if line.strip()]


def real(value) -> str:
    """A value as the TSV report writes it: nothing for n/a and No Result"""
    return "" if value in (None, "n/a", "N/A", "No Result") else str(value).strip()


def name_of(dip: dict, homozygous=()) -> str:
    parts = [dip[k]["name"] for k in ("allele1", "allele2") if dip[k]]
    return "/".join(parts * 2 if len(parts) == 1 and parts[0] in homozygous else parts)


def expected_row(gene: str, r: dict) -> dict:
    dips, both = r["sourceDiplotypes"], r["matcherHomozygousComponentHaplotypes"]
    outside = r["callSource"] == "OUTSIDE"
    missing = not outside and any(v["call"] is None for v in r["variants"])
    out = {"Gene": gene, "Outside Call": "yes" if outside else "no", "Missing positions": "yes" if missing else "no"}
    if not dips or any("Unknown" in d["label"] for d in dips):
        return {**out, "Source Diplotype": "no call"}
    single = gene in pg.LOWEST_FUNCTION and not r["matcherComponentHaplotypes"]
    out["Source Diplotype"] = (" AND " if single else " OR ").join(name_of(d, both) for d in dips)
    if not single:
        out["Match Score"] = " / ".join(str(d["matchScore"]) for d in dips)
        phenotypes = [", ".join(map(real, d["phenotypes"])) for d in dips]
        out["Phenotype"] = phenotypes if any(phenotypes) else [""]
    if len(dips) == 1 and not single:
        for k in ("allele1", "allele2"):
            a, col = dips[0][k], f"Haplotype {k[-1]}"
            out.update({col: a["name"] if a else "", f"{col} Function": a["function"] or "null" if a else "", f"{col} Activity Value": real(a["activityValue"]) if a else ""})
        if gene in pg.ACTIVITY_SCORE_GENES:
            out["Activity Score"] = real(dips[0]["activityScore"])
    recs = r["recommendationDiplotypes"]
    if len(recs) == 1:
        out["Recommendation Lookup Diplotype"] = name_of(recs[0], both)
        out["Recommendation Lookup Phenotype"] = [", ".join(map(real, recs[0]["phenotypes"]))]
    return out


def tsv(run, report) -> None:
    got = {r["Gene"]: r for r in rows(run.read("report.tsv"))}
    with_data = {g for g, r in report["genes"].items() if r["callSource"] == "OUTSIDE" or any(v["call"] for v in r["variants"])} & pg.named_genes()
    code = ["print(open('out.report.tsv').read())", "print({g: [d['label'] for d in r['sourceDiplotypes']] for g, r in json.load(open('out.report.json'))['genes'].items() if r['sourceDiplotypes']})"]
    check(run, with_data <= set(got), "a gene with a result has no row in the TSV report", "TSV report: genes", code, sorted(with_data), sorted(got))
    for gene in sorted(with_data):
        want = expected_row(gene, report["genes"][gene])
        row = {k: [x.strip() for x in got[gene][k].split(" / ")] if isinstance(v, list) else got[gene][k].strip() for k, v in want.items()}
        check(run, row == want, f"the TSV report differs from the JSON report for {gene}", "TSV report: values", code, want, row)


def text_of(part: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", " ", part))).strip()


def page(run, report, sources) -> None:
    text = run.read("report.html")
    one = text[text.index('<section id="section-i">'):text.index('<section id="section-ii">')]
    two = text[text.index('<section id="section-ii">'):text.index('<section id="section-iii">')]
    shown = {}
    for part in re.split(r'<tr class="top-aligned gs-(?!dip)', one)[1:]:
        gene = html.unescape(re.search(r'class="normalWrap">([^<]*)</a>', part)[1]).replace("IFNL3/4", "IFNL3")
        shown[gene] = sorted(text_of(x).removesuffix(" (homozygous)") for x in re.findall(r'<tr class="top-aligned gs-dip[^"]*">\s*<td>(.*?)</td>', part, re.S))
    want = {}
    for gene, r in report["genes"].items():
        if gene in shown or (r["relatedDrugs"] and r["recommendationDiplotypes"] and not any("Unknown" in d["label"] for d in r["recommendationDiplotypes"]) and pg_data(r)):
            dips = r["sourceDiplotypes"] if r["callSource"] == "MATCHER" and gene != "SLCO1B1" else r["recommendationDiplotypes"]
            want[gene] = sorted(d["label"] for d in dips)
    plain = {g for g in want if g not in pg.LOWEST_FUNCTION and not any(d["allele1"] is None or d["inferred"] for d in report["genes"][g]["recommendationDiplotypes"])}
    code = ["text = open('out.report.html').read()", "print(text[text.index('<section id=\"section-i\">'):text.index('<section id=\"section-ii\">')])"]
    check(run, set(shown) == set(want), "Section I of the HTML report shows other genes", "HTML report: genes", code, sorted(want), sorted(shown))
    check(run, {g: shown[g] for g in plain} == {g: want[g] for g in plain}, "Section I of the HTML report shows another genotype", "HTML report: genotypes", code,
          {g: want[g] for g in sorted(plain)}, {g: shown[g] for g in sorted(plain)})
    drugs = {}
    for part in two.split('<section class="guideline')[1:]:
        drug = html.unescape(re.search(r"<h3[^>]*>([^<]*)</h3>", part)[1])
        drugs[drug] = Counter(text_of(x) for x in re.findall(r'<td class="drugRecommendation">(.*?)</td>', part, re.S))
    wanted: dict = {}
    for found in report["drugs"].values():
        for drug, d in found.items():
            for g in d["guidelines"]:
                for a in g["annotations"]:
                    if g["id"] != pg.CPIC_WARFARIN and g["source"][:4].strip("_") in sources:  # the JSON report always has all sources
                        star = " *" if g["source"].startswith("FDA") else ""
                        wanted.setdefault(drug, Counter())[text_of(a["drugRecommendation"] or "") + star] += 1
    drugs = {k: v for k, v in drugs.items() if v}
    same = {k: sum(v.values()) for k, v in drugs.items()} == {k: sum(v.values()) for k, v in wanted.items()}
    code = ["text = open('out.report.html').read()", "print(text[text.index('<section id=\"section-ii\">'):text.index('<section id=\"section-iii\">')])"]
    check(run, same, "Section II of the HTML report has other recommendations", "HTML report: recommendations", code, {k: sum(v.values()) for k, v in sorted(wanted.items())}, {k: sum(v.values()) for k, v in sorted(drugs.items())})
    squeezed = {k: Counter({re.sub(r"\W", "", t): n for t, n in v.items()}) for k, v in drugs.items()}
    target = {k: Counter({re.sub(r"\W", "", t): n for t, n in v.items()}) for k, v in wanted.items()}
    check(run, squeezed == target, "a recommendation of the HTML report has another text", "HTML report: recommendations", code,
          {k: v for k, v in target.items() if squeezed.get(k) != v}, {k: v for k, v in squeezed.items() if target.get(k) != v})


def pg_data(r) -> bool:
    return r["callSource"] == "OUTSIDE" or any(v["call"] for v in r["variants"])


OUTSIDE = ["CYP2D6\t*1/*4", "CYP2D6\t*4/*10x2", "CYP2D6\t\tPoor Metabolizer", "CYP2D6\t\t\t0.5", "HLA-B\t*57:01/*07:02", "HLA-A\t*31:01/*02:01", "MT-RNR1\t1555A>G", "CYP2C9\t*1/*3", "CYP2C19\t\tUltrarapid Metabolizer"]


def formats(p) -> None:
    names = [g for g in pg.genes() if g not in pg.LOWEST_FUNCTION]
    chosen = list(dict.fromkeys(names[p.int(0, len(names) - 1)] for _ in range(p.int(1, 4))))
    sites = sorted((s for g in chosen for s in pg.draw_gene(p, g, copies=1 if pg.gene(g).loci[0].chrom == "chrX" and p.bool() else 2)), key=lambda s: (s.locus.chrom, s.locus.pos))
    files, args = {"one.vcf": pg.vcf(sites)}, ["-matcher", "-vcf", "one.vcf", "-phenotyper", "-reporter", "-reporterJson", "-reporterHtml", "-reporterCallsOnlyTsv"]
    calls = [x for x in dict.fromkeys(p.pick(OUTSIDE) for _ in range(p.int(0, 3))) if x.split("\t")[0] not in chosen]
    calls = list({x.split("\t")[0]: x for x in calls}.values())
    if calls:
        files["calls.tsv"] = "\n".join(calls) + "\n"
        args += ["-po", "calls.tsv"]
    sources = p.pick(["CPIC,DPWG,FDA", "CPIC,DPWG,FDA", "CPIC,DPWG,FDA", "CPIC", "DPWG", "FDA", "CPIC,FDA"])
    if sources != "CPIC,DPWG,FDA":
        args += ["-rs", sources]
    if p.int(0, 3) == 3:
        args.append("-ma")
    harness.feature("formats", len(chosen), len(calls), len(args))
    with pg.Run(files) as run:
        try:
            run.pharmcat(*args)
        except pg.Failure as e:
            pg.crash(run, e, "a VCF file with three report formats")
        report = run.read("report.json")
        other = sorted(k for k, found in report["drugs"].items() if k.split()[0] not in sources.split(",") and any(g["annotations"] for d in found.values() for g in d["guidelines"]))
        tsv(run, report)
        page(run, report, sources.split(","))
        check(run, not other, "the JSON report holds recommendations of sources that -rs leaves out", "JSON report: sources", ["report = json.load(open('out.report.json'))", "print([k for k, found in report['drugs'].items() if any(g['annotations'] for d in found.values() for g in d['guidelines'])])"],
              sources, other, "A laboratory limits the sources to those that its country uses. The documentation says that -rs limits the recommendations, and the HTML report follows it.")


def sheet(path) -> dict[str, list[list[str]]]:
    """The sheets of an Excel file, as rows of texts"""
    with zipfile.ZipFile(path) as z:
        strings = [text_of(x) for x in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode(), re.S)]
        out = {}
        for i, name in enumerate(re.findall(r'<sheet name="([^"]*)"', z.read("xl/workbook.xml").decode()), 1):
            body = z.read(f"xl/worksheets/sheet{i}.xml").decode()
            out[name] = [[strings[int(v)] if 't="s"' in a else v for a, v in re.findall(r"<c ([^>]*)><v>([^<]*)</v>", row)] for row in re.findall(r"<row [^>]*>(.*?)</row>", body, re.S)]
        return out


def cohort(p) -> None:
    names = [g for g in pg.genes() if g not in pg.LOWEST_FUNCTION and pg.gene(g).loci[0].chrom != "chrX"]
    chosen = list(dict.fromkeys(names[p.int(0, len(names) - 1)] for _ in range(p.int(1, 2))))
    people = [f"P{k + 1}" for k in range(p.int(2, 4))]
    lost = p.bool()
    samples = []
    for _ in people:
        sites = [pg.replace(s, alts=tuple(s.locus.alts)) for g in chosen for s in pg.draw_gene(p, g, missing=["none"])]
        samples.append(sorted(sites, key=lambda s: (s.locus.chrom, s.locus.pos)))
    if lost:  # the same positions are missing for everyone
        required = {(g, pos) for g in chosen for pos in pg.gene(g).required}
        gone = {i for i, s in enumerate(samples[0]) if (s.gene, s.locus.pos) not in required and p.int(0, 7) == 0}
        samples = [[s for i, s in enumerate(x) if i not in gone] for x in samples] if len(gone) < len(samples[0]) else samples
    groups = [p.pick(["north", "south"]) for _ in people]
    files = {"in/study.vcf": pg.vcf(*samples, names=people), "groups.tsv": "".join(f"{a}\tRegion\t{b}\n" for a, b in zip(people, groups))}
    pivot = p.bool()
    harness.feature("cohort", len(chosen), len(people), lost, pivot)
    with pg.Run(files) as run:
        try:
            run.tool("BatchPharmCAT", "-i", "in", "-reporterJson", "-reporterCallsOnlyTsv", "-cp", "1")
            single = p.int(0, len(people) - 1)
            run.pharmcat("-matcher", "-vcf", "in/study.vcf", "-s", people[single], "-phenotyper", "-reporter", "-reporterJson", name="alone")
            batch = {x: f"in/study.{x}" for x in people}
            reports = {}
            for x, name in batch.items():
                check(run, (run.path / f"{name}.report.json").is_file(), "BatchPharmCAT writes no report for a patient", "BatchPharmCAT: reports", ["print(sorted(os.listdir('in')))"],
                      f"{name}.report.json", sorted(f.name for f in (run.path / "in").iterdir()), WHY_MANY)
                reports[x] = run.read("report.json", name)
            want, got = ({g: [d["label"] for d in r["sourceDiplotypes"]] for g, r in x["genes"].items()} for x in (run.read("report.json", "alone"), reports[people[single]]))
            check(run, want == got and pg.reported(run.read("report.json", "alone")) == pg.reported(reports[people[single]]), "BatchPharmCAT gives a patient another result than PharmCAT", "BatchPharmCAT: same result",
                  [f"print(*[{{g: [d['label'] for d in r['sourceDiplotypes']] for g, r in json.load(open(n))['genes'].items() if r['sourceDiplotypes']}} for n in ('alone.report.json', 'in/study.{people[single]}.report.json')], sep='\\n')"],
                  want, got, WHY_MANY)
            run.tool("stats.MergeCalls", "-i", "in", *(["-sm", "groups.tsv"] if pivot else []))
            merged = rows(run.read("report.tsv", "in/merged"))
            single_rows = {x: {r["Gene"]: {k: r[k] for k in NAMES} for r in rows(run.read("report.tsv", n))} for x, n in batch.items()}
            table: dict = {}
            for r in merged:
                table.setdefault(r["Sample ID"], {})[r["Gene"]] = {k: r[k] for k in NAMES}
            check(run, table == single_rows and len(merged) == sum(map(len, single_rows.values())), "the merged table differs from the reports of the patients", "MergeCalls: rows", ["print(open('in/merged.report.tsv').read())"], single_rows, table, WHY_MANY)
            if pivot:
                check(run, all(r.get("Region") == groups[people.index(r["Sample ID"])] for r in merged), "the merged table gives a patient another group", "MergeCalls: sample metadata", ["print(open('in/merged.report.tsv').read())"],
                      dict(zip(people, groups)), {r["Sample ID"]: r.get("Region") for r in merged}, WHY_MANY)
            run.tool("stats.CalcAlleleFrequencies", "-i", "in/merged.report.tsv", *(["-pc", "18"] if pivot else []))
        except pg.Failure as e:
            pg.crash(run, e, "a study of several patients")
        for gene in chosen:
            frequencies(run, gene, [r for r in merged if r["Gene"] == gene], dict(zip(people, groups)) if pivot else None)


def frequencies(run, gene, calls, groups) -> None:
    tabs = sheet(run.path / "in" / f"{gene}_stats.xlsx")
    several = "multiple calls"
    dips = Counter(several if " OR " in r["Source Diplotype"] else r["Source Diplotype"] for r in calls)
    alleles = Counter(a for r in calls if " OR " not in r["Source Diplotype"] and r["Source Diplotype"] != "no call" for a in r["Source Diplotype"].split("/"))
    code = ["# needs: pip install openpyxl", "import openpyxl", f"book = openpyxl.load_workbook('in/{gene}_stats.xlsx')", "for page in book:", "    print(page.title, [[c.value for c in row] for row in page.rows])"]
    for tab, counts in (("Diplotypes", dips), ("Alleles", alleles)):
        head, *body = tabs[tab]
        got = {r[0]: int(r[1]) for r in body}
        check(run, got == dict(counts), f"CalcAlleleFrequencies counts other {tab.lower()} than the table holds", f"CalcAlleleFrequencies: {tab}", code, dict(counts), got, WHY_MANY)
        total = sum(counts.values())
        share = {r[0]: float(r[2].rstrip("%")) for r in body}
        check(run, all(abs(share[k] - 100 * n / total) < 6e-4 for k, n in counts.items()), f"CalcAlleleFrequencies gives another frequency than count divided by total for {tab.lower()}", f"CalcAlleleFrequencies: {tab}", code,
              {k: round(100 * n / total, 3) for k, n in counts.items()}, share, WHY_MANY)
        if groups and body:
            regions = {m[1]: i for i, h in enumerate(head) if (m := re.match(r"(\w+) Count \(n=", h))}
            per = {(r[0], g): int(r[i]) for r in body for g, i in regions.items() if r[i] != "0"}
            want: Counter = Counter()
            for r in calls:
                d = r["Source Diplotype"]
                for key in ([several if " OR " in d else d] if tab == "Diplotypes" else [] if " OR " in d or d == "no call" else d.split("/")):
                    want[key, groups[r["Sample ID"]]] += 1
            check(run, per == dict(want), f"CalcAlleleFrequencies counts other {tab.lower()} per group", "CalcAlleleFrequencies: groups", code, {str(k): v for k, v in want.items()}, {str(k): v for k, v in per.items()}, WHY_MANY)
    people = sum(int(r[1]) for r in tabs["Phenotypes"][1:])
    check(run, people == len(calls), "the phenotypes of CalcAlleleFrequencies do not add up to the number of patients", "CalcAlleleFrequencies: Phenotypes", code, len(calls), json.dumps(tabs["Phenotypes"]), WHY_MANY)


MODES = [formats, formats, formats, cohort]


def test_one_input(data: bytes) -> None:
    if not pg.installed():
        return
    p = harness.Params(data)
    p.pick(MODES)(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=8))
