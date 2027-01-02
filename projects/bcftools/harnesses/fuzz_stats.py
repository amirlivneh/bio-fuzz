#!/usr/bin/env python3
"""Fuzz the numbers that bcftools counts from genotypes: ``stats``, ``gtcheck``, ``+smpl-stats``, ``+mendelian2``, ``+trio-stats`` and ``+fill-tags``.

The harness counts the same genotypes in Python.
"""

import math
from collections import Counter

import bcfgen as bg

from biofuzz import harness

MODES = ["stats", "samples", "family", "identity", "tags", "pair"]
WHY = "These numbers show whether a sample is good, whether two samples come from one person, and whether a child has a new variant."
TRANSITIONS = {"AG", "GA", "CT", "TC"}


def is_transition(ref: str, alt: str) -> bool:
    return ref + alt in TRANSITIONS


def calls_of(r: bg.Record, i: int):
    return bg.genotype(r.samples[i]["GT"])


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return
    p, rng = bg.start(data[:-1])
    mode = MODES[data[-1] % len(MODES)] if data else MODES[0]
    seqs = bg.genome(rng, 250)
    kinds = p.pick([["snp"], ["snp", "snp", "del", "ins"]])
    count = 3 if mode == "family" else p.int(2, 7)
    v = bg.Variants({"chr1": 250}, [f"S{i + 1}" for i in range(count)], bg.draw_sites(p, rng, seqs, kinds, p.int(3, 14), p.pick([1, 1, 3]) if mode in ("tags", "family") else 1))
    if not v.records:
        return
    v.format["GT"] = bg.FORMAT["GT"]
    bg.add_genotypes(rng, v.records, count, missing=p.pick([0, 0.15]), phased=p.pick([0, 0.5]), half_missing=p.pick([0, 0, 0.15]) if mode == "tags" else 0, haploid=p.pick([0, 0, 0.2]) if mode in ("tags", "samples") else 0)
    if mode == "family" and p.bool():
        for r in v.records:  # the child takes one allele of each parent, with some errors
            if rng.random() < 0.85:
                r.samples[0]["GT"] = "/".join("." if a is None else str(a) for a in (rng.choice(calls_of(r, 1)), rng.choice(calls_of(r, 2))))
                if "." in r.samples[0]["GT"]:
                    r.samples[0]["GT"] = "./."
    harness.note("mode", mode)
    harness.feature("stats", mode, count, len(kinds))
    with bg.Folder() as folder:
        folder.write("in.vcf", v.text())
        {"stats": stats, "samples": samples, "family": family, "identity": identity, "tags": tags, "pair": pair}[mode](p, rng, folder, v)


def stats(p, rng, folder, v) -> None:
    bg.add_format(rng, v, ["DP"], p.pick([0, 0.2]))
    folder.write("in.vcf", v.text())
    out = folder.run("stats", "-s", "-", "in.vcf")
    lines = [line.split("\t") for line in out.splitlines() if line and line[0] != "#"]
    snps = [r for r in v.records if len(r.ref) == len(r.alts[0])]
    indels = [r for r in v.records if len(r.ref) != len(r.alts[0])]
    show = "[line.split('\\t') for line in done.stdout.splitlines() if line.startswith(('SN', 'ST', 'PSC', 'PSI', 'IDD', 'TSTV'))]"

    def check(name, want, got):
        folder.check(want == got, f"bcftools stats counts {name} wrongly", check=f"stats: {name}", expected=want, got=got, why=WHY, show=show)

    sums = {f[2].removeprefix("number of ").rstrip(":"): int(f[3]) for f in lines if f[0] == "SN"}
    check("lines", {"samples": len(v.samples), "records": len(v.records), "SNPs": len(snps), "indels": len(indels), "multiallelic sites": 0}, {k: sums.get(k) for k in ("samples", "records", "SNPs", "indels", "multiallelic sites")})
    kinds = Counter(f"{r.ref}>{r.alts[0]}" for r in snps)
    check("substitution types", dict(kinds), {f[2]: int(f[3]) for f in lines if f[0] == "ST" and f[3] != "0"})
    ts = sum(is_transition(r.ref, r.alts[0]) for r in snps)
    check("transitions", [ts, len(snps) - ts], [int(x) for f in lines if f[0] == "TSTV" for x in f[2:4]])
    lengths = Counter(len(r.alts[0]) - len(r.ref) for r in indels)
    check("indel lengths", dict(lengths), {int(f[2]): int(f[3]) for f in lines if f[0] == "IDD" and f[3] != "0"})
    want, got = [], [[f[2], *map(int, f[3:9]), float(f[9]), int(f[10]), int(f[13])] for f in lines if f[0] == "PSC"]
    for i, name in enumerate(v.samples):
        c, depth = Counter(), [int(r.samples[i]["DP"]) for r in v.records if r.samples[i]["DP"] not in (".", "0")]
        for r in v.records:
            calls = calls_of(r, i)
            if None in calls:
                c["missing"] += 1
                continue
            n = sum(calls)
            if len(r.ref) == len(r.alts[0]) or not n:  # bcftools counts hom ref at indels too
                c[("hom ref", "het", "hom alt")[n]] += 1
                if n:
                    c["ts" if is_transition(r.ref, r.alts[0]) else "tv"] += 1
            elif n:
                c["indel"] += 1
            if n and sum(any(calls_of(r, k)) for k in range(len(v.samples))) == 1:  # the only sample with the allele
                c["single"] += 1
        want.append([name, *(c[k] for k in ("hom ref", "hom alt", "het", "ts", "tv", "indel")), sum(depth) / len(depth) if depth else 0.0, c["single"], c["missing"]])
    folder.check(all(a[:7] + a[8:] == b[:7] + b[8:] and abs(a[7] - b[7]) < 0.06 for a, b in zip(want, got)) and len(want) == len(got), "bcftools stats counts the genotypes of the samples wrongly", check="stats: genotypes per sample",
                 expected=want, got=got, why=WHY, show=show)


def samples(p, rng, folder, v) -> None:
    haploid = any(len(calls_of(r, i)) == 1 for r in v.records for i in range(len(v.samples)))
    if haploid:
        out = folder.run("+smpl-stats", "in.vcf", refusal=None, dies=True)  # one bug: wrong counts, an error or damaged memory
        folder.check(out is not None, "bcftools +smpl-stats fails for haploid genotypes", check="smpl-stats: haploid genotypes", expected=0, got=folder.returncode, why=WHY, show="done.returncode")
    else:
        out = folder.run("+smpl-stats", "in.vcf")
    got = [[f[1], *map(int, f[2:14])] for f in (line.split("\t") for line in out.splitlines()) if f[0] == "FLT0"]
    want = []
    for i, name in enumerate(v.samples):
        c = Counter()
        for r in v.records:
            calls = calls_of(r, i)
            if None in calls:
                c["missing"] += 1
                continue
            c["pass"] += 1
            if any(calls):
                c["non-ref"] += 1
                snp = len(r.ref) == len(r.alts[0])
                c["snv" if snp else "indel"] += 1
                if snp:
                    c["ts" if is_transition(r.ref, r.alts[0]) else "tv"] += 1
                if sum(sum(a for a in calls_of(r, k) if a) for k in range(len(v.samples))) == 1:
                    c["single"] += 1
            if len(calls) == 1:
                c["hemi"] += 1
            c["ref" if not any(calls) else "hom" if len(set(calls)) == 1 and len(calls) == 2 else "het" if len(calls) == 2 else "one"] += 1
        want.append([name, *(c[k] for k in ("pass", "non-ref", "ref", "hom", "het", "hemi", "snv", "indel", "single", "missing", "ts", "tv"))])
    folder.check(want == got, "bcftools +smpl-stats counts the genotypes of the samples wrongly", check="smpl-stats: haploid genotypes" if haploid else "smpl-stats: genotypes per sample", expected=want, got=got, why=WHY,
                 show="[[f[1], *map(int, f[2:14])] for f in (x.split('\\t') for x in done.stdout.splitlines()) if f[0] == 'FLT0']")


def family(p, rng, folder, v) -> None:
    good, wrong, missing, alt = [], [], [], 0
    for r in v.records:
        child, father, mother = (calls_of(r, i) for i in range(3))
        if None in child + father + mother:
            missing.append(r.id)
        fits = lambda allele, parent: allele is None or allele in parent or None in parent  # noqa: E731
        if any(fits(child[a], father) and fits(child[1 - a], mother) for a in (0, 1)):
            if r.id in missing:
                continue
            good.append(r.id)
            alt += any(child + father + mother)
        else:
            wrong.append(r.id)
    out = folder.run("+mendelian2", "in.vcf", "-p", "S1,S2,S3", "-m", "c")
    got = {f[0]: int(f[1]) for f in (line.split("\t") for line in out.splitlines()) if f[0] in ("ngood", "ngood_alt", "nmerr", "nmissing")}
    want = {"ngood": len(good), "ngood_alt": alt, "nmerr": len(wrong), "nmissing": len(missing)}
    folder.check(got == want, "bcftools +mendelian2 counts the genotypes of a family wrongly", check="mendelian2: counts", expected=want, got=got, why=WHY, show="[x for x in done.stdout.splitlines() if x[0] == 'n']")
    how = p.pick("eEgmM")
    out = folder.run("+mendelian2", "in.vcf", "-p", "S1,S2,S3", "-m", how)
    want = {"e": wrong, "g": good, "m": missing}.get(how) if how in "egm" else [r.id for r in v.records if r.id not in (wrong if how == "E" else missing)]
    got = [r.id for r in bg.read(out).records]
    folder.check(got == want, f"bcftools +mendelian2 -m {how} keeps the wrong lines", check="mendelian2: lines", expected=want, got=got, why=WHY, show=bg.ROWS)
    out = folder.run("+trio-stats", "-P", "S1,S2,S3", "in.vcf")
    got = [[int(f[4]), int(f[6])] for f in (line.split("\t") for line in out.splitlines()) if f[0] == "FLT0"]
    whole = [x for x in wrong if x not in missing]
    want = [[len(good) + len(whole), len(whole)]]
    folder.check(got == want, "bcftools +trio-stats counts the genotypes of a family wrongly", check="trio-stats: counts", expected=want, got=got, why=WHY, show="[x for x in done.stdout.splitlines() if x.startswith('FLT')]")


def identity(p, rng, folder, v) -> None:
    """Without -E and with GT the score is the number of different genotypes (the manual says so)."""
    out = folder.run("gtcheck", "-E", "0", "-u", "GT,GT", "--keep-refs", "in.vcf")
    got = {tuple(sorted(f[1:3])): [float(f[3]), int(f[5]), int(f[6])] for f in (line.split("\t") for line in out.splitlines()) if f[0].startswith("DC")}
    want = {}
    for i in range(len(v.samples)):
        for k in range(i):
            both = [(sorted(calls_of(r, i)), sorted(calls_of(r, k))) for r in v.records if None not in calls_of(r, i) + calls_of(r, k)]
            same = sum(a == b for a, b in both)
            want[v.samples[k], v.samples[i]] = [float(len(both) - same), len(both), same]
    folder.check(got == want, "bcftools gtcheck counts the different genotypes of two samples wrongly", check="gtcheck: different genotypes", expected=want, got=got, why=WHY,
                 show="[x for x in done.stdout.splitlines() if x.startswith('DC')]")


def hardy_weinberg(hets: int, one: int, two: int) -> tuple[float, float]:
    """The exact test of Wigginton, Cutler and Abecasis (2005), and the chance of as many heterozygous samples or more."""
    n = (one + two) // 2
    rare = min(one, two)
    log = {}
    for h in range(rare % 2, rare + 1, 2):
        a, b = (one - h) // 2, (two - h) // 2
        log[h] = h * math.log(2) - math.lgamma(h + 1) - math.lgamma(a + 1) - math.lgamma(b + 1) + math.lgamma(n + 1)
    total = sum(map(math.exp, log.values()))
    prob = {h: math.exp(x) / total for h, x in log.items()}
    return min(1.0, sum(x for x in prob.values() if x <= prob[hets] * (1 + 1e-9))), min(1.0, sum(x for h, x in prob.items() if h >= hets))


def tags(p, rng, folder, v) -> None:
    bg.add_format(rng, v, ["AD"], p.pick([0, 0.2]))
    folder.write("in.vcf", v.text())
    groups = {"": v.samples}
    more = []
    if len(v.samples) > 2 and p.bool():
        cut = rng.randint(1, len(v.samples) - 1)
        groups.update({"_A": v.samples[:cut], "_B": v.samples[cut:]})
        more = ["-S", folder.write("groups.txt", "".join(f"{s}\t{'A' if i < cut else 'B'}\n" for i, s in enumerate(v.samples)))]
    out = folder.run("+fill-tags", "--no-version", "in.vcf", "--", *more, "-t", "AN,AC,AF,MAF,NS,AC_Hom,AC_Het,AC_Hemi,HWE,ExcHet,FORMAT/VAF")
    for old, new in zip(v.records, bg.read(out).records):
        want, got = {}, {}
        for end, names in groups.items():
            calls = [bg.genotype(s["GT"]) for name, s in zip(v.samples, old.samples) if name in names]
            count = Counter(a for c in calls for a in c if a is not None)
            n = sum(count.values())
            want["AN" + end] = [n]
            want["NS" + end] = [sum(any(a is not None for a in c) for c in calls)]
            alts = range(1, len(old.alleles))
            want["AC" + end] = [count[a] for a in alts]
            if n:
                want["AF" + end] = [count[a] / n for a in alts]
                want["MAF" + end] = [sorted(count[a] for a in range(len(old.alleles)))[-2] / n]
            whole = [c for c in calls if len(c) == 2 and None not in c]
            want["AC_Hom" + end] = [2 * sum(c == [a, a] for c in whole) for a in alts]
            want["AC_Het" + end] = [sum(a in c and c != [a, a] for c in whole) for a in alts]
            want["AC_Hemi" + end] = [sum(a in c for c in calls if len(c) == 1 or None in c) for a in alts]
            if len(old.alts) == 1 and whole and len(whole) == len([c for c in calls if any(a is not None for a in c)]):
                hwe, excess = hardy_weinberg(sum(c[0] != c[1] for c in whole), count[0], count[1])
                want["HWE" + end], want["ExcHet" + end] = [hwe], [excess]
        for k in want:
            got[k] = bg.vector(new.info.get(k, "."))
        folder.check(all(bg.close(want[k], got[k]) for k in want), f"bcftools +fill-tags writes a wrong value at {old.chrom}:{old.pos}", check="fill-tags: INFO tags", expected=want, got=got, why=WHY, show=bg.ROWS)
        want, got = [], []
        for a, b in zip(old.samples, new.samples):
            depth = None if a["AD"] == "." else [int(x) for x in a["AD"].split(",")]
            if depth and sum(depth):
                want.append([x / sum(depth) for x in depth[1:]])
                got.append(bg.vector(b.get("VAF", ".")))
        folder.check(all(bg.close(a, b) for a, b in zip(want, got)), f"bcftools +fill-tags writes a wrong FORMAT/VAF at {old.chrom}:{old.pos}", check="fill-tags: VAF", expected=want, got=got, why=WHY, show=bg.ROWS)


CLASSES = ("RR Hom", "RA Het", "AA Hom", "AA Het", "missing")


def pair(p, rng, folder, v) -> None:
    """``stats A B``: lines of one file or both, and the same samples in both files."""
    other = bg.Variants(v.contigs, rng.sample(v.samples, len(v.samples)), [], v.info, v.format)
    for r in v.records:
        new = bg.Record(r.chrom, r.pos, r.id, r.ref, r.alts, samples=[dict(r.samples[v.samples.index(n)]) for n in other.samples])
        for s in new.samples:
            if rng.random() < 0.3:
                s["GT"] = rng.choice(["0/0", "0/1", "1/1", "./.", "1|0"])
        where = rng.choice(["both", "both", "both", "first", "second"])
        if where != "first":
            other.records.append(new)
        r.filter = "." if where != "second" else "gone"
    mine = bg.Variants(v.contigs, v.samples, [r for r in v.records if r.filter != "gone"], v.info, v.format)
    if not mine.records or not other.records:
        return
    a, b = folder.indexed("a.vcf.gz", mine), folder.indexed("b.vcf.gz", other)
    out = folder.run("stats", "-s", "-", a, b)
    lines = [line.split("\t") for line in out.splitlines() if line and line[0] != "#"]
    second = {r.pos: r for r in other.records}
    first = {r.pos: r for r in mine.records}
    show = "[line.split('\\t') for line in done.stdout.splitlines() if line.startswith(('SN', 'GC', 'NRD'))]"

    def check(name, want, got):
        folder.check(want == got, f"bcftools stats of two files counts {name} wrongly", check=f"stats of two files: {name}", expected=want, got=got, why=WHY, show=show)

    places = [first.keys() - second.keys(), second.keys() - first.keys(), first.keys() & second.keys()]
    both = {**second, **first}
    want = [[len(x), sum(len(both[i].ref) == len(both[i].alts[0]) for i in x)] for x in places]
    check("lines", want, [[int(next(f[3] for f in lines if f[0] == "SN" and f[1] == str(k) and f[2] == f"number of {w}:")) for w in ("records", "SNPs")] for k in range(3)])

    def kind(calls):
        return "missing" if None in calls else CLASSES[sum(calls)]

    for tag, snp in (("s", True), ("i", False)):
        total = Counter()
        for i, name in enumerate(v.samples):
            c = Counter()
            for at in places[2]:
                r = first[at]
                if (len(r.ref) == len(r.alts[0])) == snp:
                    c[kind(calls_of(r, i)), kind(calls_of(second[at], other.samples.index(name)))] += 1
            total += c
            table = next((list(map(int, f[2:])) for f in lines if f[0] == f"GCT{tag}" and f[1] == name), [0] * 25)
            check("pairs of genotypes", [c[x, y] for x in CLASSES for y in CLASSES], table)
            same = [c[x, x] for x in CLASSES[:3]]
            wrong = [sum(c[x, y] for y in CLASSES[:3] if y != x) for x in CLASSES[:3]]
            rate = 100 * sum(wrong) / (sum(wrong) + same[1] + same[2]) if sum(wrong) + same[1] + same[2] else 0.0
            row = next(([float(f[3]), *map(int, f[4:10])] for f in lines if f[0] == f"GC{tag}S" and f[2] == name), None)
            want = [round(rate, 2), *same, *wrong]
            check("concordance of a sample", want, row and [round(row[0], 2), *row[1:]])
        wrong = sum(total[x, y] for x in CLASSES[:3] for y in CLASSES[:3] if x != y)
        right = total["RA Het", "RA Het"] + total["AA Hom", "AA Hom"]
        row = next((float(f[2]) for f in lines if f[0] == f"NRD{tag}"), 0.0)
        check("discordance", round(100 * wrong / (wrong + right), 3) if wrong + right else 0.0, round(row, 3))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: [x + bytes([m]) for m in range(len(MODES)) for x in harness.mode_seeds(1, per=4)])
