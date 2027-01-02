#!/usr/bin/env python3
"""Fuzz changes of the format: ``bcftools convert`` and back, ``+tag2tag``, ``+setGT``, ``+fixploidy`` and ``view`` with a part of the samples.

A file that is converted and converted back must have the same genotypes. Other results are calculated in Python.
"""

from collections import Counter

import bcfgen as bg

from biofuzz import harness

MODES = ["phased files", "gen files", "likelihoods", "local alleles", "subset", "set genotypes", "print", "gvcf"]
WHY = "Phasing, imputation and association tools read these formats. A changed genotype gives a wrong result without a message."


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return
    p, rng = bg.start(data[:-1])
    mode = MODES[data[-1] % len(MODES)] if data else MODES[0]
    seqs = bg.genome(rng, 200)
    two = mode in ("phased files", "gen files")
    v = bg.Variants({"chr1": 200}, [f"S{i + 1}" for i in range(p.int(2, 5))], bg.draw_sites(p, rng, seqs, ["snp", "snp", "mnp", "del", "ins"], p.int(2, 10), 1 if two else 3))
    if not v.records:
        return
    v.format["GT"] = bg.FORMAT["GT"]
    bg.add_genotypes(rng, v.records, len(v.samples), missing=p.pick([0, 0.2]), phased=1 if mode == "phased files" else p.pick([0, 0.5]),
                     haploid=p.pick([0, 0, 0.2]) if mode in ("subset", "phased files", "set genotypes") else 0)
    harness.note("mode", mode)
    harness.feature("convert", mode, len(v.samples))
    with bg.Folder() as folder:
        {"phased files": hap, "gen files": gen, "likelihoods": likelihoods, "local alleles": local, "subset": subset, "set genotypes": set_genotypes, "print": printed, "gvcf": gvcf}[mode](p, rng, folder, v)


def genotypes(records):
    return [[r.chrom, r.pos, r.ref, ",".join(r.alts), [s["GT"] for s in r.samples]] for r in records]


def hap(p, rng, folder, v) -> None:
    folder.write("in.vcf", v.text())
    kind = p.pick(["hapsample", "haplegendsample"])
    ids = ["--vcf-ids"] if harness.setting("--vcf-ids", kind == "hapsample" and p.bool(), False) else []
    folder.run("convert", *ids, f"--{kind}", "out", "in.vcf")
    # a line of the Y chromosome or of the mitochondrion: one allele for each sample, and some are missing
    one = any(all(len(bg.genotype(s["GT"])) == 1 for s in r.samples) and any(s["GT"] == "." for s in r.samples) for r in v.records)
    out = folder.run("convert", "--no-version", *ids, f"--{kind}2vcf", "out", refusal=["Error occurred while parsing"] if one else ())
    if one:
        folder.check(out is not None, f"bcftools cannot read the file that convert --{kind} wrote", check="convert: missing genotypes of a haploid chromosome", expected=0, got=255, why=WHY, show="done.returncode")
    want, got = genotypes(v.records), genotypes(bg.read(out).records)
    folder.check(want == got, f"bcftools convert --{kind} and back changes the genotypes", check=f"convert: {kind}", expected=want, got=got, why=WHY, show=bg.GENOTYPES)


def gen(p, rng, folder, v) -> None:
    """The .gen file has the chance of each genotype, so phase gets lost."""
    ids = harness.setting("--vcf-ids", p.bool(), False)
    new = harness.setting("--3N6", p.bool(), False)
    options = [*(["--vcf-ids"] if ids else []), *(["--3N6"] if new else [])]
    folder.write("in.vcf", v.text())
    folder.run("convert", *options, "--tag", "GT", "--gensample", "out", "in.vcf")
    out = folder.run("convert", "--no-version", *options, "--gensample2vcf", "out")
    for r in v.records:
        for s in r.samples:
            s["GT"] = "/".join(sorted(s["GT"].replace("|", "/").split("/")))
    want, got = genotypes(v.records), genotypes(bg.read(out).records)
    known = lambda table: [[*r[:4], [x for x, y in zip(r[4], o[4]) if "." not in y]] for r, o in zip(table, want)]  # noqa: E731
    if len(want) == len(got) and known(want) == known(got):
        folder.check(want == got, "bcftools convert --gensample2vcf turns missing genotypes into 0/0", check="convert: missing genotypes in a gen file", expected=want, got=got, why=WHY, show=bg.GENOTYPES)
    folder.check(want == got, "bcftools convert --gensample and back changes the genotypes", check="convert: gensample", expected=want, got=got, why=WHY, show=bg.GENOTYPES)


def likelihoods(p, rng, folder, v) -> None:
    bg.add_format(rng, v, ["PL"], p.pick([0, 0.2]))
    folder.write("in.vcf", v.text())
    to = p.pick(["GL", "GP", "GT"])
    harness.note("to", to)
    out = folder.run("+tag2tag", "--no-version", "in.vcf", "--", f"--PL-to-{to}", *(["-t", "0.2"] if to == "GT" else []))
    want, got = [], []
    for old, new in zip(v.records, bg.read(out).records):
        for a, b in zip(old.samples, new.samples):
            if a["PL"] == ".":
                continue
            pl = [int(x) for x in a["PL"].split(",")]
            chance = [10 ** (-x / 10) for x in pl]
            chance = [x / sum(chance) for x in chance]
            if to == "GL":
                want.append([-x / 10 for x in pl])
                got.append(bg.vector(b.get("GL", ".")))
            elif to == "GP":
                want.append(chance)
                got.append(bg.vector(b.get("GP", ".")))
            else:
                best = max(range(len(pl)), key=chance.__getitem__)
                if abs(chance[best] - 0.8) < 1e-3:
                    continue
                want.append(list(bg.pairs(len(old.alleles))[best]) if chance[best] > 0.8 else [None, None])
                got.append(sorted(bg.genotype(b["GT"]), key=lambda x: -1 if x is None else x))
    folder.check(len(want) == len(got) and all(bg.close(a, b) for a, b in zip(want, got)), f"bcftools +tag2tag --PL-to-{to} writes wrong values", check=f"tag2tag: PL to {to}", expected=want, got=got, why=WHY, show=bg.ROWS)


def local(p, rng, folder, v) -> None:
    """Values for the alleles of one sample only (LPL, LAD), as in files of many samples, become values for all alleles."""
    v.format.update({"LAA": (".", "Integer"), "LAD": (".", "Integer"), "LPL": (".", "Integer")})
    want = []
    for r in v.records:
        for s in r.samples:
            called = sorted({a for a in bg.genotype(s["GT"]) if a})
            chosen = sorted({*called, *(a for a in range(1, len(r.alleles)) if rng.random() < 0.3)})
            depth = bg.value(rng, "R", "Integer", len(chosen)).split(",")
            likely = bg.value(rng, "G", "Integer", len(chosen)).split(",")
            s.update({"LAA": ",".join(map(str, chosen)) or ".", "LAD": ",".join(depth), "LPL": ",".join(likely)})
            places = [0, *chosen]
            by = {(places[a], places[b]): x for (a, b), x in zip(bg.pairs(len(places)), likely)}
            want.append([r.id, [depth[places.index(a)] if a in places else "." for a in range(len(r.alleles))], [by.get(x, ".") for x in bg.pairs(len(r.alleles))]])
    folder.write("in.vcf", v.text())
    out = folder.run("+tag2tag", "--no-version", "in.vcf", "--", "-r", "--LXX-to-XX")
    got = [[r.id, s.get("AD", ".").split(","), s.get("PL", ".").split(",")] for r in bg.read(out).records for s in r.samples]
    folder.check(want == got, "bcftools +tag2tag --LXX-to-XX writes wrong values", check="tag2tag: local alleles", expected=want, got=got, why=WHY, show=bg.ROWS)


def subset(p, rng, folder, v) -> None:
    bg.add_info(rng, v, ["AF", "DP"])
    bg.add_format(rng, v, ["AD", "PL"], p.pick([0, 0.2]))
    folder.write("in.vcf", v.text())
    names = rng.sample(v.samples, rng.randint(1, len(v.samples) - 1))
    trim = harness.setting("--trim-alt-alleles", p.bool(), False)
    least = p.pick([None, None, 1, 2])
    exclude = p.pick([False, False, True])
    drop = harness.setting("^", p.bool(), False)
    order = [s for s in v.samples if s in names] if drop else names
    listed = "^" + ",".join(s for s in v.samples if s not in names) if drop else ",".join(names)
    options = [*(["-a"] if trim else []), *(["-c", least] if least else []), *(["-U"] if exclude else [])]
    harness.note("options", " ".join(map(str, options)))
    out = folder.run("view", "--no-version", "-s", listed, *options, "in.vcf")
    want = []
    for r in v.records:
        chosen = [r.samples[v.samples.index(s)] for s in order]
        count = Counter(a for s in chosen for a in bg.genotype(s["GT"]) if a is not None)
        if (exclude and not count) or (least and sum(count[a] for a in range(1, len(r.alleles))) < least):
            continue
        keep = [0, *(a for a in range(1, len(r.alleles)) if count[a] or not trim)]
        order_g = [k for k, (a, b) in enumerate(bg.pairs(len(r.alleles))) if a in keep and b in keep]
        cut = lambda text, places: text if text == "." else ",".join(text.split(",")[i] for i in places)  # noqa: E731
        made = []
        for s in chosen:
            sep = "|" if "|" in s["GT"] else "/"
            two = len(bg.genotype(s["GT"])) == 2
            made.append({"GT": sep.join("." if a is None else str(keep.index(a)) for a in bg.genotype(s["GT"])), "AD": cut(s["AD"], keep), "PL": cut(s["PL"], order_g if two else keep)})
        info = {"AF": ",".join(r.info["AF"].split(",")[a - 1] for a in keep[1:]) or None, "DP": r.info["DP"], "AC": ",".join(str(count[a]) for a in keep[1:]) or None, "AN": str(sum(count.values()))}
        want.append([r.pos, r.ref, [r.alleles[a] for a in keep[1:]], info, made])
    got = [[r.pos, r.ref, r.alts, {k: r.info.get(k) for k in ("AF", "DP", "AC", "AN")}, [{k: s[k] for k in ("GT", "AD", "PL")} for s in r.samples]] for r in bg.read(out).records]
    folder.check(want == got, "bcftools view -s writes wrong values for the chosen samples", check="view: chosen samples", expected=want, got=got, why=WHY, show=bg.ROWS)


def set_genotypes(p, rng, folder, v) -> None:
    folder.write("in.vcf", v.text())
    target, new = p.pick([".", "a"]), p.pick(["0", "M", "m", "p", "u", "i"])
    if target == "." and new in "pui":
        target = "a"
    harness.note("target and new genotype", f"{target} {new}")
    out = folder.run("+setGT", "--no-version", "in.vcf", "--", "-t", target, "-n", new)
    want = []
    for r in v.records:
        count = Counter(a for s in r.samples for a in bg.genotype(s["GT"]) if a is not None)
        ranked = sorted(count.values(), reverse=True)
        if new in "Mm" and (len(ranked) < 2 or len(set(ranked[:3])) < len(ranked[:3])):
            return  # no single most common allele
        row = []
        for s in r.samples:
            calls = bg.genotype(s["GT"])
            text = s["GT"]
            if target == "a" or None in calls:
                if new in "0Mm":
                    a = 0 if new == "0" else count.most_common(2)[new == "m"][0]
                    text = "/".join([str(a)] * len(calls))
                elif new == "p":
                    text = text.replace("/", "|")
                elif new == "u" and None not in calls:
                    text = "/".join(map(str, sorted(calls)))
                elif new == "i":
                    text = "|".join(reversed(text.split("|"))) if "|" in text else text
            row.append(text)
        want.append([r.pos, row])
    got = [[r.pos, [s["GT"] for s in r.samples]] for r in bg.read(out).records]
    if new in "ui":  # the order of the alleles without a phase says nothing
        want, got = ([[a, [x if "|" in x else "/".join(sorted(x.split("/"))) for x in b]] for a, b in t] for t in (want, got))
    if new == "u" or new in "0Mm":  # the mark between two equal or missing alleles says nothing
        want, got = ([[a, [x.replace("|", "/") for x in b]] for a, b in t] for t in (want, got))
    folder.check(want == got, f"bcftools +setGT -t {target} -n {new} writes the wrong genotypes", check=f"setGT: -n {new}", expected=want, got=got, why=WHY, show="[[f[1], *f[3:]] for f in " + bg.GENOTYPES + "]")


CODES = {"A": "A", "C": "C", "G": "G", "T": "T", "AC": "M", "AG": "R", "AT": "W", "CG": "S", "CT": "Y", "GT": "K"}
TRANSITIONS = ({"A", "G"}, {"C", "T"})


def kind_of(r: bg.Record) -> str:
    """%TYPE: the different types of the ALT alleles."""
    kinds = []
    for alt in r.alts:
        ref = r.ref
        while len(ref) > 1 and len(alt) > 1 and ref[-1] == alt[-1]:
            ref, alt = ref[:-1], alt[:-1]
        while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
            ref, alt = ref[1:], alt[1:]
        kinds.append("INDEL" if len(ref) != len(alt) else "SNP" if len(ref) == 1 else "MNP")
    return ",".join(k for k in ("SNP", "MNP", "INDEL") if k in kinds)


def called(s, r) -> str:
    """%TGT: the letters of the genotype."""
    return bg.re.sub(r"\d+", lambda m: r.alleles[int(m[0])], s["GT"])


def printed(p, rng, folder, v) -> None:
    """``query -f``: every kind of field next to the same value from the file."""
    bg.add_info(rng, v, ["DP", "AF", "ADT", "CLASS", "DB"], 0.2)
    bg.add_format(rng, v, ["DP", "AD", "FT", "PL", "VF"], 0.2)
    v.filters = ["q10", "s50"]
    for i, r in enumerate(v.records):
        r.id = f"rs{rng.randint(1, 10 ** 6)}" if rng.random() < 0.9 else "."
        r.qual, r.filter = rng.choice([".", str(rng.randint(0, 250))]), rng.choice(["PASS", "q10", "q10;s50", "."])
    k = rng.randint(0, 3)
    part = lambda text, k: "." if text == "." or k >= len(text.split(",")) else text.split(",")[k]  # noqa: E731
    flag = lambda r, t: "1" if t in r.info else "."  # noqa: E731
    site = {"%CHROM": lambda r: r.chrom, "%POS": lambda r: str(r.pos), "%POS0": lambda r: str(r.pos - 1), "%END": lambda r: str(r.end), "%END0": lambda r: str(r.end - 1), "%ID": lambda r: r.id, "%REF": lambda r: r.ref,
            "%ALT": lambda r: ",".join(r.alts), "%FIRST_ALT": lambda r: r.alts[0], f"%ALT{{{k}}}": lambda r: part(",".join(r.alts), k), "%QUAL": lambda r: r.qual, "%FILTER": lambda r: r.filter, "%TYPE": kind_of,
            "%INFO/DP": lambda r: r.info.get("DP", "."), "%INFO/AF": lambda r: r.info.get("AF", "."), f"%INFO/ADT{{{k}}}": lambda r: part(r.info.get("ADT", "."), k), f"%INFO/CLASS{{{k}}}": lambda r: part(r.info.get("CLASS", "."), k),
            "%INFO/DB": lambda r: flag(r, "DB"), "%INFO": lambda r: r.text().split("\t")[7], "%LINE": lambda r: r.text(), 'x=%N_PASS(GT="alt")': lambda r: "x=" + str(sum(any(a for a in bg.genotype(s["GT"]) if a) and None not in bg.genotype(s["GT"]) for s in r.samples)),
            "%IS_TS": lambda r: str(int(len(r.ref) == 1 and {r.ref, r.alts[0]} in TRANSITIONS)), "%RSX": lambda r: f"{int(r.id[2:]):08x}"}
    each = {"%SAMPLE": lambda s, r, n: n, "%GT": lambda s, r, n: s["GT"], "%TGT": lambda s, r, n: called(s, r), "%DP": lambda s, r, n: s["DP"], "%AD": lambda s, r, n: s["AD"], f"%AD{{{k}}}": lambda s, r, n: part(s["AD"], k),
            f"%VF{{{k}}}": lambda s, r, n: part(s["VF"], k), "%FT": lambda s, r, n: s["FT"], f"%PL{{{k}}}": lambda s, r, n: part(s["PL"], k), "%IUPACGT": lambda s, r, n: CODES["".join(sorted(set(called(s, r).replace("|", "/").split("/"))))],
            "%CHROM:%POS": lambda s, r, n: f"{r.chrom}:{r.pos}", "%FORMAT": None}
    one = all(len(r.ref) == len(a) == 1 for r in v.records for a in r.alts) and not any("." in s["GT"] for r in v.records for s in r.samples)
    if not one:
        del each["%IUPACGT"]
    if any(r.id == "." for r in v.records):
        del site["%RSX"]
    if any(len(r.alts) > 1 or len(r.ref) != len(r.alts[0]) for r in v.records):
        del site["%IS_TS"]
    del each["%FORMAT"]
    chosen, samples = rng.sample(list(site), p.int(1, 4)), rng.sample(list(each), p.int(0, 3))
    source = p.pick(["in.vcf", "in.bcf"])
    if source == "in.vcf":
        folder.write("in.vcf", v.text())
    else:
        folder.indexed("in.bcf", v, "b")
    text = "\\t".join(chosen) + (f"[\\t{';'.join(samples)}]" if samples else "") + "\\n"
    harness.note("-f", text)
    for x in (*chosen, *samples):
        harness.feature("print", x)
    out = folder.run("query", "-f", text, source)
    got = out.splitlines()
    want = []
    for r in v.records:
        want.append("\t".join([site[x](r) for x in chosen] + ([";".join(each[x](s, r, n) for x in samples) for s, n in zip(r.samples, v.samples)] if samples else [])))
    for a, b in zip(got, want):
        if a != b:
            pieces = [x for x, y, z in zip(chosen, a.split("\t"), b.split("\t")) if y != z]
            names = bg.re.sub(r"\{\d\}", "{N}", pieces[0] if pieces else ";".join(samples))
            folder.check(False, f"bcftools query prints {names} wrongly", check=f"print: {names}", expected=b, got=a, why=WHY, show="done.stdout.splitlines()")
    folder.check(len(got) == len(want), "bcftools query prints another number of lines", check="print: lines", expected=len(want), got=len(got), why=WHY)


def gvcf(p, rng, folder, v) -> None:
    """``--gvcf2vcf``: a block becomes one line for each base."""
    seq = bg.genome(rng, 60)["chr1"]
    v.contigs, v.records = {"chr1": 60}, []
    v.info["END"], v.format["DP"] = ("1", "Integer"), bg.FORMAT["DP"]
    at, symbol = rng.randint(1, 5), p.pick(["<*>", "<NON_REF>", "."])
    want = []
    limit = p.pick([None, 20])
    while at <= 60:
        samples = [{"GT": "0/0", "DP": str(rng.randint(1, 40))} for _ in v.samples]
        r = bg.Record("chr1", at, ".", seq[at - 1], [] if symbol == "." else [symbol], str(rng.randint(1, 50)), samples=samples)
        last = at
        if rng.random() < 0.3:
            r.alts = [bg.other_base(rng, seq[at - 1]), *r.alts]
            r.samples[0]["GT"] = "0/1"
        else:
            last = min(60, at + rng.randint(0, 12))
            r.info["END"] = str(last)
        v.records.append(r)
        if "END" in r.info and (limit is None or float(r.qual) > limit):
            want += [[i, seq[i - 1], ",".join(r.alts) or ".", [s["GT"] + ":" + s["DP"] for s in samples]] for i in range(at, last + 1)]
        else:
            want.append([at, r.ref, ",".join(r.alts) or ".", [s["GT"] + ":" + s["DP"] for s in samples]])
        at = last + 1 + (rng.randint(1, 5) if rng.random() < 0.2 else 0)
    folder.fasta("ref.fa", {"chr1": seq})
    folder.write("in.vcf", v.text())
    out = folder.run("convert", "--no-version", "--gvcf2vcf", "-f", "ref.fa", *(["-i", f"QUAL>{limit}"] if limit else []), "in.vcf")
    got = [[r.pos, r.ref, ",".join(r.alts) or ".", [s["GT"] + ":" + s["DP"] for s in r.samples]] for r in bg.read(out).records]
    folder.check(got == want, "bcftools convert --gvcf2vcf writes the wrong lines", check="convert: gvcf2vcf", expected=want, got=got, why=WHY, show=bg.ROWS)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: [x + bytes([m]) for m in range(len(MODES)) for x in harness.mode_seeds(1, per=4)])
