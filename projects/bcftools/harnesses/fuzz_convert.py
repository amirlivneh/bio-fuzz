#!/usr/bin/env python3
"""Fuzz changes of the format: ``bcftools convert`` and back, ``+tag2tag``, ``+setGT``, ``+fixploidy`` and ``view`` with a part of the samples.

A file that is converted and converted back must have the same genotypes. Other results are calculated in Python.
"""

from collections import Counter

import bcfgen as bg

from biofuzz import harness

MODES = ["phased files", "gen files", "likelihoods", "local alleles", "subset", "set genotypes"]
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
        {"phased files": hap, "gen files": gen, "likelihoods": likelihoods, "local alleles": local, "subset": subset, "set genotypes": set_genotypes}[mode](p, rng, folder, v)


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


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: [x + bytes([m]) for m in range(len(MODES)) for x in harness.mode_seeds(1, per=4)])
