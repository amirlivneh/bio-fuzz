#!/usr/bin/env python3
"""Fuzz the plugins that change or count genotypes: ``+setGT`` with conditions, ``+fixploidy``, ``+missing2ref``, ``+fixref``,
``+fill-from-fasta``, ``+dosage``, ``+isecGT``, ``+contrast``, ``+trio-switch-rate``, ``+impute-info``, ``+GTisec``, ``+check-ploidy``,
``+counts`` and ``+allele-length``.

The harness calculates each result from the same genotypes in Python.
"""

import math
from collections import Counter
from itertools import combinations

import bcfgen as bg

from biofuzz import harness

MODES = ["change", "ploidy", "strand", "fasta", "dosage", "compare", "groups", "phase", "imputed", "census"]
WHY = "These plugins prepare the genotypes of a study. A changed genotype or a wrong count gives a wrong result without a message."
CALLS = "[[int(f[1]), f[3], f[4], [s.split(':')[0] for s in f[9:]]] for f in " + bg.ROWS + "]"
SORTED = "[[int(f[1]), f[3], f[4], ['/'.join(sorted(s.split(':')[0].replace('|', '/').split('/'))) for s in f[9:]]] for f in " + bg.ROWS + "]"
NAMED = "[[int(f[1]), f[3], f[4], [[{'0': 'ref', '1': 'alt'}.get(a) for a in s.split(':')[0].replace('|', '/').split('/')] for s in f[9:]]] for f in " + bg.ROWS + "]"
ORDINARY = ["snp", "snp", "mnp", "del", "ins"]


def drawn(p, rng, samples: int, kinds, most_alts: int, **genotypes) -> tuple[dict, bg.Variants]:
    seqs = bg.genome(rng, 250)
    v = bg.Variants({"chr1": 250}, [f"S{i + 1}" for i in range(samples)], bg.draw_sites(p, rng, seqs, kinds, p.int(3, 12), most_alts))
    v.format["GT"] = bg.FORMAT["GT"]
    bg.add_genotypes(rng, v.records, samples, **genotypes)
    return seqs, v


def gt(r: bg.Record, i: int) -> list[int | None]:
    return bg.genotype(r.samples[i]["GT"])


def plain(text: str) -> str:
    """A genotype without what says nothing: the order of alleles that have no phase, and the mark between equal alleles."""
    calls = text.replace("|", "/").split("/")
    return text if "|" in text and len(set(calls)) > 1 else "/".join(sorted(calls))


def allele_counts(r: bg.Record) -> Counter:
    return Counter(a for s in r.samples for a in bg.genotype(s["GT"]) if a is not None)


def binomial(a: int, b: int) -> float:
    """The two-sided binomial test for two counts that should be equal."""
    n, low = a + b, min(a, b)
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(low + 1)) / 2**n)


def change(p, rng, folder) -> None:
    seqs, v = drawn(p, rng, p.int(2, 5), ORDINARY, 2, missing=0.15, half_missing=0.15, phased=p.pick([0, 0.5]), haploid=p.pick([0, 0, 0.2]))
    bg.add_format(rng, v, ["DP", "GQ", "AD"], 0)
    target = p.pick(["./.", "./x", ".", "a", "q", "b"])
    new = p.pick([".", "0", "0p", "X", "c:0/1", "c:1|0", "c:0", "c:./.", "c:X/X", "p", "u"])
    limit = p.pick([5, 20, 60])
    test = p.pick(["<", ">"])
    command = ["-n", new]
    if target == "q":
        name = p.pick(["DP", "GQ"])
        command += ["-t", "q", p.pick(["-i", "-e"]), f"FMT/{name}{test}{limit}"]
        for s in [s for r in v.records for s in r.samples]:
            if s[name] == str(limit):
                s[name] = str(limit + 1)
    elif target == "b":
        bound = p.pick([0.1, 0.01])
        command += ["-t", f"b:AD{test}{bound}"]
    else:
        command += ["-t", target]
    harness.feature("set", target, new, test)
    folder.write("in.vcf", v.text())
    out = folder.run("+setGT", "--no-version", "in.vcf", "--", *command)
    want = []
    for r in v.records:
        row = []
        for s in r.samples:
            calls, text = bg.genotype(s["GT"]), s["GT"]
            gone = calls.count(None)
            if target == "q":
                hit = (int(s[name]) < limit) == (test == "<")
                hit = hit == (command[4] == "-i")
            elif target == "b":
                hit = False
                if len(calls) == 2 and not gone and calls[0] != calls[1]:
                    if not sum(int(s["AD"].split(",")[a]) for a in calls):
                        return  # no reads, so there is no test
                    chance = binomial(*(int(s["AD"].split(",")[a]) for a in calls))
                    if abs(chance - bound) < bound / 50:
                        return  # rounding decides
                    hit = (chance < bound) == (test == "<")
            else:
                hit = {"./.": gone == len(calls), "./x": 0 < gone < len(calls), ".": gone > 0, "a": True}[target]
            if hit:
                depth = [int(x) for x in s["AD"].split(",")]
                if "X" in new and depth.count(max(depth)) > 1:
                    return  # two alleles have the largest depth
                best = str(depth.index(max(depth)))
                if new in (".", "0", "0p", "X"):
                    text = ("|" if new == "0p" else "/").join([{".": ".", "0": "0", "0p": "0", "X": best}[new]] * len(calls))
                elif new == "p":
                    text = text.replace("/", "|")
                elif new == "u":
                    text = text.replace("|", "/")
                else:
                    text = new[2:].replace("X", best)
            row.append(plain(text))
        want.append([r.pos, r.ref, ",".join(r.alts), row])
    got = [[r.pos, r.ref, ",".join(r.alts), [plain(s["GT"]) for s in r.samples]] for r in bg.read(out).records]
    equal = target == "b" and any("|" in s["GT"] and len({*bg.genotype(s["GT"])}) == 1 for r in v.records for s in r.samples)
    folder.check(want == got, f"bcftools +setGT {' '.join(command)} writes the wrong genotypes", check="setGT: binomial test and phased genotypes" if equal and test == ">" else f"setGT: target {target}", expected=want, got=got, why=WHY, show=CALLS)


def ploidy(p, rng, folder) -> None:
    how = p.pick(["force", "table", "missing", "major"])
    seqs, v = drawn(p, rng, p.int(2, 5), ORDINARY, 2, missing=0.2, half_missing=0 if how in ("force", "table") else 0.15, phased=p.pick([0, 0.5]), haploid=p.pick([0, 0.3]))
    folder.write("in.vcf", v.text())
    limits = [1, 250, 1]  # the place of the region, and the ploidy of men in it
    men = [rng.random() < 0.5 for _ in v.samples]
    if how == "force":
        n = p.int(1, 2)
        out = folder.run("+fixploidy", "--no-version", "in.vcf", "--", "-f", n)
    elif how == "table":
        a, b = sorted(rng.sample(range(1, 251), 2))
        limits = [a, b, p.int(0, 1)]
        folder.write("ploidy.txt", f"chr1 {a} {b} M {limits[2]}\n")
        folder.write("sex.txt", "".join(f"{s} {'M' if m else 'F'}\n" for s, m in zip(v.samples, men)))
        out = folder.run("+fixploidy", "--no-version", "in.vcf", "--", "-p", "ploidy.txt", "-s", "sex.txt")
    else:
        phased = p.bool()
        out = folder.run("+missing2ref", "--no-version", "in.vcf", "--", *(["-p"] if phased else []), *(["-m"] if how == "major" else []))
    want = []
    for r in v.records:
        row, count = [], allele_counts(r)
        ranked = count.most_common(2)
        if how == "major" and (not ranked or len(ranked) == 2 and ranked[0][1] == ranked[1][1]):
            return  # no single most common allele
        for i, s in enumerate(r.samples):
            calls = s["GT"].replace("|", "/").split("/")
            if how in ("missing", "major"):
                new = "0" if how == "missing" else str(ranked[0][0])
                row.append("/".join(sorted(new if c == "." else c for c in calls)))
                continue
            n_i = n if how == "force" else limits[2] if men[i] and limits[0] <= r.pos <= limits[1] else 2
            calls = (calls + calls[-1:])[:n_i] if n_i else ["."]
            row.append("/".join(sorted(calls)))
        want.append([r.pos, r.ref, ",".join(r.alts), row])
    got = [[r.pos, r.ref, ",".join(r.alts), ["/".join(sorted(s["GT"].replace("|", "/").split("/"))) for s in r.samples]] for r in bg.read(out).records]
    name = "missing2ref" if how in ("missing", "major") else "fixploidy"
    folder.check(want == got, f"bcftools +{name} writes the wrong genotypes", check=f"{name}: {how}", expected=want, got=got, why=WHY, show=SORTED)


AMBIGUOUS = ({"A", "T"}, {"C", "G"})


def top_strand(seq: str, pos: int, pair: set) -> bool | None:
    """Whether the forward strand is Illumina's TOP strand for a SNP. None if no neighbor decides it.

    A or T on one side and C or G on the other decide it for A/T and C/G, going outwards from the SNP (Illumina, "TOP/BOT strand").
    """
    if pair not in AMBIGUOUS:
        return "A" in pair
    for k in range(1, 30):
        if pos - 1 - k < 0 or pos - 1 + k >= len(seq):
            return None
        left, right = seq[pos - 1 - k], seq[pos - 1 + k]
        if (left in "AT") != (right in "AT"):
            return left in "AT"
    return None


def strand(p, rng, folder) -> None:
    """A chip reports a SNP on the other strand, or with its two alleles in the other order. The letters of each person are known."""
    lines = p.pick([0, 0, 0.3])  # of them only with haploid genotypes, as on the Y chromosome
    seqs, v = drawn(p, rng, p.int(1, 4), ["snp"], 1, missing=0.1, phased=p.pick([0, 0.5]))
    mode = p.pick(["flip", "flip-all", "top", "ref-alt", "swap"])
    harness.feature("strand", mode, bool(lines))
    want, seq = [], seqs["chr1"]
    for r in v.records:
        if rng.random() < lines:
            for s in r.samples:
                s["GT"] = s["GT"][0]
        letters = [[None if a is None else r.alleles[a] for a in gt(r, i)] for i in range(len(v.samples))]
        pair = {r.ref, *r.alts}
        flip, turn = rng.random() < 0.5, rng.random() < 0.5
        if mode == "top":
            forward = top_strand(seq, r.pos, pair)
            if forward is None:
                continue
            flip = not forward
            first = r.ref if not flip else bg.reverse_complement(r.ref)
            turn = first != min(pair if not flip else map(bg.reverse_complement, pair))  # allele A comes first: A, or C of C/G
        elif pair in AMBIGUOUS and mode != "flip":
            flip = False
        if mode == "swap":
            flip = False
        if flip:
            r.ref, r.alts = bg.reverse_complement(r.ref), [bg.reverse_complement(r.alts[0])]
        if turn:
            r.ref, r.alts = r.alts[0], [r.ref]
            for s in r.samples:
                s["GT"] = s["GT"].translate(str.maketrans("01", "10"))
        calls = [[None if a is None else ("ref", "alt")[a] for a in gt(r, i)] for i in range(len(v.samples))]
        if mode == "flip" and pair in AMBIGUOUS:
            want.append([r.pos, r.ref, r.alts[0], calls])
        elif mode in ("ref-alt", "swap"):  # only the columns change
            want.append([r.pos, seq[r.pos - 1], (pair - {seq[r.pos - 1]}).pop(), calls])
        else:
            want.append([r.pos, seq[r.pos - 1], (pair - {seq[r.pos - 1]}).pop(), [[None if a is None else "ref" if a == seq[r.pos - 1] else "alt" for a in s] for s in letters]])
    keep = {w[0] for w in want}
    v.records = [r for r in v.records if r.pos in keep]
    if not v.records:
        return
    folder.write("in.vcf", v.text())
    folder.fasta("ref.fa", seqs)
    out = folder.run("+fixref", "--no-version", "in.vcf", "--", "-f", "ref.fa", "-m", mode)
    got = [[r.pos, r.ref, r.alts[0], [[None if a is None else ("ref", "alt")[a] for a in bg.genotype(s["GT"])] for s in r.samples]] for r in bg.read(out).records]
    name = "haploid lines" if any(len(gt(r, 0)) == 1 for r in v.records) else f"-m {mode}"
    folder.check(want == got, f"bcftools +fixref -m {mode} gives wrong alleles or genotypes", check=f"fixref: {name}", expected=want, got=got, why=WHY, show=NAMED)


def fasta(p, rng, folder) -> None:
    seqs, v = drawn(p, rng, 2, ORDINARY, 2)
    other = "".join(rng.choice("ACGTRYN") if rng.random() < 0.15 else b for b in seqs["chr1"])
    if p.bool():
        other = "".join(b.lower() if rng.random() < 0.3 else b for b in other)
    folder.fasta("other.fa", {"chr1": other})
    replace, column = p.bool(), p.pick(["REF", "AA"])
    only = p.pick([None, 'TYPE="snp"'])
    clean = lambda text: "".join(b if b in "ACGTN" or not replace else "N" for b in text.upper())  # noqa: E731
    folder.write("aa.hdr", '##INFO=<ID=AA,Number=1,Type=String,Description="Ancestral allele">\n')
    folder.write("in.vcf", v.text())
    out = folder.run("+fill-from-fasta", "--no-version", "in.vcf", "--", "-c", column, "-f", "other.fa", "-h", "aa.hdr", *(["-N"] if replace else []), *(["-i", only] if only else []))
    want, got = [], [[r.pos, r.ref, r.info.get("AA")] for r in bg.read(out).records]
    for r in v.records:
        if only and not all(len(a) == len(r.ref) and sum(x != y for x, y in zip(a, r.ref)) == 1 for a in r.alts):
            if any(len(a) == len(r.ref) and sum(x != y for x, y in zip(a, r.ref)) == 1 for a in r.alts):
                return  # the expression holds for one of several alleles
            want.append([r.pos, r.ref, None])
            continue
        new = clean(other[r.pos - 1:r.end])
        want.append([r.pos, new if column == "REF" else r.ref, new if column == "AA" else None])
    folder.check(want == got, "bcftools +fill-from-fasta writes other bases than the sequence has", check=f"fill-from-fasta: {'REF' if column == 'REF' else 'INFO'}", expected=want, got=got, why=WHY, show="[[f[1], f[3], f[7]] for f in " + bg.ROWS + "]")


def dosage(p, rng, folder) -> None:
    seqs, v = drawn(p, rng, p.int(1, 4), ORDINARY, 3, missing=0.15, phased=0.5)
    tag = p.pick(["GT", "PL"])
    bg.add_format(rng, v, ["PL"], 0.15)
    folder.write("in.vcf", v.text())
    out = folder.run("+dosage", "in.vcf", *(["--", "-t", "GT"] if tag == "GT" else []))
    want = []
    for r in v.records:
        row = []
        for i, s in enumerate(r.samples):
            n = len(r.alts)
            if tag == "GT":
                row.append([-1.0] * n if None in gt(r, i) else [float(gt(r, i).count(a)) for a in range(1, n + 1)])
            elif s["PL"] == ".":
                row.append([-1.0] * n)
            else:
                chance = [10 ** (-int(x) / 10) for x in s["PL"].split(",")]
                row.append([sum(c * pair.count(a) for c, pair in zip(chance, bg.pairs(n + 1))) / sum(chance) for a in range(1, n + 1)])
        want.append([r.pos, row])
    if tag == "PL" and any(all(s["PL"] == "." for s in r.samples) for r in v.records):
        return  # a line without likelihoods falls back to the genotypes
    got = [[int(f[1]), [[float(x) for x in s.split(",")] for s in f[4:]]] for f in bg.rows(out)]
    folder.check(len(want) == len(got) and all(a[0] == b[0] and all(bg.close(x, y, 1e-3) for x, y in zip(a[1], b[1])) for a, b in zip(want, got)), f"bcftools +dosage gives a wrong number of ALT alleles from {tag}", check=f"dosage: {tag}", expected=want, got=got, why=WHY)


def compare(p, rng, folder) -> None:
    seqs, v = drawn(p, rng, p.int(2, 5), ORDINARY, 2, missing=0.15, phased=0)
    if p.bool():  # the same people in two files, in another order and with some other genotypes and lines
        order = rng.sample(range(len(v.samples)), len(v.samples))
        second = bg.Variants(v.contigs, [v.samples[i] for i in order], [], format=v.format)
        for r in v.records:
            if rng.random() < 0.8:
                new = bg.Record(r.chrom, r.pos, r.id, r.ref, r.alts, samples=[dict(s) for s in r.samples])
                for s in new.samples:
                    if rng.random() < 0.3:
                        s["GT"] = rng.choice(["0/0", "0/1", "1/1", "./."])
                new.samples = [new.samples[i] for i in order]
                second.records.append(new)
        if not second.records or folder.indexed("a.vcf.gz", v) is None or folder.indexed("b.vcf.gz", second) is None:
            return
        out = folder.run("+isecGT", "a.vcf.gz", "b.vcf.gz")
        there = {r.pos: {name: s["GT"] for name, s in zip(second.samples, r.samples)} for r in second.records}
        want = [[r.pos, r.ref, ",".join(r.alts), [s["GT"] if there.get(r.pos, {}).get(n, s["GT"]) == s["GT"] else "./." for n, s in zip(v.samples, r.samples)]] for r in v.records]
        got = [[r.pos, r.ref, ",".join(r.alts), [s["GT"] for s in r.samples]] for r in bg.read(out).records]
        folder.check(want == got, "bcftools +isecGT keeps or removes the wrong genotypes", check="isecGT: genotypes", expected=want, got=got, why=WHY, show=CALLS)
        return
    folder.write("in.vcf", v.text())
    out = folder.run("+GTisec", "in.vcf", "--", "-v", "-m")
    shared, gone = Counter(), Counter()
    for r in v.records:
        groups: dict = {}
        for i, name in enumerate(v.samples):
            calls = gt(r, i)
            if None in calls:
                gone[name] += 1
            else:
                groups.setdefault(tuple(sorted(calls)), []).append(name)
        for names in groups.values():
            shared[tuple(sorted(names))] += 1
    want = {",".join(c): shared[c] for n in range(1, len(v.samples) + 1) for c in combinations(sorted(v.samples), n)}
    got, lost = {}, {}
    for f in bg.rows(out):
        if not f[0].isdigit():
            continue
        names = ",".join(sorted(f[1].rstrip("-").split(","))) if len(f) > 1 else ""
        (lost if len(f) > 1 and f[1].endswith("-") else got)[names] = int(f[0])
    folder.check(want == got, "bcftools +GTisec counts the shared genotypes wrongly", check="GTisec: shared genotypes", expected=want, got=got, why=WHY)
    want = {n: gone[n] for n in v.samples}
    folder.check(want == lost, "bcftools +GTisec counts the missing genotypes wrongly", check="GTisec: missing genotypes", expected=want, got=lost, why=WHY)


def groups(p, rng, folder) -> None:
    """Cases and controls. The counts are those of a 2x2 table of alleles."""
    size = p.int(4, 12)
    rare = p.pick([None, 0.3, 0.2, 3])
    seqs, v = drawn(p, rng, size, ORDINARY, 1 if rare else 2, missing=0.1, phased=0.3)
    limit = rare * 2 * size if isinstance(rare, float) else rare
    for r in v.records if rare else []:  # variants that are clearly rarer or more common than the limit, and never the common allele
        n = rng.choice([x for x in range(1, size) if isinstance(rare, int) or abs(x - limit) >= 1])
        alleles = ["1"] * n + ["0"] * (2 * size - n)
        rng.shuffle(alleles)
        for i, s in enumerate(r.samples):
            s["GT"] = "/".join(alleles[2 * i:2 * i + 2])
    cut = rng.randint(2, size - 2)
    order = rng.sample(range(size), size)
    controls, cases = order[:cut], order[cut:]
    folder.write("in.vcf", v.text())
    command = ["+contrast", "-a", "PASSOC,FASSOC,NASSOC,NOVELAL", "-0", ",".join(v.samples[i] for i in controls), "-1", ",".join(v.samples[i] for i in cases)]
    out = folder.run(*command, *(["-f", rare] if rare else []), "in.vcf")
    total = [0] * 4
    for r, new in zip(v.records, bg.read(out).records):
        known = [a for i in controls for a in gt(r, i) if a is not None]
        seen = [a for i in cases for a in gt(r, i) if a is not None]
        if not known or not seen:
            continue
        n = [known.count(0), len(known) - known.count(0), seen.count(0), len(seen) - seen.count(0)]
        want = {"NASSOC": n, "FASSOC": [n[1] / (n[0] + n[1]), n[3] / (n[2] + n[3])], "PASSOC": [fisher(*n)],
                "NOVELAL": sorted(v.samples[i] for i in cases if any(a is not None and a not in known for a in gt(r, i)))}
        got = {k: bg.vector(new.info.get(k, ".")) for k in ("NASSOC", "FASSOC", "PASSOC")} | {"NOVELAL": sorted(filter(None, new.info.get("NOVELAL", "").split(",")))}
        folder.check(all(bg.close(want[k], got[k]) if k != "NOVELAL" else want[k] == got[k] for k in want), f"bcftools +contrast writes wrong numbers at {r.chrom}:{r.pos}", check="contrast: INFO tags", expected=want, got=got, why=WHY, show=bg.ROWS)
        if rare and n[1] + n[3] <= limit:
            total = [a + b for a, b in zip(total, n)]
    if rare:
        line = [x for x in folder.stderr.splitlines() if x.startswith("max_AC")]
        got = [int(x) for x in line[0].split("\t")[4].split(",")] if line else None
        folder.check(got == total, f"bcftools +contrast -f {rare} counts other rare alleles than asked for", check=f"contrast: -f as {'a frequency' if isinstance(rare, float) else 'a count'}", expected=total, got=got, why=WHY,
                     show="[int(x) for line in done.stderr.splitlines() if line.startswith('max_AC') for x in line.split('\\t')[4].split(',')]")


def fisher(a: int, b: int, c: int, d: int) -> float:
    """Fisher's exact test, two-sided."""
    row, column, n = a + b, a + c, a + b + c + d
    chance = [math.comb(column, k) * math.comb(n - column, row - k) for k in range(max(0, row + column - n), min(row, column) + 1)]
    here = math.comb(column, a) * math.comb(n - column, row - a)
    return sum(x for x in chance if x <= here * (1 + 1e-9)) / math.comb(n, row)


def phase(p, rng, folder) -> None:
    """The child's phase is right, or swapped from some line on. The parents show which of the two alleles came from the father."""
    seqs, v = drawn(p, rng, 3, ["snp"], 1)
    swapped, before = False, None
    tested = errors = switches = 0
    for r in v.records:
        child, father, mother = ([rng.randint(0, 1), rng.randint(0, 1)] for _ in range(3))
        if rng.random() < 0.9:
            child = [rng.choice(father), rng.choice(mother)]
        if rng.random() < 0.25:
            swapped = not swapped
        shown = child[::-1] if swapped else child
        mark = "/" if rng.random() < 0.1 else "|"
        for s, calls, m in zip(r.samples, (shown, father, mother), (mark, "/", "|")):
            s["GT"] = m.join(map(str, calls))
        if mark == "/" or sum(child) != 1 or sum(father) == sum(mother) == 1:
            continue
        if sum(father) == sum(mother):
            errors += 1
            continue
        if sum(father) != 1:
            side = shown.index(father[0])  # where the father's allele stands
        else:
            side = 1 - shown.index(mother[0])
        tested += 1
        switches += before is not None and side != before
        before = side
    folder.write("in.vcf", v.text())
    folder.write("family.ped", "F1 S1 S2 S3 1 0 POP\n")
    out = folder.run("+trio-switch-rate", "in.vcf", "--", "-p", "family.ped")
    got = [list(map(int, f[4:7])) + [float(f[7])] for f in bg.rows(out) if f[0] == "TRIO"]
    want = [[tested, errors, switches, round(100 * switches / tested, 2) if tested else 0.0]]
    folder.check(bg.close(want, got, 1e-2), "bcftools +trio-switch-rate counts the phase switches of a child wrongly", check="trio-switch-rate: counts", expected=want, got=got, why=WHY)


def imputed(p, rng, folder) -> None:
    """IMPUTE2's info score: 1 - mean(f - e^2) / (2 theta (1 - theta)), with e and f the expected number of ALT alleles and of its square."""
    seqs, v = drawn(p, rng, p.int(3, 8), ["snp"], 1)
    v.format["GP"] = ("G", "Float")
    want = []
    for r in v.records:
        terms = []
        for s in r.samples:
            a, b = sorted((rng.randint(0, 1000), rng.randint(0, 1000)))
            part = [a / 1000, (b - a) / 1000, (1000 - b) / 1000] if rng.random() < 0.5 else rng.choice([[0.98, 0.02, 0], [0.01, 0.97, 0.02], [0, 0.05, 0.95]])
            if rng.random() < 0.1:
                s["GP"] = "."
                continue
            s["GP"] = ",".join(f"{x:g}" for x in part)
            terms.append((part[1] + 2 * part[2], part[1] + 4 * part[2]))
        if not terms:
            return
        theta = sum(e for e, _ in terms) / (2 * len(terms))
        want.append([r.pos, 1 - sum(f - e * e for e, f in terms) / (2 * len(terms) * theta * (1 - theta)) if 0 < theta < 1 else 1.0])
    folder.write("in.vcf", v.text())
    out = folder.run("+impute-info", "--no-version", "in.vcf")
    got = [[r.pos, bg.number(r.info.get("INFO", "."))] for r in bg.read(out).records]
    folder.check(bg.close(want, got, 1e-3), "bcftools +impute-info writes a wrong info score", check="impute-info: INFO", expected=want, got=got, why=WHY, show="[[f[1], f[7]] for f in " + bg.ROWS + "]")


def census(p, rng, folder) -> None:
    seqs, v = drawn(p, rng, p.int(1, 4), ORDINARY, 1, missing=0.15, haploid=p.pick([0.1, 0.4]))
    v.contigs["chr2"] = 250
    for r in v.records[len(v.records) * 2 // 3:]:
        r.chrom = "chr2"
    folder.write("in.vcf", v.text())
    which = p.pick(["counts", "allele-length", "check-ploidy"])
    harness.feature("census", which)
    if which == "counts":
        out = folder.run("+counts", "in.vcf")
        got = {k.strip(): int(x) for k, x in (line.split(":") for line in out.splitlines())}
        kinds = Counter("indel" if len(r.ref) != len(r.alts[0]) else "SNP" if sum(a != b for a, b in zip(r.ref, r.alts[0])) == 1 else "MNP" for r in v.records)
        want = {"Number of samples": len(v.samples), "Number of SNPs": kinds["SNP"], "Number of INDELs": kinds["indel"], "Number of MNPs": kinds["MNP"], "Number of others": 0, "Number of sites": len(v.records)}
    elif which == "allele-length":
        out = folder.run("+allele-length", "in.vcf")
        got = {int(f[0]): [int(x) for x in f[1:4]] for f in bg.rows(out)[1:] if f[0] and f[1:4] != ["0"] * 3}
        want = {}
        for r in v.records:
            for column, n in enumerate((len(r.ref), len(r.alts[0]), len(r.ref) + len(r.alts[0]))):
                want.setdefault(n, [0] * 3)[column] += 1
    else:
        out = folder.run("+check-ploidy", "in.vcf")
        got, want = sorted([f[0], f[1], *map(int, f[2:])] for f in bg.rows(out)), []
        for i, name in enumerate(v.samples):
            for chrom in ("chr1", "chr2"):
                runs: list = []
                for r in v.records:
                    if r.chrom == chrom and None not in gt(r, i):
                        if runs and runs[-1][4] == len(gt(r, i)):
                            runs[-1][3] = r.pos
                        else:
                            runs.append([name, chrom, r.pos, r.pos, len(gt(r, i))])
                want += runs
        want.sort()
    folder.check(want == got, f"bcftools +{which} gives other numbers than the file has", check=f"{which}: numbers", expected=want, got=got, why=WHY)


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return
    p, rng = bg.start(data[:-1])
    mode = MODES[data[-1] % len(MODES)] if data else MODES[0]
    harness.note("mode", mode)
    with bg.Folder() as folder:
        globals()[mode](p, rng, folder)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: [x + bytes([m]) for m in range(len(MODES)) for x in harness.mode_seeds(1, per=4)])
