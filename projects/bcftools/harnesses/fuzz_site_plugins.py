#!/usr/bin/env python3
"""Fuzz the tools that split, join, rename, thin out and annotate whole files: ``+split``, ``+scatter``, ``+split-vep``, ``reheader``,
``head``, ``index``, ``concat`` with ``--ligate``, ``--naive`` and ``-d``, ``+prune``, ``+remove-overlaps``, ``+variant-distance`` and ``roh``.

No line, sample or value may get lost or move. The selections are compared with the same rules in Python.
"""

import math

import bcfgen as bg

from biofuzz import harness

MODES = ["split", "scatter", "vep", "names", "index", "ligate", "join", "linked", "crowded", "overlaps", "homozygous"]
WHY = "Pipelines cut, join and thin out files with these tools. A lost line or a value at the wrong place is not visible in the result."
SITES = "[f[:5] for f in " + bg.ROWS + "]"


def drawn(p, rng, samples: int, count: tuple[int, int], gap=(1, 12), kinds=("snp", "snp", "mnp", "del", "ins"), size: int = 300, alts: int = 2, contigs: int = 1, **genotypes) -> bg.Variants:
    seqs = bg.genome(rng, size, tuple(f"chr{i + 1}" for i in range(contigs)))
    records = []
    for name, seq in seqs.items():
        records += bg.draw_sites(p, rng, {name: seq}, list(kinds), p.int(*count), alts, gap)
    v = bg.Variants({n: size for n in seqs}, [f"S{i + 1}" for i in range(samples)], records)
    for i, r in enumerate(records):
        r.id, r.qual = f"v{i + 1}", str(rng.randint(1, 999))
    if samples:
        v.format["GT"] = bg.FORMAT["GT"]
        bg.add_genotypes(rng, records, samples, **genotypes)
    return v


def line(r: bg.Record, samples=None) -> list:
    """Everything that a record says."""
    return [r.chrom, r.pos, r.id, r.ref, r.alts, r.qual, r.filter, dict(r.info), [dict(s) for s in (r.samples if samples is None else [r.samples[i] for i in samples])]]


def lines(v: bg.Variants) -> list:
    return [line(r) for r in v.records]


def outputs(folder, name: str) -> dict[str, bg.Variants]:
    """The files that a command wrote into a folder."""
    return {x.name: bg.read(x.read_text()) for x in sorted((folder.path / name).glob("*.vcf"))}


def split(p, rng, folder) -> None:
    v = drawn(p, rng, p.int(1, 5), (2, 10), missing=0.1, phased=0.3)
    bg.add_format(rng, v, ["DP", "AD"], 0.1)
    bg.add_info(rng, v, ["DP", "MQ"])
    folder.write("in.vcf", v.text())
    how = p.pick(["plain", "alt", "samples", "groups", "tags"])
    harness.feature("split", how)
    command, sets = ["+split", "in.vcf", "-Ov", "-o", "out"], {n: ([i], [n]) for i, n in enumerate(v.samples)}
    keep = lambda r, chosen: True  # noqa: E731
    clean = lambda r: r  # noqa: E731
    if how == "alt":
        command += ["-i", 'GT="alt"']
        keep = lambda r, chosen: any(a for i in chosen for a in bg.genotype(r.samples[i]["GT"]) if a)  # noqa: E731
    elif how == "tags":
        command += ["-k", "INFO/MQ,FMT/GT"]
        clean = lambda r: bg.Record(r.chrom, r.pos, r.id, r.ref, r.alts, r.qual, r.filter, {k: x for k, x in r.info.items() if k == "MQ"}, [{"GT": s["GT"]} for s in r.samples])  # noqa: E731
    elif how == "samples":
        sets, text, rest = {}, "", list(range(len(v.samples)))
        rng.shuffle(rest)
        while rest:
            part = [rest.pop() for _ in range(min(len(rest), rng.randint(1, 2)))]
            new = [f"new{i}" for i in part]
            sets[f"file{len(sets)}"] = (part, new)
            text += f"{','.join(v.samples[i] for i in part)}\t{','.join(new)}\tfile{len(sets) - 1}\n"
        command += ["-S", folder.write("samples.txt", text)]
    elif how == "groups":
        sets, text = {}, ""
        for i, n in enumerate(v.samples):
            files = sorted(rng.sample(["a", "b", "c"], rng.randint(1, 2)))
            rename = rng.random() < 0.5
            text += f"{n}\t{'new' + n if rename else '-'}\t{','.join(files)}\n"
            for x in files:
                sets.setdefault(x, ([], []))
                sets[x][0].append(i)
                sets[x][1].append("new" + n if rename else n)
        command += ["-G", folder.write("groups.txt", text)]
    folder.run(*command)
    want = {f"{name}.vcf": [names, [line(clean(r), chosen) for r in v.records if keep(r, chosen)]] for name, (chosen, names) in sets.items()}
    got = {name: [x.samples, lines(x)] for name, x in outputs(folder, "out").items()}
    if how in ("samples", "groups"):  # the order of the samples in a file is not documented
        tidy = lambda t: {k: [sorted(n), [[*r[:8], [s for _, s in sorted(zip(n, r[8]), key=lambda x: x[0])]] for r in x]] for k, (n, x) in t.items()}  # noqa: E731
        want, got = tidy(want), tidy(got)
    folder.check(want == got, "bcftools +split writes files with other lines, names or values", check=f"split: {how}", expected=want, got=got, why=WHY, show="{x: open('out/' + x).read() for x in __import__('os').listdir('out')}")


def scatter(p, rng, folder) -> None:
    v = drawn(p, rng, 1, (2, 14), contigs=2)
    if folder.indexed("in.vcf.gz", v) is None or not v.records:
        return
    if p.bool():
        n = p.int(1, 6)
        folder.run("+scatter", "in.vcf.gz", "-Ov", "-o", "out", "-n", n, "-p", "part-")
        files = outputs(folder, "out")
        parts = [files[k] for k in sorted(files, key=lambda x: int("".join(c for c in x if c.isdigit())))]
        want = [lines(v)[i:i + n] for i in range(0, len(v.records), n)]
        got = [lines(x) for x in parts]
        # a chunk also ends with its chromosome, as the manual does not say
        folder.check(sum(got, []) == sum(want, []) and all(1 <= len(x) <= n for x in got), "bcftools +scatter loses or repeats lines", check="scatter: -n", expected=want, got=got, why=WHY, show="{x: open('out/' + x).read() for x in __import__('os').listdir('out')}")
        return
    cuts = sorted(rng.sample(range(2, 299), 2))
    regions = {"a": ("chr1", 1, cuts[0]), "b": ("chr1", cuts[0] + 1, cuts[1]), "c": ("chr2", 1, 300)}
    folder.write("parts.txt", "".join(f"{c}:{a}-{b}\t{name}\n" for name, (c, a, b) in regions.items()))
    folder.run("+scatter", "in.vcf.gz", "-Ov", "-o", "out", "-S", "parts.txt", "--no-version")
    got = {k.removesuffix(".vcf"): [r.id for r in x.records] for k, x in outputs(folder, "out").items()}
    places = lambda r, c, a, b: r.chrom == c and a <= r.pos <= b  # noqa: E731
    if any(r.chrom == c and r.pos < a <= r.end for r in v.records for c, a, b in regions.values()):
        return  # a deletion that reaches into a region
    want = {k: [r.id for r in v.records if places(r, *x)] for k, x in regions.items()}
    folder.check(want == {k: got.get(k, []) for k in want}, "bcftools +scatter puts lines into the wrong region", check="scatter: -S", expected=want, got=got, why=WHY, show="{x: open('out/' + x).read() for x in __import__('os').listdir('out')}")


SEVERITY = {"intergenic_variant": 0, "upstream_gene_variant": 1, "intron_variant": 2, "synonymous_variant": 3, "missense_variant": 4, "stop_gained": 5, "frameshift_variant": 5, "splice_donor_variant": 6}
FIELDS = ["Allele", "Consequence", "IMPACT", "SYMBOL", "Gene", "Feature", "CANONICAL", "gnomAD_AF", "DISTANCE"]


def vep(p, rng, folder) -> None:
    """Annotations as Ensembl's VEP writes them: one text with | for each transcript."""
    v = drawn(p, rng, 0, (2, 8), alts=1)
    v.info["CSQ"] = (".", "String")
    truth = []
    for r in v.records:
        rows = []
        for k in range(rng.randint(1, 4)):
            parts = rng.sample(sorted(SEVERITY), rng.choice([1, 1, 2]))
            far = str(rng.randint(1, 4999)) if "upstream_gene_variant" in parts else ""
            rows.append(dict(zip(FIELDS, [r.alts[0], "&".join(parts), rng.choice(["HIGH", "LOW"]), rng.choice(["BRCA1", "TP53", ""]), f"ENSG{rng.randint(1, 9)}", f"ENST{k + 1}", rng.choice(["YES", ""]), rng.choice(["", f"{rng.randint(1, 999) / 1000:g}"]), far])))
        r.info = {} if rng.random() < 0.15 else {"CSQ": ",".join("|".join(t.values()) for t in rows)}
        truth.append(rows if r.info else [])
    text = v.text().replace('Description="CSQ"', f'Description="Consequence annotations from Ensembl VEP. Format: {"|".join(FIELDS)}"')
    folder.write("in.vcf", text)
    who = p.pick(["all", "worst", "primary", "CANONICAL=YES"])
    what = p.pick(["any", "missense", "missense+", "intron+", "synonymous"])
    harness.feature("vep", who, what)
    score = lambda t: max(SEVERITY[c] for c in t["Consequence"].split("&"))  # noqa: E731
    low = {"any": 0, "missense": 4, "missense+": 4, "intron+": 2, "synonymous": 3}[what]
    high = low if what in ("missense", "synonymous") else 9
    chosen = []
    for rows in truth:
        if who == "worst" and rows:
            top = [t for t in rows if score(t) == max(map(score, rows))]
            if len(top) > 1:
                return  # several transcripts have the worst effect
            rows = top
        elif who in ("primary", "CANONICAL=YES"):
            rows = [t for t in rows if t["CANONICAL"] == "YES"]
        rows = [t for t in rows if (low == 0 or any(low <= SEVERITY[c] <= high for c in t["Consequence"].split("&")))]
        chosen.append(rows)
    shown = [x for x in FIELDS if x == "Consequence" or rng.random() < 0.5]  # a line without any value is left out
    select = ["-s", f"{who}:{what}"]
    show = lambda t, k: t[k] or "."  # noqa: E731
    way = p.pick(["lines", "one line", "all fields", "columns"])
    if way == "columns":
        out = folder.run("+split-vep", "--no-version", "in.vcf", *select, "-c", ",".join(shown), *(["-x"] if (drop := p.bool()) else []))
        want = [[r.id, {k: [show(t, k) for t in rows] for k in shown} if rows else {}] for r, rows in zip(v.records, chosen) if rows or not drop]
        got = [[r.id, {k: r.info[k].split(",") for k in shown if k in r.info}] for r in bg.read(out).records]
        number = lambda x: float(x) if x.replace(".", "", 1).isdigit() else x  # noqa: E731
        # a tag without any value can be absent
        want, got = ([[a, {k: [number(y) for y in x] for k, x in b.items() if any(y != "." for y in x)}] for a, b in t] for t in (want, got))
        folder.check(bg.close([x for a in want for x in [a[0], *sum(a[1].values(), [])]], [x for a in got for x in [a[0], *sum(a[1].values(), [])]]) and [sorted(a[1]) for a in want] == [sorted(a[1]) for a in got], "bcftools +split-vep -c writes other values than the annotation has", check="split-vep: -c", expected=want, got=got, why=WHY, show="[[f[2], f[7]] for f in " + bg.ROWS + "]")
        return
    if way == "all fields":
        out = folder.run("+split-vep", "in.vcf", *select, "-f", "%ID\\t%CSQ\\n", "-A", "tab", "-d")
        want = [[r.id, *(show(t, k) for k in FIELDS)] for r, rows in zip(v.records, chosen) for t in rows]
    else:
        out = folder.run("+split-vep", "in.vcf", *select, "-f", "%ID\\t" + "\\t".join("%" + k for k in shown) + "\\n", *(["-d"] if way == "lines" else []))
        if way == "lines":
            want = [[r.id, *(show(t, k) for k in shown)] for r, rows in zip(v.records, chosen) for t in rows]
        else:
            want = [[r.id, *(",".join(show(t, k) for t in rows) for k in shown)] for r, rows in zip(v.records, chosen) if rows]
    got = bg.rows(out)
    if way == "one line":  # several missing values can be one point
        want, got = ([[x if x.strip(".,") else "." for x in row] for row in t] for t in (want, got))
    folder.check(want == got, "bcftools +split-vep gives other annotations than the file has", check=f"split-vep: {way}", expected=want, got=got, why=WHY)


def names(p, rng, folder) -> None:
    v = drawn(p, rng, p.int(1, 5), (1, 8), missing=0.1, contigs=2)
    kind = p.pick("zbv")
    file = "in.vcf" if kind == "v" else "in.gz"
    if kind == "v":
        folder.write(file, v.text())
    elif folder.indexed(file, v, kind) is None:
        return
    how = p.pick(["list", "file", "pairs", "header", "fai", "head"])
    harness.feature("names", how, kind)
    samples, contigs, n = list(v.samples), dict(v.contigs), len(v.records)
    if how == "head":
        n = p.int(1, 9)
        out = folder.run("head", "-n", n, file)
        n = min(n, len(v.records))
    else:
        new = [f"Person_{i}{'x' * rng.choice([0, 0, 40])}" for i in range(len(samples))]
        if how == "list":
            command, samples = ["-n", ",".join(new)], new
        elif how == "file":
            command, samples = ["-N", folder.write("new.txt", "".join(x + "\n" for x in new))], new
        elif how == "pairs":  # only some samples get a new name, in any order
            some = rng.sample(range(len(new)), rng.randint(1, len(new)))
            command = ["-N", folder.write("new.txt", "".join(f"{samples[i]} {new[i]}\n" for i in some))]
            samples = [new[i] if i in some else s for i, s in enumerate(samples)]
        elif how == "header":
            head = "".join(x + "\n" for x in v.text().splitlines() if x.startswith("#")).replace("##contig=<ID=chr1", "##comment=added\n##contig=<ID=chr1")
            command = ["-h", folder.write("head.txt", head.replace("\t".join(samples), "\t".join(new)))]
            samples = new
        else:
            contigs = {"chr1": rng.randint(300, 10**8), "chr2": rng.randint(300, 10**8)}
            command = ["-f", folder.write("new.fai", "".join(f"{k}\t{x}\t6\t60\t61\n" for k, x in contigs.items()))]
        folder.run("reheader", *command, "-o", "out", file)
        out = folder.run("view", "--no-version", "out")
    got, want = bg.read(out), v
    folder.check([samples, contigs, lines(want)[:n]] == [got.samples, got.contigs, lines(got)], f"bcftools {'head' if how == 'head' else 'reheader'} changes other parts of the file", check=f"reheader: {how}", expected=[samples, contigs, lines(want)[:n]], got=[got.samples, got.contigs, lines(got)], why=WHY)


def index(p, rng, folder) -> None:
    size = p.pick([300, 300, 70000])
    v = drawn(p, rng, 1, (1, 14), contigs=3, size=300)
    if size > 300:  # far apart, so that the index has several bins
        v.contigs = {k: 600_000_000 if k == "chr1" else 2_000_000 for k in v.contigs}
        for i, r in enumerate(v.records):
            r.pos = r.pos * (1_900_000 if r.chrom == "chr1" else 6000)
    v.records = [r for r in v.records if r.chrom != "chr2" or rng.random() < 0.3]
    kind, far = p.pick("zb"), size > 300
    folder.write("plain.vcf", v.text())
    folder.run("view", "--no-version", "-O", kind, "-o", "in.gz", "plain.vcf")
    tbi = kind == "z" and not far and p.bool()
    shift = p.pick([14, 14, 9, 12, 17])
    folder.run("index", "in.gz", *(["-t"] if tbi else ["-c", "-m", shift]))
    harness.feature("index", kind, tbi, shift, far)
    count = {k: sum(r.chrom == k for r in v.records) for k in v.contigs}
    out = folder.run("index", "-n", "in.gz")
    folder.check(out.strip() == str(len(v.records)), "bcftools index -n counts the lines wrongly", check="index: -n", expected=len(v.records), got=out.strip(), why=WHY)
    out = folder.run("index", "-s", "-a", "in.gz")
    got = {f[0]: int(f[2].replace(".", "0")) for f in bg.rows(out)}
    want = {k: x for k, x in count.items() if x or k in got}
    folder.check(want == got, "bcftools index -s counts the lines of a chromosome wrongly", check="index: -s", expected=want, got=got, why=WHY)
    for _ in range(3):
        name = rng.choice(list(v.contigs))
        here = [r for r in v.records if r.chrom == name]
        a = max(1, rng.choice(here).pos + rng.randint(-5, 5)) if here and rng.random() < 0.7 else rng.randint(1, v.contigs[name])
        b = min(v.contigs[name], a + rng.choice([0, 20, 100, 10**6, 10**8]))
        out = folder.run("view", "-H", "--regions-overlap", 0, "-r", f"{name}:{a}-{b}", "in.gz")
        want, got = [r.id for r in here if a <= r.pos <= b], [f[2] for f in bg.rows(out)]
        folder.check(want == got, "A region of an indexed file has other lines than the file", check="index: region", expected=want, got=got, why=WHY, show="[f[2] for f in " + bg.ROWS + "]")


def ligate(p, rng, folder) -> None:
    """A phased chromosome is phased again in pieces that overlap. In each piece, the two copies of a person can have changed places."""
    v = drawn(p, rng, p.int(1, 3), (8, 24), gap=(1, 8), alts=1, phased=1.0)
    for r in v.records:
        for s in r.samples:
            if rng.random() < 0.6:
                s["GT"] = rng.choice(["0|1", "1|0"])
    n = len(v.records)
    if n < 8:
        return
    pieces, at = [], 0
    while at < n:
        end = min(n, at + rng.randint(4, 8))
        if n - end < 2:
            end = n
        pieces.append((at, end))
        if end == n:
            break
        at = max(end - rng.randint(1, 3), pieces[-2][1] if len(pieces) > 1 else 0)  # at most two files share a line
    if len(pieces) < 2:
        return
    files = []
    for k, (a, b) in enumerate(pieces):
        turn = [rng.random() < 0.5 for _ in v.samples]
        part = bg.Variants(v.contigs, v.samples, [bg.Record(r.chrom, r.pos, r.id, r.ref, r.alts, samples=[{"GT": s["GT"][::-1] if t else s["GT"]} for s, t in zip(r.samples, turn)]) for r in v.records[a:b]], format=v.format)
        files.append(f"p{k}.vcf.gz")
        if folder.indexed(files[-1], part) is None:
            return
    way = p.pick(["-l", "-l --ligate-force", "-l --ligate-warn"])
    out = folder.run("concat", "--no-version", *way.split(), *files)
    got = bg.read(out).records
    folder.check([r.id for r in got] == [r.id for r in v.records], f"bcftools concat {way} loses or repeats lines", check="ligate: lines", expected=[r.id for r in v.records], got=[r.id for r in got], why=WHY, show=SITES)
    joints = [(b[0], a[1]) for a, b in zip(pieces, pieces[1:])]
    for i, name in enumerate(v.samples):
        # from one joint to the next, the phase is known if a heterozygous line lies in the overlap
        runs, current, start = [], [], 0
        known = [any(r.samples[i]["GT"] in ("0|1", "1|0") for r in v.records[a:b]) for a, b in joints]
        edges = [(a + b) // 2 for (a, b), ok in zip(joints, known) if not ok]
        for k, r in enumerate(v.records):
            if k in edges or any(a <= k < b and not ok for (a, b), ok in zip(joints, known)):
                runs, current = [*runs, current], []
            current.append(k)
        for run in [*runs, current]:
            pairs = [(v.records[k].samples[i]["GT"], got[k].samples[i]["GT"]) for k in run]
            same = {(a == b) for a, b in pairs if a in ("0|1", "1|0")}
            right = all(sorted(a.split("|")) == sorted(b.replace("/", "|").split("|")) for a, b in pairs)
            folder.check(right and len(same) <= 1 and all("|" in b for a, b in pairs if a in ("0|1", "1|0")), f"bcftools concat {way} switches the two chromosome copies of {name} between the files", check="ligate: phase",
                         expected=[a for a, _ in pairs], got=[b for _, b in pairs], why="The two copies of a chromosome get mixed, so variants of one copy look as if they were on both.", show=bg.GENOTYPES)


def join(p, rng, folder) -> None:
    v = drawn(p, rng, p.int(1, 3), (3, 14), contigs=2, missing=0.1)
    if len(v.records) < 2:
        return
    how = p.pick(["naive", "no genotypes", "duplicates"])
    kind = p.pick("zb")
    harness.feature("join", how, kind)
    if how == "duplicates":
        parts = [[r for r in v.records if rng.random() < 0.7] for _ in range(p.int(2, 3))]
    else:
        cuts = sorted(rng.sample(range(1, len(v.records)), min(2, len(v.records) - 1)))
        parts = [v.records[a:b] for a, b in zip([0, *cuts], [*cuts, len(v.records)])]
    files = []
    for k, part in enumerate(parts):
        files.append(f"p{k}.gz")
        if folder.indexed(files[-1], bg.Variants(v.contigs, v.samples, part, format=v.format), kind) is None:
            return
    if how == "naive":
        folder.run("concat", "-n", "-o", "out", "-O", kind, *files)
        out = folder.run("view", "--no-version", "out")
        want = lines(v)
    elif how == "no genotypes":
        out = folder.run("concat", "--no-version", "-G", *files, refusal=("Failed to read",))
        folder.check(out is not None, "bcftools concat -G cannot read BCF files", check="concat: -G with BCF", expected=0, got=folder.returncode, why="The option is documented for VCF and BCF, but it stops at the first line.", show="done.returncode")
        want = [line(r, []) for r in v.records]
    else:
        out = folder.run("concat", "--no-version", "-a", *p.pick([["-D"], ["-d", "exact"]]), *files)
        want = [line(r) for r in v.records if any(r in part for part in parts)]
    got = lines(bg.read(out))
    if how == "duplicates":  # a chromosome that the first file does not have comes after the others, which the format allows
        got.sort(key=lambda x: x[0])
    folder.check(want == got, f"bcftools concat loses or changes lines ({how})", check=f"concat: {how}", expected=want, got=got, why=WHY, show=SITES)


def correlation(a: list[int], b: list[int]) -> float:
    n, ma, mb = len(a), sum(a) / len(a), sum(b) / len(b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / n / math.sqrt(sum((x - ma) ** 2 for x in a) / n * sum((y - mb) ** 2 for y in b) / n)


def linked(p, rng, folder) -> None:
    """How strongly the genotypes of two sites go together: r2, Lewontin's D' and the estimate of Ragsdale and Gravel (2019).

    D' is D divided by the largest value of the same sign that the allele frequencies allow, so it is never negative.
    """
    size = p.int(6, 20)
    v = drawn(p, rng, size, (3, 9), alts=1, kinds=("snp",))
    base = [[rng.random() < 0.5, rng.random() < 0.5] for _ in range(size)]
    for r in v.records:  # most genotypes follow the same two chromosome copies
        noise, rare, turn = rng.choice([0.05, 0.2, 0.5]), rng.random(), rng.random() < 0.4
        for s, copies in zip(r.samples, base):
            s["GT"] = "/".join(str(int((rng.random() < rare if rng.random() < noise else c and rng.random() < 0.3 + 0.7 * rare) != turn)) for c in copies)
    doses = [[sum(bg.genotype(s["GT"])) for s in r.samples] for r in v.records]
    if len(doses) < 2 or any(len({*d}) < 2 for d in doses):
        return
    folder.write("in.vcf", v.text())
    near = p.int(1, 4)
    out = folder.run("+prune", "--no-version", "-w", near, "-a", "r2,LD,RD", "-f", ".", "in.vcf")
    got = bg.read(out).records
    for k in range(1, len(doses)):
        best: dict = {"R2": None, "LD": None, "RD": None}
        for j in range(max(0, k - near), k):
            a, b = doses[j], doses[k]
            cor, pa, pb = correlation(a, b), sum(a) / (2 * size), sum(b) / (2 * size)
            d = cor * math.sqrt(pa * (1 - pa) * pb * (1 - pb))
            most = min(pa * (1 - pb), (1 - pa) * pb) if d > 0 else min(pa * pb, (1 - pa) * (1 - pb))
            n = [[sum(x == i and y == m for x, y in zip(a, b)) for m in range(3)] for i in range(3)]
            rd = ((n[0][0] + n[0][1] / 2 + n[1][0] / 2 + n[1][1] / 4) * (n[1][1] / 4 + n[1][2] / 2 + n[2][1] / 2 + n[2][2])
                  - (n[0][1] / 2 + n[0][2] + n[1][1] / 4 + n[1][2] / 2) * (n[1][0] / 2 + n[1][1] / 4 + n[2][0] + n[2][1] / 2)) / (size * (size + 1))
            for name, x in zip(best, (cor * cor, min(1.0, abs(d) / most), rd)):
                best[name] = x if best[name] is None else max(best[name], x)
        for name in best:
            value = bg.number(got[k].info.get(name, "."))
            folder.check(value is not None and abs(value - best[name]) < 2e-3, f"bcftools +prune -a {name} writes a wrong value at {got[k].chrom}:{got[k].pos}", check=f"prune: {name}", expected=float(f"{best[name]:.6g}"), got=value, why="Studies use these values to keep variants that are independent of each other.", show=f"float(dict(x.split('=') for x in {bg.ROWS}[{k}][7].split(';'))[{name!r}])")
    limit = p.pick([0.2, 0.5, 0.8])
    out = folder.run("+prune", "--no-version", "-w", near, "-m", f"r2={limit}", "in.vcf")
    kept: list[int] = []
    for k in range(len(doses)):
        values = [correlation(doses[j], doses[k]) ** 2 for j in kept[-near:]]
        if any(abs(x - limit) < 1e-4 for x in values):
            return
        if all(x <= limit for x in values):
            kept.append(k)
    want, got = [v.records[k].id for k in kept], [r.id for r in bg.read(out).records]
    folder.check(want == got, "bcftools +prune keeps or removes the wrong linked sites", check="prune: -m r2", expected=want, got=got, why=WHY, show=SITES)


def crowded(p, rng, folder) -> None:
    """Sites that stand close together."""
    people = p.pick([0, 1, 1, 1])
    v = drawn(p, rng, people, (3, 20), contigs=2, gap=p.pick([(1, 12), (1, 40)]))
    window = p.pick([5, 15, 40])
    bp = f"{window}bp"
    where = [[r for r in v.records if r.chrom == c] for c in v.contigs]
    way = p.pick(["distance", "count", "first", "most frequent"])
    harness.feature("crowded", way, window)
    if way in ("first", "most frequent"):
        v.info["AF"] = ("A", "Float")
        shares = rng.sample(range(1, 1000), len(v.records))
        for r, x in zip(v.records, shares):
            r.alts, r.info = r.alts[:1], {"AF": f"{x / 1000:g}"}
    folder.write("in.vcf", v.text())
    if way == "distance":
        side = p.pick(["nearest", "fwd", "rev", "both"])
        out = folder.run("+variant-distance", "in.vcf", "-d", side)
        want = []
        for rows in where:
            for i, r in enumerate(rows):
                back, ahead = r.pos - rows[i - 1].pos if i else 0, rows[i + 1].pos - r.pos if i + 1 < len(rows) else 0
                near = [x for x in (back, ahead) if x]
                want.append([r.id, {"nearest": [min(near)] if near else None, "fwd": [ahead] if ahead else None, "rev": [back] if back else None, "both": [back, ahead] if near else None}[side]])
        got = [[r.id, [int(x) for x in r.info["DIST"].split(",")] if "DIST" in r.info else None] for r in bg.read(out).records]
        folder.check(want == got, f"bcftools +variant-distance -d {side} writes a wrong distance", check="variant-distance: DIST", expected=want, got=got, why=WHY, show="[[f[2], f[7]] for f in " + bg.ROWS + "]")
    elif way == "count":
        most = p.int(1, 3)
        cut = p.bool()
        out = folder.run("+prune", "--no-version", "-w", bp, *(["-m", f"count={most}"] if cut else ["-a", "count"]), "in.vcf", refusal=("n_sample",), dies=True)
        folder.check(out is not None, "bcftools +prune cannot count the sites of a file without samples", check="prune: count without samples", expected=0, got=folder.returncode, why="The number of sites in a window does not need genotypes, but bcftools aborts.", show="done.returncode")
        sizes = {r.id: max(sum(a.pos <= x.pos < a.pos + window for x in rows) for a in rows if a.pos <= r.pos < a.pos + window) for rows in where for r in rows}
        if cut:
            want, got = [r.id for r in v.records if sizes[r.id] <= most], [r.id for r in bg.read(out).records]
        else:
            want, got = [[r.id, sizes[r.id]] for r in v.records], [[r.id, int(r.info.get("CLUSTER_SIZE", 0))] for r in bg.read(out).records]
        folder.check(want == got, "bcftools +prune finds other clusters of sites than the file has", check=f"prune: {'-m' if cut else '-a'} count", expected=want, got=got, why=WHY, show="[[f[2], f[7]] for f in " + bg.ROWS + "]")
    else:
        most = p.int(1, 3)
        out = folder.run("+prune", "--no-version", "-w", bp, "-n", most, "-N", "1st" if way == "first" else "maxAF", "--AF-tag", "AF", "in.vcf")
        got = [r.id for r in bg.read(out).records]
        kept = [[r for r in rows if r.id in got] for rows in where]
        # the manual promises at most N sites in every window; which windows are looked at is not described
        crowd = max((sum(a.pos <= x.pos < a.pos + window for x in rows) for rows in kept for a in rows), default=0)
        folder.check(crowd <= most, "bcftools +prune -n leaves more sites in a window than asked for", check=f"prune: -n with -N {'1st' if way == 'first' else 'maxAF'}", expected=f"at most {most}", got=crowd, why=WHY,
                     show=f"max(sum(a[0] == x[0] and 0 <= int(x[1]) - int(a[1]) < {window} for x in sites) for sites in [{bg.ROWS}] for a in sites)")


def reach(r: bg.Record) -> tuple[int, int]:
    """The bases that a site changes. An insertion changes none, so it stands between two bases."""
    same = min(len(bg.os.path.commonprefix([r.ref, a])) for a in r.alts)
    return r.pos + same, r.end


def overlaps(p, rng, folder) -> None:
    v = drawn(p, rng, 0, (3, 16), contigs=2, kinds=("snp", "mnp", "del"), gap=(-3, 9), alts=1)
    v.records = sorted((r for r in v.records if r.ref and r.pos > 1), key=lambda r: (r.chrom, r.pos))
    for r in list(v.records):
        if rng.random() < 0.15:  # the same place once more
            other = bg.Record(r.chrom, r.pos, r.id + "b", r.ref, [bg.other_base(rng, r.ref[0]) + r.ref[1:]], r.qual)
            v.records.insert(v.records.index(r) + 1, other)
    for r, q in zip(v.records, rng.sample(range(1, 999), len(v.records))):
        r.qual = str(q)
    way = p.pick(["dup", "overlap", "min(QUAL)"])
    mark, reverse = p.bool(), way != "min(QUAL)" and p.bool()
    if way == "min(QUAL)" and p.bool():
        v.records = [r for r in v.records if r.chrom == v.records[0].chrom]
    folder.write("in.vcf", v.text())
    harness.feature("overlaps", way, mark, reverse)
    out = folder.run("+remove-overlaps", "--no-version", "-m", way, *(["-M", "HIT"] if mark else []), *(["--reverse"] if reverse else []), "in.vcf")
    records = bg.read(out).records
    hit = {r.id for r in records if "HIT" in r.info} if mark else {r.id for r in v.records} - {r.id for r in records}
    if reverse:
        hit = {r.id for r in v.records} - hit
    # the first base of a deletion stays, so it can count or not: two sites overlap for certain when the changed bases do
    near = lambda a, b: a is not b and a.chrom == b.chrom and a.pos <= b.end and b.pos <= a.end  # noqa: E731
    touch = lambda a, b: near(a, b) and reach(a)[0] <= reach(b)[1] and reach(b)[0] <= reach(a)[1]  # noqa: E731
    if way == "dup":
        want = most = {r.id for r in v.records if sum(x.chrom == r.chrom and x.pos == r.pos for x in v.records) > 1}
    elif way == "overlap":
        want, most = ({r.id for r in v.records if any(f(x, r) for x in v.records)} for f in (touch, near))
    else:
        rest, want = list(v.records), set()
        while bad := [r for r in rest if any(near(x, r) for x in rest)]:
            worst = min(bad, key=lambda r: int(r.qual))
            want.add(worst.id)
            rest.remove(worst)
        most = want
    if way != "dup" and any(near(a, b) and not touch(a, b) for a in v.records for b in v.records):
        return
    first = {r.id for r in v.records if r.chrom == v.records[0].chrom}
    everything = {r.id for r in v.records}
    parts = [(first, ""), (everything - first, " after the first chromosome")]
    if way == "min(QUAL)":
        # sites after the first chromosome fail because their overlaps are not found, which the check of "overlap" reports
        parts = parts[:1]
        if first == everything:
            last: list = []  # the sites at the end of the file that overlap each other
            for r in v.records:
                last = [*last, r] if any(near(x, r) for x in last) else [r]
            end = {r.id for r in last}
            parts = [(first - end, ""), (end, " at the end of the file")]
    marked = " if 'HIT' in f[7]" if mark else ""
    shown = f"{{f[2] for f in {bg.ROWS}{marked}}}"
    for part, name in parts:
        folder.check(want & part <= hit and hit & part <= most, f"bcftools +remove-overlaps -m '{way}' finds the wrong sites{name}", check=f"remove-overlaps: {way}{name}", expected=sorted(want & part), got=sorted(hit & part), why=WHY,
                     show=f"[x for x in {sorted(part)} if x {'in' if mark != reverse else 'not in'} {shown}]")


def homozygous(p, rng, folder) -> None:
    """A person whose parents are related has long stretches without heterozygous sites."""
    count, a = 420, rng.randint(40, 120)
    b = a + rng.randint(160, 220)
    people = p.int(1, 2)
    v = bg.Variants({"chr1": 10**7}, [f"S{i + 1}" for i in range(people)], [], format={"GT": bg.FORMAT["GT"], "PL": bg.FORMAT["PL"]}, info={"AF": ("A", "Float")})
    for k in range(count):
        share = rng.uniform(0.3, 0.7)
        samples = []
        for i in range(people):
            copies = sorted(int(rng.random() < share) for _ in range(2))
            if i == 0 and a <= k < b:
                copies = [copies[0]] * 2
            samples.append({"GT": "/".join(map(str, copies)), "PL": ",".join("0" if s == sum(copies) else "40" for s in range(3))})
        ref = rng.choice("ACGT")
        v.records.append(bg.Record("chr1", 1000 + 2000 * k, f"v{k}", ref, [bg.other_base(rng, ref)], info={"AF": f"{share:.3g}"}, samples=samples))
    folder.write("in.vcf", v.text())
    source = p.pick([["--AF-tag", "AF"], ["--AF-dflt", "0.5"]])
    likely = p.pick([[], ["-G", "30"]])
    out = folder.run("roh", *source, *likely, "in.vcf")
    rows = bg.rows(out)
    states = {name: [int(f[4]) for f in rows if f[0] == "ST" and f[1] == name] for name in v.samples}
    regions = [f for f in rows if f[0] == "RG"]
    for name in v.samples:
        found = []
        for k, s in enumerate(states[name]):
            if s and k and states[name][k - 1]:
                found[-1][1] = k
            elif s:
                found.append([k, k])
        want = [[v.records[x].pos, v.records[y].pos, v.records[y].pos - v.records[x].pos + 1, y - x + 1] for x, y in found]
        got = [[int(x) for x in f[3:7]] for f in regions if f[1] == name]
        folder.check(want == got, "bcftools roh prints regions that do not fit the states of their sites", check="roh: regions", expected=want, got=got, why=WHY)
    inside = sum(states["S1"][a + 20:b - 20]) / (b - a - 40)
    outside = sum(states["S1"][:a - 20] + states["S1"][b + 20:])
    folder.check(inside > 0.9 and outside < 30, "bcftools roh misses a long homozygous stretch, or finds one where sites are heterozygous", check="roh: stretch", expected="all of the stretch and nothing else", got=f"{inside:.0%} of the stretch and {outside} sites outside", why="These stretches show relatedness of the parents and where a recessive disease gene can be.", show="[x for x in done.stdout.splitlines() if x.startswith('RG')]")
    if people == 2:
        alone = bg.rows(folder.run("roh", *source, *likely, "-s", "S1", "-O", "r", "in.vcf"))
        want, got = [f for f in regions if f[1] == "S1"], [f for f in alone if f[0] == "RG"]
        folder.check(want == got, "bcftools roh gives another result for a sample when the file is read for this sample only", check="roh: one sample", expected=want, got=got, why=WHY)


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
