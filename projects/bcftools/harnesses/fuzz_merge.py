#!/usr/bin/env python3
"""Fuzz ``bcftools merge``, ``isec`` and ``concat``: files that are put together must keep each variant and each genotype.

After a merge, every sample must have the same DNA letters at every place as in its own file, and the values of a tag must belong to
the same allele. ``isec`` is compared with set operations, and ``concat`` with one sorted list.
"""

import bcfgen as bg

from biofuzz import harness

MODES = ["merge", "isec", "concat", "blocks", "local", "rules"]
WHY = "Studies combine the files of many people and sources. A changed genotype or a lost variant is wrong for every later step."


def in_words(r: bg.Record, i: int, tag: str):
    """The value of a tag of a sample, named by allele instead of by number."""
    s = r.samples[i]
    text = s.get(tag, ".")
    if tag == "GT":
        called = [None if a is None else r.alleles[a] for a in bg.genotype(text)]
        return called if "|" in text else sorted(called, key=str)
    if tag in ("AD", "PL") and text != ".":
        values = text.split(",")
        if set(values) == {"."}:
            return {}
        keys = r.alleles if tag == "AD" else ["/".join(sorted((r.alleles[a], r.alleles[b]))) for a, b in bg.pairs(len(r.alleles))]
        return {k: x for k, x in zip(keys, values) if x != "."}
    return {} if tag in ("AD", "PL") else text


def has_value(sample: dict[str, str], nothing: str) -> bool:
    """Whether a sample has more than a line that its file does not have. ``nothing`` is the genotype of such a line."""
    return sample["GT"] != nothing or any(x.strip(".,") for tag, x in sample.items() if tag != "GT")


def longer(r: bg.Record, ref: str) -> bg.Record:
    """The record with a longer REF: the same letters follow each allele."""
    return bg.Record(r.chrom, r.pos, r.id, ref, [a + ref[len(r.ref):] for a in r.alts], r.qual, r.filter, r.info, r.samples)


def files_of(p, rng, seqs, count: int, samples: int, kinds, most_alts: int, shared: float) -> list[bg.Variants]:
    """Files that share some of their variants. No file has two lines at one position."""
    places = bg.draw_sites(p, rng, seqs, kinds, p.int(2, 10), 1, gap=(1, 12))
    out = []
    for k in range(count):
        v = bg.Variants({n: len(s) for n, s in seqs.items()}, [f"F{k + 1}S{i + 1}" for i in range(samples)], [])
        for r in places:
            if rng.random() < shared:
                ref, alts = r.ref, r.alts
                if rng.random() < 0.4:
                    ref, alts = bg.alleles(rng, seqs[r.chrom], r.pos, kinds, rng.randint(1, most_alts))
                if alts:
                    v.records.append(bg.Record(r.chrom, r.pos, ".", ref, alts, str(rng.randint(1, 200))))
        # lines of one file must not overlap, because a longer REF can reach the next one
        v.records = [r for i, r in enumerate(v.records) if i == 0 or v.records[i - 1].chrom != r.chrom or v.records[i - 1].end < r.pos]
        v.format["GT"] = bg.FORMAT["GT"]
        bg.add_genotypes(rng, v.records, samples, missing=0.1, phased=0.4, haploid=0)
        bg.add_format(rng, v, ["DP", "AD", "PL"], 0.1)
        bg.add_info(rng, v, ["DP"])
        out.append(v)
    return out


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return
    p, rng = bg.start(data[:-1])
    mode = MODES[data[-1] % len(MODES)] if data else MODES[0]
    seqs = bg.genome(rng, 150, ("chr1", "chr2")[:p.int(1, 2)])
    if mode == "blocks":
        with bg.Folder() as folder:
            blocks(p, rng, folder)
        return
    kinds = p.pick([["snp"], ["snp", "del", "ins"], ["snp", "mnp", "del", "ins"]])
    files = files_of(p, rng, seqs, p.int(2, 3), p.int(1, 2), kinds, p.pick([1, 2, 3]), p.pick([0.8, 0.5]))
    if not all(v.records for v in files):
        return
    harness.note("mode", mode)
    harness.feature("merge", mode, len(files), len(kinds))
    with bg.Folder() as folder:
        names = [f"f{i + 1}.{'bcf' if p.bool() else 'vcf.gz'}" for i in range(len(files))]
        if mode != "concat" and not all(folder.indexed(n, v, "b" if n.endswith("bcf") else "z") for n, v in zip(names, files)):
            return
        if mode == "merge":
            merge(p, folder, names, files)
        elif mode == "isec":
            isec(p, folder, names, files)
        elif mode == "local":
            local(p, folder, names, files)
        elif mode == "rules":
            rules(p, rng, folder, files)
        else:
            concat(p, rng, folder, files[0])


def merge(p, folder, names, files) -> None:
    how = harness.setting("-m", p.pick(["both", "none", "all", "exact", "snps", "indels"]), "both")
    zero = harness.setting("--missing-to-ref", p.pick([False, False, True]), False)
    out = folder.run("merge", "--no-version", "-m", how, *(["-0"] if zero else []), *names)
    show = bg.ROWS
    merged = bg.read(out)
    folder.check(merged.samples == [s for v in files for s in v.samples], "bcftools merge changes the samples", check="merge: samples", expected=[v.samples for v in files], got=merged.samples, why=WHY)
    first, sums = 0, [0] * len(merged.records)
    for v in files:
        used = set()
        for r in v.records:
            alts = [set(longer(r, m.ref).alts) if (m.chrom, m.pos) == (r.chrom, r.pos) and len(m.ref) >= len(r.ref) else {"?"} for m in merged.records]
            rows = [k for k, m in enumerate(merged.records) if alts[k] <= set(m.alts)]
            rows = [k for k in rows if alts[k] == set(merged.records[k].alts)] or rows  # C>T and C>A,T can stay in two lines
            if len(rows) > 1:  # -m none can put T>A in the line TA>AA,AG of another file: the right line has the values of the samples
                if not any(has_value(s, "./.") for s in r.samples):
                    return  # nothing tells which line it is
                nothing = "0/0" if zero else "./."
                filled = [k for k in rows if any(has_value(s, nothing) for s in merged.records[k].samples[first:first + len(v.samples)])]
                rows = filled or rows
            if len(rows) != 1:
                folder.check(False, f"The line {r.chrom}:{r.pos} {r.ref}>{','.join(r.alts)} is in {len(rows)} lines after bcftools merge", check="merge: lines", expected=1, got=len(rows), why=WHY, show=show)
            used.add(rows[0])
            sums[rows[0]] += int(r.info["DP"])
            m = merged.records[rows[0]]
            for i, name in enumerate(v.samples):
                want = {t: in_words(longer(r, m.ref), i, t) for t in ("GT", "DP", "AD", "PL")}
                got = {t: in_words(m, first + i, t) for t in ("GT", "DP", "AD", "PL")}
                folder.check(want == got, f"bcftools merge changes the values of sample {name} at {r.chrom}:{r.pos}", check="merge: values of a sample", expected=want, got=got, why=WHY, show=show)
        for k, m in enumerate(merged.records):
            if k not in used:
                want, got = ["0/0" if zero else "./."] * len(v.samples), [m.samples[first + i]["GT"] for i in range(len(v.samples))]
                folder.check(got == want, f"bcftools merge gives genotypes to {', '.join(v.samples)} at {m.chrom}:{m.pos}, a line that their file does not have",
                             check="merge: absent line", expected=want, got=got, why=WHY, show=show)
        first += len(v.samples)
    got = [int(m.info["DP"]) for m in merged.records]
    folder.check(got == sums, "bcftools merge gives a wrong sum of INFO/DP", check="merge: INFO/DP", expected=sums, got=got, why=WHY, show=show)


def key(r: bg.Record, how: str):
    alleles = (r.ref, ",".join(sorted(r.alts))) if how == "none" else ()
    return (r.chrom, r.pos, *alleles)


def isec(p, folder, names, files) -> None:
    how = harness.setting("-c", p.pick(["none", "all"]), "none")
    n = p.int(1, len(files))
    sign = p.pick(["=", "+", "-"])
    pattern = harness.setting("-n", p.pick([f"{sign}{n}", f"{sign}{n}", "~" + "".join(str(p.int(0, 1)) for _ in names[1:]) + "1"]), "")
    if pattern == "-n=1":
        return
    out = folder.run("isec", "-n", pattern, "-c", how, *names)
    where = {}
    for i, v in enumerate(files):
        for r in v.records:
            where.setdefault(key(r, how), [0] * len(files))[i] = 1
    ok = {"=": lambda x: sum(x) == n, "+": lambda x: sum(x) >= n, "-": lambda x: sum(x) <= n, "~": lambda x: "".join(map(str, x)) == pattern[1:]}[pattern[0]]
    want = sorted([c, pos, "".join(map(str, x))] for (c, pos, *_), x in where.items() if ok(x))
    got = sorted([f[0], int(f[1]), f[4]] for f in bg.rows(out))
    folder.check(got == want, f"bcftools isec -n{pattern} -c {how} lists the wrong lines", check="isec: lines", expected=want, got=got, why=WHY, show=bg.ROWS)


def concat(p, rng, folder, v: bg.Variants) -> None:
    """One file is cut in pieces and put together again."""
    overlap = p.bool()
    pieces = []
    if overlap:
        # each line goes to one of the pieces, some lines go to both
        choice = [rng.choice([(0,), (1,), (0, 1)]) for _ in v.records]
        pieces = [[r for r, c in zip(v.records, choice) if k in c] for k in (0, 1)]
    else:
        cut = rng.randint(1, len(v.records))
        pieces = [v.records[:cut], v.records[cut:]]
    names = []
    for i, part in enumerate(pieces):
        if part:
            one = bg.Variants(v.contigs, v.samples, part, v.info, v.format)
            names.append(folder.indexed(f"p{i + 1}.vcf.gz", one))
    options = p.pick([["-a", "-d", "exact"], ["-a", "-D"], ["-a", "-d", "all"]]) if overlap else p.pick([[], ["-a"], ["--naive"]])
    harness.note("options", " ".join(options))
    out = folder.run("concat", *(["--no-version"] if "--naive" not in options else ["-O", "z"]), *options, "-o", "out.vcf.gz", *names)
    out = folder.run("view", "--no-version", "-H", "out.vcf.gz")
    want = [r.text().split("\t") for r in v.records]
    folder.check(bg.rows(out) == want, f"bcftools concat {' '.join(options)} does not give the original file", check="concat: lines", expected=want, got=bg.rows(out), why=WHY, show=bg.ROWS)


def blocks(p, rng, folder) -> None:
    """gVCF files: a block says that a stretch has no variant. At every base, each sample must keep the values of its own file."""
    seq = bg.genome(rng, 60)["chr1"]
    files, names = [], []
    variants = {i: bg.other_base(rng, seq[i - 1]) for i in rng.sample(range(2, 60), rng.randint(1, 5))}
    for k in range(p.int(2, 3)):
        v = bg.Variants({"chr1": 60}, [f"S{k + 1}"], [], {"END": ("1", "Integer")}, {t: bg.FORMAT[t] for t in ("GT", "DP", "PL")})
        pos = rng.randint(1, 6)
        while pos <= 60:
            r = bg.Record("chr1", pos, ".", seq[pos - 1], ["<*>"])
            if pos in variants and rng.random() < 0.7:
                r.alts = [variants[pos] if rng.random() < 0.8 else bg.other_base(rng, seq[pos - 1]), "<*>"]
                r.samples = [{"GT": rng.choice(["0/1", "1/1", "0|1"]), "DP": str(rng.randint(1, 60)), "PL": bg.value(rng, "G", "Integer", 2)}]
                pos += 1
            else:
                last = min([60, pos + rng.randint(0, 14), *(i - 1 for i in variants if i > pos)])
                r.info["END"] = str(last)
                r.samples = [{"GT": "0/0", "DP": str(rng.randint(1, 60)), "PL": bg.value(rng, "G", "Integer", 1)}]
                pos = last + 1
            v.records.append(r)
            if rng.random() < 0.15:
                pos += rng.randint(1, 6)  # no data here
        files.append(v)
        names.append(folder.indexed(f"g{k + 1}.vcf.gz", v))
    fasta = p.int(0, 3) > 0
    folder.fasta("ref.fa", {"chr1": seq})
    out = folder.run("merge", "--no-version", "-g", "ref.fa" if fasta else "-", *names)
    merged = bg.read(out).records
    last = lambda r: int(r.info.get("END", r.pos))  # noqa: E731
    cover = {}
    for m in merged:
        for at in range(m.pos, last(m) + 1):
            cover.setdefault(at, []).append(m)
    for at in range(1, 61):
        own = [next((r for r in v.records if r.pos <= at <= last(r)), None) for v in files]
        lines = cover.get(at, [])
        folder.check(len(lines) == (1 if any(own) else 0), f"bcftools merge -g writes {len(lines)} lines for chr1:{at}", check="merge -g: lines of a base", expected=1 if any(own) else 0, got=len(lines), why=WHY, show=bg.ROWS)
        if not any(own):
            continue
        m = lines[0]
        if at == m.pos and (fasta or any(r and r.pos == at for r in own)):
            folder.check(m.ref == seq[at - 1], f"bcftools merge -g writes a wrong REF at chr1:{at}", check="merge -g: REF", expected=seq[at - 1], got=m.ref, why=WHY, show=bg.ROWS)
        wanted = {a for r in own if r for a in r.alts if a != "<*>"}
        folder.check(wanted == {a for a in m.alts if a not in ("<*>", ".")}, f"bcftools merge -g writes the wrong ALT at chr1:{at}", check="merge -g: ALT", expected=sorted(wanted), got=m.alts, why=WHY, show=bg.ROWS)
        for k, r in enumerate(own):
            s = m.samples[k]
            letters = lambda x, i: ["REF" if a == 0 else None if a is None else x.alleles[a] for a in bg.genotype(x.samples[i]["GT"])]  # noqa: E731
            got = {"GT": letters(m, k), "DP": s.get("DP", ".")}
            want = {"GT": [None, None], "DP": "."}
            if r:
                want = {"GT": letters(r, 0), "DP": r.samples[0]["DP"]}
                mine = dict(zip(bg.pairs(len(r.alleles)), r.samples[0]["PL"].split(",")))
                place = [0, *(r.alleles.index(a if a in r.alleles else "<*>") for a in m.alts)]  # <*> stands for the alleles of the other files
                want["PL"] = ",".join(mine[tuple(sorted((place[a], place[b])))] for a, b in bg.pairs(len(m.alleles)))
                got["PL"] = s.get("PL", ".")
            if r:
                folder.check(got["PL"] == want["PL"], f"bcftools merge -g does not use the PL values of <*> of sample S{k + 1} at chr1:{at}", check="merge -g: PL of <*> for the alleles of other files" if len(m.alts) > len(r.alts) else "merge -g: PL of a sample", expected=want["PL"], got=got["PL"],
                             why="The manual says that the values of <*> are used for the alleles of the other files.", show=bg.ROWS)
            folder.check(got == want, f"bcftools merge -g gives sample S{k + 1} the wrong values at chr1:{at}", check="merge -g: values of a sample", expected=want, got=got, why=WHY, show=bg.ROWS)


def local(p, folder, names, files) -> None:
    """``-L``: a sample has only the values of its own alleles, and LAA lists these alleles."""
    most = p.int(1, 3)
    harness.note("-L", most)
    out = folder.run("merge", "--no-version", "-m", "all", "-L", most, *names, refusal=["Todo: "])
    if out is None:
        return  # not done yet for some missing values
    lines = {(m.chrom, m.pos): m for m in bg.read(out).records}
    first = 0
    for v in files:
        for r in v.records:
            m = lines[r.chrom, r.pos]
            own = longer(r, m.ref)
            if len(r.alts) > most:
                continue
            for i, name in enumerate(v.samples):
                s = m.samples[first + i]
                mine = [m.alleles[int(x)] for x in s.get("LAA", ".").split(",") if x != "."]
                if "LAA" not in s:
                    mine = m.alts  # a line with few alleles stays as it is
                small = bg.Record(m.chrom, m.pos, ".", m.ref, mine, samples=[{t: s.get("L" + t, s.get(t, ".")) for t in ("AD", "PL")}])
                got = {t: in_words(small, 0, t) for t in ("AD", "PL")} | {"GT": in_words(m, first + i, "GT")}
                want = {t: in_words(own, i, t) for t in ("AD", "PL", "GT")}
                folder.check(own.samples[i]["AD"] != "." or not got["AD"], f"bcftools merge -L {most} writes AD values for sample {name}, which has none at {r.chrom}:{r.pos}", check="merge -L: AD of a sample without AD", expected={}, got=got["AD"], why=WHY, show=bg.ROWS)
                folder.check(got == want, f"bcftools merge -L {most} changes the values of sample {name} at {r.chrom}:{r.pos}", check="merge -L: values of a sample", expected=want, got=got, why=WHY, show=bg.ROWS)
        first += len(v.samples)


RULES = {"sum": sum, "avg": lambda x: sum(x) / len(x), "min": min, "max": max}


def rules(p, rng, folder, files) -> None:
    """INFO values that are added, averaged or joined, the best QUAL, and the filters."""
    tags = {"N1": "1", "NA": "A", "NR": "R"}
    how = {t: p.pick(list(RULES)) for t in tags}
    flt = harness.setting("-F", p.pick(["+", "x"]), "+")
    names = []
    for k, v in enumerate(files):
        v.filters = ["q10", "s50"]
        v.info.update({t: (n, "Float") for t, n in tags.items()}, JN=(".", "Integer"), JT=(".", "String"))
        for r in v.records:
            r.filter = rng.choice(["PASS", "q10", "s50", "q10;s50"])
            r.info.update({t: ",".join(str(rng.randint(0, 40)) for _ in range({"1": 1, "A": len(r.alts), "R": len(r.alts) + 1}[n])) for t, n in tags.items()})
            r.info.update(JN=str(rng.randint(0, 40)), JT=rng.choice(bg.WORDS))
        names.append(folder.indexed(f"r{k + 1}.vcf.gz", v))
    text = ",".join(f"{t}:{m}" for t, m in how.items()) + ",JN:join,JT:join"
    harness.note("-i", text)
    out = folder.run("merge", "--no-version", "-m", "all", "-F", flt, "-i", text, *names)
    lines = {(m.chrom, m.pos): m for m in bg.read(out).records}
    for place, m in lines.items():
        own = [longer(r, m.ref) for v in files for r in v.records if (r.chrom, r.pos) == place]
        want, got = {}, {}
        for t, n in tags.items():
            slots = [None] if n == "1" else m.alts if n == "A" else m.alleles
            per = []
            for r in own:
                keys = [None] if n == "1" else r.alts if n == "A" else r.alleles
                per.append(dict(zip(keys, map(int, r.info[t].split(",")))))
            want[t] = [RULES[how[t]]([x[a] for x in per if a in x]) for a in slots]
            got[t] = bg.vector(m.info.get(t, "."))
            if how[t] == "avg" and any(a not in x for x in per for a in slots):
                continue  # bcftools counts an allele that a file does not have as 0, and the manual does not say what is right
            folder.check(bg.close(got[t], want[t]), f"bcftools merge -i {t}:{how[t]} writes a wrong value at {place[0]}:{place[1]}", check=f"merge -i: {how[t]} of Number={n}", expected=want[t], got=got[t], why=WHY, show=bg.ROWS)
        for t in ("JN", "JT"):
            want = [r.info[t] for r in own]
            folder.check(m.info.get(t, ".").split(",") == want, f"bcftools merge -i {t}:join writes the wrong values", check=f"merge -i: join of {v.info[t][1]}", expected=want, got=m.info.get(t), why=WHY, show=bg.ROWS)
        folder.check(float(m.qual) == max(float(r.qual) for r in own), "bcftools merge does not keep the best QUAL", check="merge: QUAL", expected=max(float(r.qual) for r in own), got=m.qual, why=WHY, show=bg.ROWS)
        every = {x for r in own for x in r.filter.split(";")}
        want = {"PASS"} if every == {"PASS"} or flt == "x" and any(r.filter == "PASS" for r in own) else every - {"PASS"}
        folder.check(set(m.filter.split(";")) == want, f"bcftools merge -F {flt} writes the wrong FILTER", check=f"merge: -F {flt}", expected=sorted(want), got=m.filter, why=WHY, show=bg.ROWS)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: [x + bytes([m]) for m in range(len(MODES)) for x in harness.mode_seeds(1, per=5)])
