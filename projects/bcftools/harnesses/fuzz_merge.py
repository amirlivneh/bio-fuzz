#!/usr/bin/env python3
"""Fuzz ``bcftools merge``, ``isec`` and ``concat``: files that are put together must keep each variant and each genotype.

After a merge, every sample must have the same DNA letters at every place as in its own file, and the values of a tag must belong to
the same allele. ``isec`` is compared with set operations, and ``concat`` with one sorted list.
"""

import bcfgen as bg

from biofuzz import harness

MODES = ["merge", "isec", "concat"]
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


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: [x + bytes([m]) for m in range(len(MODES)) for x in harness.mode_seeds(1, per=5)])
