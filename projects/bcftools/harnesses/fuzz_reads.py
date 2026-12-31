#!/usr/bin/env python3
"""Fuzz ``bcftools mpileup`` and ``bcftools call``: read counts vs counts made from the same reads, and genotypes vs the known ones.

The harness draws one or two chromosome copies for each sample and error-free reads from them, so it knows every count and genotype.
"""

from collections import Counter, defaultdict

import bcfgen as bg

from biofuzz import harness

MODES = ["counts", "filters", "calls", "indels"]
WHY = "Every variant call starts from these counts. A wrong count or genotype changes which variants a person seems to have."
BASES = "ACGT"


def alignment(name: str, copy, start: int, length: int, flag: int, mapq: int, quality) -> tuple[str, list]:
    """A read of a chromosome copy, given as (reference place or None, letters), as a SAM line and its (place, base, quality)."""
    part = copy[start:start + length]
    text = "".join(b for _, b in part)
    cigar, last, seen = [], None, []
    for (place, base), q in zip(part, quality):
        if place is None:
            step = "I"
        else:
            if last is not None and place > last + 1:
                cigar += ["D"] * (place - last - 1)
            last, step = place, "M"
            seen.append((place, base, q))
        cigar.append(step)
    runs = []
    for step in cigar:
        if runs and runs[-1][1] == step:
            runs[-1][0] += 1
        else:
            runs.append([1, step])
    first = next(place for place, _ in part if place is not None)
    line = f"{name}\t{flag}\tchr1\t{first + 1}\t{mapq}\t{''.join(f'{n}{s}' for n, s in runs)}\t*\t0\t0\t{text}\t{''.join(chr(33 + q) for q in quality)}"
    return line, seen


def copy_of(seq: str, changes) -> list[tuple[int | None, str]]:
    """A chromosome copy as a list of (reference place from 0, letter). An inserted letter has no place."""
    out, at = [], 0
    for pos, ref, alt in changes:
        out += [(i, seq[i]) for i in range(at, pos - 1)]
        out += [(pos - 1 + i if i < len(ref) else None, b) for i, b in enumerate(alt)]
        at = pos - 1 + len(ref)
    return out + [(i, seq[i]) for i in range(at, len(seq))]


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return
    p, rng = bg.start(data[:-1])
    mode = MODES[data[-1] % len(MODES)] if data else MODES[0]
    seq = "".join(rng.choice(BASES) for _ in range(300))
    names = [f"S{i + 1}" for i in range(p.int(1, 3))]
    kinds = ["del", "ins"] if mode == "indels" else ["snp"]
    v = bg.Variants({"chr1": 300}, names, [])
    pos = rng.randint(100, 120)
    while pos < 200 and not (mode == "indels" and v.records):
        ref, alt = bg.allele(rng, seq, pos, rng.choice(kinds), 5)
        v.records.append(bg.Record("chr1", pos, ".", ref, [alt]))
        pos += rng.randint(60, 90) if mode == "indels" else rng.choice([1, 5, 30])
    bg.add_genotypes(rng, v.records, len(names), phased=1)
    depth = p.pick([40, 60]) if mode in ("calls", "indels") else p.pick([3, 10, 30])
    harness.note("mode", mode)
    harness.note("reads per chromosome copy", depth)
    harness.feature("reads", mode, len(names), depth)
    low = mode == "filters"
    counts, files, least_q, least_mq = [], [], 0, 0
    if low:
        least_q, least_mq = harness.setting("-Q", p.pick([13, 20, 1]), 1), harness.setting("-q", p.pick([0, 20]), 0)
    with bg.Folder() as folder:
        folder.fasta("ref.fa", {"chr1": seq})
        for i, name in enumerate(names):
            lines, seen = [], defaultdict(Counter)
            for k in (0, 1):
                copy = copy_of(seq, [(r.pos, r.ref, r.alts[0]) for r in v.records if bg.genotype(r.samples[i]["GT"])[k]])
                for n in range(depth):
                    length = rng.randint(60, 100)
                    start = rng.randint(80 - length + 20, 200) if mode in ("counts", "filters") else rng.randint(40, 230) - length // 2
                    start = max(0, min(start, len(copy) - length))
                    flag = rng.choice([0, 16])
                    if low:
                        flag |= rng.choice([0, 0, 0, 0, 1024, 256, 512])
                    mapq = rng.choice([60, 60, 40, 19, 20, 5]) if low else 60
                    quality = [rng.choice([40, 30, 21, 20, 14, 13, 12, 5, 2]) if low else 35 for _ in range(length)]
                    line, places = alignment(f"r{k}_{n}", copy, start, length, flag, mapq, quality)
                    lines.append((places[0][0], line))
                    if not flag & 0x700 and mapq >= least_mq:
                        for place, base, q in places:
                            if q >= least_q:
                                seen[place][base] += 1
            lines.sort(key=lambda x: x[0])
            head = f"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:300\n@RG\tID:{name}\tSM:{name}\n"
            files.append(folder.write(f"{name}.sam", head + "".join(f"{line}\tRG:Z:{name}\n" for _, line in lines)))
            counts.append(seen)
        options = ["-B", "-f", "ref.fa", "-a", "FORMAT/AD,FORMAT/DP,FORMAT/ADF,FORMAT/ADR", *(["-Q", least_q, "-q", least_mq] if low else []), *(["-I"] if mode != "indels" else [])]
        out = folder.run("mpileup", "--no-version", *options, "-o", "pile.vcf", *files)
        out = folder.run("view", "--no-version", "pile.vcf")
        piles = {r.pos: r for r in bg.read(out).records if "INDEL" not in r.info}
        if mode in ("counts", "filters"):
            for place in range(300):
                want = [{b: seen[place][b] for b in BASES if seen[place][b]} for seen in counts]
                r = piles.get(place + 1)
                if r is None:
                    folder.check(not any(want), f"bcftools mpileup leaves out chr1:{place + 1}", check="mpileup: places", expected=want, got=None, why=WHY)
                    continue
                got = []
                for s in r.samples:
                    n = dict(zip(r.alleles, map(int, s["AD"].split(","))))
                    n.pop("<*>", None)
                    got.append({b: x for b, x in n.items() if x})
                depths = [int(s["DP"]) for s in r.samples]
                two = [[int(a) + int(b) for a, b in zip(s["ADF"].split(","), s["ADR"].split(","))] == [int(x) for x in s["AD"].split(",")] for s in r.samples]
                want = [want, [sum(x.values()) for x in want], True]
                got = [[dict(sorted(x.items())) for x in got], depths, all(two)]
                folder.check(want == got, f"bcftools mpileup counts the reads at chr1:{place + 1} wrongly (AD, DP, and whether ADF and ADR sum to AD)", check="mpileup: AD and DP", expected=want, got=got, why=WHY, show=bg.ROWS)
            return
        if mode == "calls" and any(min(seen[r.pos - 1][b] for b in (r.ref, r.alts[0])) < 5 for r in v.records for seen, s in zip(counts, r.samples) if sum(bg.genotype(s["GT"])) == 1):
            return  # too few reads of one copy to know that both exist
        together = harness.setting("-G", p.pick([[], [], ["-G", "-"]]), [])  # each sample on its own, or as one population
        out = folder.run("call", "--no-version", "-m", *together, "-v", "pile.vcf")
        want = [[r.pos, r.ref, r.alts[0], ["/".join(sorted(s["GT"].split("|"))) for s in r.samples]] for r in v.records if any("1" in s["GT"] for s in r.samples)]
        records = bg.read(out).records
        if mode == "calls":
            got = [[r.pos, r.ref, ",".join(r.alts), [s["GT"] for s in r.samples]] for r in records]
            folder.check(want == got, "bcftools call gives wrong genotypes for error-free reads", check="call: genotypes", expected=want, got=got, why=WHY, show=bg.ROWS)
        else:  # an indel can be written in several ways: compare the DNA
            table = [[r.pos, r.ref, ",".join(r.alts), [s["GT"] for s in r.samples]] for r in records]
            for r in want:
                fits = [g for g in table if "," not in g[2] and bg.apply(seq, [tuple(g[:3])]) == bg.apply(seq, [tuple(r[:3])])]
                folder.check(len(fits) == 1 and fits[0][3] == r[3], f"bcftools call misses or changes the {'deletion' if len(r[1]) > 1 else 'insertion'} at chr1:{r[0]}", check="call: indels", expected=r, got=table, why=WHY, show=bg.ROWS)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: [x + bytes([m]) for m in range(len(MODES)) for x in harness.mode_seeds(1, per=4)])
