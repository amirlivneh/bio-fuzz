#!/usr/bin/env python3
"""Fuzz ``bcftools norm``: another way to write a variant must describe the same DNA.

Left alignment is compared with a second implementation. Splitting is compared with the values computed from the original line.
Joining, atomizing and deatomizing must keep the DNA of each chromosome copy of each sample.
"""

import bcfgen as bg

from biofuzz import harness

MODES = ["left", "split", "join", "atomize", "deatomize", "together", "swapped", "duplicates", "texts", "right", "copies", "letters"]
KINDS = [["snp"], ["del", "ins"], ["snp", "del", "ins"], ["snp", "mnp", "del", "ins", "complex"]]
SAME_DNA = "norm changes only how a variant is written. Another DNA sequence means other variants for every later step of a study."


def left_aligned(seq: str, pos: int, alleles: list[str]) -> tuple[int, list[str]]:
    """The leftmost and shortest form of a variant (Tan, Abecasis and Kang, Bioinformatics 2015)."""
    alleles = list(alleles)
    while True:
        if min(map(len, alleles)) > 0 and len({a[-1] for a in alleles}) == 1 and (min(map(len, alleles)) > 1 or pos > 1):
            alleles = [a[:-1] for a in alleles]
        elif min(map(len, alleles)) == 0:
            pos -= 1
            alleles = [seq[pos - 1] + a for a in alleles]
        else:
            break
    while min(map(len, alleles)) > 1 and len({a[0] for a in alleles}) == 1:
        alleles = [a[1:] for a in alleles]
        pos += 1
    return pos, alleles


def split_values(rec, tag, number, text, k, haploid=False):
    """The part of a value that belongs to REF and the ALT allele ``k`` (from 1)."""
    if text == "." or number not in "ARG":
        return text
    items = text.split(",")
    if number == "A":
        return items[k - 1]
    if number == "R" or haploid:
        return f"{items[0]},{items[k]}"
    order = bg.pairs(len(rec.alleles))
    return ",".join(items[order.index(x)] for x in ((0, 0), (0, k), (k, k)))


def split_genotype(text, k, other):
    sep = "|" if "|" in text else "/"
    return sep.join(a if a in (".", "0") else "1" if int(a) == k else other for a in text.replace("|", "/").split("/"))


def compact(records):
    return [[r.chrom, r.pos, r.id, r.ref, ",".join(r.alts)] for r in records]


def sample_values(records):
    return [[r.id, [dict(s) for s in r.samples]] for r in records]


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return
    p, rng = bg.start(data[:-1])
    mode = MODES[data[-1] % len(MODES)] if data else MODES[0]
    kinds = p.pick(KINDS)
    seqs = bg.genome(rng, p.pick([80, 200]), ("chr1", "chr2")[:p.int(1, 2)])
    v = bg.Variants({k: len(s) for k, s in seqs.items()}, [f"S{i + 1}" for i in range(p.int(1, 3))], [])
    v.format["GT"] = bg.FORMAT["GT"]
    most_alts = 1 if mode in ("swapped", "deatomize", "right", "copies") else p.pick([2, 1, 3])
    if mode == "deatomize" and "complex" in kinds:
        kinds = ["snp", "mnp", "del", "ins"]  # a complex change gives a new letter and an insertion at one position, which cannot be joined in one way
    count = p.int(1, 5)
    v.records = bg.draw_sites(p, rng, seqs, ["snp"] if mode == "swapped" else kinds, count, most_alts, gap=(0 if mode == "deatomize" else 1, p.pick([3, 12])))
    if not v.records:
        return
    phased = mode not in ("left", "split") or p.bool()
    bg.add_genotypes(rng, v.records, len(v.samples), missing=0 if mode == "deatomize" else p.pick([0, 0.2]), phased=float(phased), haploid=p.pick([0, 0, 0.3]) if mode in ("left", "split") else 0)
    harness.note("mode", mode)
    harness.feature("norm", mode, len(kinds), len(v.records) > 1, max(len(r.alts) for r in v.records))
    with bg.Folder() as folder:
        folder.fasta("ref.fa", seqs)
        globals()[mode](p, rng, folder, seqs, v)
        harness.note("variants", v.text().split("#CHROM", 1)[1])


def norm(folder, v, *options, name="in.vcf"):
    folder.write(name, v.text())
    return bg.read(folder.run("norm", "--no-version", *options, name))


def same_dna(folder, seqs, before, after, check, summary):
    for i, sample in enumerate(before.samples):
        for name, seq in seqs.items():
            want = bg.haplotypes(seq, [r for r in before.records if r.chrom == name], i)
            got = bg.haplotypes(seq, [r for r in after.records if r.chrom == name], i)
            if want != (got or want):
                folder.steps.append(bg.DNA)
            folder.check(want == (got or want), f"{summary} changes the DNA of {sample} on {name}", check=check, expected=want, got=got, why=SAME_DNA,
                         show=f"dna({bg.ROWS}, {name!r}, {seq!r}, {i})")


def left(p, rng, folder, seqs, v):
    bg.add_format(rng, v, p.pick([[], ["AD"], ["PL", "AD"]]))
    out = norm(folder, v, "-f", "ref.fa")
    want = []
    for r in v.records:
        pos, (ref, *alts) = left_aligned(seqs[r.chrom], r.pos, r.alleles)
        want.append(bg.Record(r.chrom, pos, r.id, ref, alts, samples=r.samples))
    key = lambda r: (r.chrom, r.pos, r.id)  # noqa: E731
    folder.check(sorted(compact(want)) == sorted(compact(out.records)), "norm -f does not write the variants in their leftmost, shortest form",
                 check="left alignment", expected=sorted(compact(want)), got=sorted(compact(out.records)),
                 why="Two files describe one variant in the same way only when both are left-aligned. Otherwise a comparison misses it.",
                 show="sorted([r[0], int(r[1]), *r[2:5]] for r in " + bg.ROWS + ")")
    folder.check(sample_values(sorted(want, key=key)) == sample_values(sorted(out.records, key=key)), "norm -f changes the values of the samples",
                 check="left alignment: samples", expected=sample_values(sorted(want, key=key)), got=sample_values(sorted(out.records, key=key)), why=SAME_DNA)
    order = [(r.chrom, r.pos) for r in out.records]
    folder.check(order == sorted(order), "norm -f writes the records out of order", check="left alignment: order", expected=sorted(order), got=order,
                 why="An unsorted file cannot be indexed.", show="[(r[0], int(r[1])) for r in " + bg.ROWS + "]")


def split(p, rng, folder, seqs, v):
    bg.add_info(rng, v, p.pick([[], ["AF"], ["ADT", "DP"], ["AF", "ADT", "SVT"]]))
    bg.add_format(rng, v, p.pick([[], ["AD"], ["PL", "AD"], ["VF", "DP"]]), missing=p.pick([0, 0.2]))
    overlaps = harness.setting("--multi-overlaps", p.pick(["0", "."]), "0")
    keep = harness.setting("--keep-sum", p.pick([False, True]) and "AD" in v.format, False)
    options = ["-m", "-any", "--multi-overlaps", overlaps, *(["--keep-sum", "AD"] if keep else [])]
    out = norm(folder, v, *options)
    want = []
    for r in v.records:
        for k in range(1, len(r.alts) + 1):
            new = bg.Record(r.chrom, r.pos, r.id, r.ref, [r.alts[k - 1]])
            new.info = {t: split_values(r, t, v.info[t][0], x, k) for t, x in r.info.items()}
            for s in r.samples:
                haploid = len(bg.genotype(s["GT"])) == 1
                new.samples.append({t: split_genotype(x, k, overlaps) if t == "GT" and len(r.alts) > 1 else split_values(r, t, v.format[t][0], x, k, haploid)
                                    for t, x in s.items()})
                if keep and s["AD"] != ".":
                    counts = [int(x) for x in s["AD"].split(",")]
                    new.samples[-1]["AD"] = f"{sum(counts) - counts[k]},{counts[k]}"
            want.append(new)
    folder.check(compact(want) == compact(out.records), "norm -m -any does not write one line for each ALT allele", check="split: alleles", expected=compact(want),
                 got=compact(out.records), why=SAME_DNA, show="[[r[0], int(r[1]), *r[2:5]] for r in " + bg.ROWS + "]")
    for w, r in zip(want, out.records):
        for tag, x in w.info.items():
            folder.check(r.info.get(tag) == x, f"norm -m -any gives {tag} of the ALT allele {w.alts[0]} the wrong value", check=f"split: INFO of Number={v.info[tag][0]}",
                         expected=x, got=r.info.get(tag), why="Each line must carry the values of its own allele.")
        for s, a, b in zip(v.samples, w.samples, r.samples):
            for tag, x in a.items():
                got = b.get(tag)
                empty = set(x) <= {".", ","} and set(got or ".") <= {".", ","}
                folder.check(got == x or empty, f"norm -m -any gives {tag} of {s} the wrong value for the ALT allele {w.alts[0]}",
                             check=f"split: {'GT' if tag == 'GT' else 'FORMAT of Number=' + v.format[tag][0]}{' --keep-sum' if keep and tag == 'AD' else ''}", expected=x, got=got,
                             why="Each line must carry the values of its own allele.")


def join(p, rng, folder, seqs, v):
    """Split, then join: the file must come back."""
    bg.add_info(rng, v, p.pick([[], ["AF"], ["ADT"]]))
    bg.add_format(rng, v, p.pick([[], ["AD"], ["VF"], ["AD", "VF"]]))
    parts = norm(folder, v, "-m", "-any")
    if p.bool():
        for r in parts.records:
            r.id = "."
    out = norm(folder, parts, "-m", "+any", name="split.vcf")
    want = [[r.chrom, r.pos, r.ref, ",".join(r.alts), r.info, r.samples] for r in v.records]
    got = [[r.chrom, r.pos, r.ref, ",".join(r.alts), r.info, r.samples] for r in out.records]
    folder.check([x[:4] for x in want] == [x[:4] for x in got], "norm -m +any does not restore the lines that norm -m -any split", check="join: alleles",
                 expected=[x[:4] for x in want], got=[x[:4] for x in got], why=SAME_DNA, show="[[r[0], int(r[1]), r[3], r[4]] for r in " + bg.ROWS + "]")
    same_dna(folder, seqs, v, out, "join: DNA", "norm -m -any, then norm -m +any")
    folder.check([x[4] for x in want] == [x[4] for x in got], "norm -m +any does not restore the INFO values that norm -m -any split", check="join: INFO",
                 expected=[x[4] for x in want], got=[x[4] for x in got], why="The values belong to an allele, and each allele still has its value.")
    folder.check([x[5] for x in want] == [x[5] for x in got], "norm -m +any does not restore the sample values that norm -m -any split", check="join: samples",
                 expected=[x[5] for x in want], got=[x[5] for x in got], why="The values belong to an allele, and each allele still has its value.")


def atomic(r):
    return all(a == "*" or len(r.ref) == len(a) == 1 or (min(len(r.ref), len(a)) == 1 and r.ref[0] == a[0]) for a in r.alts)


def atomize(p, rng, folder, seqs, v):
    star = harness.setting("--atom-overlaps", p.pick([".", "*"]), "*")
    out = norm(folder, v, "-a", "--atom-overlaps", star)
    same_dna(folder, seqs, v, out, "atomize: DNA", f"norm -a --atom-overlaps '{star}'")
    bad = compact([r for r in out.records if not atomic(r)])
    folder.check(not bad, "norm -a leaves a variant that is not a single change", check="atomize: single changes", expected=[], got=bad,
                 why="Tools that read atomized files count and compare single changes.")


def deatomize(p, rng, folder, seqs, v):
    how = harness.setting("-A", p.pick(["all", "snvs"]), "all")
    first = norm(folder, v, "-a") if p.bool() else v
    out = norm(folder, first, "-A", how, name="atoms.vcf")
    same_dna(folder, seqs, first, out, f"deatomize: DNA ({how})", f"norm -A {how}")


def together(p, rng, folder, seqs, v):
    """Several options in one run. Each original line keeps its ID, so its DNA is compared on its own: left alignment can move a deletion past its neighbor."""
    ways = [["-m", "-any"], ["-m", "-any", "-a"], ["-m", "-both"]]
    if all(len(r.ref) == len(a) or r.ref[0] == a[0] for r in v.records for a in r.alts):
        ways += [["-a"], ["-a", "-m", "+any"]]  # with other changes, -a alone gives wrong genotypes: the mode atomize reports it
    options = ["-f", "ref.fa", *p.pick(ways)]
    out = norm(folder, v, *options)
    for r in v.records:
        one = bg.Variants(v.contigs, v.samples, [r])
        new = bg.Variants(v.contigs, v.samples, [x for x in out.records if r.id in x.id.split(";")])
        if len(v.records) == 1 or "+any" not in options:
            same_dna(folder, {r.chrom: seqs[r.chrom]}, one, new, f"together: DNA ({' '.join(options[2:])})", f"norm {' '.join(options)}")


def swapped(p, rng, folder, seqs, v):
    """Files from genotyping chips can have REF and ALT exchanged. ``-c s`` corrects them, with the genotypes."""
    want = [r.text() for r in v.records]
    wrong = []
    for r in v.records:
        if r.alts and rng.random() < 0.5:
            flip = str.maketrans("01", "10")
            r = bg.Record(r.chrom, r.pos, r.id, r.alts[0], [r.ref], samples=[{"GT": s["GT"].translate(flip)} for s in r.samples])
        wrong.append(r)
    v.records = wrong
    out = norm(folder, v, "-f", "ref.fa", "-c", "s")
    got = [r.text() for r in out.records]
    folder.check(want == got, "norm -c s does not restore REF, ALT and the genotypes", check="swapped alleles", expected=want, got=got, why=SAME_DNA,
                 show="[line for line in done.stdout.splitlines() if not line.startswith('#')]")


def duplicates(p, rng, folder, seqs, v):
    """``-d exact`` keeps the first of the lines with the same position and alleles."""
    many = []
    for r in v.records:
        for _ in range(rng.choice([1, 1, 2, 3])):
            many.append(bg.Record(r.chrom, r.pos, f"w{len(many) + 1}", r.ref, r.alts, samples=r.samples))
        if rng.random() < 0.5:
            other = next((b for b in "ACGT" if b != r.ref[0] and r.ref != b and b + r.ref[1:] not in r.alts), None)
            if other:
                many.append(bg.Record(r.chrom, r.pos, f"w{len(many) + 1}", r.ref, [other + r.ref[1:]], samples=[{"GT": "0|1"} for _ in v.samples]))
    seen, want = set(), []
    for r in many:
        key = (r.chrom, r.pos, r.ref, *sorted(r.alts))
        if key not in seen:
            seen.add(key)
            want.append(r.id)
    v.records = many
    out = norm(folder, v, "-d", "exact")
    got = [r.id for r in out.records]
    folder.check(want == got, "norm -d exact does not keep exactly the first line of each variant", check="duplicates", expected=want, got=got,
                 why="A duplicate that stays is counted twice, and a variant that goes is lost.", show="[r[2] for r in " + bg.ROWS + "]")


def texts(p, rng, folder, seqs, v):
    """Splitting and joining with text that belongs to alleles or genotypes, ``--keep-sum`` and ``--old-rec-tag``."""
    tags = {"SA": "A", "SR": "R", "SG": "G", "S1": "1", "AD": "R"}
    words = lambda n, alts: ",".join(rng.choice(bg.WORDS) for _ in range({"1": 1, "A": alts, "R": alts + 1, "G": len(bg.pairs(alts + 1))}[n]))  # noqa: E731
    for t, n in tags.items():
        v.format[t] = (n, "String" if t != "AD" else "Integer")
        if t != "AD":
            v.info["I" + t] = (n, "String")
    for r in v.records:
        for t, n in tags.items():
            if t == "AD":
                for s in r.samples:
                    s[t] = ",".join(str(rng.randint(0, 50)) for _ in r.alleles)
            else:
                r.info["I" + t] = words(n, len(r.alts))
                for s in r.samples:
                    s[t] = words(n, len(r.alts))
    keep = harness.setting("--keep-sum", p.bool(), False)
    parts = norm(folder, v, "-m", "-any", "--old-rec-tag", "OLD", *(["--keep-sum", "AD"] if keep else []))
    lines = iter(parts.records)
    for r in v.records:
        for k in range(1, len(r.alts) + 1):
            new = next(lines, None)
            folder.check(new is not None, "bcftools norm -m -any loses a line", check="text: lines", expected=[r.chrom, r.pos, r.alts], got=None, why=SAME_DNA)
            old = f"{r.chrom}|{r.pos}|{r.ref}|{','.join(r.alts)}|{k}" if len(r.alts) > 1 else None
            folder.check(new.info.get("OLD") == old, "bcftools norm --old-rec-tag writes the wrong line", check="text: --old-rec-tag", expected=old, got=new.info.get("OLD"), why="The tag says from which line a variant comes.", show=bg.ROWS)
            for t, n in tags.items():
                if t != "AD":
                    want = split_values(r, t, n, r.info["I" + t], k)
                    folder.check(new.info.get("I" + t, ".").strip(".,") == want.strip(".,"), f"bcftools norm -m -any gives the wrong text of INFO/I{t}", check=f"text: split of INFO Number={n}", expected=want, got=new.info.get("I" + t), why=OWN, show=bg.ROWS)
                for a, b in zip(r.samples, new.samples):
                    want = split_values(r, t, n, a[t], k, len(bg.genotype(a["GT"])) == 1)
                    if keep and t == "AD":
                        reads = list(map(int, a["AD"].split(",")))
                        want = f"{sum(reads) - reads[k]},{reads[k]}"
                    folder.check(b[t] == want, f"bcftools norm -m -any gives a sample the wrong {t}", check=f"text: {'--keep-sum' if keep and t == 'AD' else 'split of FORMAT Number=' + n}", expected=want, got=b[t], why=OWN, show=bg.ROWS)
    if keep:
        return
    for r in parts.records:
        r.info.pop("OLD", None)
    parts.info.pop("OLD", None)
    out = norm(folder, parts, "-m", "+any", name="split.vcf")
    for r, new in zip(v.records, out.records):
        for t, n in tags.items():
            if t != "AD" and not (n == "G" and len(r.alts) > 1):
                folder.check(new.info.get("I" + t) == r.info["I" + t], f"bcftools norm -m +any does not restore INFO/I{t}", check=f"text: joined INFO Number={n}", expected=r.info["I" + t], got=new.info.get("I" + t), why=OWN, show=bg.ROWS)
            want, got = [s[t] for s in r.samples], [s[t] for s in new.samples]
            if n == "G" and len(r.alts) > 1:  # the genotypes of two ALT alleles are in no line
                known = [i for i, (a, b) in enumerate(bg.pairs(len(r.alleles))) if a == 0 or a == b]
                want, got = ([[x[i] for i in known if i < len(x)] for x in (y.split(",") for y in z)] for z in (want, got))
            folder.check(want == got, f"bcftools norm -m +any does not restore the {t} of the samples", check=f"text: joined FORMAT Number={n}", expected=want, got=got, why=OWN, show=bg.ROWS)


OWN = "The values belong to an allele. A value at another allele is wrong without a message."


def right(p, rng, folder, seqs, v):
    """``-g``: in a gene of the forward strand, an insertion or a deletion goes to its last place."""
    strand = {name: rng.choice("++-") for name in seqs}
    gff = ["##gff-version 3"]
    for i, (name, seq) in enumerate(seqs.items()):
        ids = f"chr\t.\t{{}}\t1\t{len(seq)}\t.\t{strand[name]}\t{{}}\t"
        gff += [(ids.format("gene", ".") + f"ID=gene:g{i};Name=g{i};biotype=protein_coding").replace("chr", name, 1),
                (ids.format("mRNA", ".") + f"ID=transcript:t{i};Parent=gene:g{i};biotype=protein_coding").replace("chr", name, 1),
                (ids.format("exon", ".") + f"Parent=transcript:t{i}").replace("chr", name, 1), (ids.format("CDS", "0") + f"Parent=transcript:t{i}").replace("chr", name, 1)]
    folder.write("genes.gff", "\n".join(gff) + "\n")
    out = norm(folder, v, "-f", "ref.fa", "-g", "genes.gff")
    got, want = {r.id: [r.pos, r.ref, r.alts[0]] for r in out.records}, {}
    for r in v.records:
        seq = seqs[r.chrom]
        pos, (ref, alt) = left_aligned(seq, r.pos, r.alleles)
        if strand[r.chrom] == "+" and len(ref) != len(alt) and 1 in (len(ref), len(alt)) and ref[0] == alt[0]:
            while True:  # one base further as long as the DNA stays the same
                unit = (ref if len(ref) > 1 else alt)[1:]
                if pos + len(ref) > len(seq) or unit[0] != seq[pos + len(ref) - 1]:
                    break
                pos += 1
                unit = unit[1:] + unit[0]
                ref, alt = (seq[pos - 1] + unit, seq[pos - 1]) if len(ref) > 1 else (seq[pos - 1], seq[pos - 1] + unit)
        want[r.id] = [pos, ref, alt]
    folder.check(got == want, "bcftools norm -g puts a variant at the wrong place", check="right: place", expected=want, got=got, why="HGVS names use the last possible place of a variant in the direction of the gene.", show=bg.ROWS)


def copies(p, rng, folder, seqs, v):
    """``-a`` with one ALT allele: each part of a variant has the values of the whole variant."""
    bg.add_info(rng, v, ["DP", "AF", "ADT", "SVT", "CLASS"], 0.2)
    bg.add_format(rng, v, ["DP", "AD", "VF", "FT", "PL"], p.pick([0, 0.2]))
    for i, r in enumerate(v.records):
        r.id, r.qual = f"v{i + 1}", str(rng.randint(1, 99))
    out = norm(folder, v, "-a")
    by = {r.id: r for r in v.records}
    seen = set()
    for new in out.records:
        r = by[new.id]
        seen.add(r.id)
        if "*" in new.alts:
            continue
        for what, want, got in (("QUAL", r.qual, new.qual), *((f"INFO/{t}", r.info.get(t), new.info.get(t)) for t in v.info), *((f"FORMAT/{t}", [s[t] for s in r.samples], [s.get(t, ".") for s in new.samples]) for t in v.format)):
            folder.check(want == got, f"bcftools norm -a changes {what} of {r.id}", check=f"copies: {what}", expected=want, got=got, why="Each part of the variant was seen in the same reads and the same samples.", show=bg.ROWS)
    folder.check(seen == set(by), "bcftools norm -a loses a variant", check="copies: lines", expected=sorted(by), got=sorted(seen), why=SAME_DNA, show=bg.ROWS)


def letters(p, rng, folder, seqs, v):
    """``-c c`` and ``-c C``: small letters as in the reference, or capital letters everywhere."""
    mixed = {n: "".join(b.lower() if (i // 9) % 2 else b for i, b in enumerate(s)) for n, s in seqs.items()}
    folder.fasta("mixed.fa", mixed)
    how = p.pick(["c", "C"])
    harness.note("-c", how)
    for r in v.records:
        if p.bool():
            r.ref, r.alts = r.ref.lower(), [a.lower() for a in r.alts]
    out = norm(folder, v, "-N", "-f", "mixed.fa", "-c", how)
    want, got = [], [[r.chrom, r.pos, r.ref, [a.upper() for a in r.alts] if how == "c" else r.alts] for r in out.records]
    for r in v.records:
        text = mixed[r.chrom][r.pos - 1:r.end]
        want.append([r.chrom, r.pos, text if how == "c" else text.upper(), [a.upper() for a in r.alts]])
    folder.check(got == want, f"bcftools norm -c {how} writes the wrong letters", check=f"letters: -c {how}", expected=want, got=got, why="Small letters mark repeats of the genome.", show=bg.ROWS)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: [x + bytes([m]) for m in range(len(MODES)) for x in harness.mode_seeds(1, per=3)])
