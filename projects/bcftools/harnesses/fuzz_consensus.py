#!/usr/bin/env python3
"""Fuzz ``bcftools consensus``: the DNA of a sample, made from the reference and its variants, vs a second implementation.

The options are the choice of the chromosome copy, masks, marks for changed bases, regions, and the chain file that maps places
between the two sequences.
"""

import bcfgen as bg

from biofuzz import harness

WHICH = ["1", "2", "R", "A", "LR", "LA", "SR", "SA", None, "I", "1pIu", "2pIu"]
KINDS = [["snp"], ["del", "ins"], ["snp", "del", "ins"], ["snp", "mnp", "del", "ins"]]
IUPAC = {frozenset("AC"): "M", frozenset("AG"): "R", frozenset("AT"): "W", frozenset("CG"): "S", frozenset("CT"): "Y", frozenset("GT"): "K"}
WHY = "The sequence goes into phylogenies, primer design and lineage assignment, where one wrong base is a false mutation."


def chosen(r, gt: str, which: str | None) -> str | None:
    """The letters that replace REF, or None when the reference stays."""
    calls, phased = bg.genotype(gt), "|" in gt
    if which is None:
        return r.alts[0]
    if which in ("1pIu", "2pIu"):
        which = which[0] if phased or len(calls) == 1 else "I"
    if which in "12":
        k = calls[int(which) - 1]
        return None if not k else r.alleles[k]
    texts = [r.alleles[k] for k in calls]
    if which == "I":
        a, b = texts[0], texts[-1]
        if a == b:
            return None if a == r.ref else a
        return "".join(x if x == y else IUPAC[frozenset((x, y))] for x, y in zip(a, b))
    if which == "R":
        pick = r.ref if r.ref in texts else texts[0]
    elif which == "A":
        pick = next((t for t in texts if t != r.ref), r.ref)
    else:
        size = (max if which[0] == "L" else min)(len(t) for t in texts)
        fit = [t for t in texts if len(t) == size]
        pick = next((t for t in fit if (t == r.ref) == (which[1] == "R")), fit[0])
    return None if pick == r.ref else pick


def lift(chain: str, size: int, name: str) -> dict[int, int]:
    """The places (from 0) of the reference in the new sequence, from a chain file."""
    out = {}
    header, *lines = chain.strip().splitlines()
    f = header.split()
    a, b = int(f[5]), int(f[10])
    for line in lines:
        n, *gaps = map(int, line.split())
        out.update({a + i: b + i for i in range(n)})
        a, b = a + n + (gaps[0] if gaps else 0), b + n + (gaps[1] if gaps else 0)
    return out


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return
    p, rng = bg.start(data)
    which = harness.setting("-H", p.pick(WHICH), None)
    kinds = [["snp"]] if which in ("I", "1pIu", "2pIu") else KINDS
    kinds = p.pick(kinds)
    seqs = bg.genome(rng, p.pick([80, 200]), ("chr1", "chr2")[:p.int(1, 2)])
    v = bg.Variants({k: len(s) for k, s in seqs.items()}, ["S1", "S2"][:p.int(1, 2)], [])
    v.format["GT"] = bg.FORMAT["GT"]
    v.records = bg.draw_sites(p, rng, seqs, kinds, p.int(1, 8), p.pick([1, 2, 3]) if which in ("1", "2", None) else 1, gap=(1, p.pick([4, 20])))
    if not v.records:
        return
    missing = p.pick([0, 0, 0.3]) if which in ("1", "2") else 0
    bg.add_genotypes(rng, v.records, len(v.samples), phased=p.pick([0.0, 1.0, 0.5]), missing=missing)
    s = rng.randrange(len(v.samples))
    options = []
    if which:
        options += ["-H", which, "-s", v.samples[s]]
    else:
        options += ["-s", "-"]
    snv_mark = harness.setting("--mark-snv", p.pick([None, None, "lc", "!"]), None)
    ins_mark = harness.setting("--mark-ins", p.pick([None, None, "lc", "+"]), None)
    del_mark = harness.setting("--mark-del", p.pick([None, None, "-"]), None)
    absent = harness.setting("--absent", None if missing else p.pick([None, None, None, "n"]), None)
    if missing:
        snv_mark = ins_mark = del_mark = None  # the manual does not say whether a missing genotype gets a mark
    missing_as = harness.setting("--missing", p.pick([None, "?"]) if missing else None, None)
    chain = not (del_mark or absent) and p.bool()
    masks = [(name, a, min(a + rng.randint(1, 9), len(seq))) for name, seq in seqs.items() for a in sorted(rng.sample(range(len(seq) - 1), rng.randint(0, 2)))] if p.int(0, 2) == 2 else []
    mask_with = harness.setting("--mask-with", p.pick(["N", "lc", "X"]), "N") if masks else "N"
    if mask_with == "lc":
        absent = None  # it depends on the order of the variants whether --absent changes the letters next to such a mask
    for name, value in (("--mark-snv", snv_mark), ("--mark-ins", ins_mark), ("--mark-del", del_mark), ("--absent", absent), ("--missing", missing_as)):
        options += [name, value] if value else []
    harness.note("options", " ".join(options))
    harness.note("variants", v.text().split("#CHROM", 1)[1])
    harness.feature("consensus", which, len(kinds), bool(masks), mask_with, bool(chain), snv_mark, ins_mark, del_mark)

    want = {}
    for name, seq in seqs.items():
        masked = {i for n, a, b in masks if n == name for i in range(a, b)}
        base = list(seq)
        for i in masked:
            base[i] = base[i].lower() if mask_with == "lc" else mask_with
        if absent:
            spans = [set(range(r.pos - 1, r.end)) for r in v.records if r.chrom == name]
            covered = {i for span in spans if mask_with == "lc" or not span & masked for i in span}  # a mask hides the variants that it touches
            base = [b if i in covered else absent for i, b in enumerate(base)]
        for r in v.records:
            if r.chrom != name:
                continue
            at = r.pos - 1
            if mask_with != "lc" and masked & set(range(at, r.end)):
                continue
            if which and missing and bg.genotype(r.samples[s]["GT"])[0] is None:
                if missing_as:
                    base[at:r.end] = [missing_as] + [""] * (len(r.ref) - 1)
                    if len(r.ref) > 1:
                        return  # the manual does not say how many characters a longer REF gets
                continue
            new = chosen(r, r.samples[s]["GT"], which)
            if new is None:
                continue
            out = []
            for i in range(max(len(r.ref), len(new))):
                a, b = r.ref[i:i + 1], new[i:i + 1]
                if a and b:
                    mark = snv_mark if a != b else None
                    out.append(b.lower() if mark == "lc" else mark or b)
                elif b:
                    out[-1] += b.lower() if ins_mark == "lc" else ins_mark or b
                else:
                    out.append(del_mark or "")
            base[at:r.end] = out
        want[name] = "".join(base)
    # With a mask in small letters, the letters of a variant inside the mask can have either case.
    with bg.Folder() as folder:
        folder.fasta("ref.fa", seqs)
        if folder.indexed("in.vcf.gz", v) is None:
            return
        if masks:
            folder.write("mask.bed", "".join(f"{n}\t{a}\t{b}\n" for n, a, b in masks))
            options += ["--mask", "mask.bed", *(["--mask-with", mask_with] if mask_with != "N" else [])]
        if chain:
            options += ["-c", "out.chain"]
        text = folder.run("consensus", "-f", "ref.fa", *options, "in.vcf.gz")
        got = {part.split("\n", 1)[0].split()[0]: part.split("\n", 1)[1].replace("\n", "") for part in text.split(">")[1:]}
        fold = (lambda x: {k: t.upper() for k, t in x.items()}) if mask_with == "lc" else (lambda x: x)
        if del_mark and snv_mark == "!" and any(len(a) < len(r.ref) for r in v.records for a in r.alts):
            only = lambda x: {k: t.replace("!", "-").upper() for k, t in x.items()}  # noqa: E731
            folder.check(only(want) != only(got) or fold(want) == fold(got), "bcftools consensus marks deleted bases as substitutions", check="consensus: --mark-del with --mark-snv",
                         expected=want, got=got, why=WHY, show="{x.split()[0]: ''.join(x.split()[1:]) for x in done.stdout.split('>')[1:]}")
        folder.check(fold(want) == fold(got), f"bcftools consensus {' '.join(options)} gives the wrong sequence",
                     check=f"consensus: sequence {'-H ' + which if which else 'of ALT'}{' with --mask' if masks else ''}", expected=want, got=got, why=WHY,
                     show="{x.split()[0]: ''.join(x.split()[1:]) for x in done.stdout.split('>')[1:]}")
        if chain:
            blocks = [b for b in (folder.path / "out.chain").read_text().split("chain ") if b.strip()]
            plain = {name: got[name].upper() for name in got}
            for block in blocks:
                name = block.split()[1]
                sizes = int(block.split()[2]), int(block.split()[7])
                folder.check(sizes == (len(seqs[name]), len(got[name])), "The chain file names the wrong lengths", check="consensus: chain lengths",
                             expected=(len(seqs[name]), len(got[name])), got=sizes, why="Tools that move annotations with the chain file refuse it or move them wrongly.",
                             show="open('out.chain').read()")
                places = lift("chain " + block, sizes[0], name)
                changed = {i for r in v.records if r.chrom == name for i in range(r.pos - 1, r.end)} | {i for n, a, b in masks if n == name for i in range(a, b)}
                bad = [(i, j) for i, j in places.items() if i not in changed and (j >= len(plain[name]) or plain[name][j] != seqs[name][i])]
                lost = [i for i in range(sizes[0]) if i not in places and i not in changed]
                folder.check(not bad and not lost, "The chain file maps places of the reference to other bases of the new sequence", check="consensus: chain places",
                             expected={"wrong": [], "lost": []}, got={"wrong": bad[:5], "lost": lost[:5]}, why="Genes and masks that are moved with this file land in the wrong place.",
                             show="open('out.chain').read()")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(8, per=4))
