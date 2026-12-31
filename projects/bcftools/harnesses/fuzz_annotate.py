#!/usr/bin/env python3
"""Fuzz lines chosen by place and values taken from another file: ``-r``, ``-t``, ``-R``, ``-T``, ``bcftools sort`` and ``annotate``.

The harness finds the overlaps of regions and lines itself, and joins the values of overlapping regions in Python.
"""

import statistics

import bcfgen as bg

from biofuzz import harness

MODES = ["regions", "table", "variants", "sort", "remove"]
WHY = "Annotations tell which genes and known variants a line belongs to. A wrong or missing one changes how a variant is judged."


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return
    p, rng = bg.start(data[:-1])
    mode = MODES[data[-1] % len(MODES)] if data else MODES[0]
    seqs = bg.genome(rng, 200, ("chr1", "chr2", "chr10")[:p.int(1, 3)])
    kinds = p.pick([["snp"], ["snp", "del", "ins"], ["snp", "mnp", "del", "ins"]])
    v = bg.Variants({n: len(s) for n, s in seqs.items()}, ["S1", "S2"][:p.int(1, 2)], bg.draw_sites(p, rng, seqs, kinds, p.int(3, 14), p.pick([1, 1, 3])))
    if not v.records:
        return
    v.format["GT"] = bg.FORMAT["GT"]
    bg.add_genotypes(rng, v.records, len(v.samples))
    harness.note("mode", mode)
    harness.feature("annotate", mode, len(seqs), len(kinds))
    with bg.Folder() as folder:
        {"regions": regions, "table": table, "variants": variants, "sort": sort, "remove": remove}[mode](p, rng, folder, v, seqs)


def intervals(rng, seqs, count: int) -> list[tuple[str, int, int]]:
    """Regions (from 1, both ends included) in the order of the genome."""
    out = []
    for _ in range(count):
        name = rng.choice(list(seqs))
        a = rng.randint(1, 180)
        out.append((name, a, min(200, a + rng.choice([0, 1, rng.randint(0, 10), rng.randint(0, 60)]))))
    order = list(seqs)
    return sorted(set(out), key=lambda x: (order.index(x[0]), x[1], x[2]))


def touches(r: bg.Record, region, how: int) -> bool:
    name, a, b = region
    if r.chrom != name:
        return False
    if how == 0:
        return a <= r.pos <= b
    if how == 1:
        return r.pos <= b and r.end >= a
    return changed(r)[0] <= b and changed(r)[1] >= a


def changed(r: bg.Record) -> tuple[int, int]:
    """The reference bases that an insertion, a deletion or a substitution with one ALT allele touches."""
    alt = r.alts[0]
    if len(alt) == len(r.ref):
        return r.pos, r.end
    return (r.pos + 1, r.end) if len(alt) < len(r.ref) else (r.pos, r.pos)


def regions(p, rng, folder, v, seqs) -> None:
    how = p.pick([1, 0, 2])
    if how == 2:  # which bases a line with several alleles or an insertion touches is a matter of definition
        v.records = [r for r in v.records if len(r.alts) == 1 and len(r.alts[0]) <= len(r.ref)]
    if not v.records:
        return
    option = p.pick(["-r", "-R", "-t", "-T"])
    chosen = intervals(rng, seqs, p.int(1, 5))
    bed = option in "-R-T" and p.bool()
    if option in ("-R", "-T"):
        value = folder.write("regions.bed" if bed else "regions.txt", "".join(f"{c}\t{a - bed}\t{b}\n" for c, a, b in chosen))
    else:
        value = ",".join(f"{c}:{a}-{b}" if b > a or rng.random() < 0.5 else f"{c}:{a}" for c, a, b in chosen)
    invert = option in ("-t", "-T") and p.pick([False, False, True])
    harness.note("option", f"{option} {'^' if invert else ''}{value}, overlap mode {how}")
    source = folder.indexed("in.bcf" if p.bool() else "in.vcf.gz", v, "b" if p.bool() else "z")
    out = folder.run("query", option, ("^" if invert else "") + value, "--regions-overlap" if option in ("-r", "-R") else "--targets-overlap", how, "-f", "%ID\\n", source)
    want = [r.id for r in v.records if any(touches(r, x, how) for x in chosen) != invert]
    got = out.split()
    folder.check(sorted(got) == sorted(want), f"bcftools query {option} prints the wrong lines", check=f"regions: lines of {'-r and -R' if option in ('-r', '-R') else '-t and -T'}",
                 expected=want, got=got, why="A region query decides which variants a study looks at. A lost one is not reported.")


LOGIC = {"first": lambda x: x[0], "append": ",".join, "unique": lambda x: ",".join(dict.fromkeys(x)), "sum": lambda x: str(sum(map(int, x))), "min": lambda x: str(min(map(int, x))),
         "max": lambda x: str(max(map(int, x))), "avg": lambda x: statistics.fmean(map(int, x))}


def table(p, rng, folder, v, seqs) -> None:
    logic = harness.setting("--merge-logic", p.pick(list(LOGIC)), "first")
    number, kind = (".", "String") if logic in ("append", "unique") else ("1", "Float" if logic == "avg" else "Integer")
    bed = p.bool()
    places = intervals(rng, seqs, p.int(2, 12))
    if logic == "first":  # which of two regions with one start comes first is a matter of definition
        places = list({x[:2]: x for x in places}.values())
    rows = [(c, a, b, str(rng.randint(0, 40)) if number == "1" else rng.choice(bg.WORDS)) for c, a, b in places]
    name = "ann.bed.gz" if bed else "ann.txt.gz"
    folder.table(name, [(c, a - bed, b, x) for c, a, b, x in rows], bed)
    folder.write("header.txt", f'##INFO=<ID=ANN,Number={number},Type={kind},Description="From the table">\n')
    folder.write("in.vcf", v.text())
    out = folder.run("annotate", "--no-version", "-a", name, "-c", "CHROM,FROM,TO,ANN", "-h", "header.txt", "-l", f"ANN:{logic}", "in.vcf")
    got = [[r.id, r.info.get("ANN", ".")] for r in bg.read(out).records]
    want = [[r.id, LOGIC[logic](x) if x else "."] for r in v.records for x in [[t[3] for t in rows if touches(r, t[:3], 1)]]]
    if logic == "avg":
        got = [[a, bg.number(b)] for a, b in got]
        want = [[a, None if b == "." else b] for a, b in want]
    if logic in ("append", "unique"):  # the order of the values does not matter
        got, want = ([[a, sorted(b.split(","))] for a, b in x] for x in (got, want))
    folder.check(len(got) == len(want) and all(a[0] == b[0] and (bg.close(a[1], b[1]) if logic == "avg" else a[1] == b[1]) for a, b in zip(got, want)), f"bcftools annotate -l ANN:{logic} writes the wrong value", check="annotate: values of a table",
                 expected=want, got=got, why=WHY, show=bg.ROWS)


def variants(p, rng, folder, v, seqs) -> None:
    """Values from a second VCF that has some of the same variants, with the ALT alleles in another order."""
    source = bg.Variants(v.contigs, v.samples, [])
    for r in v.records:
        if rng.random() < 0.7:
            alts = list(r.alts)
            rng.shuffle(alts)
            if len(alts) > 1 and rng.random() < 0.3:
                alts.pop()
            source.records.append(bg.Record(r.chrom, r.pos, f"rs{len(source.records) + 1}", r.ref, alts, str(rng.randint(1, 90))))
    if not source.records:
        return
    bg.add_info(rng, source, ["AF", "ADT", "NS"], p.pick([0, 0.2]))
    source.format["GT"] = bg.FORMAT["GT"]
    bg.add_genotypes(rng, source.records, len(source.samples))
    bg.add_info(rng, v, ["NS"], 0.5)
    file = folder.indexed("ann.vcf.gz", source)
    target = folder.indexed("in.vcf.gz", v)
    sign = harness.setting("NS", p.pick(["", "+"]), "")
    out = folder.run("annotate", "--no-version", "-a", file, "-c", f"ID,INFO/AF,INFO/ADT,{sign}INFO/NS", target)
    known = {(r.chrom, r.pos): r for r in source.records}
    for old, new in zip(v.records, bg.read(out).records):
        s = known.get((old.chrom, old.pos))
        want = {"ID": old.id, "NS": old.info.get("NS"), "AF": None, "ADT": None}
        if s:
            want["ID"] = s.id
            theirs = s.info.get("NS")
            if theirs and (sign == "" or (sign == "+" and want["NS"] is None)):
                want["NS"] = theirs
            if "AF" in s.info:
                by = dict(zip(s.alts, s.info["AF"].split(",")))
                want["AF"] = ",".join(by.get(a, ".") for a in old.alts)
            if "ADT" in s.info:
                by = dict(zip(s.alleles, s.info["ADT"].split(",")))
                want["ADT"] = ",".join(by.get(a, ".") for a in old.alleles)
        got = {"ID": new.id, **{t: new.info.get(t) for t in ("NS", "AF", "ADT")}}
        folder.check(got == want, f"bcftools annotate writes the wrong values at {old.chrom}:{old.pos} {old.ref}>{','.join(old.alts)}", check="annotate: values of a VCF",
                     expected=want, got=got, why=WHY, show=bg.ROWS)


def sort(p, rng, folder, v, seqs) -> None:
    mixed = list(v.records)
    rng.shuffle(mixed)
    bg.add_info(rng, v, ["DP", "CLASS"])
    folder.write("in.vcf", bg.Variants(v.contigs, v.samples, mixed, v.info, v.format).text())
    out = folder.run("sort", "-O", p.pick("vv"), *(["-m", "1k"] if p.bool() else []), "in.vcf")
    want = [r.text().split("\t") for r in v.records]
    folder.check(bg.rows(out) == want, "bcftools sort does not give the lines in the order of the genome", check="sort: lines", expected=want, got=bg.rows(out), why="Later steps read a sorted file by place.", show=bg.ROWS)


def remove(p, rng, folder, v, seqs) -> None:
    tags, formats = ["DP", "AF", "DB", "CLASS"], ["DP", "AD", "PL"]
    bg.add_info(rng, v, tags, 0.2)
    bg.add_format(rng, v, formats, 0.2)
    gone = [t for t in tags if p.bool()]
    lost = [t for t in formats if p.bool()]
    if not gone and not lost:
        return
    keep = harness.setting("^", p.bool(), False)  # name the tags to keep instead
    names = [f"INFO/{t}" for t in gone] + [f"FORMAT/{t}" for t in lost]
    if keep:
        parts = [[f"INFO/{t}" for t in tags if t not in gone], ["FORMAT/GT", *(f"FORMAT/{t}" for t in formats if t not in lost)]]
        names = ["^" + ",".join(x) for x in parts if x]
        if not parts[0]:
            names.append("INFO")
    same_name = keep and "DP" in gone and "DP" not in lost  # INFO/DP goes, FORMAT/DP stays
    if same_name and gone == ["DP"] and not lost:
        return  # the same bug as below stops bcftools with a message
    folder.write("in.vcf", v.text())
    out = folder.run("annotate", "--no-version", "-x", ",".join(names), "--set-id", "%CHROM\\_%POS\\_%REF\\_%FIRST_ALT", "in.vcf")
    want = []
    for r in v.records:
        new = bg.Record(r.chrom, r.pos, f"{r.chrom}_{r.pos}_{r.ref}_{r.alts[0]}", r.ref, r.alts, r.qual, r.filter, {k: x for k, x in r.info.items() if k not in gone},
                        [{k: x for k, x in s.items() if k not in lost} for s in r.samples])
        want.append(new.text().split("\t"))
    folder.check(bg.rows(out) == want, f"bcftools annotate -x {','.join(names)} changes something else", check="annotate: INFO tag with the name of a kept FORMAT tag" if same_name else "annotate: removed tags", expected=want, got=bg.rows(out), why=WHY, show=bg.ROWS)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: [x + bytes([m]) for m in range(len(MODES)) for x in harness.mode_seeds(1, per=4)])
