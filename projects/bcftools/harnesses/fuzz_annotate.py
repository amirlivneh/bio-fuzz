#!/usr/bin/env python3
"""Fuzz lines chosen by place and values taken from another file: ``-r``, ``-t``, ``-R``, ``-T``, ``bcftools sort`` and ``annotate``.

The harness finds the overlaps of regions and lines itself, and joins the values of overlapping regions in Python.
"""

import statistics

import bcfgen as bg

from biofuzz import harness

MODES = ["regions", "table", "variants", "sort", "remove", "formats", "alleles", "rename", "marks", "matches", "every"]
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
        {"regions": regions, "table": table, "variants": variants, "sort": sort, "remove": remove, "formats": formats, "alleles": alleles, "rename": rename, "marks": marks, "matches": matches,
         "every": every}[mode](p, rng, folder, v, seqs)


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


def named(r: bg.Record, s: dict, tag: str):
    """A value of a sample, named by allele instead of by number."""
    text = s.get(tag, ".")
    if set(text) <= set(".,"):
        return None
    if tag == "GT":
        calls = [None if c is None else r.alleles[c] for c in bg.genotype(text)]
        return calls if "|" in text else sorted(calls, key=str)
    if tag == "AD":
        return {a: x for a, x in zip(r.alleles, text.split(",")) if x != "."}
    if tag == "VF":
        return {a: bg.number(x) for a, x in zip(r.alts, text.split(",")) if x != "."}
    return text


def formats(p, rng, folder, v, seqs) -> None:
    """Values of samples from a second VCF, with the samples and the ALT alleles in another order."""
    names = list(v.samples)
    if others := p.bool():
        names = rng.sample([*v.samples, "X1"], p.int(2, 3) if len(names) > 1 else 2)
    if not set(names) & set(v.samples):
        return
    swapped = p.bool()
    source = bg.Variants(v.contigs, names, [])
    for r in v.records:
        if rng.random() < 0.7:
            alts = list(r.alts)
            if swapped:
                rng.shuffle(alts)
            source.records.append(bg.Record(r.chrom, r.pos, ".", r.ref, alts))
    if not source.records:
        return
    tags = ["DP", "AD", "FT", "VF"]
    source.format["GT"] = bg.FORMAT["GT"]
    bg.add_genotypes(rng, source.records, len(names), phased=p.pick([0, 0.5]))
    sign = harness.setting("-c", p.pick(["", "", "+", "-"]), "")
    bg.add_format(rng, source, tags, p.pick([0, 0.3]) if sign != "-" else 0)  # the manual does not say what -TAG does with a missing value
    bg.add_format(rng, v, tags if p.bool() else ["DP"], p.pick([0, 0.3]))
    chosen = [t for t in ["GT", *tags] if p.bool()] or ["DP"]
    if sign == "-":
        chosen = [t for t in chosen if t in v.format]
    if not chosen:
        return
    a, b = folder.indexed("ann.vcf.gz", source), folder.indexed("in.vcf.gz", v)
    out = folder.run("annotate", "--no-version", "-a", a, "-c", ",".join(f"{sign}FMT/{t}" for t in chosen), b, refusal=None, dies=True)
    vectors = bool({"VF"} & set(chosen)) or "AD" in chosen and any(x.alts != r.alts for x in source.records for r in v.records if (r.chrom, r.pos) == (x.chrom, x.pos))
    mixed_up = "annotate: values of alleles with other samples"  # wrong values and crashes have one cause
    folder.check(out is not None, "bcftools annotate dies while it copies values of samples", check=mixed_up if vectors and others else "annotate: crash with values of samples", expected=0,
                 got=[folder.returncode, folder.stderr.strip()[-200:]], why="The memory of the program is damaged, so a run that does not stop can give wrong values.")
    known = {(r.chrom, r.pos): r for r in source.records}
    for old, new in zip(v.records, bg.read(out).records):
        s = known.get((old.chrom, old.pos))
        for i, name in enumerate(v.samples):
            want = {t: named(old, old.samples[i], t) for t in chosen}
            if s and name in names:
                for t in chosen:
                    theirs = named(s, s.samples[names.index(name)], t)
                    if theirs is not None and (sign == "" or (want[t] is None) == (sign == "+")):
                        want[t] = theirs
            got = {t: named(new, new.samples[i], t) for t in chosen}
            for t in chosen:
                check = f"annotate: {t} of a sample"
                if t == "VF" or s and t in ("AD", "GT") and s.alts != old.alts:
                    check = "annotate: GT with the alleles in another order" if t == "GT" else mixed_up if others else "annotate: missing values of alleles, or +TAG"
                folder.check(got[t] == want[t], f"bcftools annotate gives sample {name} the wrong {t} at {old.chrom}:{old.pos} {old.ref}>{','.join(old.alts)}", check=check,
                             expected=want[t], got=got[t], why="The values of a sample must come from the same sample and the same allele.", show=bg.ROWS)


def alleles(p, rng, folder, v, seqs) -> None:
    """A table that names REF and ALT: a value belongs to one allele."""
    rows, by = [], {}
    for r in v.records:
        for a in r.alts:
            if rng.random() < 0.6:
                by[r.chrom, r.pos, a] = (str(rng.randint(0, 99)), rng.choice(bg.WORDS))
                rows.append((r.chrom, r.pos, r.ref, a, *by[r.chrom, r.pos, a]))
        if rng.random() < 0.3:
            rows.append((r.chrom, r.pos, r.ref, r.ref + "TTTTTTTT", "1000", "wrong"))  # an allele that the file does not have
    if not rows:
        return
    folder.write("ann.txt", "".join("\t".join(map(str, r)) + "\n" for r in rows))
    for command in (["bgzip", "-f", "ann.txt"], ["tabix", "-s1", "-b2", "-e2", "ann.txt.gz"]):
        bg.subprocess.run(command, cwd=folder.path, env=bg.ENV, check=True, timeout=60)
        folder.steps.append(f"subprocess.run({command!r}, check=True)")
    folder.write("header.txt", '##INFO=<ID=NUM,Number=A,Type=Integer,Description="n">\n##INFO=<ID=TXT,Number=A,Type=String,Description="t">\n')
    folder.write("in.vcf", v.text())
    out = folder.run("annotate", "--no-version", "-a", "ann.txt.gz", "-c", "CHROM,POS,REF,ALT,NUM,TXT", "-h", "header.txt", "in.vcf")
    for old, new in zip(v.records, bg.read(out).records):
        values = [by.get((old.chrom, old.pos, a), (".", ".")) for a in old.alts]
        want = {t: [x[k] for x in values] for k, t in enumerate(("NUM", "TXT"))}
        got = {t: new.info[t].split(",") if t in new.info else ["."] * len(old.alts) for t in ("NUM", "TXT")}
        for t, kind in (("NUM", "numbers"), ("TXT", "text")):
            folder.check(got[t] == want[t], f"bcftools annotate gives an allele at {old.chrom}:{old.pos} {old.ref}>{','.join(old.alts)} the wrong value", check=f"annotate: {kind} of alleles in a table", expected=want[t], got=got[t], why=WHY, show=bg.ROWS)


def rename(p, rng, folder, v, seqs) -> None:
    """New names for tags and chromosomes: everything else stays."""
    bg.add_info(rng, v, ["DP", "AF", "DB", "CLASS"], 0.2)
    bg.add_format(rng, v, ["DP", "AD"], 0.2)
    v.filters = ["q10", "s50"]
    for r in v.records:
        r.filter = rng.choice(["PASS", "q10", "s50", "q10;s50"])
    maps = {"INFO": {t: f"{t}x" for t in v.info if p.bool()}, "FORMAT": {t: f"{t}y" for t in v.format if t != "GT" and p.bool()}, "FILTER": {t: f"{t}z" for t in v.filters if p.bool()}}
    if p.bool() and {"q10", "s50"} & set(maps["FILTER"]) == set():
        maps["FILTER"] = {}
    names = dict(zip(v.contigs, ["1", "two", "chr1"])) if p.bool() else {}
    if "chr1" in names.values() and len(names) < 3:
        return
    options = []
    if any(maps.values()):
        options += ["--rename-annots", folder.write("tags.txt", "".join(f"{kind}/{a}\t{b}\n" for kind, m in maps.items() for a, b in m.items()))]
    if names:
        options += ["--rename-chrs", folder.write("chrs.txt", "".join(f"{a}\t{b}\n" for a, b in names.items()))]
    if not options:
        return
    folder.write("in.vcf", v.text())
    out = folder.run("annotate", "--no-version", *options, "in.vcf")
    want = []
    for r in v.records:
        flt = ";".join(maps["FILTER"].get(x, x) for x in r.filter.split(";"))
        want.append(bg.Record(names.get(r.chrom, r.chrom), r.pos, r.id, r.ref, r.alts, r.qual, flt, {maps["INFO"].get(k, k): x for k, x in r.info.items()},
                              [{maps["FORMAT"].get(k, k): x for k, x in s.items()} for s in r.samples]).text().split("\t"))
    folder.check(bg.rows(out) == want, "bcftools annotate does more or less than to rename", check="annotate: renamed tags and chromosomes", expected=want, got=bg.rows(out), why=WHY, show=bg.ROWS)
    heads = {k: {names.get(a, a) if k == "contigs" else maps[k.upper()].get(a, a) for a in getattr(v, k)} for k in ("info", "format", "contigs")}
    got = {k: set(getattr(bg.read(out), k)) for k in heads}
    folder.check(got == heads, "bcftools annotate leaves the header with the wrong names", check="annotate: renamed header", expected={k: sorted(x) for k, x in heads.items()}, got={k: sorted(x) for k, x in got.items()}, why=WHY)


def marks(p, rng, folder, v, seqs) -> None:
    """``-m`` marks the lines that a list has, or does not have, and ``--min-overlap`` asks for a part of the region."""
    places = intervals(rng, seqs, p.int(1, 8))
    bed = p.bool()
    name = "ann.bed.gz" if bed else "ann.txt.gz"
    folder.table(name, [(c, a - bed, b) for c, a, b in places], bed)
    folder.write("in.vcf", v.text())
    sign = harness.setting("-m", p.pick(["+", "-"]), "+")
    least = p.pick([None, "0.5", ":0.5", "0.5:0.5", "1:"]) if p.bool() else None
    harness.note("--min-overlap", least)
    out = folder.run("annotate", "--no-version", "-a", name, "-c", "CHROM,BEG,END", "-m", f"{sign}LISTED", *(["--min-overlap", least] if least else []), "in.vcf")
    first, second = [float(x or 0) for x in ((least or "") + ":").split(":")[:2]]

    def listed(r) -> bool:
        for c, a, b in places:
            shared = min(r.end, b) - max(r.pos, a) + 1
            if c == r.chrom and shared > 0 and shared >= first * (b - a + 1) and shared >= second * len(r.ref):
                return True
        return False

    got = [[r.id, "LISTED" in r.info] for r in bg.read(out).records]
    want = [[r.id, listed(r) == (sign == "+")] for r in v.records]
    folder.check(got == want, "bcftools annotate -m marks the wrong lines", check="annotate: marked lines" + (" with --min-overlap" if least else ""), expected=want, got=got, why=WHY, show=bg.ROWS)


def matches(p, rng, folder, v, seqs) -> None:
    """A condition that compares a value of the line with one of the table: ``-i 'CLASS={STR}'``."""
    v.info["CLASS"], v.info["NS"] = ("1", "String"), ("1", "Integer")
    rows = []
    for r in v.records:
        if rng.random() < 0.9:
            r.info.update(CLASS=rng.choice(bg.WORDS[:3]), NS=str(rng.randint(0, 20)))
        for _ in range(rng.choice([0, 1, 1, 2]) if rng.random() < 0.9 else 0):
            if not any(x[:2] == (r.chrom, r.pos) for x in rows):  # several lines at one place are a matter of definition
                rows.append((r.chrom, r.pos, rng.choice(bg.WORDS[:3]), rng.randint(0, 20), f"s{len(rows)}"))
    if not rows:
        return
    folder.write("ann.txt", "".join("\t".join(map(str, r)) + "\n" for r in rows))
    for command in (["bgzip", "-f", "ann.txt"], ["tabix", "-s1", "-b2", "-e2", "ann.txt.gz"]):
        bg.subprocess.run(command, cwd=folder.path, env=bg.ENV, check=True, timeout=60)
        folder.steps.append(f"subprocess.run({command!r}, check=True)")
    folder.write("header.txt", '##INFO=<ID=SCORE,Number=1,Type=String,Description="s">\n')
    folder.write("in.vcf", v.text())
    text = p.pick(["CLASS={WORD}", "NS>{INT}", "NS<={INT}", "NS={INT}"])
    word = "WORD" in text
    text = text.replace("WORD", "STR")
    columns = "CHROM,POS,~STR,-,SCORE" if word else "CHROM,POS,-,~INT,SCORE"
    harness.note("-i", text)
    out = folder.run("annotate", "--no-version", "-a", "ann.txt.gz", "-c", columns, "-h", "header.txt", "-i", text, "-k", "in.vcf")
    ok = {"CLASS={STR}": lambda r, x: r.info.get("CLASS") == x[2], "NS>{INT}": lambda r, x: "NS" in r.info and int(r.info["NS"]) > x[3], "NS<={INT}": lambda r, x: "NS" in r.info and int(r.info["NS"]) <= x[3],
          "NS={INT}": lambda r, x: "NS" in r.info and int(r.info["NS"]) == x[3]}[text]
    want = [[r.id, next((x[4] for x in rows if x[:2] == (r.chrom, r.pos) and ok(r, x)), None)] for r in v.records]
    got = [[r.id, r.info.get("SCORE")] for r in bg.read(out).records]
    folder.check(got == want, f"bcftools annotate -i '{text}' gives the value to the wrong lines", check="annotate: condition with a value of the table", expected=want, got=got, why=WHY, show=bg.ROWS)


def every(p, rng, folder, v, seqs) -> None:
    """All INFO tags of a second VCF, all but one, one under a new name, and QUAL and FILTER."""
    source = bg.Variants(v.contigs, [], [bg.Record(r.chrom, r.pos, ".", r.ref, list(r.alts), str(rng.randint(1, 90)), rng.choice(["PASS", "q10", "s50", "q10;s50"])) for r in v.records if rng.random() < 0.7], filters=["q10", "s50"])
    if not source.records:
        return
    bg.add_info(rng, source, ["DP", "AF", "DB", "CLASS", "ADT"], p.pick([0, 0.2]))
    bg.add_info(rng, v, ["DP", "CLASS"], 0.3)
    for r in v.records:
        r.qual = str(rng.randint(100, 200))
    how = p.pick(["INFO", "^INFO/DP", "new name", "QUAL,FILTER"])
    harness.note("-c", how)
    a, b = folder.indexed("ann.vcf.gz", source), folder.indexed("in.vcf.gz", v)
    out = folder.run("annotate", "--no-version", "-a", a, "-c", "INFO/NEW:=INFO/DP" if how == "new name" else how, b)
    known = {(r.chrom, r.pos): r for r in source.records}
    for old, new in zip(v.records, bg.read(out).records):
        s = known.get((old.chrom, old.pos))
        want = {**old.info, "QUAL": old.qual, "FILTER": old.filter}
        if s and how == "INFO":
            want.update(s.info)
        elif s and how == "^INFO/DP":
            want.update({k: x for k, x in s.info.items() if k != "DP"})
        elif s and how == "new name":
            want.update({"NEW": s.info["DP"]} if "DP" in s.info else {})
        elif s and how == "QUAL,FILTER":
            want.update(QUAL=s.qual, FILTER=s.filter)
        got = {**new.info, "QUAL": new.qual, "FILTER": new.filter}
        folder.check(got == want, f"bcftools annotate -c {how} writes the wrong values at {old.chrom}:{old.pos}", check=f"annotate: {how}", expected=want, got=got, why=WHY, show=bg.ROWS)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: [x + bytes([m]) for m in range(len(MODES)) for x in harness.mode_seeds(1, per=4)])
