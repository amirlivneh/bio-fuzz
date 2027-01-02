#!/usr/bin/env python3
"""Fuzz the filtering expressions of bcftools (``view -i``, ``query -i``, ``filter -s``) vs the same conditions calculated in Python.

Expressions compare columns, INFO and FORMAT values, genotypes, counts and functions over samples, joined with ``&&``, ``||``, ``&`` and
``|``. ``-e`` must drop exactly the lines that ``-i`` keeps.
"""

import math
import operator
import statistics

import bcfgen as bg

from biofuzz import harness

MODES = ["sites", "samples", "functions", "soft", "genotypes", "statistics", "strings", "chosen", "mixed"]
WHY = "Filters decide which variants a study or a clinic looks at. A wrong one drops a real variant or keeps a bad one, without a message."
OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le, "=": operator.eq, "==": operator.eq}


def compare(op, a, b) -> bool:
    return a is not None and OPS[op](a, b)


def ints(text: str) -> list[int | None]:
    return [None if x == "." else int(x) for x in text.split(",")]


def genotype_class(name: str, calls) -> bool:
    known = [c for c in calls if c is not None]
    if name == "mis":
        return len(known) < len(calls)
    if len(known) < len(calls):
        return False
    alt = [c > 0 for c in calls]
    return {"ref": not any(alt), "alt": any(alt), "het": len(calls) > 1 and len(set(calls)) > 1, "hom": len(set(calls)) == 1 and len(calls) > 1, "hap": len(calls) == 1,
            "RR": len(calls) == 2 and not any(alt), "RA": sum(alt) == 1 and len(calls) == 2, "AA": all(alt) and len(set(calls)) == 1 and len(calls) == 2,
            "aA": all(alt) and len(set(calls)) == 2}[name]


def kind_of(ref: str, alt: str) -> str:
    while len(ref) > 1 and len(alt) > 1 and ref[-1] == alt[-1]:
        ref, alt = ref[:-1], alt[:-1]
    while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
        ref, alt = ref[1:], alt[1:]
    return ("snp" if len(ref) == 1 else "mnp") if len(ref) == len(alt) else "indel"


def site_atom(rng):
    """An expression about a line, and the function that calculates it."""
    op = rng.choice(list(OPS))
    n = rng.choice([0, rng.randint(0, 60), rng.randint(0, 250)])
    share = rng.choice([0, 0.5, 1, rng.randint(1, 999) / 1000])
    counts = lambda r: [sum(c == a for s in r.samples for c in bg.genotype(s["GT"])) for a in range(len(r.alleles))]  # noqa: E731
    return rng.choice([
        (f"QUAL{op}{n}", lambda r: compare(op, bg.number(r.qual), n)),
        (f"POS{op}{n}", lambda r: OPS[op](r.pos, n)),
        (f"INFO/DP{op}{n}", lambda r: compare(op, bg.number(r.info.get("DP", ".")), n)),
        (f"INFO/ADT[*]{op}{n}", lambda r: any(compare(op, x, n) for x in ints(r.info.get("ADT", ".")))),
        (f"INFO/ADT[1]{op}{n}", lambda r: "ADT" in r.info and compare(op, ints(r.info["ADT"])[1], n)),
        (f"SUM(INFO/ADT){op}{n}", lambda r: "ADT" in r.info and OPS[op](sum(ints(r.info["ADT"])), n)),
        ("DB=1", lambda r: "DB" in r.info),
        ("DB=0", lambda r: "DB" not in r.info),
        ('TYPE="snp"', lambda r: all(kind_of(r.ref, a) == "snp" for a in r.alts)),
        ('TYPE~"indel"', lambda r: any(kind_of(r.ref, a) == "indel" for a in r.alts)),
        ('TYPE!~"snp"', lambda r: not any(kind_of(r.ref, a) == "snp" for a in r.alts)),
        ('FILTER="PASS"', lambda r: r.filter == "PASS"),
        ('FILTER="q10"', lambda r: r.filter == "q10"),
        ('FILTER~"q10"', lambda r: "q10" in r.filter.split(";")),
        ('FILTER!~"q10"', lambda r: "q10" not in r.filter.split(";")),
        ('FILTER="s50;q10"', lambda r: set(r.filter.split(";")) == {"q10", "s50"}),
        ('ID="v2"', lambda r: r.id == "v2"),
        ('ID!="v2"', lambda r: r.id != "v2"),
        (f"N_ALT{op}2", lambda r: OPS[op](len(r.alts), 2)),
        (f"ILEN[0]{op}{n % 4}", lambda r: OPS[op](len(r.alts[0]) - len(r.ref), n % 4)),
        (f"ILEN{op}{n % 4}", lambda r: any(OPS[op](len(a) - len(r.ref), n % 4) for a in r.alts)),
        (f"AC[0]{op}{n % 6}", lambda r: sum(counts(r)) > 0 and OPS[op](counts(r)[1], n % 6)),
        (f"AN{op}{n % 9}", lambda r: OPS[op](sum(counts(r)), n % 9)),
        (f"INFO/AF[*]{op}{share:g}", lambda r: "AF" in r.info and any(OPS[op](bg.number(x), share) for x in r.info["AF"].split(","))),
        (f"N_MISSING{op}{n % 3}", lambda r: OPS[op](sum(None in bg.genotype(s["GT"]) for s in r.samples), n % 3)),
        (f"INFO/DP+QUAL{op}{2 * n}", lambda r: "DP" in r.info and r.qual != "." and OPS[op](float(r.info["DP"]) + float(r.qual), 2 * n)),
        (f'COUNT(GT="het"){op}{n % 4}', lambda r: OPS[op](sum(genotype_class("het", bg.genotype(s["GT"])) for s in r.samples), n % 4)),
        (f"N_PASS(GQ{op}{n}){op}{n % 4}", lambda r: OPS[op](sum(compare(op, bg.number(s["GQ"]), n) for s in r.samples), n % 4)),
        (f"F_PASS(GQ{op}{n})>0.5", lambda r: sum(compare(op, bg.number(s["GQ"]), n) for s in r.samples) / len(r.samples) > 0.5),
    ])


def sample_atom(rng):
    """An expression about each sample, and the function that calculates it for one of them."""
    op = rng.choice(list(OPS))
    n = rng.choice([0, rng.randint(0, 60), rng.randint(0, 250)])
    name = rng.choice(["ref", "alt", "mis", "hom", "het", "hap", "RR", "RA", "AA", "aA"])
    return rng.choice([
        (f"FMT/DP{op}{n}", lambda s: compare(op, bg.number(s["DP"]), n)),
        (f"GQ{op}{n}", lambda s: compare(op, bg.number(s["GQ"]), n)),
        (f"AD[:1]{op}{n}", lambda s: s["AD"] != "." and compare(op, ints(s["AD"])[1], n)),
        (f"AD[:0]{op}{n}", lambda s: s["AD"] != "." and compare(op, ints(s["AD"])[0], n)),
        (f"sSUM(AD){op}{n}", lambda s: s["AD"] != "." and OPS[op](sum(ints(s["AD"])), n)),
        (f"sMAX(AD){op}{n}", lambda s: s["AD"] != "." and OPS[op](max(ints(s["AD"])), n)),
        (f'GT="{name}"', lambda s: genotype_class(name, bg.genotype(s["GT"]))),
        (f'GT="{name}"', lambda s: genotype_class(name, bg.genotype(s["GT"]))),
        (f"FMT/DP+GQ{op}{2 * n}", lambda s: "." not in (s["DP"], s["GQ"]) and OPS[op](int(s["DP"]) + int(s["GQ"]), 2 * n)),
    ])


def per_sample(rng):
    """One or two conditions that the same sample must meet."""
    a, f = sample_atom(rng)
    if rng.random() < 0.4:
        return a, f
    b, g = sample_atom(rng)
    if rng.random() < 0.5:
        return f"({a} & {b})", lambda s: f(s) and g(s)
    return f"({a} | {b})", lambda s: f(s) or g(s)


def site_expression(rng, depth: int = 2):
    if depth == 0 or rng.random() < 0.3:
        if rng.random() < 0.6:
            return site_atom(rng)
        text, f = per_sample(rng)
        return text, lambda r: any(f(s) for s in r.samples)
    (a, f), (b, g) = site_expression(rng, depth - 1), site_expression(rng, depth - 1)
    if rng.random() < 0.5:
        return f"({a} && {b})", lambda r: f(r) and g(r)
    return f"({a} || {b})", lambda r: f(r) or g(r)


FUNCTIONS = {"MAX": max, "MIN": min, "MEAN": statistics.fmean, "MEDIAN": statistics.median, "SUM": sum}


SPREAD = {**FUNCTIONS, "STDEV": statistics.pstdev, "AVG": statistics.fmean}
STRINGS = ["low", "mid", "high", "exon", "intron", "Exon2"]


def binomial(a: int, b: int) -> float | None:
    """The two-sided test of ``a`` and ``b`` reads when both are equally likely."""
    n = a + b
    if not n:
        return None
    return 1.0 if a == b else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


def fisher(a: int, b: int, c: int, d: int) -> float:
    """The two-sided exact test of a table: the sum of the tables that are not more likely."""
    rows, first, n = a + b, a + c, a + b + c + d
    chance = lambda k: math.comb(first, k) * math.comb(n - first, rows - k) / math.comb(n, rows)  # noqa: E731
    mine = chance(a)
    return min(1.0, sum(x for k in range(max(0, rows + first - n), min(rows, first) + 1) if (x := chance(k)) <= mine * (1 + 1e-7)))


ABSENT = "filter: part of a tag that a line does not have"


def absent(v) -> bool:
    """Whether a line has no AD values at all."""
    return any(all(s["AD"] == "." for s in r.samples) for r in v.records)


def numbers(p, rng, folder, v, source) -> None:
    """The functions over a list of values, for a line and for each sample, as ``query`` prints them."""
    name = p.pick(list(SPREAD))
    f = lambda text: None if text == "." else float(SPREAD[name](ints(text)))  # noqa: E731
    each = {  # an expression about each sample
        f"s{name}(FMT/AD)": lambda r, s: f(s["AD"]),
        "binom(FMT/AD)": lambda r, s: reads_of(s, "AD", binomial),
        "binom(FMT/AD[:0],FMT/AD[:1])": lambda r, s: None if s["AD"] == "." else binomial(*ints(s["AD"])[:2]),
        "fisher(FMT/ADF,FMT/ADR)": lambda r, s: reads_of(s, "ADF", lambda a, b: reads_of(s, "ADR", lambda c, d: fisher(a, b, c, d))),
        "fisher(FMT/ADF[:0,1],FMT/ADR[:0,1])": lambda r, s: None if "." in (s["ADF"], s["ADR"]) else fisher(*ints(s["ADF"])[:2], *ints(s["ADR"])[:2]),
        "fisher(FMT/DP4)": lambda r, s: None if s["DP4"] == "." else fisher(*ints(s["DP4"])),
        "abs(FMT/DP-FMT/GQ)": lambda r, s: None if "." in (s["DP"], s["GQ"]) else abs(int(s["DP"]) - int(s["GQ"])),
    }
    whole = {  # an expression about the line
        f"{name}(INFO/ADT)": lambda r: f(r.info.get("ADT", ".")),
        f"{name}(FMT/DP)": lambda r: f(",".join(s["DP"] for s in r.samples if s["DP"] != ".") or "."),
        f"{name}(s{name}(FMT/AD))": lambda r: None if all(s["AD"] == "." for s in r.samples) else float(SPREAD[name]([f(s["AD"]) for s in r.samples if s["AD"] != "."])),
        "binom(INFO/ADT[0],INFO/ADT[1])": lambda r: binomial(*ints(r.info["ADT"])[:2]) if "ADT" in r.info else None,
        "fisher(INFO/DP4)": lambda r: fisher(*ints(r.info["DP4"])) if "DP4" in r.info else None,
        "strlen(REF)": lambda r: len(r.ref),
        "strlen(ALT[0])": lambda r: len(r.alts[0]),
        "abs(INFO/DP-QUAL)": lambda r: abs(int(r.info["DP"]) - float(r.qual)) if "DP" in r.info and r.qual != "." else None,
    }
    for tag in ("ADF", "ADR"):
        v.format[tag] = ("R", "Integer")
    v.format["DP4"] = v.info["DP4"] = ("4", "Integer")
    for r in v.records:
        four = lambda: ",".join(str(rng.choice([0, rng.randint(0, 9), rng.randint(0, 40)])) for _ in range(4))  # noqa: E731
        if rng.random() < 0.8:
            r.info["DP4"] = four()
        for s in r.samples:
            s.update({t: bg.value(rng, "R", "Integer", len(r.alts)) for t in ("ADF", "ADR")}, DP4=four())
    folder.write("in.vcf", v.text())
    text = p.pick([*each, *whole])
    harness.note("expression", text)
    harness.feature("statistics", text)
    want = [[r.id, [each[text](r, s) for s in r.samples] if text in each else [whole[text](r)]] for r in v.records]
    check = ABSENT if text == "binom(FMT/AD)" and absent(v) else f"filter: {text.replace(name, 'F')}"
    if "fisher" in text:  # query has no %fisher(), so the value is compared with a limit
        limit = rng.choice([0.01, 0.05, 0.3, 0.9])
        low = [[i, [x is not None and x < limit for x in xs]] for i, xs in want]
        if any(x is not None and abs(x - limit) < 1e-6 for _, xs in want for x in xs):
            return
        if text in each:
            out = folder.run("query", "-i", f"{text}<{limit}", "-f", "[%ID %SAMPLE\\n]", "in.vcf").splitlines()
            want = [f"{i} {n}" for i, xs in low for n, x in zip(v.samples, xs) if x]
        else:
            out = folder.run("query", "-i", f"{text}<{limit}", "-f", "%ID\\n", "in.vcf").splitlines()
            want = [i for i, xs in low if xs[0]]
        folder.check(out == want, f"{text}<{limit} selects the wrong lines or samples", check=check, expected=want, got=out, why=WHY, show="done.stdout.splitlines()")
        return
    out = folder.run("query", "-f", f"%ID[ %{text}]\\n" if text in each else f"%ID %{text}\\n", "in.vcf", refusal=None, dies=True)
    folder.check(out is not None, f"bcftools query cannot print %{text} when a line has no value", check="filter: query of a function without values", expected=want, got=folder.stderr.strip()[-200:], why=WHY)
    got = [[i, [None if x == "nan" else bg.number(x) for x in xs]] for i, *xs in (line.split() for line in out.splitlines())]
    folder.check(len(got) == len(want) and all(a[0] == b[0] and bg.close(a[1], b[1], 1e-3) for a, b in zip(got, want)), f"bcftools query prints a wrong %{text}", check=check, expected=want, got=got, why=WHY)


def reads_of(s: dict, tag: str, f):
    """``f`` of the reads of both alleles of the genotype."""
    calls = bg.genotype(s["GT"])
    if s[tag] == "." or None in calls or len(calls) != 2:
        return None
    reads = ints(s[tag])
    return f(reads[calls[0]], reads[calls[1]])


def string_atom(rng, folder, v):
    """An expression about text, and the function that calculates it."""
    a, b = rng.sample(STRINGS, 2)
    ids = rng.sample([r.id for r in v.records], rng.randint(1, len(v.records)))
    k = rng.randint(0, 1)
    words = lambda r: r.info["CLASS"].split(",") if "CLASS" in r.info else []  # noqa: E731
    base = rng.choice("ACGT")
    low = lambda x: x.lower()  # noqa: E731
    if rng.random() < 0.15:
        name = folder.write(f"ids{len(folder.steps)}.txt", "".join(x + "\n" for x in ids))
        return rng.choice([(f"ID=@{name}", lambda r: r.id in ids), (f"ID!=@{name}", lambda r: r.id not in ids)])
    return rng.choice([
        (f'INFO/CLASS="{a}"', lambda r: low(a) in map(low, words(r))),
        (f'INFO/CLASS="{a},{b}"', lambda r: any(low(w) in (low(a), low(b)) for w in words(r))),
        (f'INFO/CLASS[{k}]="{a}"', lambda r: [low(a)] == [low(w) for w in words(r)[k:k + 1]]),
        (f'INFO/CLASS~"{a[:2]}"', lambda r: any(a[:2] in w for w in words(r))),
        (f'INFO/CLASS~"{a[:2].upper()}[a-z]/i"', lambda r: any(low(a[:2]) in low(w)[:-1] for w in words(r))),
        (f'REF="{base}"', lambda r: r.ref == base),
        (f'REF!="{base}"', lambda r: r.ref != base),
        (f'ALT="{base}"', lambda r: base in r.alts),
        (f'ALT[0]="{base}"', lambda r: r.alts[0] == base),
        (f'REF~"^{base}"', lambda r: r.ref.startswith(base)),
        ('CHROM="chr1"', lambda r: True),
        (f'ID="{ids[0]}"', lambda r: r.id == ids[0]),
        (f'ID~"^v{ids[0][1]}"', lambda r: r.id.startswith("v" + ids[0][1])),
        ('INFO/DP="."', lambda r: "DP" not in r.info),
        ('INFO/DP!="."', lambda r: "DP" in r.info),
        ('INFO/CLASS="."', lambda r: "CLASS" not in r.info),
        ('QUAL="."', lambda r: r.qual == "."),
        (f'N_PASS(FT="{a}")>1', lambda r: sum(low(s["FT"]) == low(a) for s in r.samples) > 1),
        (f'FMT/FT="{a}"', lambda r: any(low(s["FT"]) == low(a) for s in r.samples)),
        (f'COUNT(FMT/FT~"{a[1:]}")=1', lambda r: sum(a[1:] in s["FT"] for s in r.samples) == 1),
    ])


def strings(p, rng, folder, v, source) -> None:
    v.info["CLASS"], v.format["FT"] = (".", "String"), ("1", "String")
    for r in v.records:
        if rng.random() < 0.8:
            r.info["CLASS"] = ",".join(rng.choice(STRINGS) for _ in range(rng.randint(1, 3)))
        for s in r.samples:
            s["FT"] = rng.choice(STRINGS)
    folder.write("in.vcf", v.text())
    text, f = string_atom(rng, folder, v)
    if rng.random() < 0.3:
        a, g, (b, h) = text, f, string_atom(rng, folder, v)
        text, f = rng.choice([(f"{a} && {b}", lambda r: g(r) and h(r)), (f"{a} || {b}", lambda r: g(r) or h(r))])
    lines(p, folder, v, "in.vcf", text, f, "filter: text")


def lines(p, folder, v, source, text, f, check) -> None:
    harness.note("expression", text)
    harness.feature(check, "".join(c for c in text if not c.isdigit())[:20])
    option = p.pick(["-i", "-e"])
    out = folder.run("view", "-H", option, text, source)
    got, want = [r[2] for r in bg.rows(out)], [r.id for r in v.records if f(r) == (option == "-i")]
    folder.check(got == want, f"bcftools view {option} '{text}' keeps the wrong lines", check=check, expected=want, got=got, why=WHY, show="[f[2] for f in " + bg.ROWS + "]")


def chosen(p, rng, folder, v, source) -> None:
    """Conditions about some of the samples and some of the values."""
    n = len(v.samples)
    picks = sorted(rng.sample(range(n), rng.randint(1, n)))
    a = rng.randrange(n)
    b = rng.randint(a, n - 1)
    which, samples = rng.choice([(str(a), [a]), (f"{a}-{b}", list(range(a, b + 1))), (f"{a}-", list(range(a, n))), (",".join(map(str, picks)), picks), ("@names.txt", picks), ("*", list(range(n)))])
    if which[0] == "@":
        folder.write("names.txt", "".join(v.samples[i] + "\n" for i in picks))
    op, limit, k = rng.choice(list(OPS)), rng.choice([0, rng.randint(0, 60), rng.randint(0, 250)]), rng.randint(0, 1)
    name = rng.choice(["ref", "alt", "het", "hom", "RA", "AA"])
    values = lambda s, ks=None: [] if s["AD"] == "." else [x for i, x in enumerate(ints(s["AD"])) if ks is None or i in ks]  # noqa: E731
    called = lambda s: [x for x in bg.genotype(s["GT"]) if x is not None]  # noqa: E731
    text, f = rng.choice([
        (f"FMT/DP[{which}]{op}{limit}", lambda s: compare(op, bg.number(s["DP"]), limit)),
        (f"FMT/AD[{which}:{k}]{op}{limit}", lambda s: any(compare(op, x, limit) for x in values(s, [k]))),
        (f"FMT/AD[{which}:*]{op}{limit}", lambda s: any(compare(op, x, limit) for x in values(s))),
        (f"FMT/AD[{which}:0-1]{op}{limit}", lambda s: any(compare(op, x, limit) for x in values(s, [0, 1]))),
        (f"FMT/AD[{which}:GT]{op}{limit}", lambda s: any(compare(op, x, limit) for x in values(s, called(s)))),
        (f'GT[{which}]="{name}"', lambda s: genotype_class(name, bg.genotype(s["GT"]))),
    ])
    if "@" in which and ":" in text:
        return
    lines(p, folder, v, source, text, lambda r: any(f(r.samples[i]) for i in samples), "filter: values of the genotype" if ":GT]" in text else ABSENT if absent(v) and ":" in text else "filter: chosen samples")


def mixed(p, rng, folder, v, source) -> None:
    """A condition about the line together with one about each sample."""
    (a, f), (b, g) = site_atom(rng), per_sample(rng)
    if "ILEN[" in a or "N_PASS" in a or "COUNT" in a:
        return
    if p.bool():
        text, ok = p.pick([f"{a} & {b}", f"{b} & {a}"]), lambda r, s: f(r) and g(s)
    else:
        text, ok = p.pick([f"{a} | {b}", f"{b} | {a}"]), lambda r, s: g(s)  # the manual: | selects only the samples that meet the condition about samples
    harness.note("expression", text)
    harness.feature("filter mixed", text[:12])
    option = p.pick(["-i", "-e"])
    out = folder.run("query", option, text, "-f", "[%ID %SAMPLE\\n]", source)
    want = [f"{r.id} {name}" for r in v.records for name, s in zip(v.samples, r.samples) if ok(r, s) == (option == "-i")]
    folder.check(out.splitlines() == want, f"bcftools query {option} '{text}' prints the wrong samples", check="filter: line and sample", expected=want, got=out.splitlines(), why=WHY, show="done.stdout.splitlines()")


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return
    p, rng = bg.start(data[:-1])
    mode = MODES[data[-1] % len(MODES)] if data else MODES[0]
    seqs = bg.genome(rng, 200)
    v = bg.Variants({"chr1": 200}, [f"S{i + 1}" for i in range(p.int(1, 5))], bg.draw_sites(p, rng, seqs, ["snp", "snp", "mnp", "del", "ins"], p.int(2, 10), p.pick([1, 2, 3])),
                    filters=["q10", "s50"])
    if not v.records:
        return
    v.format["GT"] = bg.FORMAT["GT"]
    bg.add_genotypes(rng, v.records, len(v.samples), missing=p.pick([0, 0.2]), phased=p.pick([0, 0.5]), half_missing=p.pick([0, 0, 0.2]), haploid=p.pick([0, 0, 0.2]))
    bg.add_format(rng, v, ["DP", "GQ", "AD"], p.pick([0, 0.2]))
    bg.add_info(rng, v, ["DP", "AF", "ADT", "DB"], p.pick([0, 0.2]))
    for r in v.records:
        r.qual = rng.choice([".", *(str(rng.randint(0, 250)) for _ in range(5))])
        r.filter = rng.choice(["PASS", "q10", "s50", "q10;s50"])
    harness.note("mode", mode)
    names = [r.id for r in v.records]
    with bg.Folder() as folder:
        source = p.pick(["in.vcf", "in.bcf"])
        if source == "in.vcf":
            folder.write("in.vcf", v.text())
        elif folder.indexed("in.bcf", v, "b") is None:
            return
        if mode in MORE:
            MORE[mode](p, rng, folder, v, source)
        elif mode == "sites":
            text, f = site_expression(rng)
            harness.note("expression", text)
            harness.feature("filter", text.split("(")[0][:12], text.count("&&"), text.count("||"))
            keep = [r.id for r in v.records if f(r)]
            for option in ("-i", "-e"):  # query -e drops samples, so a line with one kept sample stays
                out = folder.run("query", option, text, "-f", "%ID\\n", source) if option == "-i" and p.bool() else folder.run("view", "-H", option, text, source)
                got = [x for line in out.splitlines() for x in line.split("\t") if x in names]
                want = keep if option == "-i" else [x for x in names if x not in keep]
                folder.check(got == want, f"bcftools {option} '{text}' keeps the wrong lines", check="filter: ILEN with an index" if "ILEN[" in text else "filter: lines", expected=want, got=got, why=WHY,
                             show="[x for x in done.stdout.split() if x[0] == 'v']")
        elif mode == "samples":
            text, f = per_sample(rng)
            harness.note("expression", text)
            harness.feature("filter samples", text[:12])
            option = p.pick(["-i", "-e"])
            out = folder.run("query", option, text, "-f", "[%ID %SAMPLE\\n]", source)
            want = [f"{r.id} {name}" for r in v.records for name, s in zip(v.samples, r.samples) if f(s) == (option == "-i")]
            folder.check(out.splitlines() == want, f"bcftools query {option} '{text}' prints the wrong samples", check="filter: samples", expected=want, got=out.splitlines(), why=WHY, show="done.stdout.splitlines()")
        elif mode == "functions":
            name = p.pick(list(FUNCTIONS))
            tag = p.pick(["DP", "GQ"])
            text, f = per_sample(rng) if p.bool() else ("", lambda s: True)
            call = f"{name}(FMT/{tag}{', ' + text if text else ''})"
            harness.note("function", call)
            out = folder.run("query", "-f", f"%ID %{call}\\n", source)
            got = [[i, bg.number(x)] for i, x in (line.split() for line in out.splitlines())]
            want = []
            for r in v.records:
                values = [int(s[tag]) for s in r.samples if s[tag] != "." and f(s)]
                want.append([r.id, float(FUNCTIONS[name](values)) if values else None])
            folder.check(all(a[0] == b[0] and bg.close(a[1], b[1]) for a, b in zip(got, want)) and len(got) == len(want), f"{call} gives a wrong value",
                         check=f"filter: {'function over chosen samples' if text else 'function over samples'}", expected=want, got=got, why=WHY)
        elif mode == "soft":
            text, f = site_expression(rng, 1)
            how = p.pick(["", "+", "x", "+x"])
            option = p.pick(["-i", "-e"])
            harness.note("expression", text)
            harness.note("-m", how)
            out = folder.run("filter", "--no-version", option, text, "-s", "BAD", *(["-m", how] if how else []), source)
            got = [[r.id, sorted(r.filter.split(";"))] for r in bg.read(out).records]
            want = []
            for r in v.records:
                old = [] if r.filter == "PASS" else r.filter.split(";")
                if f(r) == (option == "-i"):
                    new = [] if "x" in how else old
                else:
                    new = [*old, "BAD"] if "+" in how else ["BAD"]
                want.append([r.id, sorted(new) or ["PASS"]])
            folder.check(got == want, "bcftools filter -s writes the wrong FILTER column", check="filter: ILEN with an index" if "ILEN[" in text else "filter: FILTER column", expected=want, got=got, why=WHY,
                         show="[[f[2], sorted(f[6].split(';'))] for f in " + bg.ROWS + "]")
        else:
            text, f = per_sample(rng)
            new = p.pick([".", "0"])
            option = p.pick(["-i", "-e"])
            harness.note("expression", text)
            harness.note("-S", new)
            out = folder.run("filter", "--no-version", option, text, "-S", new, source)
            got = [[r.id, [s["GT"] for s in r.samples]] for r in bg.read(out).records]
            want = []
            for r in v.records:
                want.append([r.id, [s["GT"] if f(s) == (option == "-i") else "/".join([new] * len(bg.genotype(s["GT"]))) for s in r.samples]])
            plain = lambda x: [[i, [g.replace("|", "/") for g in gs]] for i, gs in x]  # noqa: E731
            folder.check(plain(got) == plain(want), f"bcftools filter -S {new} changes the wrong genotypes", check="filter: genotypes of failed samples", expected=want, got=got, why=WHY)


MORE = {"statistics": numbers, "strings": strings, "chosen": chosen, "mixed": mixed}


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: [x + bytes([m]) for m in range(len(MODES)) for x in harness.mode_seeds(1, per=4)])
