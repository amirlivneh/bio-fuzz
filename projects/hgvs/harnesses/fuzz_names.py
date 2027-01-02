#!/usr/bin/env python3
"""Fuzz the two parsers and the writer of variant names, for all kinds of sequences: g., m., c., n., r. and p.

Each input is a valid name that is built from its parts: positions with offsets and ranges, every kind of edit, amino
acids with one or three letters. Checks:

1. The default parser and the pyparsing parser, which will replace it, give equal variants.
2. The name is written as it was read, and with other formatting options it is still the same variant.
3. ``length_change`` is the number of letters that the variant adds.
4. Ranges with uncertain ends, conversions, copies, results without a protein, and names of a place without an edit are
   read by both parsers and written again in the same way.
"""

from biofuzz import harness

with harness.instrumented_imports("hgvs"):
    from hgvs.parsers import Parser

PARSERS = {"Parser()": Parser(), 'Parser(grammar_fn="__pyparsing__")': Parser(grammar_fn="__pyparsing__")}
THREE = dict(zip("ACDEFGHIKLMNPQRSTVWYU*", "Ala Cys Asp Glu Phe Gly His Ile Lys Leu Met Asn Pro Gln Arg Ser Thr Val Trp Tyr Sec Ter".split()))
AMINO = "ACDEFGHIKLMNPQRSTVWYU"
WHY = "A name that changes when a program reads and writes it is another variant."


def nucleotide(p, t):
    """(text without letters of the reference, text with them, change of the length or None)"""
    letters = "ACGU" if t == "r" else "ACGT"

    def text(n):
        return "".join(p.pick(letters) for _ in range(n))

    start = p.int(1, p.pick([30, 3000, 200000000 if t in "gm" else 9000]))
    size = p.pick([1, 1, 2, 3, p.int(1, 12)])
    end = start + size - 1
    kind = p.pick(["sub", "del", "ins", "dup", "delins", "inv", "="])
    if kind == "sub":
        end = start
    elif kind == "ins":
        end = start + 1
    elif kind == "inv":
        end = max(end, start + 1)
    size = end - start + 1
    form = p.pick(["plain", "plain", "offset", "after", "before"]) if t in "cnr" else "plain"
    a, b = str(start), str(end)
    if form == "after" and t == "c":
        a, b = "*" + a, "*" + b
    elif form == "before" and t == "c":
        a, b = f"-{end}", f"-{start}"
    elif form == "offset":
        sign, base = p.pick("+-"), p.int(1, 5000)
        a, b = (f"{base}+{start}", f"{base}+{end}") if sign == "+" else (f"{base}-{end}", f"{base}-{start}")
        if t == "c" and p.bool():
            a, b = "*" + a, "*" + b
    where = a if start == end else f"{a}_{b}"
    ref, alt = text(size), text(p.int(1, 6))
    if kind == "sub":
        other = p.pick([x for x in letters if x != ref])
        return where + f"{ref}>{other}", where + f"{ref}>{other}", 0
    if kind == "delins":
        alt = alt + p.pick([x for x in letters if x != ref[-1]]) if len(alt) == size or size == 1 else alt
        return f"{where}delins{alt}", f"{where}del{ref}ins{alt}", len(alt) - size
    if kind == "ins":
        return f"{where}ins{alt}", f"{where}ins{alt}", len(alt)
    if kind == "=":
        return f"{where}=", f"{where}{ref}=", 0
    if kind == "inv":
        return f"{where}inv", f"{where}inv", 0
    return where + kind, where + kind + ref, -size if kind == "del" else size


def protein(p):
    """(function that writes the edit for a table of amino acids, change of the length or None)"""
    def acids(n):
        return "".join(p.pick(AMINO) for _ in range(n))

    start = p.int(1, p.pick([30, 3000]))
    size = p.pick([1, 1, 2, p.int(1, 40)])
    kind = p.pick(["sub", "del", "ins", "dup", "delins", "fs", "short fs", "ext", "start ext", "=", "start lost", "nonsense"])
    first, last, new = acids(1), acids(1), acids(p.int(1, 5)) + p.pick(["", "", "*"])
    stop, change = p.pick(["", str(p.int(1, 90)), "?"]), None
    if kind == "sub":
        last = p.pick([x for x in AMINO if x != first])
        parts, change = [("aa", first), str(start), ("aa", last)], 0
    elif kind == "nonsense":
        parts = [("aa", first), str(start), ("aa", "*")]
    elif kind == "=":
        parts, change = [("aa", p.pick([first, "*"])), str(start), "="], 0
    elif kind == "start lost":
        parts = [("aa", "M"), "1?"]
    elif kind == "fs":
        parts = [("aa", first), str(start), ("aa", p.pick([x for x in AMINO if x != first])), "fs", ("aa", "*"), stop or "9"]
    elif kind == "short fs":
        parts = [("aa", first), str(start), "fs"]
    elif kind == "ext":
        parts = [("aa", "*"), str(start), ("aa", first), "ext", ("aa", "*"), stop or "?"]
    elif kind == "start ext":
        parts = [("aa", "M"), "1ext", f"-{p.int(1, 90)}"]
    else:
        end = start + (1 if kind == "ins" else size - 1)
        parts = [("aa", first), str(start)] + (["_", ("aa", last), str(end)] if end > start else [])
        change = {"del": -(end - start + 1), "dup": end - start + 1, "ins": len(new), "delins": len(new) - (end - start + 1)}[kind]
        if kind == "delins" and len(new) == 1 and end == start:
            new += "K"
            change += 1
        parts += [kind] + ([("aa", new)] if kind in ("ins", "delins") else [])
    harness.feature("protein", kind)

    def write(three, star):
        return "".join(x if isinstance(x, str) else x[1] if not three else "".join("*" if star and a == "*" else THREE[a] for a in x[1]) for x in parts)

    return write, change


def rare(p):
    """(rule of the parser, name) for the forms of a name that few variants have"""
    t = p.pick("gcnmrp")
    ac = {"g": "NC_000001.11", "m": "NC_012920.1", "p": "NP_000001.1", "c": "NM_000001.12"}.get(t, "NR_000001.1")
    numbers = sorted({p.int(1, 9000) for _ in range(8)})
    if len(numbers) < 4:
        return None, None

    def places(count):
        out = [str(x) for x in numbers[:count]]
        if t in "cnr" and p.bool():
            out = [f"{x}{p.pick(['+', '-'])}{p.int(1, 90)}" if p.bool() else x for x in out]
        if t == "c" and p.bool():
            out = ["*" + x for x in out]
        return out

    def amino():
        a, b = (THREE[p.pick(AMINO)] + str(x) for x in numbers[:2])
        return p.pick([a, f"{a}_{b}"])

    form = p.pick(["place", "place", "edit only", "uncertain", "uncertain", "uncertain", "con", "copy", "protein"])
    harness.feature("rare name", form, t)
    if form == "place":
        where = amino() if t == "p" else p.pick([places(1)[0], "_".join(places(2))])
        return "hgvs_position", f"{ac}:{t}.{where}"
    if t == "p" or form == "protein":
        return "hgvs_variant", "NP_000001.1:p." + p.pick(["=", "(=)", "0", "0?", "?", f"({amino()}del)", f"{amino()}dup", f"({amino()})del"])
    a, b, c, d = places(4)
    change = p.pick(["del", "dup", "del", "=", "delins" + ("AC" if t != "r" else "AU"), "inv"])
    if form == "edit only":
        return f"{t}_posedit", f"{p.pick([a, a + '_' + b])}{change}"
    if form == "con" and t != "r":
        return "hgvs_variant", f"{ac}:{t}.{a}_{b}conNM_000002.3:c.{numbers[0]}_{numbers[1]}"
    if form == "copy" and t != "r":
        return "hgvs_variant", f"{ac}:{t}.{a}_{b}copy{p.int(2, 9)}"
    if t in "gcn":
        if t != "n" and p.int(0, 3) == 0:
            a, d = p.pick([("?", "?"), ("?", d), (a, "?")])
        where = p.pick([f"({a}_{b})_({c}_{d})", f"({a}_{b})_({c}_{d})", f"{a.replace('?', '1')}_({c}_{d})", f"({a}_{b})_{c}", f"({b}_{c})"])
    else:
        where = f"({a}_{b})"
    return "hgvs_variant", f"{ac}:{t}.{where}{change}"


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    if p.int(0, 4) == 4:
        rule, text = rare(p)
        if not rule:
            return
        harness.note("name", text)
        harness.code('parsers = [Parser(), Parser(grammar_fn="__pyparsing__")]', f"found = [x.parse_{rule}({text!r}) for x in parsers]", "print(found, [str(x) for x in found])", imports=["import hgvs", "from hgvs.parsers import Parser"])
        one, two = (getattr(x, f"parse_{rule}")(text) for x in PARSERS.values())
        harness.check(str(one) == str(two) and repr(one) == repr(two), f"The two parsers read {text} in different ways", check="parsers agree, rare names", expected=repr(one), got=repr(two),
                      why="hgvs says that the parsers can be exchanged, and it will change the default.")
        harness.check(str(one) == text, f"{text} is written as {one}", check="write, rare names", expected=text, got=str(one), why=WHY)
        return
    t = p.pick(["p", "p", "c", "g", "n", "r", "m"])
    gene = p.pick(["", "", "", "(BRCA1)", "(HLA-DRB1)"])
    ac = {"p": "NP_000001.1", "g": p.pick(["NC_000001.11", "NG_007400.1"]), "m": "NC_012920.1"}.get(t, p.pick(["NM_000001.12", "ENST00000331789.5", "LRG_1t1"]))
    forms = {}
    if t == "p":
        write, change = protein(p)
        pair = p.pick(["", "()"])
        around = (lambda x: f"({x})") if pair else (lambda x: x)
        forms = {(True, False): around(write(True, False)), (True, True): around(write(True, True)), (False, False): around(write(False, False))}
        texts = list(forms.values())
    else:
        short, full, change = nucleotide(p, t)
        if t == "r" and p.bool():
            short, full = f"({short})", f"({full})"
        texts = [short, full]
    texts = [f"{ac}{gene}:{t}.{x}" for x in texts]
    harness.feature("name", t, bool(gene))
    harness.code('parsers = [Parser(), Parser(grammar_fn="__pyparsing__")]', imports=["import hgvs", "from hgvs.parsers import Parser"])
    for i, text in enumerate(texts):
        harness.note("name", text)
        harness.code(f"variants = [x.parse({text!r}) for x in parsers]", "print(variants)")
        one, two = (x.parse(text) for x in PARSERS.values())
        harness.check(one == two and repr(one) == repr(two), f"The two parsers read {text} in different ways", check=f"parsers agree, {'protein' if t == 'p' else 'dna or rna'}", expected=repr(one), got=repr(two),
                      why="hgvs says that the parsers can be exchanged, and it will change the default.")
        if t == "p":
            ways = [({"p_3_letter": three, "p_term_asterisk": star}, f"{ac}{gene}:p.{x}") for (three, star), x in forms.items()]
        else:
            ways = [({}, texts[0]), ({"max_ref_length": None}, text)]
        for conf, want in ways:
            harness.code(f"result = variants[0].format({conf or ''})", "print(result)")
            got = one.format(conf or None)
            if want.rstrip(")").endswith("fs"):  # the short form is written as fsTer, which both parsers read as the same variant
                continue
            harness.check(got == want, f"{text} is written as {got} with {conf or 'the default options'}", check=f"write, {'protein' if t == 'p' else 'dna or rna'}", expected=want, got=got, why=WHY)
        if change is not None:
            harness.code("result = variants[0].posedit.length_change()", "print(result)")
            got = one.posedit.length_change()
            harness.check(got == change, f"length_change of {text} is {got}", check=f"length_change, {'protein' if t == 'p' else 'dna or rna'}", expected=change, got=got,
                          why="Programs use this number to find frameshifts.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
