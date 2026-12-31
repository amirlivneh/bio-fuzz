#!/usr/bin/env python3
"""Fuzz c_to_p: the protein name (p.) of a variant in a coding sequence.

Each input is a small coding gene and an exonic variant. The check translates the altered transcript itself and applies
the protein name that hgvs returns to the reference protein. Checks:

1. The protein name gives the altered protein: substitutions, deletions, insertions, duplications, frameshifts with the
   distance to the new stop codon, and extensions.
2. It uses the right kind of name: an unchanged protein is not reported as changed and the other way round, a new stop
   codon at the first changed place is a nonsense variant, and a deletion or insertion is at the most C-terminal place.
3. The normalized name of the same variant, and the same variant on the genome, give the same protein name.
"""

import re

import hgvsgen as g

from biofuzz import harness

with harness.instrumented_imports("hgvs"):
    import hgvs
    from hgvs.assemblymapper import AssemblyMapper
    from hgvs.normalizer import Normalizer
    from hgvs.parsers import Parser
    from hgvs.variantmapper import VariantMapper

LocalData = g.provider()
parse = Parser().parse
WHY = "The protein name decides how a laboratory judges a variant. A wrong name hides a harmful change or reports one that does not exist."
THREE = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L",
         "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V", "Ter": "*"}
AA = "|".join(THREE)
NAME = re.compile(rf"^NP_000001\.1:p\.\(?(?:(?P<a>{AA})(?P<i>\d+)(?:_(?P<b>{AA})(?P<j>\d+))?)(?P<edit>=|del|dup|(?:delins|ins)(?:{AA})+|(?P<fs>{AA})fsTer(?P<n>\d+|\?)|(?P<ext>{AA})extTer(?P<m>\d+|\?)|(?P<sub>{AA}))\)?$")


def one(text):
    return "".join(THREE[text[i: i + 3]] for i in range(0, len(text), 3))


def applied(name, ref):
    """What a protein name says: (kind, protein) or, for fs and ext, (kind, unchanged part, next residue, distance)."""
    m = NAME.match(name)
    if not m:
        return None
    i = int(m["i"])
    j = int(m["j"] or i)
    if not (1 <= i <= j <= len(ref)) or ref[i - 1] != THREE[m["a"]] or ref[j - 1] != THREE[m["b"] or m["a"]]:
        return ("wrong reference residue",)
    edit = m["edit"]
    if m["fs"]:
        return "fs", ref[: i - 1], THREE[m["fs"]], m["n"]
    if m["ext"]:
        return ("ext", ref[: i - 1], THREE[m["ext"]], m["m"]) if i == len(ref) else ("wrong reference residue",)
    if edit == "=":
        return "=", ref
    if edit == "del":
        return "del", ref[: i - 1] + ref[j:]
    if edit == "dup":
        return "dup", ref[:j] + ref[i - 1: j] + ref[j:]
    if edit.startswith("ins"):
        return "ins", ref[:i] + one(edit[3:]) + ref[i:]
    new = one(edit[6:]) if edit.startswith("delins") else THREE[m["sub"]]
    return ("delins" if edit.startswith("delins") else "sub"), ref[: i - 1] + new + ref[j:]


ACIDS = {one: three for three, one in THREE.items()}


def cut(protein):
    return protein[: protein.index("*") + 1] if "*" in protein else protein


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gene = g.draw_gene(p, coding_only=True)
    c0, c1 = gene.cds
    where = p.pick(["anywhere", "anywhere", "start", "stop", "utr"])
    start = {"anywhere": p.int(c0 + 4, c1 - 3), "start": c0 + p.int(-3, 8), "stop": c1 - p.int(-3, 12), "utr": p.pick([p.int(2, c0), p.int(c1 + 1, len(gene.seq) - 1)])}[where]
    longest = p.pick([12, 3, 30])
    first, last, kind, alt = g.draw_edit(p, gene.seq, start, longest)
    if p.bool() and kind in ("del", "dup") and last - first + 1 > 3:  # whole codons
        last -= (last - first + 1) % 3
    edit = g.edited(gene.seq, first, last, kind, alt)
    if kind == "ins" and any(first == e[1] for e in gene.exons[:-1]):
        return  # hgvs has a setting that calls an insertion at a splice site intronic
    if kind == "dup" and any(first - 1 == e[0] or last == e[1] for e in gene.exons):
        return
    if first <= c0 < last or first <= c0 < c1 < last:
        harness.feature("over the start")

    def text(f, e, k, a):
        return g.write(gene.ac, "c", gene.number(f, "c"), gene.number(e, "c"), k, a, gene.seq[f - 1: e])

    text_c = text(first, last, kind, alt)
    source = g.setup(LocalData, gene)
    harness.note("variant", text_c)
    ref = gene.protein
    altered = g.spliced(gene.seq, edit)
    new = g.translate(altered[c0:])
    n = next((i for i, (x, y) in enumerate(zip(ref, new)) if x != y), min(len(ref), len(new)))  # first change
    if altered == gene.seq and kind != "=" or "*" not in new and n >= len(new):
        return  # no change, or the reading frame runs into the end of this short transcript
    harness.code("mapper = VariantMapper(data)", f"result = str(mapper.c_to_p(parse({text_c!r})))", "print(result)")
    mapper = VariantMapper(source)
    got = str(mapper.c_to_p(parse(text_c)))
    harness.note("protein name", got)
    body = got.split(":p.")[-1].strip("()")

    if "*" not in new and "Xaa" in body:
        return  # the last, incomplete codon of a transcript without a stop codon
    # hgvs writes a stop codon that stays a stop codon as Ter25Ter, and has tests for it
    if new == ref and body == f"Ter{len(ref)}Ter":
        return

    def fail(check, summary, want=None):
        harness.check(False, summary, check=check, expected=want, got=got, why=WHY)

    before_stop = edit[0] < c1 and edit[1] > c0 or (kind in ("ins", "dup") and c0 < edit[0] < c1)
    if not (edit[0] >= c0 + 3 and edit[1] <= c1 and before_stop):
        # The start codon, both untranslated regions and variants that reach over an end of the coding sequence.
        if body in ("?", "Met1?", "0?", "0"):
            if body == "Met1?" and edit[0] >= c0 + 3:
                fail("start codon is kept", f"c_to_p says that {text_c} changes the start codon, but the first codon is still ATG")
            return
        if edit[0] < c0 + 3:
            if edit[1] <= c0 or kind == "=":
                return
            if altered[c0: c0 + 3] != "ATG" and edit[0] >= c0:
                fail("start codon is lost", f"{text_c} changes the start codon, but c_to_p names another change of the protein", "NP_000001.1:p.Met1?")
            if edit[0] < c0:
                return
    if body == "?" or body == "Met1?":
        if body == "?" and "*" not in new:
            return
        fail("no protein name", f"c_to_p gives {got} for {text_c}, but the altered protein is known: {new}")
    parts = applied(got, ref)
    if parts is None:
        fail("readable protein name", f"c_to_p wrote a protein name that is not valid: {got}")
    if parts[0] == "wrong reference residue":
        fail("reference residue", f"{got} names a residue that the reference protein does not have")
    say = parts[0]
    harness.feature("protein", say, kind)
    if say in ("fs", "ext"):
        at = len(parts[1])
        distance = str(new.index("*") - at + (1 if say == "fs" else 0)) if "*" in new else "?"
        stop = str(new.index("*") - n + (1 if say == "fs" else 0)) if "*" in new else "?"
        right = new[:at] == ref[:at] and new[at: at + 1] == parts[2] and new[at] != ref[at] and parts[3] == distance
        harness.check(right, f"c_to_p gives {text_c} the protein name {got}, which does not fit the altered protein", check=f"protein: {say}",
                      expected=f"NP_000001.1:p.({ACIDS[ref[n]]}{n + 1}{ACIDS[new[n]]}{say}Ter{stop})", got=got, why=WHY)
        harness.check(new[at] != "*", f"{got} is a frameshift that starts with a stop codon", check="protein: nonsense", expected=f"NP_000001.1:p.({ACIDS[ref[n]]}{n + 1}Ter)", got=got, why=WHY)
        return
    harness.check(cut(parts[1]) == new, f"c_to_p gives {text_c} the protein name {got}. It means {cut(parts[1])}, but the altered protein is {new}", check=f"protein: {say}", got=got, why=WHY)
    if new == ref:
        harness.check(say == "=", f"c_to_p reports a change for {text_c}, but the protein stays the same", check="protein: silent", got=got, why=WHY)
        return
    m = NAME.match(got)
    if n < len(new) and new[n] == "*":
        harness.check(say == "sub" and int(m["i"]) == n + 1, f"{text_c} makes a stop codon at residue {n + 1}, but the name is {got}", check="protein: nonsense",
                      expected=f"NP_000001.1:p.({ACIDS[ref[n]]}{n + 1}Ter)", got=got, why=WHY)
    if say in ("del", "dup", "ins") and parts[1] == new:
        best = g.smallest(ref, g.smallest(ref, (0, len(ref), new)))
        i, j = int(m["i"]), int(m["j"] or m["i"])
        place = {"del": (i - 1, j), "dup": (j, j), "ins": (i, i)}[say]
        harness.check(best[:2] == place, f"{got} is not at the most C-terminal place, residues {best[0] + 1} to {best[1]}", check="protein: most C-terminal place", got=got,
                      why="The nomenclature asks for the last possible place, so that one change has one name.")

    # The same variant in other words
    inside = [e for e in gene.exons if e[0] < first and last <= e[1]]
    if not inside or kind == "=" or say == "=" or parts[1] != new:
        return  # an inserted stop codon hides the letters after it, so the name depends on how the variant is written
    e = inside[0]
    best = g.smallest(gene.seq, edit, 3, e[0], e[1])
    if best[0] <= e[0] + 1 or best[1] >= e[1] - 1 or best[1] > c1 - 3 or g.described(gene.seq, best)[0] <= max(c0 + 3, e[0] + 1):
        return
    how = p.pick(["normalized", "genome"])
    if how == "normalized":
        harness.code("normalizer = Normalizer(data)", f"result = str(mapper.c_to_p(normalizer.normalize(parse({text_c!r}))))", "print(result)")
        again = str(mapper.c_to_p(Normalizer(source).normalize(parse(text_c))))
    else:
        harness.code("assembly = AssemblyMapper(data)", f"result = str(assembly.c_to_p(assembly.g_to_c(assembly.c_to_g(parse({text_c!r})), {gene.ac!r})))", "print(result)")
        mapper = AssemblyMapper(source)
        again = str(mapper.c_to_p(mapper.g_to_c(mapper.c_to_g(parse(text_c)), gene.ac)))
    if how == "genome" and again.endswith("p.?"):
        return  # on the genome, the most 3' place is in the intron
    harness.check(again == got, f"{text_c} and its {how} name give different protein names", check="protein: another way to write the variant", expected=got, got=again, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
