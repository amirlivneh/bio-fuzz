#!/usr/bin/env python3
"""Fuzz the work with several transcripts of one gene and the validation of names against the sequences.

Each input is a gene with two transcripts (some exons are missing in the second one, or its ends are shorter) and a
variant. Checks:

1. ``relevant_transcripts`` lists the transcripts that cover the variant, for exact positions and for ranges.
2. ``Projector`` gives the name on the other transcript, and the way back gives the first name.
3. ``g_to_t`` and ``t_to_g`` choose the right kind of name, with the symbol of the gene when that is asked.
4. A gene in the region that X and Y share is mapped to the chromosome that the caller chose.
5. ``Validator`` accepts the right reference letters and refuses wrong ones, for all kinds of names.
"""

import hgvsgen as g

from biofuzz import harness

with harness.instrumented_imports("hgvs"):
    from hgvs.assemblymapper import AssemblyMapper
    from hgvs.exceptions import HGVSInvalidVariantError
    from hgvs.parsers import Parser
    from hgvs.projector import Projector
    from hgvs.validator import Validator

LocalData = g.provider()
parse = Parser().parse
X, Y = "NC_000023.11", "NC_000024.10"
WHY = "A variant is then reported on the wrong transcript or at the wrong place of it."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    one = g.draw_gene(p)
    two = g.isoform(p, one, one.ac[:-3] + "2.1")
    genes = [one, two]
    style = p.pick(["relevant", "project", "x_to_t", "validate", "par"])
    harness.feature("style", style)
    {"relevant": relevant, "project": project, "x_to_t": x_to_t, "validate": validate, "par": par}[style](p, genes)


def edit_on(p, gene, inside: bool):
    """(first, last, kind, alt) on the genome, and the name on a transcript."""
    low, high = min(e[2] for e in gene.exons) + 1, max(e[3] for e in gene.exons)
    if inside:
        e = p.pick(gene.exons)
        low, high = e[2] + 1, e[3]
    first, last, kind, alt = g.draw_edit(p, gene.genome, p.int(low, high), longest=6)
    if first < low or last > high or gene.middle(first) or gene.middle(last):
        return None
    return first, last, kind, alt


def name_on(gene, edit, t):
    first, last, kind, alt = edit
    ref = gene.genome[first - 1: last]
    if gene.strand == -1:
        first, last, alt, ref = last, first, g.complement(alt), g.complement(ref)
    return g.write(gene.ac, t, gene.named(first, t), gene.named(last, t), kind, alt, ref)


def relevant(p, genes):
    source = g.setup(LocalData, genes)
    size = len(genes[0].genome)
    ends = [x for gene in genes for e in gene.exons for x in (e[2], e[2] + 1, e[3], e[3] + 1)]
    spots = sorted(p.pick([p.int(2, size - 1), p.pick(ends)]) for _ in range(4))
    form = p.pick(["exact", "exact", "range", "unknown limits", "one range"])
    a, b, c, d = spots
    text, low, high = {
        "exact": (f"{b}_{c}", b, c), "range": (f"({a}_{b})_({c}_{d})", a, d),
        "unknown limits": (f"(?_{b})_({c}_?)", b, c), "one range": (f"{b}_({c}_{d})", b, d)}[form]
    if len(set(spots)) < 4:
        return
    text = f"{g.CHROM}:g.{text}del"
    harness.note("variant", text)
    harness.code("mapper = AssemblyMapper(data)", f"result = mapper.relevant_transcripts(parse({text!r}))", "print(result)")
    got = sorted(AssemblyMapper(source).relevant_transcripts(parse(text)))
    want = [gene.ac for gene in genes if min(e[2] for e in gene.exons) < low and high <= max(e[3] for e in gene.exons)]
    if form in ("range", "one range"):  # the documented choice is the outer limits; only the transcripts beyond doubt count here
        inner = [gene.ac for gene in genes if min(e[2] for e in gene.exons) < b and c <= max(e[3] for e in gene.exons)]
        if inner != want:
            return
    harness.check(got == want, f"relevant_transcripts gives {got} for {text}", check=f"relevant transcripts: {'exact positions' if form == 'exact' else form}", expected=want, got=got,
                  why="A program that asks for the transcripts of a variant then misses the gene.")


def project(p, genes):
    if genes[0].type == "n":
        return
    if p.bool():
        genes = genes[::-1]
    source, target = genes
    edit = edit_on(p, source, p.bool())
    if not edit or target.middle(edit[0]) or target.middle(edit[1]):
        return
    low, high = min(e[2] for e in target.exons), max(e[3] for e in target.exons)
    if edit[0] <= low or edit[1] > high:
        return
    start, end = name_on(source, edit, "c"), name_on(target, edit, "c")
    if edit[2] == "ins" and (source.between_exons(start) or target.between_exons(end)):
        return
    local = g.setup(LocalData, genes)
    harness.note("variant", f"{start} is {end}")
    harness.code(f"projector = Projector(data, {g.CHROM!r}, {source.ac!r}, {target.ac!r})", imports=["from hgvs.projector import Projector"])
    projector = Projector(local, g.CHROM, source.ac, target.ac)
    for method, a, b in (("project_variant_forward", start, end), ("project_variant_backward", end, start)):
        harness.code(f"result = str(projector.{method}(parse({a!r})))", "print(result)")
        got = str(getattr(projector, method)(parse(a)))
        harness.check(got == b, f"Projector writes {a} as {got}", check=f"projector: {method}", expected=b, got=got, why=WHY)


def x_to_t(p, genes):
    gene = p.pick(genes)
    edit = edit_on(p, gene, True)
    if not edit:
        return
    symbol = harness.setting("add_gene_symbol", p.bool(), False)
    text_g = g.write(g.CHROM, "g", *edit, gene.genome[edit[0] - 1: edit[1]])
    text_t = name_on(gene, edit, gene.type)
    if symbol:
        text_t = text_t.replace(":", "(GENE):")
    source = g.setup(LocalData, genes)
    harness.note("variant", f"{text_g} is {text_t}")
    harness.code(f"mapper = AssemblyMapper(data, normalize=False{', add_gene_symbol=True' if symbol else ''})")
    mapper = AssemblyMapper(source, normalize=False, add_gene_symbol=symbol)
    for method, a, b, args in (("g_to_t", text_g, text_t, [gene.ac]), ("t_to_g", text_t, text_g, [])):
        harness.code(f"result = str(mapper.{method}({', '.join([f'parse({a!r})', *map(repr, args)])}))", "print(result)")
        got = str(getattr(mapper, method)(parse(a), *args))
        harness.check(got == b, f"{method} writes {a} as {got}", check=method, expected=b, got=got, why=WHY)
    if gene.type == "n":
        harness.check(mapper.t_to_p(parse(text_t)) == "non-coding", "t_to_p gives a protein name for a non-coding transcript", check="t_to_p: non-coding")
    elif gene is genes[0]:  # a missing exon can leave a coding sequence without a stop codon
        a, b = str(mapper.t_to_p(parse(text_t))), str(mapper.c_to_p(parse(text_t)))
        harness.check(a == b, f"t_to_p and c_to_p differ for {text_t}", check="t_to_p and c_to_p", expected=b, got=a, why=WHY)


def par(p, genes):
    gene = p.pick(genes)
    edit = edit_on(p, gene, True)
    if not edit:
        return
    choice = harness.setting("in_par_assume", p.pick(["X", "Y"]), "X")
    shift = p.int(1, 30)
    on_y = "A" * shift + gene.genome
    record = gene.record()
    exons = record["exons"].pop(g.CHROM)
    copies = {X: exons, Y: [[a, b, c + shift, d + shift, cigar] for a, b, c, d, cigar in exons]}
    record["exons"] = {k: copies[k] for k in (p.pick([(X, Y), (Y, X)]))}
    sequences = {X: gene.genome, Y: on_y, gene.ac: gene.seq}
    text, off = name_on(gene, edit, gene.type), shift if choice == "Y" else 0
    want = g.write(X if choice == "X" else Y, "g", edit[0] + off, edit[1] + off, edit[2], edit[3], gene.genome[edit[0] - 1: edit[1]])
    assembly = {X: "X", Y: "Y"}
    harness.note("variant", f"{text}, a gene of the region that X and Y share")
    harness.code(g.PROVIDER, "", "", f"data = LocalData({sequences!r}, {{{gene.ac!r}: {record!r}}}, {assembly!r})", "parse = Parser().parse", imports=g.IMPORTS)
    harness.code(f"mapper = AssemblyMapper(data, normalize=False, in_par_assume={choice!r})", f"result = str(mapper.t_to_g(parse({text!r})))", "print(result)")
    mapper = AssemblyMapper(LocalData(sequences, {gene.ac: record}, assembly), normalize=False, in_par_assume=choice)
    got = str(mapper.t_to_g(parse(text)))
    harness.check(got == want, f"{text} is mapped to {got} with in_par_assume={choice!r}", check="in_par_assume", expected=want, got=got, why=WHY)


def validate(p, genes):
    gene = genes[0]
    t = p.pick(["g", gene.type, gene.type, "p"])  # an NM_ accession with n. is refused on purpose
    if t == "p" and gene.type == "n":
        return
    seq = {"g": gene.genome, "p": gene.protein if t == "p" else ""}.get(t, gene.seq)
    start = p.int(1, len(seq))
    end = min(start + p.int(0, 4), len(seq))
    kind = p.pick(["del", "sub", "delins", "dup", "="])
    if kind == "sub" or t == "p" and kind == "=":
        end = start
    ref = seq[start - 1: end]
    letters = "ACDEFGHIKLMNPQRSTVWY" if t == "p" else "ACGT"
    at = p.int(0, len(ref) - 1) if t != "p" else p.pick([0, len(ref) - 1])
    wrong = ref[:at] + p.pick([x for x in letters if x != ref[at]]) + ref[at + 1:]
    ac = {"g": g.CHROM, "p": "NP_000001.1"}.get(t, gene.ac)
    other = p.pick([x for x in "ACGT" if x not in (ref[0], wrong[0])])

    def text(letters_):
        if t == "p":
            where = f"{letters_[0]}{start}" + (f"_{letters_[-1]}{end}" if end > start else "")
            return f"{ac}:p.{where}" + {"sub": "W" if letters_[0] != "W" else "Y", "delins": "delinsWY"}.get(kind, kind)
        a, b = (gene.number(start, t), gene.number(end, t)) if t != "g" else (start, end)
        where = f"{a}" if start == end else f"{a}_{b}"
        return f"{ac}:{t}.{where}" + {"sub": f"{letters_}>{other}", "delins": f"del{letters_}ins{other}G", "=": f"{letters_}="}.get(kind, f"{kind}{letters_}")

    source = g.setup(LocalData, genes)
    good, bad = text(ref), text(wrong)
    harness.note("variant", f"{good} has the right letters, {bad} does not")
    harness.code("validator = Validator(data)", imports=["from hgvs.validator import Validator"])
    validator = Validator(source)
    harness.code(f"result = validator.validate(parse({good!r}))", "print(result)")
    try:
        accepted, message = validator.validate(parse(good)), ""
    except HGVSInvalidVariantError as e:
        accepted, message = False, str(e)
    if "ill-defined" in message:  # the length of c.74_*3 is documented as not supported
        return
    harness.check(accepted is True, f"Validator refuses the right name {good}: {message}", check=f"validator: right letters, {kind}", got=message or accepted, why="A correct variant is refused.")
    if t == "p" and end > start and wrong[0] == ref[0] and wrong[-1] == ref[-1]:
        return
    harness.code("try:", f"    result = validator.validate(parse({bad!r}))", "except Exception as e:", "    result = str(e)", "print(result)")
    try:
        accepted = validator.validate(parse(bad))
    except HGVSInvalidVariantError:
        accepted = False
    harness.check(accepted is False, f"Validator accepts {bad}, but the sequence has {ref} there", check=f"validator: wrong letters, {'p' if t == 'p' else 'dna'} {kind}",
                  expected="HGVSInvalidVariantError", got=accepted, why="The check exists to find variants that were named on another sequence or with a wrong number.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
