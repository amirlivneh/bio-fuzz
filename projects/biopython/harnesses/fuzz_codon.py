#!/usr/bin/env python3
"""Fuzz Biopython's codon alignments and selection statistics (dN/dS).

Biopython has two implementations of the same analyses: the older ``Bio.codonalign`` and the newer
``Bio.Align`` (``codon_align``, ``Bio.Align.analysis``). The two must agree, and each must keep
the properties that the statistics have by definition. Checks:

1. dN/dS of two coding sequences with NG86, LWL85, YN00 and ML: the old and the new function give
   the same numbers; the result does not depend on the order of the two sequences; two identical
   sequences give 0; sequences that differ only by synonymous codons give dN = 0 with NG86.
2. dN and dS matrices and trees of a codon alignment: old and new agree; every taxon is in the
   tree.
3. McDonald-Kreitman test: old and new give the same p-value, from 0 to 1.
4. Building a codon alignment from a protein alignment and its nucleotide sequences
   (``codonalign.build`` and ``Bio.Align.codon_align``): each row without its gaps is the coding
   sequence, each codon stands under its amino acid, and the two functions agree.
5. ``CodonSeq``: translation, codon access, slicing, ungapping and reading-frame tables.
6. ``CodonAligner``: the score of a protein against its own coding sequence is its length, and the
   aligned codons translate to the aligned amino acids.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import numpy as np

    from Bio.Align import Alignment, CodonAligner, MultipleSeqAlignment, codon_align
    from Bio.Align import analysis
    from Bio import codonalign
    from Bio.codonalign.codonalignment import CodonAlignment
    from Bio.codonalign.codonalignment import mktest as old_mktest
    from Bio.codonalign.codonseq import CodonSeq, cal_dn_ds
    from Bio.Data import CodonTable
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord

warnings.filterwarnings("ignore")

MODES = ["dnds", "matrix", "mktest", "build", "codonseq", "aligner"]
WHY = ("dN/dS and the McDonald-Kreitman test are read as evidence of natural selection on a gene. A wrong number, or a codon "
       "under the wrong amino acid, changes that conclusion with no error.")
TABLE = CodonTable.generic_by_id[1]
SENSE = sorted(c for c in TABLE.forward_table if "U" not in c)
SYNONYMS = {c: [d for d in SENSE if TABLE.forward_table[d] == TABLE.forward_table[c]] for c in SENSE}
NAMES = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
METHODS = ["NG86", "LWL85", "YN00", "ML"]


def check(cond, summary, name, expected=None, got=None):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY)


def same(a, b, tol):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True)


def coding(p, length):
    return [p.pick(SENSE) for _ in range(length)]


def mutate(p, codons, style):
    """A copy with some codons changed: by a synonym only, or by any sense codon."""
    out = list(codons)
    for _ in range(p.int(0, max(1, len(out) // 2))):
        i = p.int(0, len(out) - 1)
        out[i] = p.pick(SYNONYMS[out[i]]) if style == "synonymous" else p.pick(SENSE)
    return out


def family(p, count, max_codons=12):
    length = p.int(2, max_codons)
    style = p.pick(["any", "any", "synonymous", "identical"])
    base = coding(p, length)
    seqs = [base] + [list(base) if style == "identical" else mutate(p, base, style) for _ in range(count - 1)]
    seqs = ["".join(s) for s in seqs]
    harness.note("sequences", dict(zip(NAMES, seqs)))
    harness.note("changes", style)
    return seqs, style


def pair_alignment(a, b):
    n = len(a)
    return Alignment([SeqRecord(Seq(a), id="Alpha"), SeqRecord(Seq(b), id="Beta")], np.array([[0, n], [0, n]]))


def mode_dnds(p):
    (a, b), style = family(p, 2)
    method = harness.setting("method", p.pick(METHODS), "NG86")
    k = harness.setting("k", p.pick([1, 1, 2, 0.5]), 1) if method == "NG86" else 1
    cfreq = harness.setting("cfreq", p.pick([None, "F1x4", "F3x4", "F61"]), None) if method == "ML" else None
    harness.code(f"a, b = {a!r}, {b!r}", f"old = cal_dn_ds(CodonSeq(a), CodonSeq(b), method={method!r}, k={k!r}, cfreq={cfreq!r})",
                 "alignment = Alignment([Seq(a), Seq(b)], np.array([[0, len(a)], [0, len(b)]]))",
                 f"new = calculate_dn_ds(alignment, method={method!r}, k={k!r}, cfreq={cfreq!r})",
                 imports=["import numpy as np", "from Bio.Align import Alignment", "from Bio.Align.analysis import calculate_dn_ds",
                          "from Bio.codonalign.codonseq import CodonSeq, cal_dn_ds", "from Bio.Seq import Seq"])
    with harness.rejects(strict=True) as r:
        new = analysis.calculate_dn_ds(pair_alignment(a, b), method=method, k=k, cfreq=cfreq)
    if not r.ok:
        return
    with harness.rejects(strict=True) as r:
        old = cal_dn_ds(CodonSeq(a), CodonSeq(b), method=method, k=k, cfreq=cfreq)
        back = analysis.calculate_dn_ds(pair_alignment(b, a), method=method, k=k, cfreq=cfreq)
    if not r.ok:
        return
    tol = 2e-2 if method == "ML" else 1e-6
    check(same(old, new, tol), f"Bio.codonalign and Bio.Align.analysis give different dN and dS for the same two sequences ({method})", f"dnds: old and new ({method})",
          dict(old=old), dict(new=new))
    if method != "ML":
        check(same(new, back, 1e-6), f"dN and dS change when the two sequences are swapped ({method})", f"dnds: symmetric ({method})", new, back)
    if a == b:
        check(same(new, (0, 0), 1e-6), f"Two identical sequences have a dN or dS that is not 0 ({method})", f"dnds: identical ({method})", (0, 0), new)
    elif style == "synonymous" and method == "NG86" and all(sum(x != y for x, y in zip(a[i : i + 3], b[i : i + 3])) <= 1 for i in range(0, len(a), 3)):
        # Synonymous codons that differ at two or three positions are joined by paths through other amino acids.
        check(abs(new[0]) < 1e-9, "Sequences that differ only by synonymous codons have a dN above 0 (NG86)", "dnds: synonymous changes", 0, new[0])
    if method in ("NG86", "LWL85") and all(np.isfinite(new)):
        check(new[0] >= -1e-9 and new[1] >= -1e-9 or -1 in new, f"dN or dS is negative ({method})", f"dnds: sign ({method})", ">= 0", new)


def codon_records(seqs):
    return [SeqRecord(CodonSeq(s), id=n) for s, n in zip(seqs, NAMES)]


def msa_alignment(seqs):
    n = len(seqs[0])
    return Alignment([SeqRecord(Seq(s), id=name) for s, name in zip(seqs, NAMES)], np.array([[0, n]] * len(seqs)))


def mode_matrix(p):
    count = p.int(2, 4)
    seqs, _ = family(p, count, max_codons=10)
    method = harness.setting("method", p.pick(["NG86", "LWL85", "YN00"]), "NG86")
    tree_method = harness.setting("tree_method", p.pick(["UPGMA", "NJ"]), "UPGMA")
    with harness.rejects(strict=True) as r:
        new_dn, new_ds = analysis.calculate_dn_ds_matrix(msa_alignment(seqs), method=method)
    if not r.ok:
        return
    with harness.rejects(strict=True) as r:
        aln = CodonAlignment(codon_records(seqs))
        old_dn, old_ds = aln.get_dn_ds_matrix(method=method)
        trees = aln.get_dn_ds_tree(dn_ds_method=method, tree_method=tree_method) if count > 2 else None
    if not r.ok:
        return
    check(old_dn.names == new_dn.names == NAMES[:count], "The dN matrix has other names than the alignment rows", "matrix: names", NAMES[:count], new_dn.names)
    for i in range(count):
        check(same(old_dn[i], new_dn[i], 1e-6) and same(old_ds[i], new_ds[i], 1e-6), f"Bio.codonalign and Bio.Align.analysis give different dN or dS matrices ({method})",
              f"matrix: old and new ({method})", dict(dn=old_dn[i], ds=old_ds[i]), dict(dn=new_dn[i], ds=new_ds[i]))
        for j in range(i):
            pair = analysis.calculate_dn_ds(pair_alignment(seqs[i], seqs[j]), method=method)
            check(same((new_dn[i, j], new_ds[i, j]), pair, 1e-6), "A cell of the dN/dS matrix differs from dN/dS of that pair of sequences", "matrix: cell",
                  pair, (new_dn[i, j], new_ds[i, j]))
    if trees:
        for tree in trees:
            names = sorted(t.name for t in tree.get_terminals())
            check(names == sorted(NAMES[:count]), "The dN or dS tree does not hold every sequence once", "matrix: tree taxa", sorted(NAMES[:count]), names)


def mode_mktest(p):
    first, second = p.int(1, 3), p.int(1, 3)
    seqs, _ = family(p, first + second, max_codons=10)
    species = ["one"] * first + ["two"] * second
    harness.note("species", species)
    with harness.rejects(strict=True) as r:
        new = analysis.mktest(msa_alignment(seqs), species=species)
    if not r.ok:
        return
    with harness.rejects(strict=True) as r:
        records = codon_records(seqs)
        old = old_mktest([CodonAlignment(records[:first]), CodonAlignment(records[first:])])
        swapped = analysis.mktest(msa_alignment(seqs[first:] + seqs[:first]), species=species[first:] + species[:first])
    if not r.ok:
        return
    check(same(old, new, 1e-6), "Bio.codonalign and Bio.Align.analysis give different McDonald-Kreitman p-values", "mktest: old and new", dict(old=old), dict(new=new))
    check(np.isnan(new) or -1e-9 <= new <= 1 + 1e-9, "The McDonald-Kreitman p-value is outside 0 to 1", "mktest: range", "0..1", new)
    check(same(new, swapped, 1e-6), "The McDonald-Kreitman p-value changes with the order of the species", "mktest: species order", new, swapped)


def mode_build(p):
    count = p.int(1, 4)
    length = p.int(2, 10)
    base = coding(p, length)
    coding_seqs, proteins, rows = [], [], []
    for _ in range(count):
        codons = mutate(p, base, "any")
        keep = [i for i in range(length) if p.int(0, 5) != 0] or [0]  # this sequence lacks some codons
        codons_kept = [codons[i] for i in keep]
        coding_seqs.append("".join(codons_kept))
        proteins.append("".join(TABLE.forward_table[c] for c in codons_kept))
        rows.append("".join(TABLE.forward_table[codons[i]] if i in keep else "-" for i in range(length)))
    flank = p.pick(["", "", "GG", "TTAGC"])  # untranslated bases around the coding sequence
    nucleotides = [flank + s + flank[::-1] for s in coding_seqs]
    complete = harness.setting("complete_protein", p.pick([False, False, True]), False)
    harness.note("protein alignment", dict(zip(NAMES, rows)))
    harness.note("nucleotide sequences", dict(zip(NAMES, nucleotides)))
    pro = MultipleSeqAlignment([SeqRecord(Seq(r), id=n) for r, n in zip(rows, NAMES)])
    nucs = [SeqRecord(Seq(s), id=n) for s, n in zip(nucleotides, NAMES)]
    with harness.rejects(strict=True) as r:
        built = codonalign.build(pro, nucs, complete_protein=complete)
    if not r.ok:
        return
    check(len(built) == count and built.get_alignment_length() == 3 * length, "codonalign.build returns a codon alignment of another size than the protein alignment",
          "build: size", (count, 3 * length), (len(built), built.get_alignment_length()))
    for i in range(count):
        row = str(built[i].seq)
        if flank:  # the flanks can hold another reading frame that codes for the same protein
            check(row.replace("-", "") in nucleotides[i], "A row of the codon alignment without its gaps is not part of the nucleotide sequence", "build: part of the sequence",
                  nucleotides[i], row)
        else:
            check(row.replace("-", "") == coding_seqs[i], "A row of the codon alignment without its gaps is not the coding sequence", "build: coding sequence", coding_seqs[i], row)
        under = "".join("-" if row[j : j + 3] == "---" else TABLE.forward_table.get(row[j : j + 3], "?") for j in range(0, len(row), 3))
        check(under == rows[i], "A codon of the codon alignment does not stand under its amino acid", "build: codon under amino acid", rows[i], under)
    if flank or any(set(r) == {"-"} for r in ["".join(col) for col in zip(*rows)]):
        return  # codon_align takes the coding sequence only; an Alignment cannot hold a column of gaps only
    with harness.rejects(strict=True) as r:
        new = codon_align(pro.alignment, nucs)
    if not r.ok:
        return
    got = [str(new[i]) for i in range(count)]
    want = [str(built[i].seq) for i in range(count)]
    check(got == want, "Bio.Align.codon_align and codonalign.build give different codon alignments", "build: old and new", want, got)


def mode_codonseq(p):
    length = p.int(1, 10)
    codons = coding(p, length)
    if p.bool():
        codons[p.int(0, length - 1)] = p.pick(["TAA", "TAG", "TGA"])
    gaps = sorted({p.int(0, length) for _ in range(p.int(0, 2))})
    gapped = list(codons)
    for at in reversed(gaps):
        gapped.insert(at, "---")
    text = "".join(gapped)
    harness.note("codon sequence", text)
    with harness.rejects(strict=True) as r:
        seq = CodonSeq(text)
        protein = str(seq.translate())
        count = seq.get_codon_num()
        each = [seq.get_codon(i) for i in range(len(gapped))]
        reverse = str(seq.get_codon(slice(None, None, -1)))
        ungapped = seq.ungap()
        table = seq.get_full_rf_table()
        full = seq.full_translate()
        plain = seq.toSeq()
        again = CodonSeq.from_seq(Seq(text))
    if not r.ok:
        return
    want = "".join(TABLE.forward_table.get(c, "*") for c in codons)
    check(protein == want, "CodonSeq.translate returns another protein than the codons code for", "codonseq: translate", want, protein)
    check(count == length, "CodonSeq.get_codon_num does not count the codons", "codonseq: codon count", length, count)
    check(each == gapped, "CodonSeq.get_codon returns another codon than the one at that position", "codonseq: get_codon", gapped, each)
    check(reverse == "".join(reversed(gapped)), "A reversed codon slice does not keep each codon whole", "codonseq: reversed slice", "".join(reversed(gapped)), reverse)
    check(str(ungapped) == "".join(codons) and isinstance(ungapped, CodonSeq), "CodonSeq.ungap does not return the codons without gaps", "codonseq: ungap", "".join(codons),
          str(ungapped))
    check(len(table) == len(gapped), "The full reading-frame table does not have one entry per codon or gap", "codonseq: full rf table", len(gapped), table)
    want_full = "".join("-" if c == "---" else TABLE.forward_table.get(c, "*") for c in gapped)
    check(str(full).replace("-", "") == want and len(str(full)) == len(want_full), "CodonSeq.full_translate returns another protein than the codons code for",
          "codonseq: full_translate", want_full, str(full))
    check(str(plain) == text and str(again) == text, "CodonSeq.toSeq or from_seq changes the letters", "codonseq: conversion", text, (str(plain), str(again)))
    with harness.rejects(strict=True) as r:
        aln = CodonAlignment([SeqRecord(CodonSeq(text), id="Alpha"), SeqRecord(CodonSeq(text), id="Beta")])
        size = aln.get_aln_length()
        msa = aln.toMultipleSeqAlignment()
        part = aln[:, :3]
        shown = str(aln)
        twice = aln + aln
    if not r.ok:
        return
    check(size == len(gapped), "CodonAlignment.get_aln_length does not count the codon columns", "codonseq: alignment length", len(gapped), size)
    check(str(msa[0].seq) == text and str(part[0].seq) == text[:3] and "CodonAlignment with 2 rows" in shown, "CodonAlignment conversion or slicing changes the letters",
          "codonseq: alignment conversion", text, str(msa[0].seq))
    check(twice.get_alignment_length() == 2 * len(text), "Adding two codon alignments does not join their columns", "codonseq: alignment addition", 2 * len(text),
          twice.get_alignment_length())


def mode_aligner(p):
    length = p.int(1, 10)
    codons = coding(p, length)
    protein = "".join(TABLE.forward_table[c] for c in codons)
    dna = "".join(codons)
    change = p.pick(["none", "none", "rna", "insert one base", "delete one base", "mismatch", "flanks"])
    if change == "rna":
        dna = dna.replace("T", "U")
    elif change == "insert one base":
        at = 3 * p.int(1, length)
        dna = dna[:at] + p.pick("ACGT") + dna[at:]
    elif change == "delete one base" and length > 2:
        at = 3 * p.int(1, length - 1)
        dna = dna[:at] + dna[at + 1 :]
    elif change == "mismatch":
        at = p.int(0, length - 1)
        dna = dna[: 3 * at] + p.pick(SENSE) + dna[3 * at + 3 :]
    elif change == "flanks":
        dna = "GG" + dna + "C"
    frameshift = harness.setting("frameshift_score", p.pick([-3.0, -1.0, -10.0]), -3.0)
    options = {"frameshift_score": frameshift}
    short = p.pick([None, None, "f", "n", "p", "o", "t", "m"])  # the short names of the scores
    if short == "m":
        options = {"m": (1.0, 0.0)}
    elif short:
        options = {short: frameshift}
    own = harness.setting("codon_table", p.bool(), False)
    kinds = harness.setting("type of the sequences", p.pick(["str", "str", "Seq", "SeqRecord"]), "str")
    wrap = {"str": str, "Seq": Seq, "SeqRecord": lambda s: SeqRecord(Seq(s), id="x")}[kinds]
    given = ", ".join([*(["codon_table=CodonTable.generic_by_id[1]"] if own else []), *(f"{k}={v!r}" for k, v in options.items())])
    shown = {"str": "{!r}", "Seq": "Seq({!r})", "SeqRecord": "SeqRecord(Seq({!r}), id='x')"}[kinds]
    harness.note("protein", protein)
    harness.note("nucleotides", dna)
    harness.note("change", change)
    harness.code(f"aligner = CodonAligner({given})", f"protein, nucleotides = {shown.format(protein)}, {shown.format(dna)}", "print(aligner.score(protein, nucleotides))", "alignments = aligner.align(protein, nucleotides)", "print(alignments[0])", imports=["from Bio.Align import CodonAligner", "from Bio.Data import CodonTable", "from Bio.Seq import Seq", "from Bio.SeqRecord import SeqRecord"])
    with harness.rejects(strict=True) as r:
        aligner = CodonAligner(*([TABLE] if own else []), **options)
        score = aligner.score(wrap(protein), wrap(dna))
        alignments = aligner.align(wrap(protein), wrap(dna))
        first = alignments[0] if len(alignments) else None
        text = str(first) if first is not None else ""
    if not r.ok:
        return
    check(abs(alignments.score - score) < 1e-9, "CodonAligner.align and CodonAligner.score give different scores", "aligner: score", score, alignments.score)
    if change in ("none", "rna"):
        check(score == length, "The score of a protein against its own coding sequence is not its length", "aligner: own coding sequence", length, score)
    check(score <= length + 1e-9, "The codon alignment score is above the number of amino acids", "aligner: score bound", length, score)
    if first is None:
        return
    check(len(text) > 0, "The codon alignment prints as empty text", "aligner: text")
    matches = 0
    for (p0, p1), (n0, n1) in zip(*first.aligned):
        check(n1 - n0 == 3 * (p1 - p0), "An aligned block does not hold three nucleotides per amino acid", "aligner: block size", 3 * (p1 - p0), n1 - n0)
        for i in range(p1 - p0):
            codon = dna[n0 + 3 * i : n0 + 3 * i + 3].replace("U", "T")
            matches += TABLE.forward_table.get(codon) == protein[p0 + i]
    if change in ("none", "rna", "flanks"):
        check(matches == length, "The aligned codons do not translate to the aligned amino acids", "aligner: codons translate", length, matches)


RUN = {name: globals()["mode_" + name] for name in MODES}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    RUN[mode](p)


def seeds():
    out = []
    for i in range(len(MODES)):
        out.append(bytes(64) + bytes([i]))  # values are read from the end, so the last byte picks the mode
        for k in range(10):
            out.append(bytes([(3 * i + 19 * j + 37 * k + j * k) % 256 for j in range(160)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
