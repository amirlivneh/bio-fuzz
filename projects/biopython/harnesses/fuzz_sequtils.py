#!/usr/bin/env python3
"""Fuzz Biopython's sequence utilities (``Bio.SeqUtils``) against their definitions.

Each input is a DNA or protein sequence and the settings of one family of functions:

1. Checksums: ``crc32`` vs zlib, ``seguid`` vs SHA-1; ``seq1(seq3(x))`` gives ``x`` back.
2. ``molecular_weight`` (DNA, RNA, protein; single or double stranded, linear or circular,
   average or monoisotopic) is additive: joining two molecules loses exactly one water.
3. Melting temperatures: ``Tm_Wallace`` vs its formula; ``Tm_NN`` and ``Tm_GC`` are finite over
   every thermodynamic table, salt correction and concentration, and a perfect duplex melts at
   the same temperature whichever strand is given. ``Tm_NN`` without salt correction vs the
   nearest-neighbor sum, for the DNA, RNA and RNA/DNA tables, with T or U in the sequence.
4. ``ProteinAnalysis``: amino-acid counts and percentages, aromaticity, GRAVY, the extinction
   coefficient, instability index, secondary structure fractions, flexibility and
   ``protein_scale`` vs their formulas; the net charge at the isoelectric point is zero.
5. ``nt_search`` vs a direct scan, also with ambiguous letters; ``GC_skew`` and ``GC123`` vs a
   direct count; the six frames of ``six_frame_translations`` vs a codon table; windowed local
   composition complexity (``lcc_mult``) vs the single-window function (``lcc_simp``).
   DNA and RNA, upper and lower case, with N.
6. ``CodonAdaptationIndex``: the index vs the geometric mean of the codon weights, and
   ``optimize`` keeps the protein.
"""

import base64
import collections
import hashlib
import math
import zlib

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio.Data import CodonTable, IUPACData
    from Bio.Seq import Seq
    from Bio.SeqUtils import (CheckSum, CodonAdaptationIndex, GC123, GC_skew, IsoelectricPoint, MeltingTemp as mt, lcc,
                              molecular_weight, nt_search, seq1, seq3, six_frame_translations)
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    from Bio.SeqUtils import ProtParamData

import warnings  # noqa: E402

warnings.filterwarnings("ignore")
AA = "ACDEFGHIKLMNPQRSTVWY"
COMP = str.maketrans("ACGT", "TGCA")
NN_TABLES = ["DNA_NN1", "DNA_NN2", "DNA_NN3", "DNA_NN4"]
MORE_NN_TABLES = NN_TABLES + ["RNA_NN1", "RNA_NN2", "RNA_NN3", "R_DNA_NN1"]
CODONS = {**CodonTable.unambiguous_dna_by_id[1].forward_table, **dict.fromkeys(CodonTable.unambiguous_dna_by_id[1].stop_codons, "*")}
WHY_GC = "The G+C content by codon position is used to find genes and to compare genomes."
WHY_SCALE = "These profiles are read residue by residue, for example to choose peptides for antibodies."


def draw_seq(p, letters, lo, hi):
    return "".join(p.pick(letters) for _ in range(p.int(lo, hi)))


def checksums(p):
    s = draw_seq(p, "ACGTNacgt" if p.bool() else AA, 0, 60)
    harness.note("sequence", s)
    harness.code(f"s = {s!r}", "print(CheckSum.crc32(s), CheckSum.seguid(s), CheckSum.crc64(s), CheckSum.gcg(s))",
                 imports=["from Bio.SeqUtils import CheckSum"])
    harness.check(CheckSum.crc32(s) == zlib.crc32(s.encode()), "CheckSum.crc32 differs from zlib's CRC-32", check="crc32 equals zlib",
                  expected=zlib.crc32(s.encode()), got=CheckSum.crc32(s))
    want = base64.b64encode(hashlib.sha1(s.upper().encode()).digest()).decode().rstrip("=")
    harness.check(CheckSum.seguid(s) == want, "CheckSum.seguid differs from the base64 SHA-1 of the upper-case sequence",
                  check="seguid equals SHA-1", expected=want, got=CheckSum.seguid(s),
                  why="SEGUIDs identify sequences across databases; a wrong one links the wrong records.")
    harness.check(CheckSum.crc64(s) == CheckSum.crc64(Seq(s)) and CheckSum.gcg(s) == CheckSum.gcg(Seq(s)),
                  "A checksum differs between a string and a Seq of the same letters", check="checksum of str equals Seq")
    prot = draw_seq(p, AA, 0, 40)
    harness.check(seq1(seq3(prot)) == prot, "seq1(seq3(x)) does not give x back", check="seq1 inverts seq3", expected=prot, got=seq1(seq3(prot)))


def weights(p):
    kind = p.pick(["DNA", "RNA", "protein"])
    letters = {"DNA": "ACGT", "RNA": "ACGU", "protein": AA}[kind]
    a, b = draw_seq(p, letters, 1, 30), draw_seq(p, letters, 1, 30)
    kw = dict(seq_type=kind, double_stranded=harness.setting("double_stranded", p.bool() and kind != "protein", False),
              monoisotopic=harness.setting("monoisotopic", p.bool(), False))
    harness.note("molecules", (a, b))
    harness.code(f"a, b = {a!r}, {b!r}", f"kw = {kw!r}", "print(molecular_weight(a + b, **kw), molecular_weight(a, **kw) + molecular_weight(b, **kw))",
                 imports=["from Bio.SeqUtils import molecular_weight"])
    wa, wb, wab = molecular_weight(a, **kw), molecular_weight(b, **kw), molecular_weight(a + b, **kw)
    water = (18.010565 if kw["monoisotopic"] else 18.0153) * (2 if kw["double_stranded"] else 1)
    harness.check(abs(wab - (wa + wb - water)) < 1e-3, f"The molecular weight of two joined {kind} molecules is not the sum of the "
                  "two minus one water per strand", check="molecular weight is additive", expected=wa + wb - water, got=wab,
                  why="Molecular weights set how much of a primer or protein goes into an experiment.")
    if kind != "protein":
        circ = molecular_weight(a, circular=True, **kw)
        harness.check(abs(circ - (wa - water)) < 1e-3, f"Circular {kind} does not weigh one water per strand less than linear",
                      check="circular weight", expected=wa - water, got=circ)
    harness.check(abs(molecular_weight(Seq(a), **kw) - wa) < 1e-9, "molecular_weight differs between a string and a Seq", check="weight of str equals Seq")


def nearest_neighbor_tm(s, table, dnac1, dnac2):
    """Melting temperature of a perfect duplex without salt correction: the sum over the table, in Celsius."""
    terms = ["init", "init_oneG/C" if set(s) & set("GC") else "init_allA/T"]
    terms += ["init_A/T" if c in "AT" else "init_G/C" for c in (s[0], s[-1])] + ["init_5T/A"] * ((s[0] == "T") + (s[-1] == "A"))
    for i in range(len(s) - 1):
        pair = f"{s[i:i + 2]}/{s[i:i + 2].translate(COMP)}"
        terms.append(pair if pair in table else pair[::-1])
    enthalpy, entropy = (sum(table[t][k] for t in terms) for k in (0, 1))
    return 1000 * enthalpy / (entropy + 1.987 * math.log((dnac1 - dnac2 / 2) * 1e-9)) - 273.15


def melting(p):
    s = draw_seq(p, "ACGT", 2, 40)
    harness.note("sequence", s)
    wallace = 4.0 * (s.count("G") + s.count("C")) + 2.0 * (s.count("A") + s.count("T"))
    harness.code(f"s = {s!r}", imports=["from Bio.SeqUtils import MeltingTemp as mt"])
    harness.check(abs(mt.Tm_Wallace(s) - wallace) < 1e-9, "Tm_Wallace differs from 4(G+C) + 2(A+T)", check="Wallace rule", expected=wallace,
                  got=mt.Tm_Wallace(s))
    conc = dict(Na=harness.setting("Na", p.pick([50, 0, 1, 150, 1000]), 50), K=harness.setting("K", p.pick([0, 50]), 0),
                Tris=harness.setting("Tris", p.pick([0, 10]), 0), Mg=harness.setting("Mg", p.pick([0, 1.5, 10]), 0),
                dNTPs=harness.setting("dNTPs", p.pick([0, 0.2, 2]), 0))
    rc = s.translate(COMP)[::-1]
    table = harness.setting("nn_table", p.pick(NN_TABLES), "DNA_NN3")
    saltcorr = harness.setting("saltcorr", p.pick([5, 0, 1, 2, 3, 4, 6, 7]), 5)
    kw = dict(nn_table=getattr(mt, table), saltcorr=saltcorr, dnac1=p.pick([25, 250, 1]), dnac2=p.pick([25, 0, 250]),
              selfcomp=harness.setting("selfcomp", p.bool(), False), **conc)
    if kw["dnac1"] < kw["dnac2"]:
        kw["dnac1"], kw["dnac2"] = kw["dnac2"], kw["dnac1"]
    shown = {k: (table if k == "nn_table" else v) for k, v in kw.items()}
    harness.note("Tm_NN settings", shown)
    harness.code("print(mt.Tm_NN(s, " + ", ".join(f"{k}={'mt.' + table if k == 'nn_table' else repr(v)}" for k, v in kw.items()) + "))")
    with harness.rejects(ValueError, ZeroDivisionError) as r:  # e.g. no cations at all: log(0) is refused
        t1 = mt.Tm_NN(s, **kw)
        t2 = mt.Tm_NN(rc, **kw)
    if r.ok:
        harness.check(math.isfinite(t1), "Tm_NN returns a melting temperature that is not a number", check="Tm_NN finite", got=t1)
        harness.check(abs(t1 - t2) < 1e-6, "Tm_NN gives a duplex two melting temperatures, depending on which strand is passed",
                      check="Tm_NN strand symmetry", expected=t1, got=t2,
                      why="A duplex has one melting temperature; primer design tools read it from either strand.")
    valueset = harness.setting("valueset", p.int(1, 8), 7)
    gc_corr = harness.setting("Tm_GC saltcorr", p.pick([0, 1, 2, 3, 4, 5]), 0)
    with harness.rejects(ValueError, ZeroDivisionError) as r:
        g1 = mt.Tm_GC(s, valueset=valueset, saltcorr=gc_corr, **conc)
        g2 = mt.Tm_GC(rc, valueset=valueset, saltcorr=gc_corr, **conc)
    if r.ok:
        harness.check(math.isfinite(g1) and abs(g1 - g2) < 1e-6, "Tm_GC differs between a sequence and its reverse complement",
                      check="Tm_GC strand symmetry", expected=g1, got=g2)
        base = mt.chem_correction(g1, DMSO=p.pick([0, 3, 10]), fmd=p.pick([0, 5]), fmdmethod=1)
        harness.check(base <= g1 + 1e-9, "DMSO or formamide raises the melting temperature", check="chemical correction lowers Tm",
                      expected=g1, got=base)
    shift, clean = p.int(-1, 1), p.bool()
    with harness.rejects(ValueError) as r:
        shifted = mt.Tm_NN(s, c_seq=rc[::-1], shift=shift, check=clean, strict=False)
    if r.ok and shift == 0:
        harness.check(abs(shifted - mt.Tm_NN(s)) < 1e-6, "Tm_NN gives another melting temperature when the perfect complement is passed as c_seq",
                      check="Tm_NN with the complement given", expected=mt.Tm_NN(s), got=shifted)
    name = p.pick(MORE_NN_TABLES)
    harness.code(f"print(mt.Tm_NN(s, nn_table=mt.{name}, dnac1={kw['dnac1']}, dnac2={kw['dnac2']}, saltcorr=0), "
                 f"mt.Tm_NN(s.replace('T', 'U'), nn_table=mt.{name}, dnac1={kw['dnac1']}, dnac2={kw['dnac2']}, saltcorr=0))")
    want = nearest_neighbor_tm(s, getattr(mt, name), kw["dnac1"], kw["dnac2"])
    for text in (s, s.replace("T", "U")):
        got = mt.Tm_NN(text, nn_table=getattr(mt, name), dnac1=kw["dnac1"], dnac2=kw["dnac2"], saltcorr=0)
        harness.check(abs(got - want) < 1e-6, f"Tm_NN with the table {name} differs from the nearest-neighbor sum over that table", check="Tm_NN nearest-neighbor sum",
                      expected=want, got=got, why="Primers and probes are chosen by this temperature.")


def protein(p):
    s = draw_seq(p, AA, 1, 60)
    harness.note("protein", s)
    harness.code(f"x = ProteinAnalysis({s!r})", imports=["from Bio.SeqUtils.ProtParam import ProteinAnalysis"])
    x = ProteinAnalysis(s, monoisotopic=p.bool())
    n, counts = len(s), collections.Counter(s)
    harness.check({k: v for k, v in x.count_amino_acids().items() if v} == dict(counts), "count_amino_acids differs from a direct count",
                  check="amino acid counts", expected=dict(counts), got=x.count_amino_acids())
    pct = x.amino_acids_percent
    pct = pct() if callable(pct) else pct
    total = sum(pct.values())
    harness.check(abs(total - 100.0) < 1e-6 or abs(total - 1.0) < 1e-9, "Amino-acid percentages do not add up to 100", check="percentages add up",
                  expected=100.0, got=total)
    arom = (counts["F"] + counts["W"] + counts["Y"]) / n
    harness.check(abs(x.aromaticity() - arom) < 1e-9, "aromaticity differs from (F + W + Y) / length", check="aromaticity", expected=arom,
                  got=x.aromaticity())
    gravy = sum(ProtParamData.kd[c] for c in s) / n
    harness.check(abs(x.gravy() - gravy) < 1e-9, "gravy differs from the mean Kyte-Doolittle hydropathy", check="gravy", expected=gravy, got=x.gravy())
    ext = (counts["W"] * 5500 + counts["Y"] * 1490, counts["W"] * 5500 + counts["Y"] * 1490 + (counts["C"] // 2) * 125)
    harness.check(tuple(x.molar_extinction_coefficient()) == ext, "The molar extinction coefficient differs from 5500 W + 1490 Y (+ 125 per cystine)",
                  check="extinction coefficient", expected=ext, got=tuple(x.molar_extinction_coefficient()),
                  why="Protein concentration is measured from absorbance with this coefficient.")
    pi = x.isoelectric_point()
    charge = x.charge_at_pH(pi)
    harness.check(abs(charge) < 0.05, "The net charge at the isoelectric point is not zero", check="charge at pI is zero",
                  expected=0.0, got=(pi, charge), why="The isoelectric point is by definition the pH of zero net charge.")
    harness.check(x.charge_at_pH(2.0) >= x.charge_at_pH(7.0) >= x.charge_at_pH(12.0), "Net charge rises with pH", check="charge falls with pH",
                  got=[x.charge_at_pH(v) for v in (2.0, 7.0, 12.0)])
    ip = IsoelectricPoint.IsoelectricPoint(s)
    harness.check(abs(ip.pi() - pi) < 1e-6, "IsoelectricPoint and ProteinAnalysis disagree on the isoelectric point", check="two pI routes agree",
                  expected=pi, got=ip.pi())
    want = 10.0 / n * sum(ProtParamData.DIWV[a][b] for a, b in zip(s, s[1:]))
    harness.check(abs(x.instability_index() - want) < 1e-6, "The instability index differs from 10 / length times the sum of the dipeptide weights",
                  check="instability index", expected=want, got=x.instability_index(), why="A value above 40 is read as an unstable protein.")
    want = [sum(counts[c] for c in group) / n for group in ("EMALK", "NPGSD", "VIYFWLT")]
    got = list(x.secondary_structure_fraction())
    harness.check(all(abs(a - b) < 1e-9 for a, b in zip(got, want)), "secondary_structure_fraction differs from the share of the documented helix, turn "
                  "and sheet residues", check="secondary structure fractions", expected=want, got=got)
    want = molecular_weight(s, "protein", monoisotopic=x.monoisotopic)
    harness.check(abs(x.molecular_weight() - want) < 1e-6, "ProteinAnalysis and molecular_weight give one protein two molecular weights",
                  check="two weight routes agree", expected=want, got=x.molecular_weight())
    if n >= 9:
        window, edge = p.int(2, 9), p.pick([1.0, 0.4])
        got = x.protein_scale(ProtParamData.kd, window, edge)
        if window % 2:  # an even window has no central residue
            half = window // 2
            weight = [edge + (1.0 - edge) * (half - abs(j - half)) / half for j in range(window)]
            want = [sum(w * ProtParamData.kd[c] for w, c in zip(weight, s[i:i + window])) / sum(weight) for i in range(n - window + 1)]
            harness.code(f"print(x.protein_scale(ProtParamData.kd, {window}, {edge}))", imports=["from Bio.SeqUtils import ProtParamData"])
            harness.check(len(got) == len(want) and all(abs(a - b) < 1e-6 for a, b in zip(got, want)), "protein_scale differs from the weighted mean of the "
                          "scale over each window", check="protein_scale windows", expected=want, got=got, why=WHY_SCALE)
        # Vihinen 1994: a window of nine residues with these weights, whose sum is 5.25
        weight = [0.25, 0.4375, 0.625, 0.8125, 1.0, 0.8125, 0.625, 0.4375, 0.25]
        want = [sum(w * ProtParamData.Flex[c] for w, c in zip(weight, s[i:i + 9])) / 5.25 for i in range(n - 8)]
        got = x.flexibility()
        harness.code("print(x.flexibility())")
        if p.bool():
            harness.check(len(got) == len(want), "flexibility leaves out the last window of the protein", check="flexibility window count",
                          expected=len(want), got=len(got), why=WHY_SCALE)
        harness.check(all(abs(a - b) < 1e-6 for a, b in zip(got, want)), "flexibility differs from the weighted mean over each window of nine residues",
                      check="flexibility windows", expected=want, got=got, why=WHY_SCALE)


def check_gc123(s, kind):
    """``GC123`` against a direct count: all letters, then the first, second and third codon positions."""
    parts = [s.upper(), *(s.upper()[i::3] for i in range(3))]
    known = [sum(x.count(c) for c in "ACGTU") for x in parts]
    if not known[0]:
        return  # no letter that counts
    want = [100.0 * (x.count("G") + x.count("C")) / n if n else 0.0 for x, n in zip(parts, known)]
    harness.code(f"print(GC123({s!r}))", imports=["from Bio.SeqUtils import GC123"])
    try:
        got = list(GC123(s))
    except ZeroDivisionError:  # no letter that GC123 counts
        got = None
    harness.check(got is not None and all(abs(a - b) < 1e-9 for a, b in zip(got, want)), f"GC123 differs from a direct count of the letters of {kind}",
                  check=f"GC123 equals direct count ({kind})", expected=want, got=got, why=WHY_GC)


def check_six_frames(s):
    """The letters of ``six_frame_translations``: both strands and the three frames of each."""
    dna = s.upper().replace("U", "T")
    other = dna.translate(COMP)
    if "U" in s:
        other = other.replace("T", "U")

    def frame(strand, start):
        return "".join(CODONS[strand[i:i + 3]] for i in range(start, len(strand) - 2, 3))

    back = dna.translate(COMP)[::-1]
    want = [frame(dna, 2), frame(dna, 1), frame(dna, 0), s.lower(), other.lower(), *(frame(back, k)[::-1] for k in (1, 0, 2))]
    harness.code(f"print(six_frame_translations({s!r}))", imports=["from Bio.SeqUtils import six_frame_translations"])
    report = six_frame_translations(s)
    head, rows = report.split("\n")[:2], report.split("\n")[4:]
    got = [""] * 8
    for i in range(0, len(rows) - 1, 10):  # a line with the position, eight lines and an empty line for every 60 letters
        for k in range(8):
            line = rows[i + 1 + k]
            got[k] += line.split()[0] if k == 3 else "".join(line.split())
    harness.check(got == want, "six_frame_translations prints other letters than the two strands and their six reading frames", check="six frames",
                  expected=want, got=got, why="Open reading frames are found by eye in this report.")
    percent = f"{100.0 * (dna.count('G') + dna.count('C')) / len(dna):.2f} %GC"
    harness.check(head[1].endswith(f"{len(s)} nt, {percent}"), "six_frame_translations prints another length or G+C content than the sequence has",
                  check="six frames header", expected=f"{len(s)} nt, {percent}", got=head[1])
    if not set(s) & set("Uu"):  # the header of RNA counts no U, as in the documentation
        want = "GC_Frame: " + " ".join(f"{c.lower()}:{dna.count(c)}" for c in "ATGC")
        harness.check(head[0].strip() == want, "six_frame_translations prints other letter counts than the sequence has", check="six frames letter counts",
                      expected=want, got=head[0], priority=harness.LOW)


def searching(p):
    s = draw_seq(p, "ACGT", 1, 80)
    sub = draw_seq(p, "ACGT", 1, 5)
    harness.note("sequence", s)
    harness.note("pattern", sub)
    got = nt_search(s, sub)[1:]
    want = [i for i in range(len(s) - len(sub) + 1) if s[i:i + len(sub)] == sub]
    harness.check(got == want, "nt_search misses or invents a match", check="nt_search equals direct scan", expected=want, got=got)
    amb = draw_seq(p, "ACGTNRYWSMK", 1, 4)
    harness.check(all(0 <= i <= len(s) - len(amb) for i in nt_search(s, amb)[1:]), "nt_search returns a position outside the sequence",
                  check="nt_search positions in range", got=nt_search(s, amb))
    want = [i for i in range(len(s) - len(amb) + 1) if amb and all(c in IUPACData.ambiguous_dna_values[a] for a, c in zip(amb, s[i:]))]
    harness.check(nt_search(s, amb)[1:] == want, "nt_search with ambiguous letters misses or invents a match", check="nt_search ambiguous equals direct scan",
                  expected=(amb, want), got=nt_search(s, amb))
    window = p.int(1, 30)
    skew = GC_skew(s, window)
    want = []
    for i in range(0, len(s), window):
        part = s[i:i + window]
        g, c = part.count("G"), part.count("C")
        want.append((g - c) / (g + c) if g + c else 0.0)
    harness.check(len(skew) == len(want) and all(abs(a - b) < 1e-9 for a, b in zip(skew, want)), "GC_skew differs from (G - C) / (G + C) per window",
                  check="GC skew", expected=want, got=skew)
    check_gc123(s, "DNA")
    if len(s) >= 3:
        check_six_frames(s)
    wsize = p.int(2, 12)
    if len(s) >= wsize:
        many = lcc.lcc_mult(s, wsize)
        each = [lcc.lcc_simp(s[i:i + wsize]) for i in range(len(s) - wsize + 1)]
        harness.note("window", wsize)
        harness.code(f"s, w = {s!r}, {wsize}", "print(lcc.lcc_mult(s, w))", "print([lcc.lcc_simp(s[i:i + w]) for i in range(len(s) - w + 1)])",
                     imports=["from Bio.SeqUtils import lcc"])
        harness.check(len(many) == len(each) and all(abs(a - b) < 1e-6 for a, b in zip(many, each)),
                      "lcc_mult gives a window a different complexity from lcc_simp on the same window", check="lcc_mult equals lcc_simp",
                      expected=each, got=many, why="Low-complexity filtering masks different regions depending on which function is used.")
    share = [s.count(c) / len(s) for c in "ACGT" if c in s]
    entropy = -sum(x * math.log(x, 4) for x in share)
    harness.check(abs(lcc.lcc_simp(s) - entropy) < 1e-9, "lcc_simp differs from the entropy of the letters", check="lcc_simp is the entropy", expected=entropy,
                  got=lcc.lcc_simp(s))
    mixed = draw_seq(p, "ACGTNacgtn", 0, 40) or s.lower()
    harness.note("mixed-case sequence", mixed)
    letters = mixed.upper()
    want = []
    for i in range(0, len(letters), window):
        g, c = letters[i:i + window].count("G"), letters[i:i + window].count("C")
        want.append((g - c) / (g + c) if g + c else 0.0)
    skew = GC_skew(mixed, window)
    harness.check(len(skew) == len(want) and all(abs(a - b) < 1e-9 for a, b in zip(skew, want)), "GC_skew differs from (G - C) / (G + C) for lower-case letters",
                  check="GC skew, mixed case", expected=want, got=skew)
    check_gc123(mixed, "DNA in mixed case with N")
    rna = s.replace("T", "U")
    if len(rna) >= 3:
        check_six_frames(rna)
    last = p.int(0, 1)
    if last and len(s) >= 3 and "N" not in letters and len(letters) >= 3:
        check_six_frames(mixed)
    check_gc123(rna, "RNA")  # last: it fails for most RNA (see known_issues in project.yaml)


def relative_adaptiveness(genes, codon):
    """Sharp and Li 1987: how often a codon is used, relative to the most used codon of its amino acid (0.5 for a codon that never occurs)."""
    used = collections.Counter(g[i:i + 3] for g in genes for i in range(0, len(g), 3))
    return (used[codon] or 0.5) / max(used[c] or 0.5 for c, aa in CODONS.items() if aa == CODONS[codon])


def codons(p):
    genes = ["ATG" + "".join(p.pick("ACGT") for _ in range(3 * p.int(1, 20))) for _ in range(p.int(1, 3))]
    genes = [g for g in genes if "*" not in str(Seq(g).translate())]
    if not genes:
        return
    harness.note("reference genes", genes)
    cai = CodonAdaptationIndex([Seq(g) for g in genes])
    for g in genes:
        v = cai.calculate(Seq(g))
        harness.check(0.0 < v <= 1.0 + 1e-9, "The codon adaptation index of a reference gene is outside (0, 1]", check="CAI in range", got=v)
        logs = [math.log(relative_adaptiveness(genes, g[i:i + 3])) for i in range(0, len(g), 3) if g[i:i + 3] not in ("ATG", "TGG")]
        want = math.exp(sum(logs) / len(logs)) if logs else v
        harness.check(abs(v - want) < 1e-9, "The codon adaptation index is not the geometric mean of the relative adaptiveness of the codons",
                      check="CAI formula", expected=want, got=v, why="Genes are redesigned and compared for expression with this index.")
    with harness.rejects():
        best = cai.optimize(Seq(genes[0]), "DNA")
        harness.check(str(Seq(str(best)).translate()) == str(Seq(genes[0]).translate()), "CodonAdaptationIndex.optimize changes the protein",
                      check="optimize keeps the protein", expected=str(Seq(genes[0]).translate()), got=str(Seq(str(best)).translate()))
        harness.check(cai.calculate(best) >= cai.calculate(Seq(genes[0])) - 1e-9, "The optimized sequence has a lower codon adaptation index",
                      check="optimize does not lower CAI")
    str(cai)


FAMILIES = [checksums, weights, melting, protein, searching, codons]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    family = p.pick(FAMILIES)
    harness.feature("family", family.__name__)
    harness.note("functions", family.__name__)
    family(p)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=lambda: harness.mode_seeds(len(FAMILIES)))
