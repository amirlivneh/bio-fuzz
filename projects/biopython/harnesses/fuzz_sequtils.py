#!/usr/bin/env python3
"""Fuzz Biopython's sequence utilities (``Bio.SeqUtils``) against their definitions.

Each input is a DNA or protein sequence and the settings of one family of functions:

1. Checksums: ``crc32`` vs zlib, ``seguid`` vs SHA-1; ``seq1(seq3(x))`` gives ``x`` back.
2. ``molecular_weight`` (DNA, RNA, protein; single or double stranded, linear or circular,
   average or monoisotopic) is additive: joining two molecules loses exactly one water.
3. Melting temperatures: ``Tm_Wallace`` vs its formula; ``Tm_NN`` and ``Tm_GC`` are finite over
   every thermodynamic table, salt correction and concentration, and a perfect duplex melts at
   the same temperature whichever strand is given.
4. ``ProteinAnalysis``: amino-acid counts and percentages, aromaticity, GRAVY and the extinction
   coefficient vs their formulas; the net charge at the isoelectric point is zero.
5. ``nt_search`` vs a direct scan, ``GC_skew`` vs a direct count, and windowed local composition
   complexity (``lcc_mult``) vs the single-window function (``lcc_simp``).
6. ``CodonAdaptationIndex``: the index is in (0, 1] and ``optimize`` keeps the protein.
"""

import base64
import collections
import hashlib
import math
import zlib

from biofuzz import harness

with harness.instrumented_imports("Bio"):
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
    with harness.rejects(ValueError):
        mt.Tm_NN(s, c_seq=rc[::-1][: len(s)], shift=p.int(-1, 1), check=p.bool(), strict=False)
        mt.Tm_NN(s.replace("T", "U"), nn_table=mt.RNA_NN1)
        mt.Tm_NN(s, nn_table=mt.R_DNA_NN1)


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
    x.instability_index(), x.secondary_structure_fraction(), x.molecular_weight()
    if n >= 9:
        x.flexibility()
        x.protein_scale(ProtParamData.kd, p.int(2, 9), p.pick([1.0, 0.4]))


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
    window = p.int(1, 30)
    skew = GC_skew(s, window)
    want = []
    for i in range(0, len(s), window):
        part = s[i:i + window]
        g, c = part.count("G"), part.count("C")
        want.append((g - c) / (g + c) if g + c else 0.0)
    harness.check(len(skew) == len(want) and all(abs(a - b) < 1e-9 for a, b in zip(skew, want)), "GC_skew differs from (G - C) / (G + C) per window",
                  check="GC skew", expected=want, got=skew)
    GC123(s)
    if len(s) >= 3:
        six_frame_translations(s)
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
