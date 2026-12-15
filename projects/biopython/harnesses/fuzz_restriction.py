#!/usr/bin/env python3
"""Fuzz Biopython's restriction-enzyme analysis (``Bio.Restriction``, about 1,000 enzymes).

Each input is a DNA sequence, linear or circular, and one to four enzymes. Checks:

1. Linear DNA: the fragments ``catalyse`` returns join back to the sequence, and there is one
   more fragment than cuts. Circular DNA: the fragments hold every base once, in ring order.
2. Every cut position is inside the sequence, without repeats, and sorted for linear DNA.
3. For an enzyme with a palindromic site that cuts inside it, the cuts are exactly the places
   where the site occurs.
4. ``RestrictionBatch.search`` and ``Analysis`` give each enzyme the cuts it finds alone.
"""

import re

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Restriction
    from Bio.Data import IUPACData
    from Bio.Restriction import AllEnzymes, Analysis, RestrictionBatch
    from Bio.Seq import Seq

# Enzymes that recognize one or two bases (AbaSI, EcoO157SI ...) cut far from the site and wrap around a short ring more than once.
ENZYMES = sorted((e for e in AllEnzymes if len(e.site) >= 4), key=str)
COMMON = [e for e in ENZYMES if str(e) in ("EcoRI", "BamHI", "HindIII", "NotI", "SmaI", "KpnI", "PstI", "BsaI", "BbsI", "TaqI",
                                           "HaeIII", "AluI", "MboI", "DpnI", "EcoRV", "BglII", "XhoI", "SacI", "BsmBI", "FokI")]
WHY = ("Cloning is planned from these cut positions and fragments. A missed site or a wrong fragment means a construct "
       "that cannot be built, or a digest that does not match the gel.")


def site_regex(site):
    return re.compile("(?=(" + "".join("[" + IUPACData.ambiguous_dna_values[c] + "]" for c in site.upper()) + "))")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    linear = harness.setting("linear", not p.bool(), True)
    count = p.int(1, 4)
    enzymes = []
    for _ in range(count):
        e = p.pick(COMMON) if p.bool() else ENZYMES[p.int(0, len(ENZYMES) - 1)]
        if e not in enzymes:
            enzymes.append(e)
    n = p.int(40, 160)  # longer than the reach of any enzyme, so a cut never wraps around a ring twice
    text = "".join(p.pick("ACGT") for _ in range(n))
    for e in enzymes[:2]:  # plant sites, or random DNA almost never has one
        if p.bool() and e.site and set(e.site) <= set("ACGT"):
            at = p.int(0, len(text))
            text = text[:at] + e.site + text[at:]
    seq = Seq(text)
    harness.note("DNA", f"{'linear' if linear else 'circular'} {text}")
    harness.note("enzymes", [f"{e} ({e.site})" for e in enzymes])
    harness.code(f"seq = Seq({text!r})", *[f"print(Restriction.{e}.search(seq, linear={linear}), Restriction.{e}.catalyse(seq, linear={linear}))"
                                           for e in enzymes], imports=["from Bio import Restriction", "from Bio.Seq import Seq"])
    alone = {}
    for e in enzymes:
        harness.feature("enzyme kind", e.is_palindromic(), e.is_defined(), e.is_ambiguous(), e.cut_twice(), e.is_blunt(), e.is_5overhang())
        cuts = e.search(seq, linear=linear)
        alone[e] = list(cuts)
        harness.check(all(1 <= c <= len(text) + 1 for c in cuts) and (not linear or cuts == sorted(cuts)),
                      f"{e} returns cut positions that are outside the sequence or (linear DNA) unsorted", check="cut positions valid",
                      got=cuts, why=WHY)
        if e.is_palindromic() and e.is_defined() and not e.cut_twice() and e.fst5 is not None and 0 < e.fst5 < e.size and linear:
            want = sorted({m.start() + e.fst5 + 1 for m in site_regex(e.site).finditer(text)})
            harness.check(cuts == want, f"{e} does not cut exactly where its site {e.site} occurs", check="cuts equal site occurrences",
                          expected=want, got=cuts, why=WHY)
        with harness.rejects(NotImplementedError):  # enzymes whose cut position is not known
            fragments = [str(f) for f in e.catalyse(seq, linear=linear)]
            if linear:
                harness.check("".join(fragments) == text and len(fragments) == len(cuts) + 1,
                              f"The fragments {e} cuts linear DNA into do not join back to the DNA", check="linear fragments rebuild the DNA",
                              expected=text, got=fragments, why=WHY)
            else:
                joined = "".join(fragments)
                harness.check(len(joined) == len(text) and joined in text + text and len(fragments) == max(1, len(cuts)),
                              f"The fragments {e} cuts circular DNA into are not the ring cut at its sites", check="circular fragments rebuild the ring",
                              expected=text, got=fragments, why=WHY)
        e.elucidate(), e.frequency(), e.characteristic(), e.isoschizomers()[:2], e.equischizomers()[:2], e.neoschizomers()[:2]
        e.compatible_end()[:2] if e.is_defined() and not e.is_unknown() else None, e.overhang(), e.supplier_list(), e.all_suppliers
    batch = RestrictionBatch(enzymes)
    together = batch.search(seq, linear=linear)
    for e in enzymes:
        harness.check(together[e] == alone[e], f"RestrictionBatch.search gives {e} different cuts from {e}.search",
                      check="batch equals single search", expected=alone[e], got=together[e], why=WHY)
    analysis = Analysis(batch, seq, linear=linear)
    full = analysis.full()
    harness.check({e: full[e] for e in enzymes} == alone, "Analysis.full gives different cuts from the enzymes' own search",
                  check="Analysis equals single search", expected=alone, got=full, why=WHY)
    with_sites, without = analysis.with_sites(), analysis.without_site()
    harness.check(set(with_sites) == {e for e in enzymes if alone[e]} and set(without) == {e for e in enzymes if not alone[e]},
                  "Analysis.with_sites or without_site puts an enzyme in the wrong group", check="with and without sites",
                  expected=sorted(str(e) for e in enzymes if alone[e]), got=sorted(str(e) for e in with_sites), why=WHY)
    for op in (lambda: analysis.blunt(), lambda: analysis.overhang5(), lambda: analysis.overhang3(), lambda: analysis.defined(),
               lambda: analysis.with_N_sites(1), lambda: analysis.with_name([str(enzymes[0])]), lambda: analysis.with_site_size(6),
               lambda: analysis.only_between(1, max(2, n // 2)), lambda: analysis.between(1, max(2, n // 2)),
               lambda: analysis.show_only_between(1, max(2, n // 2)), lambda: analysis.only_outside(1, max(2, n // 2)),
               lambda: analysis.outside(1, max(2, n // 2)), lambda: analysis.do_not_cut(1, max(2, n // 2)),
               lambda: analysis.format_output(), lambda: batch.elements(), lambda: batch.is_restriction(enzymes[0]),
               lambda: batch.suppl_codes(), lambda: batch.split("EcoRI"), lambda: batch + enzymes[0], lambda: enzymes[0] + enzymes[-1],
               lambda: enzymes[0] % enzymes[-1], lambda: enzymes[0] >> enzymes[-1], lambda: enzymes[0] == enzymes[-1],
               lambda: enzymes[0] / enzymes[-1], lambda: Restriction.FormattedSeq(seq, linear).circularise()):
        with harness.rejects():
            op()


if __name__ == "__main__":
    harness.run(test_one_input)
