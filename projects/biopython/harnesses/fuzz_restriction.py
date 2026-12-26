#!/usr/bin/env python3
"""Fuzz Biopython's restriction-enzyme analysis (``Bio.Restriction``, about 1,000 enzymes).

Each input is a DNA sequence, linear or circular, and one to four enzymes. Checks:

1. Linear DNA: the fragments ``catalyse`` returns join back to the sequence, and there is one
   more fragment than cuts. Circular DNA: the fragments hold every base once, in ring order.
2. Every cut position is inside the sequence, without repeats, and sorted for linear DNA.
3. For an enzyme with a palindromic site that cuts inside it, the cuts are exactly the places
   where the site occurs.
4. ``RestrictionBatch.search`` and ``Analysis`` give each enzyme the cuts it finds alone.
5. For every enzyme that cuts once per site, the cuts follow from the site on both strands and the
   two cut positions of the enzyme, on linear and on circular DNA, in upper or lower case.
6. What an enzyme says about itself: the cut positions drawn by ``elucidate``, ``overhang``,
   ``frequency`` vs the letters of the site, isoschizomers (same site) divided into
   equischizomers and neoschizomers, and compatible ends (same overhang), also for a batch.
7. The printed map writes each cut above its base in the right row, with the enzymes that cut there.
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
IUPAC_COMPLEMENT = str.maketrans(IUPACData.ambiguous_dna_complement)
COMMON = [e for e in ENZYMES if str(e) in ("EcoRI", "BamHI", "HindIII", "NotI", "SmaI", "KpnI", "PstI", "BsaI", "BbsI", "TaqI",
                                           "HaeIII", "AluI", "MboI", "DpnI", "EcoRV", "BglII", "XhoI", "SacI", "BsmBI", "FokI")]
WHY = ("Cloning is planned from these cut positions and fragments. A missed site or a wrong fragment means a construct "
       "that cannot be built, or a digest that does not match the gel.")


def site_regex(site):
    return re.compile("(?=(" + "".join("[" + IUPACData.ambiguous_dna_values[c] + "]" for c in site.upper()) + "))")


def cuts_from_site(e, text, linear):
    """Cut positions of an enzyme that cuts once per site: the first base after each cut of the top strand, from 1."""
    n = len(text)
    top, bottom = e.fst5, e.size + e.fst3  # bases between the start of the site and the cut, on the site's strand and on the other one
    around = text if linear else text + text[:e.size - 1]
    pairs = [(m.start() + top, m.start() + bottom) for m in site_regex(e.site).finditer(around)]
    if not e.is_palindromic():
        other = e.site.upper().translate(IUPAC_COMPLEMENT)[::-1]
        pairs += [(m.start() + e.size - bottom, m.start() + e.size - top) for m in site_regex(other).finditer(around)]
    if linear:
        return sorted({a + 1 for a, b in pairs if 0 < a < n and 0 < b < n})
    return sorted({a % n + 1 for a, b in pairs})


def check_facts(e, batch):
    """What an enzyme says about itself, against its site and its two cut positions."""
    why = "Enzymes are chosen and replaced by these properties before any DNA is cut."
    harness.code(f"e = Restriction.{e}", "print(e.site, e.fst5, e.fst3, e.elucidate(), e.overhang(), e.ovhg, e.frequency())")
    expected = 1.0
    for c in e.site:
        expected *= 4 / len(IUPACData.ambiguous_dna_values[c])
    harness.check(abs(e.frequency() - expected) < 1e-6 * expected, f"The cutting frequency of {e} differs from the one its site {e.site} gives",
                  check="frequency from the site", expected=expected, got=e.frequency(), why=why)
    same, equal, new = set(e.isoschizomers()), set(e.equischizomers()), set(e.neoschizomers())
    twins = {x for x in AllEnzymes if x is not e and x.site == e.site}
    harness.check(same == twins and equal | new == same and not equal & new, f"The isoschizomers of {e} are not the enzymes with its site, divided into "
                  "equischizomers and neoschizomers", check="isoschizomers share the site", expected=sorted(map(str, twins)),
                  got=[sorted(map(str, group)) for group in (same, equal, new)], why=why)
    harness.check(all((x.fst5, x.fst3) == (e.fst5, e.fst3) for x in equal), f"An equischizomer of {e} cuts at another position", check="equischizomers cut alike",
                  got=sorted(map(str, equal)), why=why)
    if e.is_unknown() or e.cut_twice():
        return
    top, bottom = e.fst5, e.size + e.fst3
    kind = "blunt" if top == bottom else "5' overhang" if top < bottom else "3' overhang"
    harness.check(e.overhang() == kind, f"The overhang of {e} does not follow from its cut positions", check="overhang from the cuts", expected=kind,
                  got=e.overhang(), why=why)
    if e.is_defined():
        ends = {x for x in AllEnzymes if x.is_defined() and x.overhang() == kind and (kind == "blunt" or x.ovhgseq == e.ovhgseq)}
        got = {x for x in e.compatible_end() if x.is_defined()}
        harness.check(got == ends, f"The enzymes with ends compatible with {e} are not the ones with the same overhang", check="compatible ends share the overhang",
                      expected=sorted(map(str, ends)), got=sorted(map(str, got)), why=why)
    drawn = e.elucidate()
    start = drawn.replace("^", "").replace("_", "").index(e.site)
    shown = (drawn.replace("_", "").index("^") - start, drawn.replace("^", "").index("_") - start)
    harness.check(shown == (top, bottom), f"elucidate draws the cuts of {e} at another place than the enzyme cuts", check="elucidate draws the cuts",
                  expected=(top, bottom), got=(drawn, shown), priority=harness.MID, why=why)
    harness.check(e.ovhg == top - bottom, f"The overhang length of {e} differs from the distance between its two cuts", check="overhang length from the cuts",
                  expected=top - bottom, got=e.ovhg, why="Cuts near the end of linear DNA are kept or dropped by this number.")
    harness.code(f"batch = Restriction.RestrictionBatch({[str(x) for x in batch]!r})", "print(e.compatible_end(batch), e.isoschizomers(batch))")
    harness.check(set(e.compatible_end(batch)) <= set(batch), f"compatible_end lists enzymes that are not in the batch it was given",
                  check="compatible_end uses the batch", expected=sorted(map(str, batch)), got=sorted(map(str, e.compatible_end(batch)))[:10], priority=harness.MID,
                  why="The batch is how a user says which enzymes are in the freezer.")


def check_map(analysis, text, alone):
    """The labels of the printed map vs the cuts. A map without some label is the job of the ``toolkit`` target."""
    harness.code("analysis = Restriction.Analysis(Restriction.RestrictionBatch([" + ", ".join(f"Restriction.{e}" for e in alone) + "]), seq)", 'analysis.print_as("map")',
                 "print(analysis.format_output())")
    analysis.print_as("map")
    report = analysis.format_output()
    at = {}
    for e, cuts in alone.items():
        for cut in cuts:
            at.setdefault(cut, set()).add(str(e))
    row, labels, top, bottom = 0, [], "", ""
    lines = report.splitlines()
    for i, line in enumerate(lines):
        label = re.fullmatch(r"[ |]*?(\d+)((?: [A-Za-z]\w*)+)", line)
        if label:
            labels.append((int(label[1]), row * 60 + label.start(1) + 1, set(label[2].split())))
        elif line and set(line) == {"|"} and 0 < i < len(lines) - 1 and len(lines[i - 1]) == len(line) == len(lines[i + 1]) and set(lines[i - 1]) <= set("ACGT"):
            top, bottom, row = top + lines[i - 1], bottom + lines[i + 1], row + 1
    if not any(alone.values()):
        return
    harness.feature("map", row, len(labels))
    harness.check(top == text and bottom == str(Seq(text).complement()), "The restriction map shows other strands than the DNA has", check="map strands", expected=text, got=top, why=WHY)
    for position, column, names in labels:
        if position >= len(text):  # a cut at the very end has no base to the right
            continue
        harness.check(column == position and names == at.get(position), "The restriction map shows a cut above another base, or with other enzymes, than search gives",
                      check="map labels", expected=(position, sorted(at.get(position, ()))), got=(column, sorted(names)), why=WHY)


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
        e.characteristic(), e.supplier_list(), e.all_suppliers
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
    style = p.int(0, 2)  # below: tail draws, so that saved inputs decode as before
    given = [text, text.lower(), "".join(c.lower() if i % 3 else c for i, c in enumerate(text))][style]
    for e in enzymes:
        if e.is_unknown() or e.cut_twice():
            continue
        want = cuts_from_site(e, text, linear)
        harness.code(f"print(Restriction.{e}.search(Seq({given!r}), linear={linear}))")
        got = e.search(Seq(given), linear=linear)
        if e.ovhg == e.fst5 - e.fst3 - e.size:  # otherwise check_facts reports the cause
            harness.check(sorted(set(got)) == want, f"The cuts of {e} differ from the ones its site {e.site} and cut positions give",
                          check=f"cuts from the site on both strands ({'linear' if linear else 'circular'})", expected=want, got=got, why=WHY)
    if linear and p.remaining() and p.int(0, 3) == 3:  # after all other draws, so that saved inputs decode as before
        check_map(analysis, text, alone)
    harness.note("enzyme checked", str(enzymes[0]))
    if set(enzymes[0].site) <= set(IUPACData.ambiguous_dna_values):
        check_facts(enzymes[0], batch)


if __name__ == "__main__":
    harness.run(test_one_input)
