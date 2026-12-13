#!/usr/bin/env python3
"""Fuzz Biomni's restriction-digest tools against Biopython's own digestion.

``digest_sequence`` and ``find_restriction_sites`` are thin wrappers around Biopython's
``Bio.Restriction``. Each input builds a DNA sequence with recognition sites of the chosen enzymes
planted in it (both orientations, sometimes at the ends, so circular wrap-around is exercised),
picks one to three enzymes (blunt, 5' and 3' overhang, and type IIS enzymes that cut outside their
site) and the topology. Checks:

1. The fragments of ``digest_sequence`` are exactly the fragments Biopython's ``catalyse`` produces.
2. Each fragment's ``start``/``end`` point at that fragment in the input, and fragment lengths add
   up to the sequence length.
3. ``find_restriction_sites`` reports the 0-based positions it documents (Biopython reports 1-based
   positions of the first base after the cut).
"""

from biofuzz import harness

with harness.instrumented_imports("biomni"):
    from biomni.tool import molecular_biology as mb

from Bio import Restriction  # noqa: E402
from Bio.Seq import Seq  # noqa: E402

from _dna import dna  # noqa: E402

ENZYMES = ["EcoRI", "BamHI", "HindIII", "NotI", "SmaI", "EcoRV", "KpnI", "PstI", "SacI", "XhoI", "NdeI",
           "BsaI", "BsmBI", "SapI", "MboI", "AluI", "HaeIII", "NcoI", "SpeI", "XbaI"]


def reference_fragments(seq: str, enzymes: list[str], circular: bool) -> list[str]:
    """Cut ``seq`` at every site of every enzyme, using Biopython's cut positions."""
    cuts = set()
    for e in enzymes:
        for pos in getattr(Restriction, e).search(Seq(seq), linear=not circular):
            cuts.add((pos - 1) % max(len(seq), 1))  # Biopython: 1-based index of the base after the cut
    cuts = sorted(cuts)
    if not cuts:
        return [seq]
    if circular:
        rot = seq[cuts[0]:] + seq[:cuts[0]]
        rel = [c - cuts[0] for c in cuts] + [len(seq)]
        return [rot[a:b] for a, b in zip(rel, rel[1:])]
    bounds = [0] + cuts + [len(seq)]
    return [seq[a:b] for a, b in zip(bounds, bounds[1:]) if b > a]


def check_sites(seq: str, enzymes: list[str], circular: bool) -> None:
    harness.code(
        f"res = find_restriction_sites({seq!r}, {enzymes!r}, is_circular={circular})",
        "print({e: v['sites'] for e, v in res['restriction_sites'].items()})",
        imports=["from biomni.tool.molecular_biology import find_restriction_sites"],
    )
    sites_res = mb.find_restriction_sites(seq, enzymes, is_circular=circular)["restriction_sites"]
    for e in enzymes:
        bio = sorted(getattr(Restriction, e).search(Seq(seq), linear=not circular))
        reported = sites_res.get(e, {}).get("sites", [])
        harness.check(
            reported == [b - 1 for b in bio],
            "find_restriction_sites reports 1-based positions although its output documents them as 0-based",
            check="site positions 0-based", expected=[b - 1 for b in bio], got=reported, priority=harness.MID,
            why="Callers (and the agent) index the sequence with these positions, so every site is off by one base.")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    enzymes = list(dict.fromkeys(p.pick(ENZYMES) for _ in range(p.int(1, 3))))  # in the order drawn, not sorted
    sites = [str(getattr(Restriction, e).site) for e in enzymes]
    seq = dna(p, 120, plant=sites, lowercase_ok=False)
    circular = p.bool()
    if not seq:
        return
    harness.note("sequence", f"{seq} ({len(seq)} bp, {'circular' if circular else 'linear'})")
    harness.note("enzymes", enzymes)
    if p.bool():
        check_sites(seq, enzymes, circular)
        return
    harness.code(
        f"seq, enzymes = {seq!r}, {enzymes!r}",
        f"res = digest_sequence(seq, enzymes, is_circular={circular})",
        "print('biomni:   ', sorted(f['fragment'] for f in res['fragments']))",
        f"cuts = sorted({{(c - 1) % len(seq) for e in enzymes for c in getattr(Restriction, e).search(Seq(seq), linear={not circular})}})",
        "print('biopython cut before (0-based):', cuts)",
        imports=["from Bio import Restriction", "from Bio.Seq import Seq",
                 "from biomni.tool.molecular_biology import digest_sequence"],
    )

    res = mb.digest_sequence(seq, enzymes, is_circular=circular)
    frags = res["fragments"]
    got = sorted(f["fragment"] for f in frags)
    want = sorted(reference_fragments(seq, enzymes, circular))
    harness.check(
        sum(f["length"] for f in frags) == len(seq) and all(f["length"] == len(f["fragment"]) for f in frags),
        "digest_sequence returns fragments whose lengths do not add up to the sequence", check="fragment lengths",
        expected=len(seq), got=[f["length"] for f in frags])
    harness.check(
        got == want,
        "digest_sequence cuts at the wrong positions: its fragments differ from Biopython's digestion of the same sequence",
        check="fragments match Biopython", expected=want, got=got,
        why="Fragment sizes are what a cloning or gel-verification plan is built on; fragments shifted by a base give "
            "wrong overhangs and wrong band sizes, and an agent relying on this tool will design constructs that fail.")
    for f in frags:
        if not f.get("is_wrapped"):
            harness.check(seq[f["start"]:f["end"]] == f["fragment"],
                          "digest_sequence reports start/end positions that do not match the fragment",
                          check="fragment coordinates", expected=seq[f["start"]:f["end"]], got=f["fragment"])


if __name__ == "__main__":
    harness.run(test_one_input)
