#!/usr/bin/env python3
"""Fuzz Biomni's in-silico PCR (``pcr_simple``) and primer alignment (``align_sequences``).

Each input builds a template with a forward primer and the reverse complement of a reverse primer
planted in it (sometimes with one mismatch, sometimes in the wrong orientation, sometimes several
times), and picks linear or circular topology. Checks:

1. ``align_sequences`` finds exactly the places where the primer or its reverse complement matches
   with at most one mismatch, with the right strand and mismatch list.
2. Every PCR product starts with the forward primer and ends with the reverse complement of the
   reverse primer (each with at most one mismatch), as a real amplicon must, and its ``size`` is its
   length.
3. The amplicon between a correctly oriented primer pair on a linear template is reported.
"""

from biofuzz import harness

with harness.instrumented_imports("biomni"):
    from biomni.tool import molecular_biology as mb

from _dna import dna, revcomp  # noqa: E402


def mismatches(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))


def mutate(p, s: str) -> str:
    if s and p.int(0, 3) == 0:
        i = p.int(0, len(s) - 1)
        s = s[:i] + p.pick([c for c in "ACGT" if c != s[i]]) + s[i + 1:]
    return s


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fwd = dna(p, 12, lowercase_ok=False).replace("N", "A") or "ACGTAC"
    rev = dna(p, 12, lowercase_ok=False).replace("N", "A") or "GTTGCA"
    if len(fwd) < 4 or len(rev) < 4:
        return
    left = dna(p, 30, lowercase_ok=False)
    mid = dna(p, 40, lowercase_ok=False)
    right = dna(p, 30, lowercase_ok=False)
    fsite = mutate(p, fwd) if p.int(0, 3) else revcomp(fwd)  # sometimes planted in the wrong orientation
    rsite = mutate(p, revcomp(rev)) if p.int(0, 3) else rev
    template = left + fsite + mid + rsite + right
    amp = fsite + mid + rsite
    for _ in range(p.int(0, 2)):
        i = p.int(0, len(template))
        template = template[:i] + p.pick([fwd, revcomp(fwd), rev, revcomp(rev)]) + template[i:]
    circular = p.bool()
    harness.note("template", f"{template} ({len(template)} bp, {'circular' if circular else 'linear'})")
    harness.note("primers", {"forward": fwd, "reverse": rev})
    harness.code(
        f"res = pcr_simple({template!r}, {fwd!r}, {rev!r}, circular={circular})",
        "for prod in res['products']: print(prod['forward_position'], prod['reverse_position'], prod['sequence'])",
        imports=["from biomni.tool.molecular_biology import pcr_simple"],
    )

    # 1. align_sequences against brute force.
    al = mb.align_sequences(template, fwd)["sequences"][0]["alignments"]
    got = sorted((a["position"], a["strand"], len(a["mismatches"])) for a in al)
    want = sorted((i, strand, mismatches(template[i:i + len(fwd)], q))
                  for strand, q in (("+", fwd), ("-", revcomp(fwd)))
                  for i in range(len(template) - len(fwd) + 1)
                  if mismatches(template[i:i + len(fwd)], q) <= 1)
    harness.check(got == want, "align_sequences misses or invents primer binding sites",
                  check="alignments match brute force", expected=want, got=got)

    res = mb.pcr_simple(template, fwd, rev, circular=circular)
    # 2. The planted amplicon is found.
    if not circular and fsite == fwd and rsite == revcomp(rev) and amp in template:
        harness.check(any(prod["sequence"] == amp for prod in res["products"]),
                      "pcr_simple does not report the amplicon between a correctly oriented primer pair",
                      check="planted amplicon found", expected=amp, got=[q["sequence"] for q in res["products"]])

    # 3. Products are real amplicons.
    for prod in res["products"]:
        s = prod["sequence"]
        harness.check(prod["size"] == len(s), "pcr_simple reports a product size that is not its length",
                      check="product size", expected=len(s), got=prod["size"], priority=harness.MID)
        if len(s) < len(fwd) + len(rev):
            continue  # primers overlap; no meaningful start/end check
        harness.check(
            mismatches(s[:len(fwd)], fwd) <= 1 and mismatches(s[-len(rev):], revcomp(rev)) <= 1,
            "pcr_simple reports a PCR product that does not start with the forward primer and end with the "
            "reverse primer's complement: it uses primer binding sites on the wrong strand",
            check="product flanked by primers", expected=f"{fwd}...{revcomp(rev)}", got=s,
            why="A PCR product can only form where the forward primer matches the top strand and the reverse "
                "primer the bottom strand. Reporting other pairs predicts bands that will never appear and can "
                "make a bad primer pair look like it works.")


if __name__ == "__main__":
    harness.run(test_one_input)
