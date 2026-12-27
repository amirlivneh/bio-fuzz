#!/usr/bin/env python3
"""Fuzz ``Bio.SeqUtils.MeltingTemp.Tm_NN`` with the same duplex described from either strand.

Each input is a DNA duplex of 14 to 28 base pairs: perfect, with one mismatch, or with one unpaired base at an end (a
dangling end). ``seq`` can be the upper or the lower strand, with the other one as ``c_seq``. It is the same molecule, and
both strands have the same concentration, so the melting temperature must be the same.
"""

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio.SeqUtils import MeltingTemp

COMPLEMENT = str.maketrans("ACGT", "TGCA")
KINDS = ["perfect", "mismatch", "upper 5' end", "upper 3' end", "lower 5' end", "lower 3' end"]
WHY = (
    "With a dangling end, `Tm_NN` uses the unpaired base of `seq` as if it were the last base pair, for the A/T end penalty and for the length in the salt correction. "
    "The error is about 1 degree, as large as the correction for the dangling end."
)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    kind = p.pick(KINDS)
    pairs = p.int(14, 28)
    upper = "".join(p.pick("ACGT") for _ in range(pairs + 1))
    lower = upper.translate(COMPLEMENT)  # 3' to 5'
    shift = tail = 0
    if kind == "mismatch":
        at = p.int(3, pairs - 4)
        lower = lower[:at] + p.pick([base for base in "ACGT" if base != lower[at]]) + lower[at + 1 :]
    elif kind == "upper 5' end":
        lower, shift = lower[1:], -1
    elif kind == "upper 3' end":
        lower, tail = lower[:-1], 1
    elif kind == "lower 5' end":
        upper, tail = upper[:-1], -1
    elif kind == "lower 3' end":
        upper, shift = upper[1:], 1
    harness.feature("kind", kind)
    salt = harness.setting("saltcorr", p.pick([5, 5, 1, 0]), 5)
    arguments = "" if salt == 5 else f", saltcorr={salt}"
    harness.code(f"upper = {upper!r}  # 5' to 3'", f"lower = {lower!r}  # 3' to 5'", f"expected = Tm_NN(upper, c_seq=lower, shift={shift}{arguments})",
                 f"found = Tm_NN(lower[::-1], c_seq=upper[::-1], shift={tail}{arguments})  # the same duplex, turned around", "print(expected, found)", imports=["from Bio.SeqUtils.MeltingTemp import Tm_NN"])
    first = MeltingTemp.Tm_NN(upper, c_seq=lower, shift=shift, saltcorr=salt)
    second = MeltingTemp.Tm_NN(lower[::-1], c_seq=upper[::-1], shift=tail, saltcorr=salt)
    dangling = kind.endswith("end")
    harness.check(abs(first - second) < 0.3, "Tm_NN gives one duplex two melting temperatures" + (" if it has a dangling end" if dangling else ""),
                  check="duplex strands: dangling end" if dangling else "duplex strands: paired", expected=round(first, 2), got=round(second, 2), why=WHY, priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(KINDS), per=8))
