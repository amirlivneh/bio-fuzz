"""Shared helpers for the Biomni harnesses: fuzzed DNA with planted features."""

COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def dna(p, max_len: int, plant=(), lowercase_ok: bool = True) -> str:
    """Random DNA (A/C/G/T, sometimes N or lowercase) with some of ``plant`` inserted."""
    n = p.int(0, max_len)
    alphabet = p.pick(["ACGT", "ACGT", "AT", "GC", "ACGTN"])
    s = "".join(alphabet[p.int(0, len(alphabet) - 1)] for _ in range(n))
    for _ in range(p.int(0, 4)):
        if plant:
            site = p.pick(list(plant))
            if p.bool():
                site = revcomp(site)
            pos = p.int(0, len(s))
            s = s[:pos] + site + s[pos:]
    if lowercase_ok and p.int(0, 7) == 0:
        s = s.lower()
    return s
