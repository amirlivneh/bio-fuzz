#!/usr/bin/env python3
"""Fuzz scikit-bio's alignment paths: conversions between texts, bits, indices, coordinates and CIGAR strings.

Each input is an alignment of 2 to 12 sequences with gaps, where each sequence starts at its own position. The
reference is the list of gapped texts. Checks:

1. Bits, indices and coordinates equal those computed from the texts, and Biopython's coordinates.
2. Reading each representation gives back the same path, ranges and texts.
3. CIGAR strings, with and without the sequences, equal the run lengths of the columns and read back.
4. Flanking regions come from the original sequences.
"""

import re

import numpy as np
from Bio.Align import Alignment
from skgen import aligned, exact, rng, sequence

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import DNA, TabularMSA
    from skbio.alignment import AlignPath, PairAlignPath

IMPORTS = ["import numpy as np", "from skbio import DNA, TabularMSA", "from skbio.alignment import AlignPath, PairAlignPath"]
WHY = "The path says which letters face each other. A wrong path gives another alignment."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gen = rng(p)
    n = p.pick([2, 2, 3, 5, 8, 9, 12])
    rows = aligned(gen, n, p.int(12, 70), gaps=p.pick([0.05, 0.2, 0.5]))
    columns = list(zip(*rows))
    columns = [c for c in columns if set(c) != {"-"}] if n > 2 or p.bool() else columns
    rows = ["".join(r) for r in zip(*columns)]
    if any(set(r) == {"-"} for r in rows):
        return
    starts = [int(gen.integers(0, 6)) for _ in rows] if p.bool() else [0] * n
    cls = PairAlignPath if n == 2 and p.bool() else AlignPath
    name = cls.__name__
    letters = [r.replace("-", "") for r in rows]
    originals = [sequence(gen, s) + x + sequence(gen, int(gen.integers(0, 6))) for s, x in zip(starts, letters)]
    harness.note("alignment", "\n".join(rows))
    harness.note("starts", starts)
    harness.feature(name, n > 8, any(starts))
    harness.code(f"rows = {rows!r}", f"path = {name}.from_aligned(rows, starts={starts})", imports=IMPORTS)
    path = cls.from_aligned(rows, starts=starts)
    bits = np.array([[c == "-" for c in r] for r in rows], dtype=int)
    changes = [0] + [i for i in range(1, bits.shape[1]) if (bits[:, i] != bits[:, i - 1]).any()] + [bits.shape[1]]
    lengths = np.diff(changes).tolist()

    def check(got, how):
        """The same path, whatever it was made from."""
        exact(got.lengths.tolist(), lengths, f"{how} gives other segments", f"{how}: lengths", WHY)
        exact(got.to_bits().tolist(), bits.tolist(), f"{how} puts the gaps in other places", f"{how}: gaps", WHY)
        exact(got.ranges.tolist(), [[s, s + len(x)] for s, x in zip(starts, letters)], f"{how} gives other start and stop positions", f"{how}: ranges", WHY)

    harness.code("print(path.lengths.tolist(), path.states.tolist(), path.ranges.tolist())")
    check(path, "from_aligned")
    exact(path.shape, bits.shape, "The shape of the path is wrong", "shape", WHY)
    check(cls.from_bits(bits, starts=starts), "from_bits")
    exact(path.to_bits(expand=False).tolist(), bits[:, changes[:-1]].tolist(), "to_bits(expand=False) differs from the gaps of each segment", "to_bits(expand=False)", WHY)
    msa = TabularMSA([DNA(r) for r in rows])
    check(cls.from_tabular(msa, starts=starts), "from_tabular")

    want = np.array([[-1 if b else s + int((1 - bits[i, :j + 1]).sum()) - 1 for j, b in enumerate(bits[i])] for i, s in enumerate(starts)])
    harness.code("print(path.to_indices().tolist())")
    exact(path.to_indices().tolist(), want.tolist(), "to_indices gives other positions", "to_indices", WHY)
    check(cls.from_indices(path.to_indices()), "from_indices")
    exact(path.to_indices(gap="del").tolist(), want[:, (want >= 0).all(axis=0)].tolist(), "to_indices(gap='del') keeps other columns", "to_indices(gap='del')", WHY)
    masked = path.to_indices(gap="mask")
    exact(np.ma.filled(masked, -1).tolist(), want.tolist(), "to_indices(gap='mask') gives other positions", "to_indices(gap='mask')", WHY)
    check(cls.from_indices(masked, gap="mask"), "from_indices(gap='mask')")

    coordinates = np.array([[s + int((1 - bits[i, :c]).sum()) for c in changes] for i, s in enumerate(starts)])
    harness.code("print(path.to_coordinates().tolist())")
    exact(path.to_coordinates().tolist(), coordinates.tolist(), "to_coordinates gives other positions", "to_coordinates", WHY)
    if (bits.sum(axis=0) < n).all():  # a column of gaps only has no coordinates
        check(cls.from_coordinates(path.to_coordinates()), "from_coordinates")
        bio = Alignment(originals, path.to_coordinates())
        exact([str(bio[i]) for i in range(n)], rows, "Biopython reads another alignment from to_coordinates", "to_coordinates in Biopython", WHY)

    harness.code(f"seqs = {originals!r}", "print(path.to_aligned(seqs))")
    exact(path.to_aligned(originals), rows, "to_aligned gives other texts", "to_aligned", WHY)
    a, b = p.int(0, 7), p.int(0, 7)
    harness.code(f"print(path.to_aligned(seqs, flanking=({a}, {b})))")
    flanked = [o[max(s - a, 0):s].rjust(a) + r + o[s + len(x):s + len(x) + b].ljust(b) for o, s, r, x in zip(originals, starts, rows, letters)]
    exact(path.to_aligned(originals, flanking=(a, b)), flanked, "to_aligned(flanking=...) gives other texts", "to_aligned with flanking", WHY)
    table = TabularMSA.from_path_seqs(path, [DNA(o) for o in originals])
    exact([str(s) for s in table], rows, "from_path_seqs gives another alignment", "from_path_seqs", WHY)

    if cls is PairAlignPath:
        states = [int(x) + 2 * int(y) for x, y in zip(*bits)]
        plain = "".join("MIDP"[s] for s in states)
        exactly = "".join("=" if x == y != "-" else "MIDP"[s].replace("M", "X") for x, y, s in zip(*rows, states))
        runs = lambda t: "".join(f"{len(m.group())}{m.group(1)}" for m in re.finditer(r"(.)\1*", t))  # noqa: E731
        harness.code("print(path.to_cigar())")
        exact(path.to_cigar(), runs(plain), "to_cigar differs from the runs of the columns", "to_cigar", WHY)
        check(cls.from_cigar(path.to_cigar(), starts=starts), "from_cigar")
        harness.code("print(path.to_cigar(seqs))")
        exact(path.to_cigar(originals), runs(exactly), "to_cigar(seqs) differs from the runs of matches and mismatches", "to_cigar(seqs)", WHY)
        check(cls.from_cigar(path.to_cigar(originals), starts=starts), "from_cigar with = and X")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(1, per=60))
