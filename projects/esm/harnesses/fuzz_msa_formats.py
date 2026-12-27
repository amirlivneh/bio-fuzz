#!/usr/bin/env python3
"""Fuzz ``MSA`` of ESM with one alignment in the two usual file formats, A3M and Stockholm.

jackhmmer writes Stockholm files and HHblits writes A3M files. The harness writes the same alignment in both formats, in
the layouts of these programs. ``MSA.from_a3m`` and ``MSA.from_stockholm`` with ``remove_insertions=True`` must give the
same sequences, and the same deletion counts, which are an input of the folding models.
"""

import io
import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("esm.utils"):
    from esm.utils.msa.msa import MSA

warnings.filterwarnings("ignore")
IMPORTS = ["import io", "from esm.utils.msa.msa import MSA"]
WHY = (
    "MSA.from_stockholm removes the columns in which the query has a gap, but it does not count the removed residues, so `deletions` stays None. "
    "ESMFold2 then reads zeros for this input feature, while the same alignment as A3M gives the real counts. jackhmmer writes Stockholm files. There is no warning."
)
LETTERS = "ACDEFGHIKLMNPQRSTVWY"


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    length, depth = p.int(4, 40), p.int(1, 6)
    names = ["query"] + [f"UniRef90_{k + 1}/1-{length}" for k in range(depth)]
    # the number of residues that some row has in front of each column of the query, 0 for most columns
    gaps = [p.int(1, 4) if p.int(0, 5) == 0 else 0 for _ in range(length)]
    gaps[0] = 0
    a3m, stockholm, counts = [], [], []
    for row in range(depth + 1):
        short = wide = ""
        count = []
        for size in gaps:
            inside = "".join(p.pick(LETTERS) for _ in range(p.int(0, size) if row else 0))
            letter = p.pick(LETTERS) if row == 0 or p.int(0, 7) else "-"
            short += inside.lower() + letter
            wide += inside.lower() + "." * (size - len(inside)) + letter
            count.append(len(inside))
        a3m.append(short)
        stockholm.append(wide)
        counts.append(count)
    width = max(map(len, names)) + 2
    first = "".join(f">{name}\n{row}\n" for name, row in zip(names, a3m))
    second = "# STOCKHOLM 1.0\n\n" + "".join(f"{name:<{width}}{row}\n" for name, row in zip(names, stockholm)) + "//\n"
    lines = [
        f"a3m = {first!r}",
        f"stockholm = {second!r}",
        "one = MSA.from_a3m(io.StringIO(a3m), remove_insertions=True)",
        "two = MSA.from_stockholm(io.StringIO(stockholm), remove_insertions=True)",
        "expected = one.deletions.tolist()",
        "found = None if two.deletions is None else two.deletions.tolist()",
    ]
    harness.feature("msa formats", depth, any(map(any, counts)))
    harness.attach("alignment.a3m", first)
    harness.attach("alignment.sto", second)
    harness.code(*lines, imports=IMPORTS)
    space = {"io": io, "MSA": MSA}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    one, two = space["one"], space["two"]
    want = ["".join(letter for letter in row if not letter.islower()) for row in a3m]
    harness.check(one.sequences == want, "from_a3m gives other sequences than the file has", check="msa formats: a3m sequences", expected=want, got=one.sequences, priority=harness.HIGH)
    harness.check([row.upper() for row in two.sequences] == want, "from_stockholm gives other sequences than the file has", check="msa formats: stockholm sequences", expected=want, got=two.sequences, priority=harness.HIGH)
    harness.check(np.array_equal(space["expected"], counts), "from_a3m gives other deletion counts than the file has", check="msa formats: a3m deletions", expected=counts, got=space["expected"], priority=harness.HIGH)
    if any(map(any, counts)):
        harness.check(space["found"] == space["expected"], "from_stockholm loses the deletion counts that from_a3m gives for the same alignment", check="msa formats: stockholm deletions", expected=space["expected"], got=space["found"], why=WHY, priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=12))
