#!/usr/bin/env python3
"""Fuzz ``Bio.Align`` with UCSC chain files, which map positions between two versions of a genome (liftOver).

The harness writes a chain as UCSC does: a score of up to nine digits, two sequences with their sizes and strands, and the
sizes of the blocks and gaps. Reading and writing the file must keep the score, the header and the blocks.
"""

import io
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Align

warnings.filterwarnings("ignore")
IMPORTS = ["import io", "from Bio import Align"]
WHY = "The best chains of UCSC's liftOver files have scores such as 21724089. The score decides which chain wins, and other tools read it as a whole number."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    chains = []
    for number in range(1, p.int(1, 3) + 1):
        blocks = [p.int(1, 500) for _ in range(p.int(1, 5))]
        # A gap in the target, in the query, or in both.
        gaps = [p.pick([(p.int(1, 40), 0), (0, p.int(1, 40)), (p.int(1, 9), p.int(1, 9))]) for _ in blocks[1:]]
        starts = [p.int(0, 9999), p.int(0, 9999)]
        ends = [starts[k] + sum(blocks) + sum(gap[k] for gap in gaps) for k in range(2)]
        sizes = [end + p.int(0, 9999) for end in ends]
        score = p.int(1, 10 ** p.int(3, 9) - 1)
        header = f"chain {score} chr{p.int(1, 22)} {sizes[0]} + {starts[0]} {ends[0]} chr{p.int(1, 22)} {sizes[1]} {p.pick('+-')} {starts[1]} {ends[1]} {number}"
        chains.append("\n".join([header, *(f"{size}\t{a}\t{b}" for size, (a, b) in zip(blocks, gaps)), str(blocks[-1])]) + "\n\n")
    text = "".join(chains)
    lines = [
        f"text = {text!r}",
        "output = io.StringIO()",
        "Align.write(Align.parse(io.StringIO(text), 'chain'), output, 'chain')",
        "expected = [line.split() for line in text.split('\\n') if line]",
        "found = [line.split() for line in output.getvalue().split('\\n') if line]",
    ]
    harness.feature("chain files", len(chains), max(len(c.split()[1]) for c in chains))
    harness.attach("a.chain", text)
    harness.code(*lines, imports=IMPORTS)
    space = {"io": io, "Align": Align}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    found, want = space["found"], space["expected"]

    def without_score(rows):
        return [row[:1] + row[2:] if row[0] == "chain" else row for row in rows]

    harness.check(without_score(found) == without_score(want), "Bio.Align changes the positions of a chain file when it writes it again", check="chain files: blocks", expected=want, got=found, why=WHY, priority=harness.HIGH)
    harness.check(found == want, "Bio.Align rounds the score of a chain to six digits when it writes the file", check="chain files: score", expected=want, got=found, why=WHY, priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(3, per=12))
