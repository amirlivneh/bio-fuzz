#!/usr/bin/env python3
"""Fuzz scikit-bio's multiple sequence alignments: building them, columns, conservation, indexing and joining.

Each input is a table of aligned sequences with gaps, ambiguous letters, labels and metadata, or a family of related
sequences to align. The reference is the list of texts. Checks:

1. Consensus, conservation and gap frequencies equal those counted from the columns.
2. Rows and columns selected by position and by label are the right ones, with their metadata.
3. Joining, extending and sorting keep each sequence with its label.
4. ``multi_align`` returns the given sequences with gaps, follows the guide tree, and for two sequences reaches the
   score of ``pair_align``. ``align_score`` equals the sum over all pairs.
"""

import math
from collections import Counter

import numpy as np
from skgen import DEGENERATE, aligned, equal, exact, ids, mutate, rng, sequence, tree

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import skbio.alignment as sa
    from skbio import DNA, RNA, Protein, TabularMSA, TreeNode

TYPES = {"DNA": DNA, "RNA": RNA, "Protein": Protein}
IMPORTS = ["import numpy as np", "import skbio.alignment as sa", "from skbio import DNA, RNA, Protein, TabularMSA, TreeNode"]
WHY = "Trees, conservation plots and consensus sequences are computed from the columns of the alignment."


def table(p, gen, ambiguous=True):
    kind = p.pick(["DNA", "RNA", "Protein"])
    rows = aligned(gen, p.int(2, 8), p.int(15, 60), kind, p.pick([0.0, 0.15, 0.3]), p.pick([0.0, 0.03]) if ambiguous else 0.0)
    labels = [f"seq{i}" for i in gen.permutation(len(rows))]
    harness.note("alignment", "\n".join(rows))
    harness.code(f"msa = TabularMSA([{kind}(s) for s in {rows!r}], index={labels!r})", imports=IMPORTS)
    harness.feature(kind, len(rows))
    return kind, rows, labels, TabularMSA([TYPES[kind](r) for r in rows], index=labels)


def columns(p, gen):
    kind, rows, labels, msa = table(p, gen)
    cols = list(zip(*rows))
    harness.code("print(msa.gap_frequencies().tolist(), msa.gap_frequencies(axis='position', relative=True).tolist())")
    exact(msa.gap_frequencies().tolist(), [c.count("-") for c in cols], "gap_frequencies counts the gaps of a column wrong", "gap_frequencies of columns", WHY)
    equal(msa.gap_frequencies(axis="position", relative=True), [r.count("-") / len(r) for r in rows], "gap_frequencies counts the gaps of a sequence wrong", "gap_frequencies of sequences", WHY)
    exact(["".join(map(str, c)) for c in msa.iter_positions()], ["".join(c) for c in cols], "iter_positions gives other columns", "iter_positions", WHY)
    exact([str(c) for c in msa.iter_positions(reverse=True, ignore_metadata=True)], ["".join(c) for c in cols][::-1], "iter_positions(reverse=True) gives other columns", "iter_positions reversed", WHY)
    harness.code("print(str(msa.consensus()))")
    consensus = str(msa.consensus())
    wrong = [i for i, (c, col) in enumerate(zip(consensus, cols)) if col.count(c) != max(Counter(col).values())]
    exact(wrong, [], "consensus holds a letter that is not the most common one of its column", "consensus", WHY)
    gap_mode = harness.setting("gap_mode", p.pick(["nan", "ignore", "include"]), "nan")
    harness.code(f"print(msa.conservation(gap_mode={gap_mode!r}, degenerate_mode='nan').tolist())")
    base = len(TYPES[kind].definite_chars) + (gap_mode == "include")
    want = []
    for col in cols:
        letters = [c for c in col if c != "-"] if gap_mode == "ignore" else list(col)
        if any(c in DEGENERATE[kind] for c in col) or gap_mode == "nan" and "-" in col or not letters:
            want.append(math.nan)
            continue
        shares = [n / len(letters) for n in Counter(letters).values()]
        want.append(1 + sum(x * math.log(x, base) for x in shares))
    got = np.array(msa.conservation(gap_mode=gap_mode, degenerate_mode="nan"))
    got[[set(c) == {"-"} for c in cols]] = math.nan  # a column without letters has no conservation
    want = [math.nan if set(c) == {"-"} else w for c, w in zip(cols, want)]
    equal(got, want, "conservation is not one minus the entropy of the column", "conservation", WHY)


def index(p, gen):
    kind, rows, labels, msa = table(p, gen)
    n, m = len(rows), len(rows[0])
    data = np.array([list(r) for r in rows])
    msa.positional_metadata = {"site": list(range(m))}
    harness.code(f"msa.positional_metadata = {{'site': list(range({m}))}}")
    lo, hi = sorted((p.int(0, n - 1), p.int(1, n)))
    a, b = sorted((p.int(0, m - 1), p.int(1, m)))
    if lo == hi or a == b:
        return
    row = p.pick([slice(None), slice(lo, hi), [lo, hi - 1] if lo != hi - 1 else [lo], (gen.random(n) < 0.6).tolist()])
    col = p.pick([slice(None), slice(a, b), sorted({a, b - 1, m - 1}), (gen.random(m) < 0.6).tolist()])
    if isinstance(row, list) and isinstance(row[0], bool) and not any(row) or isinstance(col, list) and isinstance(col[0], bool) and not any(col):
        return
    part = msa.iloc[row, col]
    want = data[row][:, col]
    harness.code(f"part = msa.iloc[{row!r}, {col!r}]", "print([str(s) for s in part], list(part.index), part.positional_metadata['site'].tolist())")
    exact([str(s) for s in part], ["".join(r) for r in want], "iloc selects other letters", "iloc: letters", WHY)
    exact(list(part.index), np.array(labels)[row].tolist(), "iloc gives other labels", "iloc: labels", WHY)
    exact(part.positional_metadata["site"].tolist(), np.arange(m)[col].tolist(), "iloc gives the metadata of other columns", "iloc: positional metadata", WHY)
    names = [labels[int(i)] for i in gen.permutation(n)[:max(1, n - 1)]]
    harness.code(f"print([str(s) for s in msa.loc[{names!r}]])")
    exact([str(s) for s in msa.loc[names]], [rows[labels.index(x)] for x in names], "loc selects other sequences", "loc", WHY)
    exact(str(msa.loc[names[0]]), rows[labels.index(names[0])], "loc selects another sequence", "loc of one label", WHY)
    msa.sort()
    exact([(x, str(s)) for x, s in zip(msa.index, msa)], sorted(zip(labels, rows)), "sort separates sequences from their labels", "sort", WHY)
    exact({k: str(v) for k, v in msa.to_dict().items()}, dict(zip(labels, rows)), "to_dict separates sequences from their labels", "to_dict", WHY)


def join(p, gen):
    kind, rows, labels, msa = table(p, gen)
    how = harness.setting("how", p.pick(["strict", "inner", "outer", "left", "right"]), "strict")
    order = [int(i) for i in gen.permutation(len(rows))]
    keep = order if how == "strict" else order[:max(1, len(rows) - 1)]
    other_rows = aligned(gen, len(keep) + (how != "strict"), p.int(5, 20), kind, 0.1)
    other_labels = [labels[i] for i in keep] + (["extra"] if how != "strict" else [])
    other = TabularMSA([TYPES[kind](r) for r in other_rows], index=other_labels)
    joined = msa.join(other, how=how)
    harness.code(f"other = TabularMSA([{kind}(s) for s in {other_rows!r}], index={other_labels!r})", f"print({{k: str(v) for k, v in msa.join(other, how={how!r}).to_dict().items()}})")
    left, right = dict(zip(labels, rows)), dict(zip(other_labels, other_rows))
    names = {"strict": left, "left": left, "right": right, "inner": left.keys() & right.keys(), "outer": left.keys() | right.keys()}[how]
    want = {x: left.get(x, "-" * len(rows[0])) + right.get(x, "-" * len(other_rows[0])) for x in names}
    exact({k: str(v) for k, v in joined.to_dict().items()}, want, f"join(how={how!r}) joins other sequences", f"join {how}", WHY)
    more = aligned(gen, 2, len(rows[0]), kind)
    msa.extend([TYPES[kind](r) for r in more], index=["x", "y"])
    exact([(x, str(s)) for x, s in zip(msa.index, msa)], [*zip(labels, rows), ("x", more[0]), ("y", more[1])], "extend separates sequences from their labels", "extend", WHY)


def pair_score(a, b, match, mismatch, first, extend, free):
    """The score of two rows of an alignment, without the columns that are gaps in both."""
    x, y = zip(*[(c, d) for c, d in zip(a, b) if c != "-" or d != "-"])
    x, y = "".join(x), "".join(y)
    total = sum(match if c == d else mismatch for c, d in zip(x, y) if c != "-" and d != "-")
    for row in (x, y):
        inner = row.strip("-") if free else row
        for run in "".join("-" if c == "-" else " " for c in inner).split():
            total -= first + extend * (len(run) - 1)
    return total


def multiple(p, gen):
    kind = p.pick(["DNA", "Protein"])
    base = sequence(gen, p.int(12, 40), kind)
    n = p.pick([2, 3, 3, 4, 6])
    seqs = [mutate(gen, base, kind, 0.15, p.pick([0.03, 0.1])) for _ in range(n)]
    seqs = [s if len(s) > 5 else base for s in seqs]
    scheme = harness.setting("sub_score", p.pick([(1.0, -1.0), (2.0, -3.0), (5.0, -4.0)]), (1.0, -1.0))
    gap = harness.setting("gap_cost", p.pick([2.0, (5.0, 2.0), (3.0, 1.0)]), 2.0)
    free = harness.setting("free_ends", p.bool(), True)
    names = ids(n)
    guide = tree(gen, names).newick() + ";" if p.bool() and n > 2 else None
    harness.note("sequences", seqs)
    harness.note("guide tree", guide)
    harness.code(f"seqs = [{kind}(s) for s in {seqs!r}]", imports=IMPORTS)
    harness.code(f"path = sa.multi_align(seqs, sub_score={scheme}, gap_cost={gap}, free_ends={free}, ids={names!r}, guide_tree={f'TreeNode.read([{guide!r}])' if guide else None}).path",
                 "rows = path.to_aligned(seqs)", "print(rows)")
    objects = [TYPES[kind](s) for s in seqs]
    result = sa.multi_align(objects, sub_score=scheme, gap_cost=gap, free_ends=free, ids=names, guide_tree=TreeNode.read([guide]) if guide else None, keep_tree=True)
    rows = result.path.to_aligned(objects)
    exact([r.replace("-", "") for r in rows], seqs, "multi_align does not return the given sequences", "multi_align: spells the sequences", WHY)
    exact(result.path.ranges.tolist(), [[0, len(s)] for s in seqs], "multi_align does not cover the whole sequences", "multi_align: ranges", WHY)
    harness.check(all(set(c) != {"-"} for c in zip(*rows)), "multi_align returns a column that holds only gaps", check="multi_align: empty column", got=rows, why=WHY)
    exact(sorted(t.name for t in result.tree.tips()), names, "The guide tree of multi_align has other tips", "multi_align: tips of the tree", WHY)
    first, extend = (gap[0] + gap[1], gap[1]) if isinstance(gap, tuple) else (gap, gap)
    want = sum(pair_score(rows[i], rows[j], *scheme, first, extend, free) for i in range(n) for j in range(i))
    source = f"sub_score={scheme}, gap_cost={gap}, free_ends={free}"
    harness.code(f"print(sa.align_score(rows, {source}))")
    if not free or all(r.strip("-") for r in rows):
        equal(sa.align_score(rows, sub_score=scheme, gap_cost=gap, free_ends=free), want, "align_score is not the sum of the scores of all pairs", "align_score: sum of pairs", WHY, atol=1e-3)
    if n == 2:
        best = sa.pair_align(*objects, sub_score=scheme, gap_cost=gap, free_ends=free, max_paths=0).score
        equal(want, best, "multi_align of two sequences has a lower score than pair_align", "multi_align of two sequences is optimal", WHY, atol=1e-3)


def random_score(p, gen):
    """``align_score`` of any alignment, not only of the best one."""
    kind = p.pick(["DNA", "Protein"])
    rows = aligned(gen, p.pick([2, 3, 5]), p.int(12, 50), kind, p.pick([0.1, 0.3]))
    scheme = harness.setting("sub_score", p.pick([(1.0, -1.0), (2.0, -3.0)]), (1.0, -1.0))
    gap = harness.setting("gap_cost", p.pick([2.0, (5.0, 2.0)]), 2.0)
    free = harness.setting("free_ends", p.bool(), True)
    first, extend = (gap[0] + gap[1], gap[1]) if isinstance(gap, tuple) else (gap, gap)
    harness.note("alignment", "\n".join(rows))
    harness.code(f"rows = [{kind}(s) for s in {rows!r}]", f"print(sa.align_score(rows, sub_score={scheme}, gap_cost={gap}, free_ends={free}))", imports=IMPORTS)
    want = sum(pair_score(rows[i], rows[j], *scheme, first, extend, free) for i in range(len(rows)) for j in range(i))
    equal(sa.align_score([TYPES[kind](r) for r in rows], sub_score=scheme, gap_cost=gap, free_ends=free), want, "align_score is not the sum of the scores of all pairs", "align_score: sum of pairs", WHY, atol=1e-3)


MODES = [columns, index, join, multiple, random_score]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
