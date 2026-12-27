#!/usr/bin/env python3
"""Fuzz Biopython's tree construction (``Bio.Phylo.TreeConstruction``) against the algorithms' own guarantees.

``phylo`` reads and writes tree files. This target builds trees from alignments and distance
matrices. Checks:

1. ``DistanceCalculator``: the identity distance of two rows is the share of columns that differ;
   every model gives a symmetric matrix with distance 0 from a row to itself and values from 0
   to 1; ``Alignment`` and ``MultipleSeqAlignment`` input give the same matrix.
2. Neighbour joining: for distances that come from a tree (an additive matrix), the tree that
   ``nj`` returns gives every distance back. This is the method's defining guarantee.
3. UPGMA: for distances that come from a clock-like tree (an ultrametric matrix), the tree that
   ``upgma`` returns gives every distance back and puts all leaves at the same depth.
4. Both methods keep every taxon once, and do not change the matrix that they are given.
5. ``ParsimonyScorer``: the score equals an independent Fitch count, or an independent Sankoff
   count with a cost matrix; it does not depend on the order of the alignment rows.
6. ``NNITreeSearcher`` and ``ParsimonyTreeConstructor``: the tree they return never scores worse
   than the starting tree, and keeps every taxon once.
7. ``DistanceMatrix``: item access, insertion, deletion and the PHYLIP text agree with a plain
   nested list.
"""

import copy
import io
import itertools

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import numpy as np

    from Bio import Phylo
    from Bio.Align import Alignment, MultipleSeqAlignment
    from Bio.Phylo.BaseTree import Clade, Tree
    from Bio.Phylo.TreeConstruction import (
        DistanceCalculator,
        DistanceMatrix,
        DistanceTreeConstructor,
        NNITreeSearcher,
        ParsimonyScorer,
        ParsimonyTreeConstructor,
        _Matrix,
    )
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord

MODES = ["distance", "nj", "upgma", "parsimony", "search", "matrix"]
WHY = ("A phylogenetic tree is read as the history of the sequences. A tree that does not fit its own distances, or a wrong "
       "parsimony score, gives a wrong history with no error.")
NAMES = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta"]
DNA = "ACGT"
PROTEIN = "ARNDCQEGHILKMFPSTWYV"


def check(cond, summary, name, expected=None, got=None):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY)


def rows(p, count, length, letters, gaps):
    """Related rows: one random row, and copies with some letters changed."""
    base = [p.pick(letters) for _ in range(length)]
    out = []
    for _ in range(count):
        row = list(base)
        for _ in range(p.int(0, max(1, length // 2))):
            row[p.int(0, length - 1)] = p.pick(letters + ("-" if gaps else ""))
        out.append("".join(row))
    return out


def alignment(p, count=None, gaps=True, protein=None):
    count = count or p.int(2, 6)
    length = p.int(1, 12)
    protein = p.bool() if protein is None else protein
    seqs = rows(p, count, length, PROTEIN if protein else DNA, gaps)
    names = NAMES[:count]
    if p.bool():
        names = names[::-1]
    harness.note("alignment", dict(zip(names, seqs)))
    return names, seqs, protein


def as_msa(names, seqs):
    return MultipleSeqAlignment([SeqRecord(Seq(s), id=n) for n, s in zip(names, seqs)])


def as_alignment(names, seqs):
    records = [SeqRecord(Seq(s.replace("-", "")), id=n) for n, s in zip(names, seqs)]
    return Alignment(records, Alignment.parse_printed_alignment([s.encode() for s in seqs])[1])


def random_tree(p, count, clock):
    """A random binary tree over ``count`` leaves with branch lengths; clock-like on request."""
    lengths = [0.5, 1.0, 1.5, 2.0, 3.0, 0.25]
    nodes = [(Clade(name=NAMES[i]), 0.0) for i in range(count)]  # clade, height of the clade
    while len(nodes) > 1:
        i = p.int(0, len(nodes) - 1)
        a, ha = nodes.pop(i)
        j = p.int(0, len(nodes) - 1)
        b, hb = nodes.pop(j)
        if clock:
            height = max(ha, hb) + p.pick(lengths)
            a.branch_length, b.branch_length = height - ha, height - hb
        else:
            height = 0.0
            a.branch_length, b.branch_length = p.pick(lengths), p.pick(lengths)
        parent = Clade()
        parent.clades = [a, b]
        nodes.append((parent, height))
    return Tree(root=nodes[0][0], rooted=True)


def tree_distances(tree, names):
    return {(a, b): tree.distance(a, b) for a, b in itertools.combinations(names, 2)}


def matrix_from(tree, names):
    dm = DistanceMatrix(list(names))
    for (a, b), value in tree_distances(tree, names).items():
        dm[a, b] = value
    return dm


def leaf_names(tree):
    return sorted(t.name for t in tree.get_terminals())


def mode_distance(p):
    names, seqs, protein = alignment(p)
    models = ["identity"] + (DistanceCalculator.protein_models if protein else DistanceCalculator.dna_models)
    model = harness.setting("model", p.pick(models), "identity")
    skip = harness.setting("skip_letters", p.pick([None, None, "-", "-*", "A"]), None)
    harness.code(f"calculator = DistanceCalculator({model!r}, skip_letters={skip!r})", imports=["from Bio.Phylo.TreeConstruction import DistanceCalculator"])
    with harness.rejects(strict=True) as r:
        calc = DistanceCalculator(model, skip_letters=skip)
        dm = calc.get_distance(as_msa(names, seqs))
        other = calc.get_distance(as_alignment(names, seqs))
    if not r.ok:
        return
    gap_column = any(all(s[i] == "-" for s in seqs) for i in range(len(seqs[0])))
    check(dm.names == names, "DistanceCalculator returns a matrix with other names than the alignment rows", "distance: names", names, dm.names)
    for a, b in itertools.combinations(range(len(names)), 2):
        d = dm[names[a], names[b]]
        check(d == dm[names[b], names[a]], "The distance matrix is not symmetric", "distance: symmetric", d, dm[names[b], names[a]])
        # An Alignment cannot hold a column of gaps only, so the two inputs differ for such a column.
        check(gap_column or abs(d - other[names[a], names[b]]) < 1e-9, "DistanceCalculator gives another distance for an Alignment than for a MultipleSeqAlignment of the same rows",
              "distance: Alignment and MultipleSeqAlignment", d, other[names[a], names[b]])
        if model == "identity" and skip is None:
            want = sum(x != y for x, y in zip(seqs[a], seqs[b])) / len(seqs[a])
            check(abs(d - want) < 1e-9, "The identity distance is not the share of columns that differ", "distance: identity", want, d)
            check(0 <= d <= 1, "The identity distance is outside 0 to 1", "distance: range", "0..1", d)
        if seqs[a] == seqs[b] and skip is None and model == "identity":
            check(d == 0, "Two identical rows have a distance above 0", "distance: identical rows", 0, d)
    for name in names:
        check(dm[name, name] == 0, "A row has a distance to itself that is not 0", "distance: diagonal", 0, dm[name, name])


def build(p, clock, name, method):
    count = p.int(3, 8)
    names = NAMES[:count]
    tree = random_tree(p, count, clock)
    dm = matrix_from(tree, names)
    order = p.pick(["as built", "reversed"])
    if order == "reversed":
        dm = DistanceMatrix(names[::-1], [[dm[a, b] for b in names[::-1][: i + 1]] for i, a in enumerate(names[::-1])])
    harness.note("true tree", tree.format("newick").strip())
    harness.note("distance matrix", {n: dm[n] for n in dm.names})
    harness.code(f"dm = DistanceMatrix({dm.names!r}, {dm.matrix!r})", f"tree = DistanceTreeConstructor().{method}(dm)",
                 imports=["from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor"])
    before = copy.deepcopy(dm.matrix)
    with harness.rejects(strict=True) as r:
        built = getattr(DistanceTreeConstructor(), method)(dm)
    if not r.ok:
        return
    check(leaf_names(built) == sorted(names), f"{name} returns a tree that does not hold every taxon once", f"{method}: taxa", sorted(names), leaf_names(built))
    check(dm.matrix == before, f"{name} changes the distance matrix that it is given", f"{method}: input unchanged", before, dm.matrix)
    want = tree_distances(tree, names)
    got = tree_distances(built, names)
    worst = max(want, key=lambda k: abs(want[k] - got[k]))
    check(abs(want[worst] - got[worst]) < 1e-6, f"{name} returns a tree that does not give back the distances of a tree-like matrix",
          f"{method}: distances", {" - ".join(worst): want[worst]}, {" - ".join(worst): got[worst]})
    lengths = [c.branch_length for c in built.find_clades() if c.branch_length is not None]
    check(min(lengths) > -1e-9, f"{name} returns a negative branch length for a tree-like matrix", f"{method}: branch lengths", ">= 0", min(lengths))
    if clock:
        depths = [built.distance(n) for n in names]
        check(max(depths) - min(depths) < 1e-6, "UPGMA returns a tree whose leaves are not at one depth", "upgma: leaf depth", depths[0], depths)
        check(built.rooted, "UPGMA returns an unrooted tree", "upgma: rooted")
    return built


def mode_nj(p):
    build(p, False, "Neighbour joining", "nj")


def mode_upgma(p):
    build(p, True, "UPGMA", "upgma")


def fitch(tree, column):
    """Independent Fitch count for one column: ``column`` maps a leaf name to its letter."""
    changes = 0

    def visit(clade):
        nonlocal changes
        if clade.is_terminal():
            return {column[clade.name]}
        left, right = (visit(c) for c in clade.clades)
        if left & right:
            return left & right
        changes += 1
        return left | right

    visit(tree.root)
    return changes


def sankoff(tree, column, letters, cost):
    def visit(clade):
        if clade.is_terminal():
            return [0 if letter == column[clade.name] else float("inf") for letter in letters]
        left, right = (visit(c) for c in clade.clades)
        return [min(cost[m][n] + left[n] for n in range(len(letters))) + min(cost[m][n] + right[n] for n in range(len(letters))) for m in range(len(letters))]

    return min(visit(tree.root))


def cost_matrix(p):
    """A symmetric cost matrix over the DNA letters with a zero diagonal."""
    letters = list(DNA)
    cost = [[0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(i):
            cost[i][j] = cost[j][i] = p.pick([1, 2, 3, 5])
    harness.note("cost matrix", cost)
    return letters, cost, _Matrix(letters, [cost[i][: i + 1] for i in range(4)])


def mode_parsimony(p):
    count = p.int(3, 7)
    names, seqs, _ = alignment(p, count=count, gaps=False, protein=False)
    tree = random_tree(p, count, clock=False)
    harness.note("tree", tree.format("newick").strip())
    use_cost = p.bool()
    letters, cost, matrix = cost_matrix(p) if use_cost else (None, None, None)
    with harness.rejects(strict=True) as r:
        scorer = ParsimonyScorer(matrix)
        got = scorer.get_score(copy.deepcopy(tree), as_msa(names, seqs))
        swapped = scorer.get_score(copy.deepcopy(tree), as_msa(names[::-1], seqs[::-1]))
        other = scorer.get_score(copy.deepcopy(tree), as_alignment(names, seqs))
    if not r.ok:
        return
    want = 0
    for i in range(len(seqs[0])):
        column = {n: s[i] for n, s in zip(names, seqs)}
        if len(set(column.values())) == 1:
            continue
        want += sankoff(tree, column, letters, cost) if use_cost else fitch(tree, column)
    check(got == want, "ParsimonyScorer returns a score that differs from an independent " + ("Sankoff" if use_cost else "Fitch") + " count", "parsimony: score", want, got)
    check(got == swapped, "The parsimony score changes with the order of the alignment rows", "parsimony: row order", got, swapped)
    check(got == other, "ParsimonyScorer gives another score for an Alignment than for a MultipleSeqAlignment of the same rows", "parsimony: Alignment input", got, other)
    if all(clade.branch_length for clade in tree.find_clades() if clade is not tree.root):  # a midpoint needs lengths
        unchanged_arguments(tree, names[::-1], seqs[::-1])


def unchanged_arguments(tree, names, seqs):
    """A score is a number about a tree and an alignment. Neither of them changes."""
    lines = [f"tree = Phylo.read(io.StringIO({tree.format('newick').strip()!r}), 'newick')",
             f"rows = MultipleSeqAlignment([SeqRecord(Seq(s), id=n) for n, s in {list(zip(names, seqs))!r}])",
             "expected = [row.id for row in rows], tree.format('newick')",
             "ParsimonyScorer().get_score(tree, rows)",
             "got = [row.id for row in rows], tree.format('newick')"]
    harness.code(*lines, "print(expected, got)",
                 imports=["import io", "from Bio import Phylo", "from Bio.Align import MultipleSeqAlignment", "from Bio.Phylo.TreeConstruction import ParsimonyScorer",
                          "from Bio.Seq import Seq", "from Bio.SeqRecord import SeqRecord"])
    space = {"io": io, "Phylo": Phylo, "MultipleSeqAlignment": MultipleSeqAlignment, "SeqRecord": SeqRecord, "Seq": Seq, "ParsimonyScorer": ParsimonyScorer}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    harness.check(space["got"] == space["expected"], "ParsimonyScorer.get_score sorts the rows of the alignment it gets and moves the root of the tree",
                  check="parsimony: changed arguments", expected=space["expected"], got=space["got"], priority=harness.MID,
                  why="The method only reports a score, and its documentation mentions no change. Afterwards, the rows of the alignment are in another order, "
                      "so lists that belong to the rows, such as species or colors, no longer match. An unrooted tree has a new root.")


def mode_search(p):
    count = p.int(3, 6)
    names, seqs, _ = alignment(p, count=count, gaps=False, protein=False)
    start = p.pick(["random tree", "none", "upgma", "nj"])
    use_cost = p.pick([False, False, True])
    letters, cost, matrix = cost_matrix(p) if use_cost else (None, None, None)
    harness.note("starting tree", start)
    with harness.rejects(strict=True) as r:
        scorer = ParsimonyScorer(matrix)
        if start == "random tree":
            first = random_tree(p, count, clock=False)
        elif start == "none":
            first = None
        else:
            first = DistanceTreeConstructor(DistanceCalculator("identity"), start).build_tree(as_msa(names, seqs))
        searcher = NNITreeSearcher(scorer)
        if p.bool() and first is not None:
            best = searcher.search(copy.deepcopy(first), as_msa(names, seqs))
        else:
            best = ParsimonyTreeConstructor(searcher, copy.deepcopy(first)).build_tree(as_msa(names, seqs))
        score = scorer.get_score(copy.deepcopy(best), as_msa(names, seqs))
        first_score = scorer.get_score(copy.deepcopy(first), as_msa(names, seqs)) if first is not None and first.is_bifurcating() else None
    if not r.ok:
        return
    check(leaf_names(best) == sorted(names), "The parsimony search returns a tree that does not hold every taxon once", "search: taxa", sorted(names), leaf_names(best))
    if first_score is not None:
        check(score <= first_score, "The parsimony search returns a tree that scores worse than its starting tree", "search: no worse than start", first_score, score)
    if start in ("upgma", "nj"):
        check(leaf_names(first) == sorted(names), "DistanceTreeConstructor.build_tree returns a tree that does not hold every taxon once", "search: build_tree taxa",
              sorted(names), leaf_names(first))


def mode_matrix(p):
    count = p.int(1, 6)
    names = NAMES[:count]
    ref = [[float(p.int(0, 9)) if j < i else 0.0 for j in range(i + 1)] for i in range(count)]
    harness.note("matrix", dict(names=names, rows=ref))
    with harness.rejects(strict=True) as r:
        dm = DistanceMatrix(list(names), copy.deepcopy(ref))
    if not r.ok:
        return
    full = np.zeros((count, count))
    for i in range(count):
        for j in range(i):
            full[i, j] = full[j, i] = ref[i][j]
    for i, j in itertools.product(range(count), repeat=2):
        check(dm[names[i], names[j]] == full[i, j] == dm[i, j], "DistanceMatrix returns another value than the one it was given", "matrix: item", full[i, j], dm[names[i], names[j]])
    check(dm[names[0]] == full[0].tolist(), "DistanceMatrix returns a wrong row", "matrix: row", full[0].tolist(), dm[names[0]])
    action = p.pick(["set", "insert", "delete", "phylip"])
    harness.note("action", action)
    with harness.rejects(strict=True) as r:
        if action == "set":
            i, j = p.int(0, count - 1), p.int(0, count - 1)
            if i == j:
                return
            dm[names[i], names[j]] = 42.0
            full[i, j] = full[j, i] = 42.0
        elif action == "insert":
            at = p.int(0, count)
            values = [float(p.int(1, 9)) for _ in range(count)]
            dm.insert("New", values[:at] + [0.0] + values[at:], at)
            full = np.insert(np.insert(full, at, values, axis=0), at, values[:at] + [0.0] + values[at:], axis=1)
            names = names[:at] + ["New"] + names[at:]
        elif action == "delete":
            if count < 2:
                return
            at = p.int(0, count - 1)
            del dm[names[at]]
            full = np.delete(np.delete(full, at, axis=0), at, axis=1)
            names = names[:at] + names[at + 1 :]
        else:
            handle = io.StringIO()
            dm.format_phylip(handle)
            lines = handle.getvalue().splitlines()
            check(int(lines[0].strip()) == count and len(lines) == count + 1, "format_phylip writes a wrong number of taxa", "matrix: phylip count", count, lines[:1])
            for i, line in enumerate(lines[1:]):
                values = [float(v) for v in line[10:].split()]
                check(line[:10].strip() == names[i][:10] and np.allclose(values, full[i]), "format_phylip writes a row that differs from the matrix", "matrix: phylip row",
                      full[i].tolist(), line)
    if not r.ok:
        return
    check(dm.names == names, "DistanceMatrix holds wrong names after a change", "matrix: names after " + action, names, dm.names)
    for i, j in itertools.product(range(len(names)), repeat=2):
        check(dm[names[i], names[j]] == full[i, j], "DistanceMatrix holds a wrong value after a change", "matrix: values after " + action, full.tolist(), [dm[n] for n in names])


RUN = {name: globals()["mode_" + name] for name in MODES}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    RUN[mode](p)


def seeds():
    out = []
    for i in range(len(MODES)):
        out.append(bytes(64) + bytes([i]))  # values are read from the end, so the last byte picks the mode
        for k in range(10):
            out.append(bytes([(3 * i + 17 * j + 41 * k + j * k) % 256 for j in range(120)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
