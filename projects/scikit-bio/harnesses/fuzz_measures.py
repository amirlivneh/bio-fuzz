#!/usr/bin/env python3
"""Fuzz public functions of scikit-bio that no other target calls: tree comparisons, counts, matrices and letters.

Checks:

1. ``subset``, ``bipart``, ``compare_subsets``, ``compare_biparts`` and ``find_by_func`` equal sets built from the tips.
2. ``osd`` counts observed, single and double taxa. ``rclr_inv`` undoes ``rclr`` on any axis.
3. ``as_condensed`` and ``as_redundant`` keep the values and the names, equality sees the diagonal, and ``randdm`` gives a valid matrix.
4. Questions about the letters of a sequence (``has_gaps``, ``has_degenerates``, ``has_stops``, ...) equal a plain search.
5. ``michaelis_menten_fit`` finds the least-squares curve through the expected numbers of taxa.
"""

import numpy as np
from skgen import DEGENERATE, LETTERS, equal, exact, ids, rng, sequence, tree

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import DNA, RNA, DistanceMatrix, Protein, TreeNode
    from skbio.diversity.alpha import michaelis_menten_fit, osd
    from skbio.stats.composition import rclr, rclr_inv
    from skbio.stats.distance import SymmetricMatrix, randdm

WHY = "Other steps take these results as they are."


def clades(node):
    """The tip names below every node of a tree, the node itself included."""
    out = {}

    def visit(n):
        out[id(n)] = frozenset([n.name]) if not n.children else frozenset().union(*map(visit, n.children))
        return out[id(n)]

    visit(node)
    return out


def trees(p, gen):
    names = ids(p.int(4, 12))
    texts = [tree(gen, [str(x) for x in gen.permutation(names)], multifurcations=p.pick([0, 0.4]), unrooted=p.bool()).newick() + ";" for _ in range(2)]
    if p.bool():  # other taxa in the second tree
        texts[1] = tree(gen, [*names[: len(names) - 1], "other"]).newick() + ";"
    one, two = (TreeNode.read([t]) for t in texts)
    imports = ["from skbio import TreeNode"]
    head = [f"one, two = (TreeNode.read([text]) for text in {texts!r})"]
    sets = [clades(t) for t in (one, two)]
    inner = [{sets[k][id(n)] for n in t.non_tips()} for k, t in enumerate((one, two))]
    full = [sets[k][id(t)] for k, t in enumerate((one, two))]
    part = p.bool()

    for n in one.traverse(include_self=False):
        mine = sets[0][id(n)]
        rest = full[0] - mine
        want = min((mine, rest), key=lambda s: (len(s), sorted(s)))
        exact(sorted(n.bipart()), sorted(want), "bipart gives other taxa than the smaller side of the branch", "tree: bipart", WHY)
        exact(sorted(n.subset()), sorted(mine) if n.children else [], "subset gives other taxa than the tips below", "tree: subset", WHY)

    limit = p.int(1, 5)
    found = [id(n) for n in one.find_by_func(lambda n: len(n.children) > 0 and len(sets[0][id(n)]) <= limit)]
    exact(sorted(found), sorted(i for i, n in ((id(n), n) for n in one.traverse()) if n.children and len(sets[0][i]) <= limit), "find_by_func finds other nodes", "tree: find_by_func", WHY)

    shared = p.bool()
    harness.code(*head, f"found = float(one.compare_subsets(two, shared_only={shared}, proportion={part}))", "print(found)", imports=imports)
    common = full[0] & full[1]

    def cut(groups, keep):
        return {g & keep for g in groups if 1 < len(g & keep) < len(keep)}

    a, b = (cut(g, common) if shared else {x for x in g if 1 < len(x) < len(f)} for g, f in zip(inner, full))
    if a or b:
        want = len(a ^ b) / (len(a) + len(b)) if part else len(a ^ b)
        equal(one.compare_subsets(two, shared_only=shared, proportion=part), want, "compare_subsets differs from the sets of the two trees", "tree: compare_subsets", WHY)

    def splits(groups):
        return {frozenset([g, common - g]) for g in cut(groups, common) if len(common - g) > 1}

    a, b = map(splits, inner)
    if a or b:
        harness.code(*head, f"found = float(one.compare_biparts(two, proportion={part}))", "print(found)", imports=imports)
        want = len(a ^ b) / (len(a) + len(b)) if part else len(a ^ b)
        equal(one.compare_biparts(two, proportion=part), want, "compare_biparts differs from the splits of the two trees", "tree: compare_biparts", WHY)


def numbers(p, gen):
    counts = gen.poisson(p.pick([0.7, 2, 5]), p.int(5, 30)) + 0
    if not counts.any():
        return
    harness.code(f"found = [int(x) for x in osd({counts.tolist()})]", "print(found)", imports=["from skbio.diversity.alpha import osd"])
    exact([int(x) for x in osd(counts)], [int((counts > 0).sum()), int((counts == 1).sum()), int((counts == 2).sum())], "osd counts other taxa", "osd", WHY)
    table = gen.poisson(2, (p.int(3, 6), p.int(3, 8))).astype(float)
    axis = p.pick([0, 1, -1])
    if (table.sum(axis=axis) == 0).any():
        return
    harness.code(f"table = np.array({table.tolist()})", f"found = rclr_inv(rclr(table, axis={axis}), axis={axis}).tolist()", "print(found)", imports=["import numpy as np", "from skbio.stats.composition import rclr, rclr_inv"])
    equal(rclr_inv(rclr(table, axis=axis), axis=axis), table / table.sum(axis=axis, keepdims=True), "rclr_inv does not undo rclr", "rclr_inv", WHY)


def matrices(p, gen):
    n = p.int(3, 9)
    data = np.round(gen.random((n, n)), 3)
    data = np.triu(data, 1) + np.triu(data, 1).T
    names, start = ids(n), p.bool()
    dm = DistanceMatrix(data, names, condensed=start)
    for name in ("as_condensed", "as_redundant"):
        harness.code(f"dm = DistanceMatrix(np.array({data.tolist()}), {names!r}, condensed={start})", f"found = dm.{name}().redundant_form().tolist()", "print(found)", imports=["import numpy as np", "from skbio import DistanceMatrix"])
        made = getattr(dm, name)()
        equal(made.redundant_form(), data, f"{name} changes the distances", f"matrix: {name}", WHY)
        exact(list(made.ids), names, f"{name} changes the names", f"matrix: {name} names", WHY)
    packed, one, two = data[np.triu_indices(n, 1)], np.round(gen.random(n), 3), np.round(gen.random(n), 3)
    harness.code(f"first, second = (SymmetricMatrix({packed.tolist()}, {names!r}, diagonal=d, condensed=True) for d in {[one.tolist(), two.tolist()]})", "found = first == second", "print(found)", imports=["from skbio.stats.distance import SymmetricMatrix"])
    first, second = (SymmetricMatrix(packed, names, diagonal=d, condensed=True) for d in (one, two))
    exact(first == first.copy(), True, "A compact matrix differs from its copy", "matrix equality: copy", WHY)
    exact(first == second, bool((one == two).all()), "Two compact matrices with other values on the diagonal count as equal", "matrix equality: diagonal", "The full form of the same matrices counts as different. A comparison then hides a real difference.", priority=harness.MID)
    made = randdm(n, ids=names, random_fn=p.int(0, 1000))
    values = made.redundant_form()
    exact(bool((values == values.T).all() and (np.diag(values) == 0).all() and list(made.ids) == names), True, "randdm gives an invalid matrix", "randdm", WHY)


def letters(p, gen):
    kind = p.pick(["DNA", "RNA", "Protein"])
    cls = {"DNA": DNA, "RNA": RNA, "Protein": Protein}[kind]
    text = sequence(gen, p.int(3, 40), kind, degenerate=p.pick([0, 0.1, 0.9]), gaps=p.pick([0, 0.1, 0.5]))
    if kind == "Protein" and p.bool():
        text += "*"
    seq = cls(text)
    plain, extra = set(LETTERS[kind]), set(DEGENERATE[kind]) | ({"J"} if kind == "Protein" else set())
    want = {"has_gaps": bool(set(text) & set("-.")), "has_degenerates": bool(set(text) & extra), "has_definites": bool(set(text) & (plain | set("OU" if kind == "Protein" else ""))), "observed_chars": set(text)}
    if kind == "Protein":
        want["has_stops"] = "*" in text
    for name, value in want.items():
        found = getattr(seq, name)
        found = found if name == "observed_chars" else found()
        harness.code(f"found = {kind}({text!r}).{name}{'' if name == 'observed_chars' else '()'}", "print(found)", imports=[f"from skbio import {kind}"])
        exact(found, value, f"{name} is wrong about the letters of a sequence", f"letters: {name}", WHY)


def curve(p, gen):
    counts = gen.negative_binomial(1, 0.15, p.int(8, 20))
    counts = counts[counts > 0]
    total = int(counts.sum())
    if not 40 <= total <= 90 or len(counts) < 5:
        return
    from scipy.optimize import least_squares
    from scipy.special import gammaln

    n = np.arange(1, total + 1)
    choose = lambda a, b: np.where(a >= b, gammaln(np.maximum(a, 0) + 1) - gammaln(b + 1) - gammaln(np.maximum(a - b, 0) + 1), -np.inf)  # noqa: E731
    expected = sum(1 - np.exp(choose(total - c, n) - choose(total, n)) for c in counts)  # the mean of all subsamples
    fit = least_squares(lambda q: q[0] * n / (q[1] + n) - expected, (len(counts), total / 2)).x
    np.random.seed(p.int(0, 1000))
    found = float(michaelis_menten_fit(counts, num_repeats=8))
    harness.note("counts", counts.tolist())
    harness.feature("fit", int(fit[0]))
    equal(found, float(fit[0]), "michaelis_menten_fit is far from the curve through the expected numbers of taxa", "michaelis_menten_fit", WHY, rtol=0.25)


MODES = [trees, trees, numbers, matrices, letters, curve]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
