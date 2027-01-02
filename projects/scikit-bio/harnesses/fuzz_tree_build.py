#!/usr/bin/env python3
"""Fuzz scikit-bio's tree building from distances: ``nj``, ``bionj``, ``upgma``, ``gme``, ``bme``, ``nni`` and ``spr``.

Each input is a distance matrix of 4 to 10 taxa (up to 30 for runs with two threads): the exact distances of a random tree, or those with noise. Checks:

1. Exact distances give back the tree they came from, with every branch length.
2. Neighbor joining and BioNJ equal plain implementations of the published algorithms on noisy distances too.
3. UPGMA and WPGMA equal SciPy's hierarchical clustering.
4. Branch lengths of the minimum evolution methods equal the least squares fit of the tree to the distances, or the
   balanced formula of Pauplin.
5. Runs with two threads, from a small number of taxa on, give the same trees as the formulas above.
6. NNI and SPR never return a longer tree than they got, and no single NNI swap makes the result shorter.
"""

import os

os.environ["OMP_NUM_THREADS"] = "2"  # the parallel code of scikit-bio runs only with more than one thread

import numpy as np
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import squareform
from skgen import Node, engine, equal, exact, from_skbio, ids, matrix, rng, same, splits, text, tree

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import DistanceMatrix, TreeNode
    from skbio.tree import bionj, bme, gme, nj, nni, spr, upgma

IMPORTS = ["from skbio import DistanceMatrix, TreeNode", "from skbio.tree import bionj, bme, gme, nj, nni, spr, upgma"]
WHY = "A phylogeny is built from distances with these functions. A wrong branch or length is a wrong evolutionary history."


def draw(p, gen, noise, hi=10):
    names = ids(p.int(4, hi), "t")
    model = tree(gen, names, unrooted=True)
    data = matrix(gen, model, names, noise)
    condensed = harness.setting("condensed", p.pick([False, False, True]), False)
    harness.note("tree behind the distances", model.newick())
    harness.code(f"dm = DistanceMatrix({text(data)}, {names!r}, condensed={condensed})", imports=IMPORTS)
    return names, model, data.copy(), DistanceMatrix(data, names, condensed=condensed)


def readable(root: Node):
    """{one side of each split: length}, with the side that lacks the first tip."""
    first = min(t.name for t in root.tips())
    return {tuple(sorted(next(side for side in split if first not in side))): length for split, length in splits(root).items()}


def same_tree(got, want: Node, how: str, check: str, rtol=1e-6):
    a, b = readable(from_skbio(got)), readable(want)
    exact(sorted(a), sorted(b), f"{how} joins other groups than the reference", f"{check}: groups", WHY)
    equal([a[k] for k in sorted(a)], [b[k] for k in sorted(b)], f"{how} gives other branch lengths than the reference", f"{check}: branch lengths", WHY, rtol=rtol, atol=1e-7)


def joining(data, names, bio: bool, last_tie: bool = False):
    """Neighbor joining (Saitou and Nei) or BioNJ (Gascuel 1997). Returns None when two pairs of clusters tie."""
    d, v = data.copy(), data.copy()
    nodes = [Node(x) for x in names]
    while len(nodes) > 3:
        n = len(nodes)
        total = d.sum(0)
        q = (n - 2) * d - total[:, None] - total[None, :]
        pairs = sorted((q[i, j], i, j) for i in range(n) for j in range(i + 1, n))
        near = [x for x in pairs if x[0] - pairs[0][0] < 1e-9]
        if len(near) > (1 if n > 4 else 2):  # with four clusters, a pair and the other two always tie
            return None
        _, i, j = near[-1 if last_tie else 0]
        nodes[i].length = d[i, j] / 2 + (total[i] - total[j]) / (2 * (n - 2))
        nodes[j].length = d[i, j] - nodes[i].length
        weight = 0.5
        rest = [k for k in range(n) if k not in (i, j)]
        if bio:
            if v[i, j] == 0:
                return None
            weight = min(1.0, max(0.0, 0.5 + sum(v[j, k] - v[i, k] for k in rest) / (2 * (n - 2) * v[i, j])))
        new_d = [weight * (d[i, k] - nodes[i].length) + (1 - weight) * (d[j, k] - nodes[j].length) for k in rest]
        new_v = [weight * v[i, k] + (1 - weight) * v[j, k] - weight * (1 - weight) * v[i, j] for k in rest]
        nodes = [nodes[k] for k in rest] + [Node(None, None, [nodes[i], nodes[j]])]
        d, v = (np.block([[m[np.ix_(rest, rest)], np.array(new)[:, None]], [np.array(new)[None, :], np.zeros((1, 1))]]) for m, new in ((d, new_d), (v, new_v)))
    for i, j, k in ((0, 1, 2), (1, 0, 2), (2, 0, 1)):
        nodes[i].length = (d[i, j] + d[i, k] - d[j, k]) / 2
    return Node(None, None, nodes)


def without_negative(root: Node, wanted: bool) -> Node:
    return Node(root.name, max(0.0, root.length) if wanted and root.length is not None else root.length, [without_negative(c, wanted) for c in root.children])


def neighbor_joining(p, gen):
    noise = p.pick([0, 0.05, 0.2])
    names, model, data, dm = draw(p, gen, noise)
    bio = p.bool()
    name, fn = ("bionj", bionj) if bio else ("nj", nj)
    options = {"neg_as_zero": harness.setting("neg_as_zero", p.pick([True, True, False]), True), "engine": engine(p)}
    if p.int(0, 3) == 0:
        options["inplace"] = harness.setting("inplace", True, False)
    if p.int(0, 3) == 0:
        options["parallel"] = harness.setting("parallel", p.pick([True, 4, 6]), False)
    harness.code(f"tree = {name}(dm, {', '.join(f'{k}={v!r}' for k, v in options.items())})", "print(tree)")
    got = fn(dm, **options)
    if not noise:
        same_tree(got, model, f"{name} of the exact distances of a tree", f"{name} of exact distances")
        return
    references = [r for r in (joining(data, names, bio), joining(data, names, bio, True)) if r is not None]
    if not references:
        return
    references = [without_negative(r, options["neg_as_zero"]) for r in references]
    for other in references[1:]:
        mine, found = readable(other), readable(from_skbio(got))
        if sorted(mine) == sorted(found) and same([found[k] for k in sorted(found)], [mine[k] for k in sorted(mine)], 1e-6, 1e-7):
            return
    same_tree(got, references[0], name, name)


def average_linkage(p, gen):
    names, _, data, dm = draw(p, gen, p.pick([0.05, 0.2]))
    weighted = harness.setting("weighted", p.bool(), False)
    pairs = squareform(data, checks=False)
    if len(np.unique(pairs)) < len(pairs):
        return  # equal distances: several trees are right
    harness.code(f"tree = upgma(dm, weighted={weighted})", f"print(tree.cophenet().filter({names!r}).data.tolist())")
    got = upgma(dm, weighted=weighted)
    # The tips of a cluster are all as far apart as the clusters were when they merged.
    want = squareform(cophenet(linkage(pairs, "weighted" if weighted else "average")))
    equal(got.cophenet().filter(names).data, want, "upgma differs from the clusters of SciPy", "upgma", WHY)


def balanced_lengths(root: Node, data, names) -> dict:
    """Branch lengths of balanced minimum evolution: averages in which the two halves of a group weigh the same."""
    index = {x: i for i, x in enumerate(names)}
    below: dict = {}

    def down(node):
        w = np.zeros(len(names))
        if not node.children:
            w[index[node.name]] = 1.0
        for child in node.children:
            w = w + down(child) / len(node.children)
        below[id(node)] = w
        return w

    down(root)
    out = {}

    def visit(node, others):
        """others: the two groups on the far side of the branch above ``node``"""
        c, d = others
        if node.children:
            a, b = (below[id(x)] for x in node.children)
            length = (a @ data @ c + b @ data @ d + a @ data @ d + b @ data @ c) / 4 - (a @ data @ b + c @ data @ d) / 2
            up = (c + d) / 2
            visit(node.children[0], (b, up))
            visit(node.children[1], (a, up))
        else:
            x = below[id(node)]
            length = (x @ data @ c + x @ data @ d - c @ data @ d) / 2
        node.length = length

    for i, child in enumerate(root.children):
        visit(child, [below[id(x)] for k, x in enumerate(root.children) if k != i])
    return out


def fitted(root: Node, data, names, balanced: bool) -> Node:
    """The same groups with the branch lengths that the method defines for these distances."""
    root = without_negative(root, False)
    if balanced:
        balanced_lengths(root, data, names)
        return root
    nodes = [n for n in root.walk() if n is not root]
    rows, wanted = [], []
    sides = [{t.name for t in n.tips()} for n in nodes]
    for i, a in enumerate(names):
        for j in range(i):
            rows.append([(a in s) != (names[j] in s) for s in sides])
            wanted.append(data[i, j])
    for node, length in zip(nodes, np.linalg.lstsq(np.array(rows, dtype=float), np.array(wanted), rcond=None)[0]):
        node.length = float(length)
    return root


def total(root: Node) -> float:
    return sum(n.length or 0.0 for n in root.walk())


def swaps(root: Node):
    """Every tree one nearest neighbor interchange away."""
    size = len(list(root.walk()))
    for k in range(size):
        for side in (0, 1):
            copy = without_negative(root, False)
            parents = {id(c): n for n in copy.walk() for c in n.children}
            node = list(copy.walk())[k]
            if node is copy or not node.children:
                continue
            parent = parents[id(node)]
            sibling = next(i for i, c in enumerate(parent.children) if c is not node)
            node.children[side], parent.children[sibling] = parent.children[sibling], node.children[side]
            yield copy


def minimum_evolution(p, gen):
    noise = p.pick([0, 0.05, 0.2])
    wide = p.int(0, 3) == 0  # the parallel steps start at some number of taxa
    names, model, data, dm = draw(p, gen, noise, 30 if wide else 10)
    how = p.pick(["gme", "bme", "nni", "nni", "spr", "spr"])
    options = {"neg_as_zero": False}
    if wide or p.int(0, 3) == 0:
        options["parallel"] = harness.setting("parallel", p.pick([True, 2, 4]), False)
        if p.bool():
            options["factor"] = harness.setting("factor", p.pick([1, 2, 8]), 4)
    more = "".join(f", {k}={v!r}" for k, v in options.items())
    start = None
    if how in ("gme", "bme"):
        balanced = how == "bme"
        harness.code(f"tree = {how}(dm{more})", "print(tree)")
        got = {"gme": gme, "bme": bme}[how](dm, **options)
    else:
        balanced = harness.setting("balanced", p.pick([True, True, False]), True)
        start = tree(gen, names, unrooted=p.bool())
        source = start.newick() + ";"
        harness.code(f"start = TreeNode.read([{source!r}])", f"tree = {how}(start, dm, balanced={balanced}{more})", "print(tree)")
        got = {"nni": nni, "spr": spr}[how](TreeNode.read([source]), dm, balanced=balanced, **options)
    framework = "balanced" if balanced else "OLS"
    name = f"{how} ({framework})"
    exact(sorted(t.name for t in got.tips()), sorted(names), f"{name} loses or repeats a taxon", f"{name}: taxa", WHY)
    found = from_skbio(got)
    same_tree(got, fitted(found, data, names, balanced), f"{name}, compared with the fit of its own tree,", f"{name}: fit", rtol=1e-6)
    if not noise and how in ("gme", "bme"):
        same_tree(got, model, f"{name} of the exact distances of a tree", f"{name} of exact distances")
    if start is None:
        return
    slack = 1e-6 * (1 + float(data.max()))
    if len(start.children) == 2:  # without the root
        a, b = start.children if start.children[0].children else start.children[::-1]
        start = Node(None, None, [*a.children, Node(b.name, 0.0, b.children)])
    before = total(fitted(start, data, names, balanced))
    harness.check(total(found) <= before + slack, f"{name} returns a longer tree than it was given", check=f"{name}: not longer", expected=before, got=total(found), why=WHY)
    if len(names) > 14:
        return  # too many trees to compare with
    best = min(total(fitted(t, data, names, balanced)) for t in swaps(found))
    harness.check(total(found) <= best + slack, f"{name} stops although one more swap of neighbors makes the tree shorter", check=f"{name}: finished", expected=best, got=total(found), why=WHY)


MODES = [neighbor_joining, neighbor_joining, average_linkage, minimum_evolution, minimum_evolution]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
