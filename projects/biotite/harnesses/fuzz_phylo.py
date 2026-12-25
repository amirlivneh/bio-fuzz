#!/usr/bin/env python3
"""Fuzz Biotite's trees: UPGMA, neighbor joining, Newick text and distances, against SciPy and Biopython.

Each input is a distance matrix (random, ultrametric or additive) or a random tree with labels.
Checks:

1. ``upgma`` puts the leaves at the distances that SciPy's average linkage puts them at.
2. ``neighbor_joining`` gives back the distances of an additive matrix.
3. A tree written as Newick text reads back with the same leaves and distances, in Biotite and in
   ``Bio.Phylo``; text that Biopython writes reads the same in Biotite.
4. Distances between leaves equal the sums of branch lengths along the path.
"""

import io

import btgen  # noqa: F401 - silences warnings
import networkx as nx
import numpy as np
from Bio import Phylo
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import squareform

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.sequence.phylo as phylo

IMPORTS = ["import numpy as np", "import biotite.sequence.phylo as phylo"]
WHY = "The tree is the result: a wrong branch or length is a wrong statement about how the sequences are related."


def random_tree(p, n):
    """(parent list with branch lengths) of a random rooted tree; leaves are 0 to n - 1."""
    nodes, edges, new = list(range(n)), [], n
    while len(nodes) > 1:
        k = min(len(nodes), p.pick([2, 2, 2, 3]))
        children = [nodes.pop(p.int(0, len(nodes) - 1)) for _ in range(k)]
        for c in children:
            edges.append((new, c, float(p.pick([1, 2, 3, 0.5, 10, 0.25]))))
        nodes.append(new)
        new += 1
    return edges, nodes[0]


def path_lengths(edges, n):
    """Distances between the leaves, summed along the undirected paths."""
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for a, b, w in edges:
        g.add_edge(a, b, w=w)
    d = dict(nx.all_pairs_dijkstra_path_length(g, weight="w"))
    return np.array([[d[i][j] for j in range(n)] for i in range(n)])


def leaf_distances(tree, n):
    return np.array([[float(phylo.get_distance(tree, i, j)) for j in range(n)] for i in range(n)])


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    [clustering, clustering, newick, newick, text][p.int(0, 4)](p)


def clustering(p):
    n = p.int(2, 9)
    kind = p.pick(["random", "additive"])
    if kind == "additive":
        edges, _ = random_tree(p, n)
        d = path_lengths(edges, n)
    else:
        d = np.zeros((n, n))
        for i in range(n):
            for j in range(i):
                d[i, j] = d[j, i] = float(p.int(1, 30)) if p.bool() else p.float(0.1, 50)
    harness.note("distances", d.tolist())
    harness.code(f"d = np.array({d.tolist()})", "print(phylo.to_newick(phylo.upgma(d)))", "print(phylo.to_newick(phylo.neighbor_joining(d)))", imports=IMPORTS)
    harness.feature("kind", kind, n)
    tree = phylo.upgma(d)
    check_tree(tree, n, "upgma")
    got = np.asarray(phylo.get_leaf_distances(tree))
    condensed = squareform(d, checks=False)
    # with equal distances several trees are right, and Biotite computes with 32-bit floats
    if n == 2 or np.min(np.diff(np.sort(condensed))) > 1e-3:
        z = linkage(condensed, "average")
        heights = np.sort(z[:, 2])
        if n == 2 or np.min(np.diff(heights)) > 1e-3:
            want = squareform(cophenet(z))
            harness.check(np.allclose(got, want, rtol=1e-4, atol=1e-4), "upgma differs from SciPy's average linkage", check="UPGMA equals average linkage", expected=want.tolist(),
                          got=got.tolist(), why=WHY)
    if n >= 4:
        tree = phylo.neighbor_joining(d)
        check_tree(tree, n, "neighbor_joining")
        if kind == "additive":
            got = np.asarray(phylo.get_leaf_distances(tree))
            harness.check(np.allclose(got, d, rtol=1e-3, atol=1e-3), "neighbor_joining does not give back the distances of a tree", check="neighbor joining of an additive matrix",
                          expected=d.tolist(), got=got.tolist(), why=WHY)


def check_tree(tree, n, name):
    harness.check(sorted(phylo.get_leaves(tree)) == list(range(n)), f"{name} loses a leaf", check=f"{name}: leaves", expected=list(range(n)), got=sorted(phylo.get_leaves(tree)), why=WHY)
    harness.check(nx.is_arborescence(tree), f"{name} returns something that is not a rooted tree", check=f"{name}: is a tree", why=WHY)


def newick(p):
    n = p.int(1, 10)
    edges, root = random_tree(p, n)
    if n == 1:
        return
    tree = nx.DiGraph()
    g = path_lengths(edges, n)
    labels = [f"{p.pick(['a', 'Seq_', 'x.', 'n-', '1'])}{i}" for i in range(n)] if p.bool() else None
    source = to_text(edges, root, labels)
    harness.note("tree", source)
    harness.code(f"tree = phylo.from_newick({source!r}, labels={labels!r})", f"print(phylo.to_newick(tree, labels={labels!r}))", "print(phylo.get_leaf_distances(tree))", imports=IMPORTS)
    tree = phylo.from_newick(source, labels)
    check_tree(tree, n, "from_newick")
    got = np.asarray(phylo.get_leaf_distances(tree))
    harness.check(np.allclose(got, g, atol=1e-4), "from_newick gives a tree with other distances than the text has", check="Newick distances", expected=g.tolist(), got=got.tolist(), why=WHY)
    one = leaf_distances(tree, n)
    harness.check(np.allclose(one, got, atol=1e-4), "get_distance and get_leaf_distances disagree", check="get_distance equals get_leaf_distances", expected=one.tolist(), got=got.tolist(), why=WHY)
    hops = path_lengths([(a, b, 1.0) for a, b, _ in edges], n)
    topo = np.asarray(phylo.get_leaf_distances(tree, topological=True))
    harness.check(np.array_equal(topo, hops), "get_leaf_distances(topological=True) does not count the edges", check="topological distances", expected=hops.tolist(), got=topo.tolist(), why=WHY)
    digits = harness.setting("round_distance", p.pick([None, 3]), None)
    out = phylo.to_newick(tree, labels=labels, round_distance=digits)
    again = phylo.from_newick(out, labels)
    got = np.asarray(phylo.get_leaf_distances(again))
    harness.check(np.allclose(got, g, atol=1e-2), "A tree changes when it is written as Newick text and read back", check="Newick round trip", expected=g.tolist(), got=got.tolist(), why=WHY)
    bio = Phylo.read(io.StringIO(out), "newick")
    names = labels or [str(i) for i in range(n)]
    want = np.array([[float(bio.distance(a, b)) if a != b else 0.0 for b in names] for a in names])
    harness.check(np.allclose(want, g, atol=1e-2), "Bio.Phylo reads other distances from the Newick text that Biotite writes", check="Newick equals Bio.Phylo", expected=g.tolist(),
                  got=want.tolist(), why=WHY)
    buffer = io.StringIO()
    Phylo.write(bio, buffer, "newick")
    if p.bool():
        harness.code(f"print(phylo.get_leaf_distances(phylo.from_newick({buffer.getvalue()!r}, {labels!r})))  # the same tree, written by Bio.Phylo")
        with harness.rejects() as r:  # labels of inner nodes and comments are not supported
            got = np.asarray(phylo.get_leaf_distances(phylo.from_newick(buffer.getvalue(), labels)))
        if r.ok:
            harness.check(np.allclose(got, g, atol=1e-2), "from_newick reads other distances than Bio.Phylo wrote", check="reads Bio.Phylo's Newick", expected=g.tolist(), got=got.tolist(), why=WHY)
    binary = phylo.as_binary(tree)
    check_tree(binary, n, "as_binary")
    harness.check(all(len(list(binary.successors(x))) in (0, 2) for x in binary.nodes), "as_binary returns a tree with a node that does not have two children", check="as_binary: two children", why=WHY)
    got = np.asarray(phylo.get_leaf_distances(binary))
    harness.check(np.allclose(got, g, atol=1e-4), "as_binary changes the distances between the leaves", check="as_binary: distances", expected=g.tolist(), got=got.tolist(), why=WHY)


def to_text(edges, root, labels):
    children: dict[int, list] = {}
    for a, b, w in edges:
        children.setdefault(a, []).append((b, w))

    def walk(node):
        if node not in children:
            return str(node) if labels is None else labels[node]
        return "(" + ",".join(f"{walk(c)}:{w}" for c, w in children[node]) + ")"

    return walk(root) + ";"


def text(p):
    """Free Newick-like text: either refused, or read like Bio.Phylo reads it."""
    raw = "".join(p.pick(["(", ")", ",", ";", ":", "0", "1", "2", "1.5", " ", "-1", "e", "((", "))", "0:1", "1:2", "\n"]) for _ in range(p.int(1, 24)))
    harness.note("text", raw)
    harness.code(f"print(phylo.to_newick(phylo.from_newick({raw!r})))", imports=IMPORTS)
    with harness.rejects() as r:
        tree = phylo.from_newick(raw)
    if not r.ok:
        return
    n = len(phylo.get_leaves(tree))
    harness.check(n >= 1 and nx.is_arborescence(tree), "from_newick returns something that is not a rooted tree", check="from_newick: is a tree", why=WHY)
    again = phylo.from_newick(phylo.to_newick(tree))
    a, b = np.asarray(phylo.get_leaf_distances(tree)), np.asarray(phylo.get_leaf_distances(again))
    harness.check(a.shape == b.shape and np.allclose(a, b, atol=1e-4, equal_nan=True), "A tree changes when it is written as Newick text and read back", check="Newick round trip of free text",
                  expected=a.tolist(), got=b.tolist(), why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(5))
