#!/usr/bin/env python3
"""Fuzz the consensus and UPGMA trees of ``Bio.Phylo`` on ordinary input.

``consensus``: several trees of the same species, some with another topology. The strict and the majority consensus
must hold the groups of species that all trees, or more than half of them, have. The root may differ, because
``majority_consensus`` stops at a root with three branches. Programs print the species of each tree in
another order, so the order differs here too. ``support``: ``get_support`` gives the share of trees with each group.
``upgma``: distances that do not fit a clock exactly, as for real sequences. The heights of the tree must be those of
average linkage in SciPy, which is UPGMA. The ape and phangorn packages of R agree with the expected results.
"""

import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import Bio.Phylo.Consensus
    import Bio.Phylo.TreeConstruction  # noqa: F401

warnings.filterwarnings("ignore")
GROUPS = [
    "",
    "def groups(tree):",
    "    return sorted(''.join(sorted(leaf.name for leaf in clade.get_terminals())) for clade in tree.get_nonterminals())",
    "",
]


def newick(gen, node):
    """One tree as text, with the two branches of each fork in a random order."""
    if isinstance(node, str):
        return f"{node}:1"
    parts = [newick(gen, child) for child in node]
    return f"({','.join(parts if gen.random() < 0.5 else parts[::-1])}):1"


def grow(gen, names):
    """A random topology of these species."""
    nodes = list(names)
    while len(nodes) > 1:
        i, j = sorted(int(k) for k in gen.choice(len(nodes), 2, replace=False))
        nodes[i] = (nodes[i], nodes.pop(j))
    return nodes[0]


def trees(p):
    """The lines that read three to nine trees"""
    gen = np.random.default_rng(p.int(0, 65535))
    names, count = "abcdefgh"[: p.int(4, 8)], p.pick([3, 5, 7, 9])  # odd, so no group is in exactly half of the trees
    # Most trees share one topology, and the others have a second one.
    shapes = [grow(gen, names), grow(gen, names)]
    texts = [newick(gen, shapes[int(gen.random() < 0.3)])[:-2] + ";" for _ in range(count)]
    return texts, ["from io import StringIO", "from Bio import Phylo", "from Bio.Phylo import Consensus", *GROUPS,
                   f"texts = {texts!r}", "trees = list(Phylo.parse(StringIO('\\n'.join(texts)), 'newick'))", "every = [set(groups(tree)) for tree in trees]"]


def consensus(p):
    texts, lines = trees(p)
    strict = p.bool()
    harness.feature("strict", strict)
    # A group and all other species are one split of the tree, which does not depend on the root.
    lines += ["def splits(names):", "    rest = [''.join(leaf for leaf in every_leaf if leaf not in group) if 'a' in group else group for group in names]",
              "    return sorted({group for group in rest if 1 < len(group) < len(every_leaf) - 1})", "", "every_leaf = max(every[0], key=len)",
              f"found = splits(groups(Consensus.{'strict_consensus(trees)' if strict else 'majority_consensus(trees, cutoff=0.5)'}))",
              f"expected = splits(group for group in set().union(*every) if sum(group in one for one in every) {'== len(trees)' if strict else '> len(trees) / 2'})"]
    return lines, "the consensus tree has groups of species that the trees do not share", "tree methods: consensus", harness.HIGH, \
        ("The groups of each tree are stored by the position of the species in that tree, and then compared between trees with the species in another order. The consensus of bootstrap trees, "
         "a standard figure in papers, can then show a wrong group with 100% support. There is no warning.")


def support(p):
    texts, lines = trees(p)
    lines += ["result = Consensus.get_support(trees[0], trees)", "found = [round(clade.confidence, 6) for clade in result.get_nonterminals()]",
              "expected = [round(100 * sum(groups_of in one for one in every) / len(trees), 6) for groups_of in [''.join(sorted(leaf.name for leaf in clade.get_terminals())) for clade in trees[0].get_nonterminals()]]"]
    return lines, "get_support gives another support than the share of trees with the group", "tree methods: get_support", harness.HIGH, "Support values decide which groups of a tree are trusted."


def upgma(p):
    gen = np.random.default_rng(p.int(0, 65535))
    n = p.int(5, 10)
    points = gen.normal(0, 1, (n, 4))
    matrix = [[round(float(np.linalg.norm(points[i] - points[j])), 4) for j in range(i)] + [0] for i in range(n)]
    lines = ["import numpy as np", "from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor", "from scipy.cluster.hierarchy import linkage", "from scipy.spatial.distance import squareform", "",
             f"lower = {matrix!r}", "tree = DistanceTreeConstructor().upgma(DistanceMatrix([f's{i}' for i in range(len(lower))], [list(row) for row in lower]))",
             "depths = tree.depths()", "found = sorted(round(max(depths.values()) - depths[clade], 4) for clade in tree.get_nonterminals())", "",
             "full = np.array([row + [0] * (len(lower) - len(row)) for row in lower])", "expected = [round(float(x), 4) for x in linkage(squareform(full + full.T), 'average')[:, 2] / 2]"]
    return lines, "`upgma` gives the branch lengths of WPGMA", "tree methods: upgma", harness.HIGH, \
        "UPGMA weights each cluster by its number of sequences. Biopython takes the plain mean of the two clusters, which is another method (WPGMA), so the branch lengths and sometimes the groups of the tree are wrong."


MODES = [consensus, consensus, support, upgma]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode.__name__)
    lines, summary, check, priority, why = mode(p)
    harness.code(*lines, "print(expected)", "print(found)")
    space = {}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    found, expected = space["found"], space["expected"]
    same = np.allclose(found, expected, atol=1e-3) if mode is not consensus else found == expected
    harness.check(same, summary, check=check, expected=expected, got=found, why=why, priority=priority)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
