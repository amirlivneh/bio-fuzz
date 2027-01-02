#!/usr/bin/env python3
"""Fuzz scikit-bio's compact tree ``BPTree`` and the tree files (Newick and jplace).

Each input is a random tree of 3 to 40 tips with names and branch lengths. A plain tree in ``skgen.py`` is the reference. Checks:

1. Every navigation method (parent, siblings, ancestors, ranks, depths, common ancestors) gives the node that the plain tree gives,
   one at a time and in batches with every engine.
2. Distances between tips, sheared and collapsed trees equal those of the plain tree.
3. Conversion to and from ``TreeNode``, the NumPy archive, Newick and jplace keep topology, names and lengths.
4. Newick names with spaces, quotes and brackets survive writing and reading, and Biopython reads the same tree.
"""

import io
import warnings

import numpy as np
from Bio import Phylo
from skgen import Node, distances, engine, equal, exact, ids, rng, tree

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import TreeNode
    from skbio.tree import BPTree

IMPORTS = ["import io", "import numpy as np", "from skbio import TreeNode", "from skbio.tree import BPTree"]
WHY = "Large reference trees are kept in this form. A wrong neighbor or ancestor gives wrong distances and placements."


def draw(p, gen, hi=40):
    names = ids(p.int(3, hi), "t")
    model = tree(gen, names, multifurcations=p.pick([0, 0.4]), unrooted=p.bool(), inner_names=True)
    source = model.newick() + ";"
    harness.code(f"t = BPTree.read([{source!r}])", imports=IMPORTS)
    return model, BPTree.read([source]), names


class Reference:
    """Positions of the nodes: the index of each opening parenthesis"""

    def __init__(self, root):
        self.open, self.close, self.parent, self.depth, self.pre, self.post = {}, {}, {}, {}, [], []
        self.count = 0
        self.nodes = {}
        self._walk(root, None, 0)

    def _walk(self, node, parent, depth):
        at = self.count
        self.count += 1
        self.nodes[at] = node
        self.open[id(node)], self.parent[at], self.depth[at] = at, parent, depth
        self.pre.append(at)
        for child in node.children:
            self._walk(child, at, depth + 1)
        self.close[at] = self.count
        self.count += 1
        self.post.append(at)

    def children(self, at):
        return [self.open[id(c)] for c in self.nodes[at].children]

    def lineage(self, at):
        out = [at]
        while self.parent[out[-1]] is not None:
            out.append(self.parent[out[-1]])
        return out


def navigate(p, gen):
    model, t, _ = draw(p, gen)
    ref = Reference(model)
    at = int(gen.choice(ref.pre))
    other = int(gen.choice(ref.pre))
    kids, up = ref.children(at), ref.parent[at]
    siblings = ref.children(up) if up is not None else [at]
    place = siblings.index(at)
    line, line2 = ref.lineage(at), ref.lineage(other)
    below = [x for x in ref.pre if at in ref.lineage(x)]
    level = [x for x in ref.pre if ref.depth[x] == ref.depth[at]]
    k = p.int(1, len(ref.pre))
    deep = max(ref.depth[x] for x in below) - ref.depth[at]
    want = {
        f"close({at})": ref.close[at], f"parent({at})": -1 if up is None else up, f"first_child({at})": kids[0] if kids else 0, f"last_child({at})": kids[-1] if kids else 0,
        f"next_sibling({at})": siblings[place + 1] if place + 1 < len(siblings) else 0, f"previous_sibling({at})": siblings[place - 1] if place else 0,
        f"is_tip({at})": not kids, f"depth({at})": ref.depth[at] + 1, f"height({at})": deep, f"count({at})": len(below), f"count({at}, tips=True)": len(ref.nodes[at].tips()),
        f"preorder_rank({at})": ref.pre.index(at) + 1, f"postorder_rank({at})": ref.post.index(at) + 1, f"preorder_select({k})": ref.pre[k - 1], f"postorder_select({k})": ref.post[k - 1],
        f"is_ancestor({at}, {other})": at in line2 and at != other, f"lca({at}, {other})": next(x for x in line if x in line2),
        f"level_next({at})": level[level.index(at) + 1] if level[-1] != at else -1, f"level_ancestor({at}, {len(line) - 1})": 0 if len(line) > 1 else None, f"name({at})": ref.nodes[at].name,
        f"length({at})": ref.nodes[at].length or 0.0,
    }
    for call, value in want.items():
        if value is None:
            continue
        name = call.split("(")[0]
        arguments = [int(x) for x in call[len(name) + 1 : -1].replace(", tips=True", "").split(", ")]
        got = getattr(t, name)(*arguments, **({"tips": True} if "tips" in call else {}))
        got = got if isinstance(got, str) else float(got) if name == "length" else int(got)
        if got != value:
            harness.code(f"print(t.{call})")
        exact(got, value if isinstance(value, (str, float)) else int(value), f"BPTree.{name} gives another node or number than the tree", f"BPTree: {name}", WHY)
    deepest = int(t.deepest_node(at))
    harness.check(deepest in below and ref.depth[deepest] == ref.depth[at] + deep, "BPTree.deepest_node is not a deepest node", check="BPTree: deepest_node", expected=deep, got=deepest, why=WHY)


def grid(p, gen, t, ref, kind):
    """Queries as PyTorch or JAX arrays, and every node of one list with every node of another"""
    import torch

    library = p.pick(["numpy", "torch", "jax"])
    if library == "jax":
        import jax

        jax.config.update("jax_enable_x64", True)
    build, source = {"numpy": (np.array, "np.array"), "torch": (torch.tensor, "torch.tensor"), "jax": (lambda x: jax.numpy.asarray(np.array(x)), "jax.numpy.array")}[library]
    a, b = ([int(x) for x in gen.choice(ref.pre, p.int(1, 6))] for _ in range(2))
    lines = {x: ref.lineage(x) for x in {*a, *b}}
    want = [[next(u for u in lines[x] if u in lines[y]) for y in b] for x in a]
    extra = {"numpy": [], "torch": ["import torch"], "jax": ["import jax", "jax.config.update('jax_enable_x64', True)"]}[library]
    harness.code(*extra, f"print(t.lca_batch({source}({[[x] for x in a]}), {source}({b}), engine={kind!r}).tolist())", f"print(t.parent_batch({source}({a}), engine={kind!r}).tolist())")
    got = t.lca_batch(build([[x] for x in a]), build(b), engine=kind)
    exact(type(got).__module__.split(".")[0].replace("jaxlib", "jax"), library, "lca_batch returns an array of another library", "BPTree: lca_batch, type of array", WHY)
    exact(got.tolist(), want, "lca_batch of every pair gives other common ancestors", "BPTree: lca_batch of every pair", WHY)
    exact(t.parent_batch(build(a), engine=kind).tolist(), [-1 if ref.parent[x] is None else ref.parent[x] for x in a], "parent_batch gives other parents", "BPTree: parent_batch", WHY)


def batches(p, gen):
    model, t, names = draw(p, gen)
    ref = Reference(model)
    size = p.int(1, 20)
    a, b = (gen.choice(ref.pre, size).astype(np.intp) for _ in range(2))
    kind = engine(p)
    levels = np.array([int(gen.integers(0, ref.depth[int(x)] + 1)) for x in a], dtype=np.intp)
    harness.code(f"a, b, levels = (np.array(x) for x in ({a.tolist()}, {b.tolist()}, {levels.tolist()}))", f"print(t.lca_batch(a, b, engine={kind!r}).tolist())", f"print(t.close_batch(a, engine={kind!r}).tolist())",
                 f"print(t.parent_batch(a, engine={kind!r}).tolist())", f"print(t.level_ancestor_batch(a, levels, engine={kind!r}).tolist())")
    lines = [(ref.lineage(int(x)), ref.lineage(int(y))) for x, y in zip(a, b)]
    if p.int(0, 2) == 0:
        grid(p, gen, t, ref, kind)
        return
    exact(t.lca_batch(a, b, engine=kind).tolist(), [next(x for x in u if x in v) for u, v in lines], "lca_batch gives other common ancestors", "BPTree: lca_batch", WHY)
    exact(t.close_batch(a, engine=kind).tolist(), [ref.close[int(x)] for x in a], "close_batch gives other positions", "BPTree: close_batch", WHY)
    exact(t.parent_batch(a, engine=kind).tolist(), [-1 if ref.parent[int(x)] is None else ref.parent[int(x)] for x in a], "parent_batch gives other parents", "BPTree: parent_batch", WHY)
    exact(t.level_ancestor_batch(a, levels, engine=kind).tolist(), [u[int(k)] if k else -1 for (u, _), k in zip(lines, levels)], "level_ancestor_batch gives other ancestors", "BPTree: level_ancestor_batch", WHY)
    everything = p.int(0, 3) == 0
    some = [n.name for n in model.tips()] if everything else [names[int(i)] for i in gen.permutation(len(names))[: p.int(2, len(names))]]
    unit = not harness.setting("use_length", p.bool(), True)
    harness.code(f"dm = t.cophenet({None if everything else some!r}, use_length={not unit}, engine={kind!r})", "print(dm.ids, dm.data.tolist())")
    got = t.cophenet(None if everything else some, use_length=not unit, engine=kind)
    pick = [names.index(x) for x in some]
    exact(list(got.ids), some, "BPTree.cophenet gives other names or another order", "BPTree: cophenet names", WHY)
    equal(got.data, distances(model, names, unit)[np.ix_(pick, pick)], "BPTree.cophenet differs from the branches between the tips", "BPTree: cophenet", WHY)


def shape(node):
    """The tree as nested tuples of (name, length, children)"""
    return (node.name, None if node.length is None else round(float(node.length), 9), tuple(shape(c) for c in node.children))


def cut(node: Node, keep) -> Node | None:
    if not node.children:
        return Node(node.name, node.length) if node.name in keep else None
    children = [c for c in (cut(x, keep) for x in node.children) if c]
    return Node(node.name, node.length, children) if children else None


def joined(node: Node, root=True) -> Node:
    """Without inner nodes that have one child; the child gets both lengths."""
    if len(node.children) == 1 and not root:
        only = node.children[0]
        return joined(Node(only.name, node.length + only.length, only.children), False)
    return Node(node.name, node.length, [joined(c, False) for c in node.children])


def as_model(t):
    """The tree of a BPTree, through its conversion to a TreeNode; the root has no length"""
    root = TreeNode.from_bptree(t)
    root.length = None
    return shape(root)


def prune(p, gen):
    model, t, names = draw(p, gen)
    keep = {names[int(i)] for i in gen.permutation(len(names))[: p.int(1, len(names))]}
    harness.code(f"part = t.shear(set({sorted(keep)!r}))", "print(TreeNode.from_bptree(part))")
    part = t.shear(keep)
    exact(as_model(part), shape(cut(model, keep)), "BPTree.shear gives another tree than removing the other tips", "BPTree: shear", WHY)
    harness.code("small = part.collapse()", "print(TreeNode.from_bptree(small))")
    exact(as_model(part.collapse()), shape(joined(cut(model, keep))), "BPTree.collapse gives another tree than joining the branches", "BPTree: collapse", WHY)
    exact(as_model(t), shape(model), "shear or collapse changed the tree itself", "BPTree: unchanged", WHY)


def convert(p, gen):
    model, t, _ = draw(p, gen)
    source = model.newick() + ";"
    want = shape(model)
    exact(as_model(t), want, "a Newick tree read as BPTree is another tree", "BPTree: newick", WHY)
    how = p.pick(["treenode", "npz", "newick", "jplace"])
    if how == "treenode":
        harness.code(f"again = BPTree.from_treenode(TreeNode.read([{source!r}]))", "print(TreeNode.from_bptree(again))")
        again = BPTree.from_treenode(TreeNode.read([source]))
    elif how == "npz":
        harness.code("file = io.BytesIO()", "t.to_npz(file)", "file.seek(0)", "print(TreeNode.from_bptree(BPTree.from_npz(file)))")
        file = io.BytesIO()
        t.to_npz(file)
        file.seek(0)
        again = BPTree.from_npz(file)
    else:
        count = t.data.size
        edges = np.zeros(count, dtype=np.int32)
        nodes = np.flatnonzero(t.data)
        edges[nodes] = gen.permutation(len(nodes))
        harness.code(f"t = t.set_edges(np.array({edges.tolist()}, dtype=np.int32)) or t", f"text = t.write(io.StringIO(), format={how!r}).getvalue()", f"again = BPTree.read(io.StringIO(text), format={how!r})",
                     "print(TreeNode.from_bptree(again), again.edges.tolist())")
        t = t.set_edges(edges) or t
        again = BPTree.read(io.StringIO(t.write(io.StringIO(), format=how).getvalue()), format=how)
        if how == "jplace":
            inner = nodes[1:]  # the root has no branch
            exact(again.edges[inner].tolist(), edges[inner].tolist(), "a jplace tree written and read again has other edge numbers", "jplace: edge numbers", WHY)
    exact(as_model(again), want, f"a BPTree converted through {how} is another tree", f"BPTree: {how}", WHY)


NAMES = ["Homo sapiens", "E. coli (K-12)", "it's", "a,b", "x:1", "sp|P12345|ABC", "taxon_1", "[draft]", "semi;colon", "Zea mays L.", "O'Brien 2", "100%", "a=b", "tab in", "{x}"]


def newick_names(p, gen):
    """Names that need quotes, written by scikit-bio and read by scikit-bio and Biopython"""
    count = p.int(3, 9)
    labels = [f"{NAMES[int(i)]}{k if p.bool() else ''}" for k, i in enumerate(gen.permutation(len(NAMES))[:count])]
    model = tree(gen, ids(count, "t"))
    t = TreeNode.read([model.newick() + ";"])
    harness.code(f"t = TreeNode.read([{model.newick() + ';'!r}])", f"names = {labels!r}", "for tip, name in zip(t.tips(), names):", "    tip.name = name", "text = str(t)", "print(text)", imports=IMPORTS)
    for tip, node, name in zip(t.tips(), model.tips(), labels):
        tip.name = node.name = name
    source = str(t)
    compact = p.bool()
    if compact:
        harness.code("again = TreeNode.from_bptree(BPTree.read([text]))", "again.length = None", "print([x.name for x in again.tips()])")
        again = TreeNode.from_bptree(BPTree.read([source]))
        again.length = None
    else:
        harness.code("again = TreeNode.read([text])", "print([x.name for x in again.tips()])")
        again = TreeNode.read([source])
    exact(shape(again), shape(model), "a tree with quoted names is different after writing and reading", f"newick: quoted names ({'BPTree' if compact else 'TreeNode'})", WHY)
    if not any("'" in x or "[" in x for x in labels):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            other = Phylo.read(io.StringIO(source), "newick")
        exact([x.name.replace("_", " ") for x in other.get_terminals()], [x.replace("_", " ") for x in labels], "Biopython reads other names from the Newick text of scikit-bio", "newick: names read by Biopython", WHY)


MODES = [navigate, navigate, batches, batches, prune, convert, convert, newick_names]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
