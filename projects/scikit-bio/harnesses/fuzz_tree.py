#!/usr/bin/env python3
"""Fuzz scikit-bio's ``TreeNode``: distances, rooting, pruning and tree comparison.

Each input is a random tree of 4 to 14 tips with branch lengths, sometimes with multifurcations, support values or
zero-length branches. The reference is a plain tree in ``skgen.py`` and its splits of the tips. Checks:

1. Distances between tips, depths, heights, path lengths and common ancestors equal sums over the splits.
2. Rooting at a node, a branch, an outgroup or the midpoint keeps every split, its length and its support. The
   midpoint is equally far from the two most distant tips.
3. Removing tips, collapsing and resolving nodes keep the distances between the remaining tips.
4. Robinson-Foulds, weighted and path distances between two trees equal those computed from their splits.
"""

import numpy as np
from skgen import distances, equal, exact, from_skbio, ids, rng, splits, tree

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import TreeNode
    from skbio.tree import majority_rule, path_dists, rf_dists, wrf_dists

IMPORTS = ["import numpy as np", "from skbio import TreeNode", "from skbio.tree import majority_rule, path_dists, rf_dists, wrf_dists"]
WHY = "Evolutionary distances and groups are read from the tree. A changed branch gives another history."


def draw(p, gen, lo=4, hi=14, name="t", **kw):
    """(plain tree, tree of skbio, names of the tips)"""
    names = ids(p.int(lo, hi), "t")
    model = tree(gen, names, multifurcations=p.pick([0, 0, 0.4]), unrooted=p.bool(), zeros=p.pick([0, 0, 0.15]), **kw)
    text = model.newick() + ";"
    harness.note(name, text)
    harness.code(f"{name} = TreeNode.read([{text!r}])", imports=IMPORTS)
    return model, TreeNode.read([text]), names


def by_split(root, attribute="length"):
    """{split: value of the branch}; None where two branches at the root make one split."""
    everything = frozenset(t.name for t in root.tips(include_self=True))
    out = {}
    for node in root.postorder(include_self=False):
        below = frozenset(t.name for t in node.tips(include_self=True))
        key = frozenset([below, everything - below])
        value = getattr(node, attribute, None)
        out[key] = value if key not in out else out[key] if value is None else value if out[key] is None else out[key] + value if attribute == "length" else out[key]
    return out


def readable(table):
    return sorted((sorted(map(sorted, k)), None if v is None else round(float(v), 6)) for k, v in table.items())


def keeps_branches(got, model, how):
    """A change of the root must not change any branch."""
    want, found = splits(model), splits(from_skbio(got))
    exact(sorted(sorted(map(sorted, k)) for k in found if frozenset() not in k), sorted(sorted(map(sorted, k)) for k in want), f"{how} changes the groups of the tree", f"{how}: groups", WHY)
    equal([found[k] for k in want], list(want.values()), f"{how} changes the length of a branch", f"{how}: branch lengths", WHY)


def measure(p, gen):
    model, t, names = draw(p, gen)
    n = len(names)
    unit = not harness.setting("use_length", p.bool(), True)
    want = distances(model, names, unit)
    harness.code(f"print(t.cophenet(use_length={not unit}).filter({names!r}).data.tolist())")
    equal(t.cophenet(use_length=not unit).filter(names).data, want, "cophenet differs from the sum of the branches between two tips", "cophenet", WHY)
    some = [names[int(i)] for i in gen.permutation(n)[: p.int(2, n)]]
    part = t.cophenet(endpoints=some, use_length=not unit)
    pick = [names.index(x) for x in part.ids]
    exact(sorted(part.ids), sorted(some), "cophenet(endpoints=...) gives other tips", "cophenet of endpoints: names", WHY)
    equal(part.data, want[np.ix_(pick, pick)], "cophenet(endpoints=...) differs from the sum of the branches", "cophenet of endpoints", WHY)
    a, b = some[0], some[1]
    harness.code(f"a, b = t.find({a!r}), t.find({b!r})", f"print(a.distance(b, use_length={not unit}), t.maxdist(use_length={not unit})[0], t.total_length())")
    x, y = t.find(a), t.find(b)
    equal(x.distance(y, use_length=not unit), want[names.index(a), names.index(b)], "distance differs from the sum of the branches between two tips", "distance", WHY)
    longest, ends = t.maxdist(use_length=not unit)
    equal(longest, want.max(), "maxdist is not the largest distance between two tips", "maxdist", WHY)
    equal(want[names.index(ends[0].name), names.index(ends[1].name)], want.max(), "maxdist returns two tips that are not the most distant ones", "maxdist: tips", WHY)
    equal(t.total_length(), sum(length for _, length in model.edges()), "total_length is not the sum of all branches", "total_length", WHY)
    group = t.lca(some)
    clades = [frozenset(z.name for z in node.tips()) for node in model.walk()]
    exact(sorted(z.name for z in group.tips()), sorted(min((c for c in clades if c >= set(some)), key=len)), "lca is not the smallest group with the given tips", "lca", WHY)
    depth = {name: sum(1 if unit else length for below, length in model.edges() if name in below) for name in names}
    equal(x.depth(use_length=not unit), depth[a], "depth is not the distance to the root", "depth", WHY)
    height, tip = t.height(use_length=not unit)
    equal(height, max(depth.values()), "height is not the distance to the farthest tip", "height", WHY)
    equal(depth[tip.name], max(depth.values()), "height returns a tip that is not the farthest one", "height: tip", WHY)
    exact(t.count(tips=True), n, "count(tips=True) counts the tips wrong", "count of tips", WHY)
    clade_names = {c for c in clades if 1 < len(c) < n}
    exact(sorted(map(sorted, t.subsets())), sorted(map(sorted, clade_names)), "subsets differs from the groups of the tree", "subsets", WHY)
    two_sided = {frozenset([c, frozenset(names) - c]) for c in clade_names if len(c) < n - 1}
    exact(len(t.biparts()), len(two_sided), "biparts gives another number of splits", "biparts", WHY)


def reroot(p, gen):
    names = ids(p.int(4, 14), "t")
    model = tree(gen, names, multifurcations=p.pick([0, 0, 0.4]), unrooted=p.bool(), zeros=p.pick([0, 0, 0.1]))
    supports = p.bool()
    if supports:  # support values are labels of the inner nodes
        rooted_pair = len(model.children) == 2
        value = None
        for i, node in enumerate(n for n in model.walk() if n is not model and n.children):
            node.name = str(50 + i)
        if rooted_pair and all(c.children for c in model.children):
            value = model.children[0].name  # both sides of the root are one branch
            model.children[1].name = value
    text = model.newick() + ";"
    harness.note("tree", text)
    harness.code(f"t = TreeNode.read([{text!r}])", imports=IMPORTS)
    t = TreeNode.read([text])
    if supports:
        harness.code("t.assign_supports()")
        t.assign_supports()
        before = by_split(t, "support")
    how = p.pick(["midpoint", "midpoint", "outgroup", "above", "node", "unroot"])
    inplace = harness.setting("inplace", p.bool(), False) and how != "unroot"
    reset = harness.setting("reset", p.pick([True, True, False]), True)
    nodes = [x for x in t.postorder(include_self=False)]
    index = p.int(0, len(nodes) - 1)
    target = nodes[index]
    options = {"inplace": inplace, "reset": reset}
    source = f"inplace={inplace}, reset={reset}"
    harness.feature(how, inplace, reset, supports)
    if how == "midpoint":
        harness.code(f"new = t.root_at_midpoint({source})")
        with harness.rejects(strict=True) as r:  # refused when a tip is the midpoint
            new = t.root_at_midpoint(**options)
        if not r.ok:
            return
    elif how == "outgroup":
        clades = [sorted(z.name for z in node.tips()) for node in model.walk() if node is not model and len(node.tips()) < len(names) - 1]
        group = clades[index % len(clades)]
        above = p.pick([True, True, False]) or len(group) == 1  # a tip cannot be the root
        harness.code(f"new = t.root_by_outgroup({group!r}, above={above}, {source})")
        new = t.root_by_outgroup(group, above=above, **options)
        if above:
            sides = [sorted(z.name for z in c.tips(include_self=True)) for c in new.children]
            harness.check(group in sides, "root_by_outgroup does not put the outgroup on its own side of the root", check="root_by_outgroup: outgroup", expected=group, got=sides, why=WHY)
    elif how == "above":
        distance = harness.setting("above", p.pick([True, 0.25, 0.5]), True)
        above = distance if distance is True else round(target.length * distance, 6)
        if target.length == 0:
            return
        harness.code(f"node = list(t.postorder(include_self=False))[{index}]", f"new = t.root_at(node, above={above}, {source})")
        below = sorted(z.name for z in target.tips(include_self=True))
        length = target.length
        at_root = target.parent is t and len(t.children) == 2 and reset
        new = t.root_at(target, above=above, **options)
        side = [c for c in new.children if sorted(z.name for z in c.tips(include_self=True)) == below]
        exact(len(side), 1, "root_at(above=...) does not put the root on the branch of the node", "root_at above: side", WHY)
        if not at_root:  # there, two branches become one before the root is placed
            equal(side[0].length, length / 2 if above is True else above, "root_at(above=...) puts the root at another distance from the node", "root_at above: distance", WHY)
    elif how == "node":
        if target.is_tip():
            return
        harness.code(f"node = list(t.postorder(include_self=False))[{index}]", f"new = t.root_at(node, {source})")
        new = t.root_at(target, **options)
    else:
        harness.code("t.unroot()", "new = t")
        t.unroot()
        new = t
    harness.code("print(str(new))")
    keeps_branches(new, model, f"root {how}")
    if how == "midpoint":
        d = distances(model, names)
        harness.code("print([new.find(tip).depth() for tip in " + repr(names) + "])")
        depths = [new.find(x).depth() for x in names]
        equal(max(depths), d.max() / 2, "root_at_midpoint does not put the root halfway between the two most distant tips", "root_at_midpoint: height", WHY)
        i, j = np.unravel_index(d.argmax(), d.shape)
        equal([depths[i], depths[j]], [d.max() / 2] * 2, "root_at_midpoint puts the root closer to one of the two most distant tips", "root_at_midpoint: balance", WHY)
    if supports:
        after = by_split(new, "support")
        inner = {k: v for k, v in before.items() if min(map(len, k)) > 1}
        harness.code("print([(sorted(tip.name for tip in node.tips()), node.support) for node in new.non_tips()])")
        exact(readable({k: after.get(k) for k in inner}), readable(inner), "A new root moves support values to other branches", f"root {how}: support values", WHY)


def edit(p, gen):
    model, t, names = draw(p, gen)
    n = len(names)
    want = distances(model, names)
    inplace = harness.setting("inplace", p.bool(), False)
    keep = sorted(names[int(i)] for i in gen.permutation(n)[: p.int(2, n)])
    pick = [names.index(x) for x in keep]
    prune = harness.setting("prune", p.bool(), True)
    new = t.shear(keep, prune=prune, inplace=inplace)
    harness.code(f"new = t.shear({keep!r}, prune={prune}, inplace={inplace})", "print(str(new))")
    exact(sorted(x.name for x in new.tips()), keep, "shear keeps other tips", "shear: tips", WHY)
    equal(new.cophenet().filter(keep).data, want[np.ix_(pick, pick)], "shear changes the distances between the remaining tips", "shear: distances", WHY)
    if prune:
        harness.check(all(len(x.children) != 1 for x in new.non_tips(include_self=True)), "shear(prune=True) leaves a node with one child", check="shear: single children", got=str(new), why=WHY)
    t = TreeNode.read([model.newick() + ";"])
    length = p.pick([None, 0.0])
    harness.code(f"t = TreeNode.read([{model.newick() + ';'!r}])", f"t.bifurcate(insert_length={length})", "print(str(t))")
    t.bifurcate(insert_length=length)
    harness.check(all(len(x.children) in (0, 2) for x in t.postorder()), "bifurcate leaves a node that does not have two children", check="bifurcate: two children", got=str(t), why=WHY)
    equal(distances(from_skbio(t), names), want, "bifurcate changes the distances between the tips", "bifurcate: distances", WHY)
    copy = t.copy(deep=p.bool())
    exact(str(copy), str(t), "copy gives another tree", "copy", WHY)
    order = [x.name for x in t.tips()]
    mapping = next(t.shuffle(shuffler=lambda x: x.reverse(), n=1))
    exact(sorted(x.name for x in mapping.tips()), sorted(order), "shuffle loses the name of a tip", "shuffle", WHY)


def compare(p, gen):
    model, one, names = draw(p, gen, 5, 12, "one")
    k = p.pick([0, 0, 1, 2])
    other = tree(gen, names[k:] + [f"u{i}" for i in range(k)], multifurcations=p.pick([0, 0.4]), unrooted=p.bool())
    harness.code(f"two = TreeNode.read([{other.newick() + ';'!r}])")
    two = TreeNode.read([other.newick() + ";"])
    harness.note("two", other.newick())
    shared = frozenset(names[k:])

    def groups(root, rooted, tips):
        out = {}
        for below, length in root.edges():
            c = below & shared
            if not c or c == shared:
                continue
            key = c if rooted else frozenset([c, shared - c])
            if not tips and (len(c) == 1 or not rooted and len(shared - c) == 1):
                continue
            out[key] = out.get(key, 0.0) + length
        return out

    rooted = harness.setting("rooted", p.bool(), False)
    proportion = harness.setting("proportion", p.bool(), False)
    a, b = groups(model, rooted, False), groups(other, rooted, False)
    count = len(a.keys() ^ b.keys())
    if not a and not b:  # no group to compare
        return
    want = count / (len(a) + len(b)) if proportion else count
    harness.code(f"print(one.compare_rfd(two, proportion={proportion}, rooted={rooted}))")
    equal(one.compare_rfd(two, proportion=proportion, rooted=rooted), want, "compare_rfd differs from the number of groups found in one tree only", "compare_rfd", WHY)
    equal(rf_dists([one, two], proportion=proportion, rooted=rooted).data[0, 1], want, "rf_dists differs from the number of groups found in one tree only", "rf_dists", WHY)
    metric = harness.setting("metric", p.pick(["cityblock", "euclidean"]), "cityblock")
    tips = harness.setting("include_tips", p.bool(), True)
    a, b = groups(model, rooted, tips), groups(other, rooted, tips)
    delta = np.array([a.get(x, 0.0) - b.get(x, 0.0) for x in a.keys() | b.keys()])
    want = float(np.abs(delta).sum() if metric == "cityblock" else np.sqrt((delta ** 2).sum()))
    harness.code(f"print(one.compare_wrfd(two, metric={metric!r}, rooted={rooted}, include_tips={tips}))")
    equal(one.compare_wrfd(two, metric=metric, rooted=rooted, include_tips=tips), want, "compare_wrfd differs from the sum over the branches", "compare_wrfd", WHY)
    equal(wrf_dists([one, two], metric=metric, rooted=rooted, include_tips=tips).data[0, 1], want, "wrf_dists differs from the sum over the branches", "wrf_dists", WHY)
    lengths = harness.setting("use_length", p.bool(), True)
    upper = np.triu_indices(len(shared), 1)
    order = sorted(shared)

    def between(root):
        every = [t.name for t in root.tips()]
        pick = [every.index(x) for x in order]
        return distances(root, every, not lengths)[np.ix_(pick, pick)][upper]

    want = float(np.sqrt(((between(model) - between(other)) ** 2).sum()))
    harness.code(f"print(one.compare_cophenet(two, metric='euclidean', use_length={lengths}))")
    equal(one.compare_cophenet(two, metric="euclidean", use_length=lengths), want, "compare_cophenet differs from the distance between the two distance matrices", "compare_cophenet", WHY)
    equal(path_dists([one, two], use_length=lengths).data[0, 1], want, "path_dists differs from the distance between the two distance matrices", "path_dists", WHY)


def consensus(p, gen):
    """Majority rule of rooted trees with the same tips: exactly the groups found in more than half of the trees."""
    names = ids(p.int(4, 8), "t")
    base = tree(gen, names)
    models = [base if gen.random() < 0.6 else tree(gen, names) for _ in range(p.pick([3, 5, 7]))]
    texts = [m.newick() + ";" for m in models]
    harness.note("trees", texts)
    harness.code(f"trees = [TreeNode.read([x]) for x in {texts!r}]", "consensus = majority_rule(trees)", "print([str(x) for x in consensus])", imports=IMPORTS)
    found = majority_rule([TreeNode.read([x]) for x in texts])
    counts: dict = {}
    for m in models:
        for below, _ in m.edges():
            if len(below) > 1:
                counts[below] = counts.get(below, 0) + 1
    want = {k: c for k, c in counts.items() if c > len(models) / 2}
    exact(len(found), 1, "majority_rule of trees with the same tips gives several trees", "majority_rule: one tree", WHY)
    got = {frozenset(t.name for t in node.tips()): node.support for node in found[0].non_tips()}
    exact(sorted(map(sorted, got)), sorted(map(sorted, want)), "majority_rule does not keep the groups found in more than half of the trees", "majority_rule: groups", WHY)
    exact(sorted((sorted(k), float(v)) for k, v in got.items()), sorted((sorted(k), float(v)) for k, v in want.items()),
          "majority_rule gives a group another support than the number of trees with it", "majority_rule: support", WHY)


MODES = [measure, reroot, reroot, edit, compare, consensus]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
