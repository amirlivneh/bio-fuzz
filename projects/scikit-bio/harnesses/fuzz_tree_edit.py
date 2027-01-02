#!/usr/bin/env python3
"""Fuzz the edits of scikit-bio's ``TreeNode``, name lookups after them, and conversions to and from other forms.

Each input is a random tree of 4 to 12 tips. All nodes have names, so every node can be found in a plain model of the
tree, which gets the same edits in a few lines of Python. Checks:

1. A chain of edits (append, extend, insert, pop, remove, prune, shear, unpack) gives the tree of the
   model: names, lengths, order of the children, parents and values that belong to a node.
2. After every edit, ``find``, ``find_all``, ``lca`` and ``path`` see the new tree, not the tree before the edit.
   ``copy`` gives a tree that does not change with the original.
3. Moving the root with ``unrooted_copy`` and ``unrooted_move`` gives the same tree. Values of a branch stay on it.
4. Every round of ``shuffle`` gives a tree in which names can be looked up.
5. Taxonomies, NCBI tables, SciPy linkage matrices and arrays give the tree they describe, and the way back.
"""

import numpy as np
from skgen import Node, distances, equal, exact, from_skbio, ids, rng, tree

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import TreeNode

IMPORTS = ["from skbio import TreeNode"]
WHY = "Evolutionary distances and groups are read from the tree. A changed tree gives another history."
LOOKUP = "The caller names a species and gets the depth, distance or group of another one."


def start(p, gen, lo=4, hi=12, name="t"):
    """(plain tree, tree of skbio, names of the tips). The nodes of both have the same names."""
    names = ids(p.int(lo, hi), "t")
    model = tree(gen, names, multifurcations=p.pick([0, 0.4]), unrooted=p.bool(), inner_names=True)
    text = model.newick() + ";"
    harness.note(name, text)
    harness.code(f"{name} = TreeNode.read([{text!r}])", imports=IMPORTS)
    return model, TreeNode.read([text]), names


def shape(node, ordered=True):
    """[name, length, children]: works for both kinds of tree."""
    children = [shape(c, ordered) for c in node.children]
    return [node.name, None if node.length is None else round(float(node.length), 6), children if ordered else sorted(children, key=str)]


def parents(model) -> dict:
    return {id(c): n for n in model.walk() for c in n.children}


def above(model, node) -> list:
    """The node and everything above it, up to the root."""
    up, out = parents(model), [node]
    while id(out[-1]) in up:
        out.append(up[id(out[-1])])
    return out


def linked(t) -> bool:
    return t.parent is None and all(c.parent is n for n in t.traverse() for c in n.children)


# ----------------------------------------------------------------------- a chain of edits


def add(a, b):
    return b if a is None else a if b is None else a + b


def squeeze(root):
    """Joins every node that has one child with this child. The order of the children is not kept."""

    def joined(node):
        node.children = [joined(c) for c in node.children]
        if len(node.children) != 1:
            return node
        only = node.children[0]
        only.length = add(only.length, node.length)
        return only

    top = joined(root)
    root.name, root.length, root.children = top.name, top.length, top.children


def edits(p, gen):
    model, t, _ = start(p, gen)
    fresh = 0
    for _ in range(p.int(1, 5)):
        nodes = list(model.walk())
        inner = [n for n in nodes if n.children and n is not model]
        node = nodes[p.int(1, len(nodes) - 1)]
        parent = parents(model)[id(node)]
        at = parent.children.index(node)
        ordered = True
        if p.bool():  # the lookup table exists before the edit
            harness.code(f"t.find({node.name!r})")
            t.find(node.name)
        what = p.pick(["append", "extend", "insert", "pop", "remove", "remove_by_func", "prune", "shear", "unpack", "unpack_by_func", "move"])
        harness.feature(what)
        if what in ("append", "extend"):
            new = [Node(f"new{fresh + i}", float(gen.integers(1, 200)) / 100) for i in range(1 if what == "append" else 2)]
            fresh += len(new)
            target = p.pick(inner) if inner else model
            made = ", ".join(f"TreeNode({n.name!r}, length={n.length})" for n in new)
            harness.code(f"t.find({target.name!r}).{what}({made if what == 'append' else '[' + made + ']'})")
            real = [TreeNode(n.name, length=n.length) for n in new]
            t.find(target.name).append(real[0]) if what == "append" else t.find(target.name).extend(real)
            target.children += new
        elif what == "move":  # a node with a parent goes to another place of the tree
            places = [n for n in inner + [model] if n not in above(model, node)[1:2] and node not in above(model, n)]
            if not places or len(parent.children) < 2:
                continue
            target = p.pick(places)
            harness.code(f"t.find({target.name!r}).append(t.find({node.name!r}))")
            t.find(target.name).append(t.find(node.name))
            del parent.children[at]
            target.children.append(node)
        elif what == "insert":
            distance = p.pick([None, 0.25, 0.5])
            distance = None if distance is None or node.length is None else round(node.length * distance, 6)
            name, fresh = f"new{fresh}", fresh + 1
            harness.code(f"t.find({node.name!r}).insert(TreeNode({name!r}), distance={distance})")
            t.find(node.name).insert(TreeNode(name), distance=distance)
            near = None if node.length is None else node.length / 2 if distance is None else distance
            parent.children[at] = Node(name, None if near is None else node.length - near, [node])
            node.length = near
        elif what in ("pop", "remove"):
            if len(parent.children) < 2:  # an inner node would become a tip
                continue
            if what == "pop":
                harness.code(f"gone = t.find({parent.name!r}).pop({at})")
                gone = t.find(parent.name).pop(at)
            else:
                harness.code(f"gone = t.find({node.name!r})", f"t.find({parent.name!r}).remove(gone)")
                gone = t.find(node.name)
                harness.check(t.find(parent.name).remove(gone) is True, "remove says that a child of the node is not there", check="remove: answer", why=WHY)
            del parent.children[at]
            harness.code("print(str(gone))")
            exact(shape(gone), shape(node), f"{what} gives another part of the tree", f"{what}: removed part", WHY)
            harness.check(linked(gone), f"The part that {what} takes out still has a parent", check=f"{what}: parent", why=WHY)
        elif what == "remove_by_func":
            drop = {n.name for n in nodes[1:] if not n.children and gen.random() < 0.3}
            if any(all(c.name in drop for c in n.children) for n in nodes if n.children):
                continue
            harness.code(f"t.remove_by_func(lambda node: node.name in {sorted(drop)!r})")
            t.remove_by_func(lambda node: node.name in drop)
            for n in nodes:
                n.children = [c for c in n.children if c.name not in drop]
        elif what == "prune":
            inplace = harness.setting("inplace", p.bool(), True)
            harness.code(f"t = t.prune(inplace={inplace})")
            t = t.prune(inplace=inplace)
            squeeze(model)
            ordered = False
        elif what == "shear":
            tips = [n.name for n in model.tips()]
            keep = sorted(str(x) for x in gen.permutation(tips)[: p.int(2, max(2, len(tips)))])
            prune, inplace = harness.setting("prune", p.bool(), True), harness.setting("inplace", p.bool(), False)
            harness.code(f"t = t.shear({keep!r}, prune={prune}, inplace={inplace})")
            t = t.shear(keep, prune=prune, inplace=inplace)

            def cut(n):
                n.children = [c for c in n.children if any(x.name in keep for x in c.tips())]
                for c in n.children:
                    cut(c)

            cut(model)
            if prune:
                squeeze(model)
                ordered = False
        else:
            some = {n.name for n in (inner if what == "unpack_by_func" else inner[:1]) if gen.random() < 0.5 or what == "unpack"}
            if not some:
                continue
            if what == "unpack":
                harness.code(f"t.find({min(some)!r}).unpack()")
                t.find(min(some)).unpack()
            else:
                harness.code(f"t.unpack_by_func(lambda node: node.name in {sorted(some)!r})")
                t.unpack_by_func(lambda node: node.name in some)
            for n in [n for n in nodes if n.name in some]:
                up = parents(model)[id(n)]
                up.children = [c for c in up.children if c is not n] + n.children
                for c in n.children:
                    c.length = add(c.length, n.length)
        harness.code("print(str(t))")
        exact(shape(t, ordered), shape(model, ordered), f"{what} gives another tree", f"{what}: tree", WHY)
        harness.check(linked(t), f"After {what}, a node does not know its parent", check=f"{what}: parents", why=WHY)
        if not ordered:
            model = from_skbio(t)  # the same tree, with the order that prune gave the children
        lookups(p, t, model, what)
        if len(model.tips()) < 3 or len(list(model.walk())) < 4:
            return


def lookups(p, t, model, what):
    """Everything that is found by name comes from the tree as it is now."""
    nodes = list(model.walk())
    names = [n.name for n in nodes]
    if len(set(names)) < len(names):
        return
    now = {n.name: n for n in t.traverse()}
    harness.code(f"print([t.find(name).root() is t for name in {names!r}])")
    lost = []
    for name in names:
        with harness.rejects() as r:
            found = t.find(name)
        if not r.ok or found is not now[name] or [x is now[name] for x in t.find_all(name)] != [True]:
            lost.append(name)
    harness.check(not lost, f"After {what}, find gives a node that is not in the tree or does not find one that is", check=f"{what}: find", expected=[], got=lost, why=LOOKUP)
    a, b = nodes[p.int(0, len(nodes) - 1)], nodes[p.int(0, len(nodes) - 1)]
    up, down = above(model, a), above(model, b)
    top = next(n for n in up if n in down)
    harness.code(f"print(t.lca([{a.name!r}, {b.name!r}]).name)")
    exact(t.lca([a.name, b.name]).name, top.name, f"After {what}, lca gives another node", f"{what}: lca", WHY)
    way = [n.name for n in up[: up.index(top) + 1] + down[: down.index(top)][::-1]]
    ends = harness.setting("include_ends", p.bool(), False)
    harness.code(f"print([node.name for node in t.find({a.name!r}).path(t.find({b.name!r}), include_ends={ends})])")
    exact([n.name for n in now[a.name].path(now[b.name], include_ends=ends)], way if ends else way[1:-1], f"After {what}, path gives other nodes", f"{what}: path", WHY)
    if ends and a is not b:
        exact(sorted(n.name for n in now[a.name].neighbors()), sorted(c.name for c in a.children + up[1:2]), f"After {what}, neighbors gives other nodes", f"{what}: neighbors", WHY)
        exact(sorted(n.name for n in now[a.name].siblings()), sorted(c.name for c in (up[1].children if up[1:] else []) if c is not a), f"After {what}, siblings gives other nodes", f"{what}: siblings", WHY)


# ----------------------------------------------------------------------- copies, new roots, shuffled names


def copies(p, gen):
    """Copies share nothing with the original. Values that refer to a node refer to the copy of this node."""
    model, t, names = start(p, gen)
    deep = harness.setting("deep", p.bool(), False)
    nodes = list(model.walk())
    marks = {n.name: int(gen.integers(100)) for n in nodes if gen.random() < 0.6}
    a, b = (nodes[p.int(0, len(nodes) - 1)].name for _ in range(2))
    clade = harness.setting("part of the tree", p.bool(), False)
    top = nodes[p.int(0, len(nodes) - 1)] if clade else model
    harness.code(f"marks = {marks!r}", "for name, mark in marks.items():", "    t.find(name).marks = [mark]", f"t.find({a!r}).partner = t.find({b!r})",
                 f"new = t.find({top.name!r}).copy(deep={deep})", "print(str(new))")
    for name, mark in marks.items():
        t.find(name).marks = [mark]
    t.find(a).partner = t.find(b)
    new = t.find(top.name).copy(deep=deep)
    exact(shape(new), shape(top), "copy gives another tree", "copy: tree", WHY)
    harness.check(linked(new), "A node of the copy does not know its parent", check="copy: parents", why=WHY)
    inside = [n.name for n in top.walk()]
    exact({n.name: n.marks for n in new.traverse() if hasattr(n, "marks")}, {k: [v] for k, v in marks.items() if k in inside}, "copy loses values that belong to the nodes", "copy: values", WHY)
    if a in inside and b in inside:
        harness.check(new.find(a).partner is new.find(b), "A value that refers to a node of the tree does not refer to the copy of this node", check="copy: value that is a node", why=WHY)
    victim = p.pick(names)
    harness.code(f"t.find({victim!r}).name = 'renamed'", "t.clear_caches()", "print(str(new))")
    for n in t.traverse():
        n.name, n.length = "renamed", 9.0
        if hasattr(n, "marks"):
            n.marks.append(1)
    exact(shape(new), shape(top), "A change of the original also changes the copy", "copy: independent", WHY)
    exact({n.name: n.marks for n in new.traverse() if hasattr(n, "marks")}, {k: [v] for k, v in marks.items() if k in inside}, "A change of the values of the original also changes the copy", "copy: independent values", WHY)


def roots(p, gen):
    """The new root keeps every branch, with its length, support and own values."""
    model, t, _ = start(p, gen)
    nodes = list(model.walk())
    inner = [n for n in nodes if n.children]
    target = p.pick(inner)
    support = {n.name: int(gen.integers(50, 101)) for n in inner if n is not model}
    every = harness.setting("every branch has the value", p.bool(), True)
    colour = {n.name: p.pick(["red", "blue"]) for n in nodes[1:] if every or gen.random() < 0.6}
    if every:
        colour[model.name] = None
    note = {n.name: int(gen.integers(100)) for n in nodes}
    harness.code(f"for name, value in {support!r}.items():", "    t.find(name).support = value", f"for name, value in {colour!r}.items():", "    t.find(name).colour = value",
                 f"for name, value in {note!r}.items():", "    t.find(name).note = value")
    for table, key in ((support, "support"), (colour, "colour"), (note, "note")):
        for name, value in table.items():
            setattr(t.find(name), key, value)
    attrs = {"length", "support", "colour"}
    how = p.pick(["unrooted_copy", "unrooted_move", "root_at", "root_at in place"])
    harness.feature(how)
    harness.code(f"new = t.find({target.name!r})")
    new = t.find(target.name)
    if how == "unrooted_copy":
        harness.code('new = new.unrooted_copy(branch_attrs={"length", "support", "colour"})')
        new = new.unrooted_copy(branch_attrs=attrs)
    elif how == "unrooted_move":
        harness.code('new.unrooted_move(branch_attrs={"length", "support", "colour"})')
        new.unrooted_move(branch_attrs=attrs)
    else:
        inplace = how != "root_at"
        harness.code(f'new = t.root_at(new, reset=False, branch_attrs=["colour"], inplace={inplace})')
        new = t.root_at(new, reset=False, branch_attrs=["colour"], inplace=inplace)

    # The same tree seen from the target. A branch is a pair of nodes.
    up = parents(model)
    want = {frozenset([n.name, up[id(n)].name]): [round(n.length, 6), support.get(n.name), colour.get(n.name)] for n in nodes if id(n) in up}
    got = {frozenset([n.name, n.parent.name]): [round(n.length, 6), n.support, getattr(n, "colour", None)] for n in new.traverse(include_self=False)}
    harness.code("found = sorted([sorted([n.name, n.parent.name]), round(n.length, 6), n.support, getattr(n, 'colour', None)] for n in new.traverse(include_self=False))", "print(found)")
    exact(new.name, target.name, f"{how} gives another root", f"{how}: root", WHY)

    def listed(table, last):
        return sorted(([sorted(k), *v[:last]] for k, v in table.items()), key=lambda row: row[0])

    exact(listed(got, 0), listed(want, 0), f"{how} connects other nodes", f"{how}: branches", WHY)
    exact(listed(got, 2), listed(want, 2), f"{how} changes the length or the support of a branch", f"{how}: lengths and support", WHY)
    # unrooted_copy serves root_at too, so both have one name
    copied = how in ("unrooted_copy", "root_at")
    exact(listed(got, 3), listed(want, 3), f"{how} loses or moves a value that belongs to a branch", f"{'unrooted_copy' if copied else 'unrooted_move'}: values of the branches", "Colours, support values from other methods and rates move to another branch or disappear, without an error.")
    exact({n.name: n.note for n in new.traverse()}, note, f"{how} loses or moves a value that belongs to a node", f"{how}: values of the nodes", WHY)
    harness.check(linked(new), f"After {how}, a node does not know its parent", check=f"{how}: parents", why=WHY)
    lookups(p, new, from_skbio(new), how)


def shuffled(p, gen):
    """Permutation tests: the names change place in every round, and the tree itself stays."""
    model, t, names = start(p, gen)
    n, seed = p.int(2, 4), p.int(0, 99)
    some = harness.setting("names", p.pick([None, 3]), None)
    picked = None if some is None else sorted(names)[:some]
    tip = picked[0] if picked else p.pick(names)
    harness.code("found = []", f"for tree in t.shuffle(names={picked!r}, shuffler={seed}, n={n}):", f"    found.append(tree.find({tip!r}).name)", "print(found)")
    found, sets, still, wrong = [], [], [], []
    for new in t.shuffle(names=picked and list(picked), shuffler=seed, n=n):
        found.append(new.find(tip).name)
        order = [x.name for x in new.tips()]
        sets.append(sorted(order) == sorted(names))
        still.append([a for a, b in zip([x.name for x in model.tips()], order) if a != b and picked and a not in picked])
        true = distances(from_skbio(new), order)
        wrong.append(not np.allclose(new.cophenet().filter(order).data, true))
    harness.check(all(sets), "shuffle loses the name of a tip", check="shuffle: names", why=WHY)
    exact(still, [[]] * n, "shuffle(names=...) also moves names that are not in the list", "shuffle: other names", WHY)
    harness.check(not any(wrong), "cophenet of a shuffled tree differs from the sum of the branches", check="shuffle: cophenet", why=WHY)
    exact(found, [tip] * n, "In a loop over shuffle(n=...), find gives another tip from the second round on", "shuffle: find", "Permutation tests that look up species by name use the values of other species, so the p-values are wrong.")


def shared(p, gen):
    """Inner nodes and a tip with the same name, as in the example of find_all."""
    names = ids(p.int(4, 8), "t")
    model = tree(gen, names, inner_names=True)
    inner = [n for n in model.walk() if n.children]
    label = p.pick(names)
    for n in inner[: p.int(1, len(inner))]:
        if gen.random() < 0.7:
            n.name = label
    text = model.newick() + ";"
    harness.code(f"t = TreeNode.read([{text!r}])", f"found = [len(t.find_all({label!r})) for _ in range(3)]", "print(found)", imports=IMPORTS)
    t = TreeNode.read([text])
    count = sum(n.name == label for n in model.walk())
    found = [len(t.find_all(label)) for _ in range(3)]
    exact(found[0], count, "find_all does not give every node with the name", "find_all: nodes", WHY)
    exact(found, [count] * 3, "Every call of find_all gives the tip once more", "find_all: called again", "A loop over the nodes with this name counts the tip several times.")
    harness.check(t.find(label).is_tip(), "find(name) prefers an inner node to the tip with this name", check="find: tip first", why=WHY)


# ----------------------------------------------------------------------- other forms of a tree


def taxonomy(p, gen):
    """Lineages to a tree and back."""
    letters = "dpcofg"[: p.int(2, 5)]
    ranks = harness.setting("extract_rank", p.pick([None, True, False]), False)
    rows = {}
    for i in range(p.int(3, 12)):
        path, name = [], ""
        for level in letters:
            name += "ABC"[int(gen.integers(3 if level == "d" else 2))]
            path.append((f"{level}__" if ranks is not None else "") + f"Taxon{name}")
        rows[f"s{i}"] = path
    form = p.pick(["dict", "pairs", "text", "table"])
    options = {} if ranks is None else {"extract_rank": ranks}
    harness.note("lineages", rows)
    made = {"dict": "rows", "pairs": "list(rows.items())", "text": "{k: '; '.join(v) for k, v in rows.items()}", "table": "pd.DataFrame.from_dict(rows, orient='index')"}[form]
    harness.code(f"rows = {rows!r}", f"t = TreeNode.from_taxonomy({made}, **{options})", "print(sorted([tip.name, lineage] for tip, lineage in t.to_taxonomy()))", imports=IMPORTS + ["import pandas as pd"] * (form == "table"))
    if form == "table":
        import pandas as pd

        data = pd.DataFrame.from_dict(rows, orient="index")
    else:
        data = {"dict": rows, "pairs": list(rows.items()), "text": {k: "; ".join(v) for k, v in rows.items()}}[form]
    t = TreeNode.from_taxonomy(data, **options)
    cut = 3 if ranks else 0
    want = sorted([k, [x[cut:] for x in v]] for k, v in rows.items())
    exact(sorted([tip.name, lineage] for tip, lineage in t.to_taxonomy()), want, "to_taxonomy does not give back the lineages of from_taxonomy", "taxonomy: lineages", WHY)
    exact(len(list(t.non_tips())), len({tuple(v[: i + 1]) for v in rows.values() for i in range(len(v))}), "from_taxonomy makes a group twice", "taxonomy: groups", WHY)
    if ranks:
        exact(sorted((n.name, n.rank) for n in t.non_tips()), sorted({(x[3:], x[0]) for v in rows.values() for x in v}), "from_taxonomy gives a group another rank", "taxonomy: ranks", WHY)
    few = sorted(rows)[: p.int(1, len(rows))]
    harness.code(f"print(sorted([tip.name, lineage] for tip, lineage in t.to_taxonomy(filter_f=lambda tip, lineage: tip.name in {few!r})))")
    exact(sorted([tip.name, lineage] for tip, lineage in t.to_taxonomy(filter_f=lambda tip, lineage: tip.name in few)), [r for r in want if r[0] in few], "to_taxonomy with a filter gives other lineages", "taxonomy: filter", WHY)


def tables(p, gen):
    """NCBI tables, linkage matrices and arrays."""
    model, t, names = start(p, gen)
    nodes = list(model.walk())
    what = p.pick(["taxdump", "linkage", "arrays"])
    harness.feature(what)
    if what == "taxdump":
        import pandas as pd

        number = {id(n): int(k) + 1 for n, k in zip(nodes, gen.permutation(len(nodes)))}
        up = parents(model)
        rows = [[number[id(n)], number[id(up.get(id(n), n))], f"level{len(above(model, n))}"] for n in nodes]
        called = {number[id(n)]: n.name for n in nodes}
        named = p.pick(["dict", "table", "none"])
        harness.code(f"rows = {rows!r}", "nodes = pd.DataFrame(rows, columns=['tax_id', 'parent_tax_id', 'rank']).set_index('tax_id')", f"names = {called!r}", imports=["import pandas as pd"])
        frame = pd.DataFrame(rows, columns=["tax_id", "parent_tax_id", "rank"]).set_index("tax_id")
        if named == "table":  # other kinds of names are in the same file
            harness.code("names = pd.DataFrame([[k, v, 'scientific name'] for k, v in names.items()] + [[k, 'x' + v, 'synonym'] for k, v in names.items()], columns=['tax_id', 'name_txt', 'name_class']).set_index('tax_id')")
            table = pd.DataFrame([[k, v, "scientific name"] for k, v in called.items()] + [[k, "x" + v, "synonym"] for k, v in called.items()], columns=["tax_id", "name_txt", "name_class"]).set_index("tax_id")
        elif named == "none":
            harness.code("names = None")
            table = None
        else:
            table = called
        harness.code("t = TreeNode.from_taxdump(nodes, names)", "print(sorted([n.name, n.id, n.parent.name, n.rank] for n in t.traverse(include_self=False)))")
        t = TreeNode.from_taxdump(frame, table)

        def label(n):
            return str(number[id(n)]) if named == "none" else n.name

        want = sorted([label(n), number[id(n)], label(up[id(n)]), f"level{len(above(model, n))}"] for n in nodes[1:])
        exact(sorted([n.name, n.id, n.parent.name, n.rank] for n in t.traverse(include_self=False)), want, "from_taxdump gives another tree than the table", "taxdump", WHY)
        return
    if what == "linkage":
        from scipy.cluster.hierarchy import cophenet, linkage

        points = gen.normal(size=(len(names), 3)).round(3)
        method = p.pick(["average", "complete", "single", "weighted", "ward"])
        harness.code(f"matrix = linkage({points.tolist()!r}, method={method!r})", f"t = TreeNode.from_linkage_matrix(matrix, {names!r})", f"print(t.cophenet().filter({names!r}).condensed_form())", imports=["from scipy.cluster.hierarchy import linkage"])
        matrix = linkage(points, method=method)
        t = TreeNode.from_linkage_matrix(matrix, names)
        equal(t.cophenet().filter(names).condensed_form(), cophenet(matrix), "The distances of the tree from from_linkage_matrix differ from SciPy's", "linkage: distances", WHY)
        return
    fill = p.pick([None, 0.0])
    harness.code(f"arrays = t.to_array(nan_length_value={fill})", "print(arrays['name'], arrays['length'], arrays['child_index'])")
    arrays = t.to_array(nan_length_value=fill)
    label = arrays["name"].tolist()
    exact(sorted(label), sorted(n.name for n in nodes), "to_array gives other names", "to_array: names", WHY)
    lengths = dict(zip(label, arrays["length"].tolist()))
    equal([lengths[n.name] for n in nodes[1:]], [n.length for n in nodes[1:]], "to_array gives a node the length of another one", "to_array: lengths", WHY)
    if fill is not None:
        exact(lengths[model.name], fill, "to_array does not replace the missing length of the root", "to_array: length of the root", WHY)
    exact({label[a]: label[b: c + 1] for a, b, c in arrays["child_index"].tolist()}, {n.name: [c.name for c in n.children] for n in nodes if n.children}, "The child_index of to_array gives a node other children", "to_array: children", WHY)
    exact([label[i] for i in range(len(label))], [arrays["id_index"][i].name for i in range(len(label))], "The arrays and the id_index of to_array have another order", "to_array: order", WHY)
    i = p.int(0, len(label) - 1)
    harness.code(f"print(t.find_by_id({i}).name)")
    exact(t.find_by_id(i).name, label[i], "find_by_id gives another node than the arrays", "find_by_id", WHY)


def orders(p, t, model):
    """The documented order of the nodes in each walk through a tree, from any node."""
    nodes = list(model.walk())
    top = nodes[p.int(0, len(nodes) - 1)]
    whole = harness.setting("include_self", p.bool(), True)

    def after(n):
        return [x for c in n.children for x in after(c)] + [n]

    def both(n):
        return [n] + [x for c in n.children for x in both(c)] + [n] if n.children else [n]

    level, rows = [top], []
    while level:
        rows += level
        level = [c for n in level for c in n.children]
    node = t.find(top.name)
    for walk, want in (("preorder", list(top.walk())), ("postorder", after(top)), ("levelorder", rows), ("pre_and_postorder", both(top))):
        want = [n.name for n in want if whole or n is not top]
        harness.code(f"print([n.name for n in t.find({top.name!r}).{walk}(include_self={whole})])")
        exact([n.name for n in getattr(node, walk)(include_self=whole)], want, f"{walk} visits the nodes in another order", f"order: {walk}", WHY)


def cached(p, gen):
    """Values collected from the tips upwards, and their removal when the tree changes; walks through the tree."""
    model, t, _ = start(p, gen)
    orders(p, t, model)
    kind = p.pick([list, tuple, set, frozenset])
    harness.code(f"t.cache_attr(lambda n: [n.name] if n.is_tip() else [], 'below', {kind.__name__})", "print({n.name: sorted(n.below) for n in t.traverse()})")
    t.cache_attr(lambda n: [n.name] if n.is_tip() else [], "below", kind)
    exact({n.name: sorted(n.below) for n in t.traverse()}, {n.name: sorted(x.name for x in n.tips()) for n in model.walk()}, "cache_attr collects other tips", "cache_attr: tips", WHY)
    harness.check(all(isinstance(n.below, kind) for n in t.traverse()), "cache_attr makes values of another type", check="cache_attr: type", why=WHY)
    harness.code("t.cache_attr(lambda n: n.length or 0.0, 'under', lambda children, own: sum(children) + own)", "print(t.under)")
    t.cache_attr(lambda n: n.length or 0.0, "under", lambda children, own: sum(children) + own)
    equal(t.under, t.total_length(), "cache_attr with a sum differs from total_length", "cache_attr: sum", WHY)
    copy = t.copy()
    harness.check(not any(hasattr(n, "below") for n in copy.traverse()), "copy keeps the caches of the original", check="cache_attr: copy", why=WHY)
    extra = p.pick([n.name for n in model.walk() if n.children])
    harness.code(f"t.find({extra!r}).append(TreeNode('new'))", "print([hasattr(n, 'below') for n in t.traverse()])")
    t.find(extra).append(TreeNode("new"))
    exact([n.name for n in t.traverse() if hasattr(n, "below") or hasattr(n, "under")], [], "Old collected values stay on the nodes after an edit", "cache_attr: cleared", WHY)


def lengths(p, gen):
    """total_length of the whole tree, of a part of it and of the branches between some nodes"""
    model, t, _ = start(p, gen)
    nodes = list(model.walk())
    top = nodes[p.int(0, len(nodes) - 1)] if p.bool() else model
    inside = list(top.walk())
    self_too = harness.setting("include_self", p.bool(), False)
    at = f"t.find({top.name!r})"
    if p.int(0, 3) == 0:
        harness.code(f"print({at}.total_length(include_self={self_too}))")
        equal(t.find(top.name).total_length(include_self=self_too), sum(n.length or 0.0 for n in inside if self_too or n is not top), "total_length differs from the sum of the branches", "total_length", WHY)
        return
    some = [inside[int(i)] for i in gen.permutation(len(inside))[: p.int(1, min(6, len(inside)))]]
    stem = harness.setting("include_stem", p.bool(), False)
    by_name = p.bool()
    picked = [n.name for n in some]
    source = repr(picked) if by_name else f"[t.find(x) for x in {picked!r}]"
    harness.code(f"print({at}.total_length({source}, include_stem={stem}, include_self={self_too}))")
    lines = [above(top, n) for n in some]
    shared_line = [n for n in lines[0] if all(n in line for line in lines)]  # from the last common ancestor up to the top
    end = shared_line[-1] if stem else shared_line[0]
    used = {id(n): n for line in lines for n in line[: line.index(end)]}
    if self_too:
        used[id(end)] = end
    got = t.find(top.name).total_length(picked if by_name else [t.find(x) for x in picked], include_stem=stem, include_self=self_too)
    equal(got, sum(n.length or 0.0 for n in used.values()), "total_length of some nodes differs from the sum of the branches that connect them", "total_length of some nodes", WHY)


MODES = [edits, edits, edits, copies, roots, roots, shuffled, shared, taxonomy, tables, cached, lengths]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
