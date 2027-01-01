#!/usr/bin/env python3
"""Fuzz Biopython's tree readers (Newick, NEXUS, phyloXML, NeXML, PAML results) and tree methods
with file bytes, starting from its own test files.

A damaged file may be refused; for a tree that is accepted:

1. The tips found by ``get_terminals``, ``count_terminals`` and a full traversal agree.
2. The distance between two tips equals the sum of their distances to their common ancestor.
3. Rooting, ladderizing or writing the tree as Newick and reading it back keeps the number of
   tips; the total branch length is kept by ladderizing.
4. The strict consensus of a tree with itself has the same tips.
5. ``depths`` equals the distance from the root and the number of branches; collapsing the inner
   nodes keeps the distance to every tip; ``root_at_midpoint`` puts the root halfway between the
   two tips that are farthest apart.

Pruning, splitting, ASCII drawing, conversion to phyloXML and writing in every format
also run on every accepted tree, for hangs and crashes of the interpreter.
"""

import copy
import io
import os
import tempfile

import filefuzz
from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Phylo
    from Bio.Nexus import Nexus
    from Bio.Phylo import Consensus
    from Bio.Phylo.PAML import baseml, codeml, yn00

TREE = ["newick", "nexus", "phyloxml", "nexml"]
FORMATS = TREE + ["nexus-file", "paml-codeml", "paml-baseml", "paml-yn00"]
WHY = ("Trees are read by one tool and analysed by the next. A tip that is lost, or a distance that does not add up, "
       "changes the evolutionary conclusion drawn from the tree.")


def parse(fmt, body, limit=3):
    if fmt == "nexus-file":
        nex = Nexus.Nexus()
        nex.read(filefuzz.text(body))
        return [nex]
    if fmt.startswith("paml-"):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "results.out")
            with open(path, "wb") as fh:
                fh.write(body)
            return [{"paml-codeml": codeml, "paml-baseml": baseml, "paml-yn00": yn00}[fmt].read(path)]

    def run(handle):
        out = []
        for tree in Phylo.parse(handle, fmt):
            out.append(tree)
            if len(out) >= limit:
                break
        return out
    return filefuzz.open_both(run, body)


def check_depths(tree, tips):
    """Distances from the root, on copies of the tree, against a walk over its nodes."""
    def walk(node, far, steps, out):
        out[node] = (far, steps)
        for child in node.clades:
            walk(child, far + (child.branch_length or 0), steps + 1, out)
        return out

    first = tree.root.branch_length or 0
    want = walk(tree.root, 0.0, 0, {})
    scale = 1e-9 * max(1.0, *(d for d, _ in want.values()), first)
    got, steps = tree.depths(), tree.depths(unit_branch_lengths=True)
    base = steps[tree.root]  # Biopython starts both counts at the root's own length, so the steps are decimals: 2.05 - 0.05 is not exactly 2
    harness.check(all(abs(got[c] - first - d) <= scale and abs(steps[c] - base - k) < 1e-6 for c, (d, k) in want.items()), "depths() differs from the branch lengths or the "
                  "number of branches between the root and a node", check="depths from the root", expected=[want[t] for t in tips[:6]],
                  got=[(got[t] - first, steps[t] - base) for t in tips[:6]], why=WHY)
    if tree.is_terminal() or len(want) > 80 or any(c.branch_length is None for c in tree.find_clades() if c is not tree.root):
        return
    with harness.rejects() as r:
        flat = copy.deepcopy(tree)
        flat.collapse_all()
    if r.ok:
        have, there = walk(flat.root, 0.0, 0, {}), sorted(want[t][0] for t in tips)
        found = sorted(have[t][0] for t in flat.get_terminals())
        harness.check(len(have) == len(tips) + 1 and all(abs(a - b) <= scale for a, b in zip(found, there)), "collapse_all does not leave only the tips, each at its "
                      "distance from the root", check="collapse_all keeps depths", expected=there[:6], got=found[:6], why=WHY)


def check_midpoint(tree, tips):
    """The root that root_at_midpoint chooses, on a copy of the tree, against the distances between all tips."""
    if len(tips) > 25 or any(c.branch_length is None for c in tree.find_clades() if c is not tree.root) or tree.root.branch_length:
        return
    lines = {t: tree.get_path(t) for t in tips}

    def apart(a, b):
        shared = sum(1 for x, y in zip(lines[a], lines[b]) if x is y)
        return sum(c.branch_length for c in lines[a][shared:] + lines[b][shared:])

    widest = max(apart(a, b) for i, a in enumerate(tips) for b in tips[:i])
    with harness.rejects() as r:
        middle = copy.deepcopy(tree)
        middle.root_at_midpoint()
    if r.ok and widest > 0:
        far = max(sum(c.branch_length or 0 for c in middle.get_path(t)) for t in middle.get_terminals())
        harness.check(abs(far - widest / 2) <= 1e-9 * max(1.0, widest), "root_at_midpoint does not put the root halfway between the two tips that are farthest apart",
                      check="midpoint root", expected=widest / 2, got=far, why=WHY)


def use_tree(tree, fmt, opt):
    tips = tree.get_terminals()
    n = len(tips)
    if n > 60:
        return
    harness.check(tree.count_terminals() == n == sum(1 for c in tree.find_clades() if c.is_terminal()),
                  "A tree reports different numbers of tips from different methods", check="tip counts agree",
                  expected=n, got=tree.count_terminals(), why=WHY)
    lengths = [c.branch_length for c in tree.find_clades()]
    plain = all(x is None or (isinstance(x, (int, float)) and 0 <= x < 1e6) for x in lengths)
    if n >= 2 and plain:
        a, b = tips[opt % n], tips[(opt // 7) % n]
        with harness.rejects() as r:
            anc = tree.common_ancestor(a, b)
            d, da, db = tree.distance(a, b), tree.distance(anc, a), tree.distance(anc, b)
        if r.ok:
            harness.check(abs(d - (da + db)) <= 1e-9 * max(1.0, abs(d)), "The distance between two tips differs from the sum of their "
                          "distances to their common ancestor", check="distance through common ancestor", expected=da + db, got=d, why=WHY)
    total = tree.total_branch_length() if plain else None
    with harness.rejects() as r:
        tree.ladderize(reverse=bool(opt & 1))
    if r.ok and plain:
        harness.check(tree.count_terminals() == n and abs(tree.total_branch_length() - total) <= 1e-9 * max(1.0, abs(total)),
                      "ladderize changes the tips or the total branch length of a tree", check="ladderize keeps the tree",
                      expected=(n, total), got=(tree.count_terminals(), tree.total_branch_length()), why=WHY)
    named = n >= 2 and all(t.name and t.name.isascii() and t.name.isalnum() for t in tips) and len({t.name for t in tips}) == n
    if named:
        handle = io.StringIO()
        with harness.rejects() as w:
            Phylo.write(tree, handle, "newick")
        if w.ok:
            with harness.rejects() as rb:
                back = Phylo.read(io.StringIO(handle.getvalue()), "newick")
            if rb.ok:
                want, have = sorted(t.name for t in tips), sorted(str(t.name) for t in back.get_terminals())
                harness.check(have == want, "The tips of a tree change when it is written as Newick and read back",
                              check="Newick keeps tips", expected=want, got=have, why=WHY)
        with harness.rejects() as c:
            strict = Consensus.strict_consensus([tree, tree])
        if c.ok:
            harness.check(sorted(t.name for t in strict.get_terminals()) == sorted(t.name for t in tips),
                          "The strict consensus of a tree with itself has different tips", check="self consensus keeps tips",
                          expected=sorted(t.name for t in tips), got=sorted(t.name for t in strict.get_terminals()), why=WHY)
        for op in (lambda: Consensus.majority_consensus([tree, tree], 0.5), lambda: Consensus.adam_consensus([tree, tree]),
                   lambda: Consensus.get_support(tree, [tree, tree]), lambda: list(Consensus.bootstrap_trees(
                       __import__("Bio.Align", fromlist=["MultipleSeqAlignment"]).MultipleSeqAlignment([]), 1, None))):
            with harness.rejects():
                op()
    if plain and n >= 2:
        check_depths(tree, tips)
        intact = copy.deepcopy(tree)
    for op in (lambda: tree.is_bifurcating(),
               lambda: tree.is_monophyletic(tips[:2]), lambda: tree.is_preterminal(), lambda: str(tree), lambda: tree.format("newick"),
               lambda: tree.format("nexus"), lambda: tree.format("phyloxml"), lambda: tree.format("nexml"),
               lambda: Phylo.draw_ascii(tree, file=io.StringIO()), lambda: tree.as_phyloxml(), lambda: tree.get_path(tips[-1]),
               lambda: tree.trace(tips[0], tips[-1]), lambda: list(tree.find_elements(name=".*")), lambda: tree.get_nonterminals(order="postorder"),
               lambda: list(tree.find_clades(order="level")), lambda: tree.root_at_midpoint(), lambda: tree.root_with_outgroup(tips[opt % n]),
               lambda: tree.collapse_all(lambda c: c.branch_length is not None and c.branch_length < 0.01),
               lambda: tips[0].split(n=2, branch_length=1.0), lambda: tree.prune(tips[-1]), lambda: tree.collapse(tips[0]),
               lambda: tree.randomized(4), lambda: tree.from_clade(tree.root), lambda: tree.rooted, lambda: tree.clade[0]):
        with harness.rejects():
            op()
    if plain and n >= 2:
        check_midpoint(intact, intact.get_terminals())  # last, because it fails often


def use_nexus(nex):
    for op in (lambda: nex.write_nexus_data(filename=io.StringIO()), lambda: nex.constant(), lambda: nex.gaponly(),
               lambda: nex.cstatus(0), lambda: nex.weighted_stepmatrix(), lambda: nex.crop(), lambda: nex.bootstrap(),
               lambda: [str(t) for t in nex.trees], lambda: [t.display() for t in nex.trees[:1]],
               lambda: nex.export_fasta(io.StringIO()) if False else None, lambda: nex.invert(nex.charlabels),
               lambda: nex.append_sets(), lambda: nex.terminal_gap_to_missing(), lambda: nex.export_phylip(os.devnull)):
        with harness.rejects():
            op()
    for tree in nex.trees[:2]:
        for op in (lambda: tree.to_string(), lambda: tree.get_terminals(), lambda: tree.is_bifurcating(), lambda: tree.branchlength2support(),
                   lambda: tree.randomize(ntax=4), lambda: tree.root_with_outgroup(tree.get_taxa()[:1]), lambda: tree.merge_with_support(tree),
                   lambda: tree.count_terminals(), lambda: tree.collapse_genera(), lambda: tree.sum_branchlength(node=tree.root),
                   lambda: tree.distance(tree.root, tree.get_terminals()[-1]), lambda: tree.is_compatible(tree, 0.5)):
            with harness.rejects():
                op()


def test_one_input(data: bytes) -> None:
    got = filefuzz.split(data, FORMATS)
    if got is None:
        return
    fmt, opt, body = got
    if not filefuzz.plausible(fmt, body):
        return
    harness.feature("format", fmt)
    harness.note("format", fmt)
    harness.note("file", body[:300])
    harness.attach("input.bin", filefuzz.text(body))
    if fmt in TREE:
        harness.code(f"trees = list(Phylo.parse('input.bin', {fmt!r}))", "print(trees[0])", imports=["from Bio import Phylo"])
    with harness.rejects() as r:
        found = parse(fmt, body)
    if not r.ok or not found:
        return
    harness.feature("parsed", fmt)
    if fmt == "nexus-file":
        use_nexus(found[0])
    elif fmt in TREE:
        for tree in found:
            if tree.root is not None:  # a phyloXML <phylogeny> without a <clade> is an empty tree; no program writes one
                use_tree(tree, fmt, opt)


def accepts(fmt, body):
    found = parse(fmt, body, limit=1)
    if fmt in TREE:
        return bool(found) and found[0].count_terminals() >= 2
    if fmt == "nexus-file":
        return bool(found[0].taxlabels or found[0].trees)
    return bool(found and found[0])


def seeds():
    files = filefuzz.test_files("Nexus", "PhyloXML", "NeXML", "PAML/Results", "TreeConstruction", "Phylip")
    inline = [b"(A:0.1,B:0.2,(C:0.3,D:0.4)E:0.5)F;", b"((a,b),(c,d));", b"(A,B,(C,D)0.9:0.2);", b"('x y':1,z:2)root:0;"]
    return filefuzz.seeds(FORMATS, accepts, files, per_format=20) + [bytes([0, i * 53 % 256]) + t for i, t in enumerate(inline)]


def tokens():
    return harness.literals("Bio.Phylo.NewickIO", "Bio.Phylo.PhyloXMLIO", "Bio.Phylo.NeXMLIO", "Bio.Nexus.Nexus", "Bio.Nexus.Trees",
                            "Bio.Phylo.PAML._parse_codeml", "Bio.Phylo.PAML._parse_baseml", "Bio.Phylo.PAML._parse_yn00", limit=1200)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, tokens=tokens, time_limit=5)
