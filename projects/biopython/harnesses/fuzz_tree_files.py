#!/usr/bin/env python3
"""Fuzz options of the tree writers and of neighbor search in Biopython that no other target sets.

1. ``nexml``: the distance from the root to each tip survives a NeXML file, with and without ``cdao_to_obo``.
2. ``cdao``: a CDAO file with an address for the tree, or with all ancestors, holds the same tree.
3. ``phyloxml``: ``indent`` changes only the white space of the file.
4. ``many``: several trees in one file come back in order, in each format.
5. ``neighbors``: ``NeighborSearch`` finds the same atoms for every bucket size, and the residues, chains and models of these atoms.
"""

import io
import os
import shutil
import tempfile
import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Phylo
    from Bio.PDB import NeighborSearch
    from Bio.PDB.Atom import Atom
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Model import Model
    from Bio.PDB.Residue import Residue
    from Bio.PDB.Structure import Structure

warnings.filterwarnings("ignore")
WHY = "Distances in a tree and contacts in a structure are results that papers report."
TMP = tempfile.mkdtemp(prefix="biofuzz-tree-files-")
IMPORTS = ["import io", "from Bio import Phylo"]


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def newick(p, names, depth=0):
    if depth and (depth > 3 or p.int(0, 2) == 0):
        names.append(f"t{len(names)}")
        return f"{names[-1]}:{p.int(1, 9)}"
    inside = ",".join(newick(p, names, depth + 1) for _ in range(p.int(2, 3)))
    return f"({inside})" + (f":{p.int(1, 9)}" if depth else "")


def tips(tree):
    """The distance from the root to every tip, without the branch above the root if it has no length."""
    depths = tree.depths()
    return {c.name: round(float(d), 6) for c, d in depths.items() if c.is_terminal()}


def splits(tree):
    return sorted((sorted(t.name for t in c.get_terminals()), c.branch_length) for c in tree.find_clades() if c is not tree.root)


def mode_nexml(p, gen):
    text = newick(p, []) + ";"
    options = p.pick([{}, {"cdao_to_obo": False}])
    harness.code(f"tree = Phylo.read(io.StringIO({text!r}), 'newick')", "out = io.StringIO()", f"Phylo.write(tree, out, 'nexml', **{options})", "back = Phylo.read(io.StringIO(out.getvalue()), 'nexml')",
                 "found = {c.name: float(d) for c, d in sorted(back.depths().items(), key=lambda x: str(x[0].name)) if c.is_terminal()}", "print(found)", imports=IMPORTS)
    tree = Phylo.read(io.StringIO(text), "newick")
    out = io.StringIO()
    Phylo.write(tree, out, "nexml", **options)
    back = Phylo.read(io.StringIO(out.getvalue()), "nexml")
    harness.check(splits(back) == splits(tree), "A tree written as NeXML reads back changed", check="nexml: branches", expected=splits(tree), got=splits(back), why=WHY)
    want, got = dict(sorted(tips(tree).items())), dict(sorted(tips(back).items()))
    harness.check(got == want, "Every tip of a tree from a NeXML file is 1 further from the root", check="nexml: depths", expected=want, got=got, why=WHY, priority=harness.MID)


def mode_cdao(p, gen):
    text = newick(p, []) + ";"
    options = p.pick([{"tree_uri": "http://example.org/tree"}, {"record_complete_ancestry": True}, {}])
    harness.code(f"tree = Phylo.read(io.StringIO({text!r}), 'newick')", f"Phylo.write(tree, 'tree.cdao', 'cdao', **{options})", "print(Phylo.read('tree.cdao', 'cdao'))", imports=IMPORTS)
    tree = Phylo.read(io.StringIO(text), "newick")
    path = os.path.join(TMP, "tree.cdao")
    Phylo.write(tree, path, "cdao", **options)
    try:
        back = Phylo.read(path, "cdao")
    except Exception as error:  # rdflib has its own error for a file that is not Turtle
        found = type(error).__name__
        harness.check(False, "Biopython cannot read the CDAO file that it wrote with an address for the tree", check="cdao: tree address", expected="the same tree", got=found, why=WHY, priority=harness.LOW)
    harness.check(splits(back) == splits(tree), "A tree written as CDAO reads back changed", check="cdao: branches", expected=splits(tree), got=splits(back), why=WHY)


def mode_phyloxml(p, gen):
    text = newick(p, []) + ";"
    harness.code(f"tree = Phylo.read(io.StringIO({text!r}), 'newick')", "for indent in (True, False):", "    Phylo.write(tree, 'tree.xml', 'phyloxml', indent=indent)", "    print(Phylo.read('tree.xml', 'phyloxml'))", imports=IMPORTS)
    tree = Phylo.read(io.StringIO(text), "newick")
    path = os.path.join(TMP, "tree.xml")
    for indent in (True, False):
        Phylo.write(tree, path, "phyloxml", indent=indent)
        back = Phylo.read(path, "phyloxml")
        harness.check(splits(back) == splits(tree) and tips(back) == tips(tree), "The indent of a phyloXML file changes the tree", check="phyloxml: indent", expected=splits(tree), got=splits(back), why=WHY)


def mode_many(p, gen):
    texts = [newick(p, []) + ";" for _ in range(p.int(2, 4))]
    fmt = p.pick(["newick", "nexus", "nexml", "phyloxml", "cdao"])
    harness.code(f"trees = [Phylo.read(io.StringIO(t), 'newick') for t in {texts}]", f"print(Phylo.write(trees, 'trees.txt', {fmt!r}))", f"for tree in Phylo.parse('trees.txt', {fmt!r}):", "    print(tree)", imports=IMPORTS)
    trees = [Phylo.read(io.StringIO(t), "newick") for t in texts]
    path = os.path.join(TMP, "trees.txt")
    count = Phylo.write(trees, path, fmt)
    if fmt != "cdao":  # this writer gives no number, which harms nobody
        harness.check(count == len(trees), "Phylo.write gives another number of trees than it wrote", check="many trees: count", expected=len(trees), got=count, why=WHY)
    found, want = [splits(t) for t in Phylo.parse(path, fmt)], [splits(t) for t in trees]
    if fmt == "cdao":  # a set of statements has no order
        found, want = sorted(found, key=str), sorted(want, key=str)
    harness.check(found == want, f"Several trees in one {fmt} file read back changed", check=f"many trees: {fmt}", expected=want, got=found, why=WHY)


def mode_neighbors(p, gen):
    n = p.int(3, 40)
    places = np.round(gen.uniform(0, p.pick([8, 20]), (n, 3)), 2).astype(np.float32)
    structure = Structure("s")
    atoms, k = [], 0
    for m in range(p.int(1, 2)):
        model = Model(m)
        structure.add(model)
        for c in "AB":
            chain = Chain(c)
            model.add(chain)
            for r in range(1, 6):
                residue = Residue((" ", r, " "), "ALA", " ")
                chain.add(residue)
                for name in ("N", "CA"):
                    if k < n:
                        atom = Atom(name, places[k], 1.0, 1.0, " ", name, k, "C")
                        residue.add(atom)
                        atoms.append(atom)
                        k += 1
    places = places[: len(atoms)]
    radius, bucket = p.pick([2.0, 5.0, 9.0]), p.int(2, 30)
    center = np.round(gen.uniform(0, 8, 3), 2)
    harness.note("places", places.tolist())
    harness.note("search", {"radius": radius, "bucket_size": bucket, "center": center.tolist()})
    search = NeighborSearch(atoms, bucket_size=bucket)
    far = np.linalg.norm(places.astype(float) - center, axis=1)
    apart = np.linalg.norm(places[:, None].astype(float) - places[None], axis=-1)
    if (np.abs(far - radius) < 1e-3).any() or (np.abs(apart - radius) < 1e-3).any():
        raise harness.Skipped("a distance at the limit")
    near = [a for a, d in zip(atoms, far) if d < radius]
    pairs = {frozenset((atoms[i], atoms[j])) for i in range(len(atoms)) for j in range(i) if apart[i, j] < radius}

    def names(items):
        return sorted(str(x.get_full_id()) for x in items)

    up = {"A": lambda a: a, "R": lambda a: a.get_parent(), "C": lambda a: a.get_parent().get_parent(), "M": lambda a: a.get_parent().get_parent().get_parent()}
    for level, parent in up.items():
        found = search.search(center, radius, level)
        want = {id(parent(a)): parent(a) for a in near}.values()
        harness.check(names(found) == names(want), f"NeighborSearch.search gives other results at level {level}", check="neighbors: search", expected=names(want), got=names(found), why=WHY)
        both = search.search_all(radius, level)
        got = sorted(tuple(names(x)) for x in both)
        wanted = {frozenset((id(parent(a)), id(parent(b)))): tuple(names((parent(a), parent(b)))) for a, b in map(tuple, pairs) if parent(a) is not parent(b)}
        harness.check(got == sorted(wanted.values()), f"NeighborSearch.search_all gives other pairs at level {level}", check="neighbors: pairs", expected=sorted(wanted.values()), got=got, why=WHY)


MODES = ["nexml", "cdao", "phyloxml", "many", "neighbors"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
    shutil.rmtree(TMP, ignore_errors=True)
