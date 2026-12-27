#!/usr/bin/env python3
"""Fuzz the tree files of Biopython with the names that real trees carry.

The tips have species names with spaces, virus strains with parentheses and slashes, gene names with an apostrophe, a comma
or a colon, or plain numbers. A tree that ``Phylo.write`` puts in a file must come back with the same names and branches
from ``Phylo.read``, in Newick, Nexus, phyloXML and NeXML. A Nexus file must list each name as one taxon label.
"""

import io
import re
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Phylo
    from Bio.Phylo.BaseTree import Clade, Tree

warnings.filterwarnings("ignore")
IMPORTS = ["import io", "from Bio import Phylo", "from Bio.Phylo.BaseTree import Clade, Tree"]
NAMES = {
    "plain": ["Homo_sapiens", "NC_045512.2", "E.coli", "HLA-A_02_01", "sp|P69905|HBA"],
    "numbers": ["9606", "10090", "7955", "7227", "6239"],
    "spaces": ["Homo sapiens", "Mus musculus", "Danio rerio", "Escherichia coli K-12", "Felis catus"],
    "punctuation": ["A/Wuhan/1/2019 (H3N2)", "5'-nucleotidase", "HLA-A*02:01", "ARG5,6", "Bacillus sp. [strain 4]"],
}
FORMATS = ["newick", "nexus", "phyloxml", "nexml"]
WHY = "Names join a tree with the data of its species, so a changed name loses the data."
LABEL = re.compile(r"'(?:[^']|'')*'|[^\s';]+")


def tips(tree):
    return sorted((str(c.name), float(c.branch_length)) for c in tree.get_terminals())


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    family, fmt = p.pick(list(NAMES)), p.pick(FORMATS)
    names, start = NAMES[family], p.int(0, 4)
    names = (names[start:] + names[:start])[: p.int(3, 5)]
    lengths = [p.int(1, 9) for _ in names]
    clades = ", ".join(f"Clade({float(b)}, {n!r})" for b, n in list(zip(lengths, names))[2:])
    lines = [
        f"inner = Clade(1.0, clades=[Clade({float(lengths[0])}, {names[0]!r}), Clade({float(lengths[1])}, {names[1]!r})])", f"tree = Tree(Clade(clades=[inner, {clades}]))",
        "file = io.StringIO()", f"Phylo.write(tree, file, {fmt!r})", "text = file.getvalue()",
    ]
    read = [f"back = Phylo.read(io.StringIO(text), {fmt!r})", "names = sorted(tip.name for tip in back.get_terminals())"]
    harness.feature("tree names", family, fmt, len(names))
    harness.code(*lines, imports=IMPORTS)
    space = {"io": io, "Phylo": Phylo, "Clade": Clade, "Tree": Tree}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    if fmt == "nexus" and p.bool():
        harness.code("line = next(x for x in text.splitlines() if 'TaxLabels' in x)", "print(line)")
        line = next(x for x in space["text"].splitlines() if "TaxLabels" in x)
        labels = LABEL.findall(line.split("TaxLabels")[1])
        harness.check(len(labels) == len(names), "A Nexus file from Phylo.write lists names with spaces or punctuation without quotes, so they read as several labels", check="tree names: taxon labels", expected=len(names), got=line.strip(), why="Other programs refuse the file or see the wrong taxa.", priority=harness.MID)
        return
    harness.code(*read)
    name = f"tree names: {fmt} with {family}"
    try:
        exec("\n".join(read), space)  # noqa: S102 -- source from the lines above
    except Exception as e:  # noqa: BLE001 -- any error here means that the file cannot be read
        harness.check(False, f"Phylo.read cannot read a {fmt} file from Phylo.write when names have {family}", check=name, expected=sorted(names), got=repr(e)[:200], why=WHY, priority=harness.MID)
    harness.check(space["names"] == sorted(names), f"A tree written as {fmt} comes back with other names", check=name, expected=sorted(names), got=space["names"], why=WHY, priority=harness.HIGH)
    harness.check(tips(space["back"]) == tips(space["tree"]), f"A tree written as {fmt} comes back with other branches", check=f"tree names: branches of {fmt}", expected=tips(space["tree"]), got=tips(space["back"]), why=WHY, priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=12))
