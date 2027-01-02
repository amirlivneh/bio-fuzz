#!/usr/bin/env python3
"""Fuzz what Biopython does with a tree after it is read: annotate, convert, draw, resample, edit.

``phylo`` reads tree files and ``tree_build`` builds trees from alignments. This target starts
from a tree that the harness builds itself, so it knows every tip, branch length and annotation.

1. ``phyloxml``: a tree with phyloXML annotations (taxonomy, sequences, confidences, events, dates,
   colours, domains, points, relations) is written as phyloXML and read back with every annotation;
   a sequence survives ``from_seqrecord`` and ``to_seqrecord``; ``Phylogeny.alignment`` holds the
   aligned sequences; the ``confidence`` and ``taxonomy`` shortcuts and ``Events`` act as documented.
2. ``formats``: the tree written as Newick (with each writer option), NEXUS, NeXML and CDAO and
   read back has the same tips, parents and branch lengths; ``Phylo.convert`` agrees.
3. ``tools``: ``to_networkx`` has one node per clade and one weighted edge per branch;
   ``to_igraph`` joins each clade to its parent and keeps the clade properties on the right vertex and edge;
   ``draw_ascii`` and ``draw`` show every tip; ``BranchColor`` round trips; ``root_with_outgroup``
   and ``prune`` keep the other tips; the ``find_elements`` filters agree with a direct search.
4. ``consensus``: bootstrap replicates are made of columns of the alignment; bootstrap trees and
   consensus trees hold every sequence; a tree has full support among copies of itself; the
   bit-string clade sets agree with Python integers.
5. ``nexus``: a NEXUS character matrix with sets and partitions: ``write_nexus_data`` and read
   back, ``combine``, ``insert_gap``, ``crop_matrix``, ``export_fasta``, ``export_phylip``,
   ``add_sequence``, ``gaponly``, ``constant`` and ``terminal_gap_to_missing`` vs the letters.
6. ``nexus_tree``: ``Bio.Nexus.Trees.Tree``: text round trip with each option, ``prune``,
   ``root_with_outgroup``, ``unroot``, ``randomize``, ``collapse_genera``, ``consensus``,
   ``merge_with_support``, distances and branch-length sums.
7. ``paml``: PAML control files written by ``Codeml``, ``Baseml`` and ``Yn00`` read back with the
   same options; ``chi2.cdf_chi2`` vs SciPy; ``run`` with a stand-in program that writes a results
   file: results, error for a failed program, refusals, and the working directory after the call.
"""

import contextlib
import copy
import glob
import io
import math
import os
import random
import shutil
import sys
import tempfile
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import igraph  # noqa: F401 - to_igraph needs it
    import networkx  # noqa: F401 - to_networkx needs it
    import numpy as np
    from scipy import stats

    from Bio import Phylo, SeqIO
    from Bio.Align import MultipleSeqAlignment
    from Bio.Nexus import Nexus, Trees
    from Bio.Phylo import BaseTree, Consensus, PhyloXML
    from Bio.Phylo.PAML import _paml, baseml, chi2, codeml, yn00
    from Bio.Phylo.TreeConstruction import DistanceCalculator, DistanceTreeConstructor
    from Bio.Seq import Seq
    from Bio.SeqFeature import SeqFeature, SimpleLocation
    from Bio.SeqRecord import SeqRecord

WHY = ("A tree that changes when it is saved, converted, re-rooted or resampled gives another answer about which species or genes are "
       "related, and support values decide which branches a paper reports.")
IMPORTS = ["import io", "from Bio import Phylo", "from Bio.Phylo import PhyloXML"]
TIPS = ["Homo", "Pan", "Mus", "Gallus", "Danio", "Apis", "Zea", "Oryza"]
LENGTHS = [None, 0.0, 0.1, 0.25, 1.0, 2.5, 1e-05, 12.0]


def check(cond, summary, name, expected=None, got=None):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY)


def shape(p, n):
    """A random rooted topology over tips 0..n-1 as nested lists; inner nodes have 2 or 3 children."""
    nodes = list(range(n))
    while len(nodes) > 1:
        k = 3 if len(nodes) > 3 and p.int(0, 3) == 0 else 2
        picked = [nodes.pop(p.int(0, len(nodes) - 1)) for _ in range(k)]
        nodes.insert(p.int(0, len(nodes)), picked)
    return nodes[0] if isinstance(nodes[0], list) else [nodes[0]]


def newick(node, lengths, names=TIPS, support=None):
    """Newick text of a nested-list topology; ``lengths`` yields a branch length (or None) per node."""
    def go(x, top):
        if isinstance(x, list):
            text = "(" + ",".join(go(c, False) for c in x) + ")"
            if support is not None and not top:
                text += str(next(support))
        else:
            text = names[x]
        length = None if top else next(lengths)
        return text if length is None else f"{text}:{length}"
    return go(node, True) + ";"


def build(p, cls=BaseTree, n=None, all_lengths=False):
    """A tree of ``cls`` (BaseTree or PhyloXML) and its tips; every clade gets a branch length."""
    n = n or p.int(2, 7)
    topo = shape(p, n)

    def go(x):
        length = p.pick(LENGTHS[1:] if all_lengths else LENGTHS)
        if isinstance(x, list):
            return cls.Clade(branch_length=length, clades=[go(c) for c in x])
        return cls.Clade(branch_length=length, name=TIPS[x])
    root = cls.Clade(clades=[go(c) for c in topo])
    tree = (PhyloXML.Phylogeny if cls is PhyloXML else BaseTree.Tree)(root=root, rooted=True)
    return tree, TIPS[:n]


def edges(tree):
    """Each named or unnamed clade as (sorted tips below it, branch length): the tree without its drawing order."""
    return sorted((tuple(sorted(t.name for t in clade.get_terminals())), clade.branch_length) for clade in tree.find_clades() if clade is not tree.root)


def same_edges(a, b, tol=1e-6):
    if [x for x, _ in a] != [x for x, _ in b]:
        return False
    return all((la is None and lb is None) or (la is not None and lb is not None and abs(la - lb) <= tol * max(1.0, abs(la))) for (_, la), (_, lb) in zip(a, b))


# --------------------------------------------------------------------------- phyloXML


def decorate(p, tree, tips, later):
    """Add phyloXML annotations; return {tip: what was added} for the comparison after the round trip."""
    added = {}
    aligned = p.bool()
    seq_len = p.int(3, 8)
    for clade in tree.get_terminals():
        info = {}
        if p.bool():
            taxonomy = PhyloXML.Taxonomy(id=PhyloXML.Id(str(p.int(1, 9999)), provider=p.pick([None, "ncbi"])), code=p.pick([None, "HUMAN", "MOUSE"]),
                                         scientific_name=p.pick([None, "Homo sapiens", "Mus <musculus> & co"]), common_names=p.pick([[], ["human"], ["a", "b"]]),
                                         rank=p.pick([None, "species", "genus"]))
            clade.taxonomies.append(taxonomy)
            info["taxonomy"] = (taxonomy.id.value, taxonomy.id.provider, taxonomy.code, taxonomy.scientific_name, list(taxonomy.common_names), taxonomy.rank)
        if p.bool():
            letters = "".join(p.pick("ACGT-" if aligned else "ACGT") for _ in range(seq_len if aligned else p.int(1, 8)))
            record = SeqRecord(Seq(letters), id=p.pick(["Q9BZ4", "NM_1.2", "<unknown id>"]), name=p.pick(["gene1", "<unknown name>", "ab"]),
                               description=p.pick(["<unknown description>", "a kinase", "x & y"]))
            if p.bool():
                record.annotations["molecule_type"] = p.pick(["DNA", "protein", "RNA"])
            if p.int(0, 2) == 0:
                record.features.append(SeqFeature(SimpleLocation(0, min(2, len(letters))), type="domain", id="PF00001",
                                                  qualifiers={"confidence": p.pick([0.5, 1e-10])}))
            sequence = PhyloXML.Sequence.from_seqrecord(record, is_aligned=aligned if p.bool() else None)
            back = sequence.to_seqrecord()
            check(str(back.seq) == letters, "A sequence changes its letters on the way into and out of a phyloXML Sequence", "phyloxml: seqrecord letters",
                  letters, str(back.seq))
            later.append((back, record))
            clade.sequences.append(sequence)
            info["sequence"] = letters
        if p.bool():
            clade.confidences.append(PhyloXML.Confidence(p.pick([0.5, 99.0, 1.0]), type=p.pick(["bootstrap", "probability"])))
            info["confidences"] = [(c.value, c.type) for c in clade.confidences]
        if p.int(0, 2) == 0:
            clade.color = p.pick([BaseTree.BranchColor(255, 0, 10), "blue", "#00ff7f", (1, 2, 3)])
            info["color"] = clade.color.to_hex()
        if p.int(0, 2) == 0:
            clade.events = PhyloXML.Events(type=p.pick([None, "speciation", "mixed"]), duplications=p.pick([None, 0, 2]), speciations=p.pick([None, 1]),
                                           losses=p.pick([None, 3]))
            info["events"] = (clade.events.type, clade.events.duplications, clade.events.speciations, clade.events.losses)
        if p.int(0, 2) == 0:
            clade.date = PhyloXML.Date(value=p.pick([None, 425.0, 0.5]), unit=p.pick([None, "mya"]), desc=p.pick([None, "Silurian"]),
                                       minimum=p.pick([None, 416.0]), maximum=p.pick([None, 443.7]))
            info["date"] = (clade.date.value, clade.date.unit, clade.date.desc, clade.date.minimum, clade.date.maximum)
        if p.int(0, 3) == 0:
            clade.distributions.append(PhyloXML.Distribution(desc=p.pick([None, "Africa"]), points=[PhyloXML.Point("WGS84", 47.5, 8.25, alt=p.pick([None, 472.0]),
                                                                                                           alt_unit="m")]))
            clade.references.append(PhyloXML.Reference(doi=p.pick([None, "10.1038/387489a0"]), desc=p.pick([None, "A paper"])))
            clade.properties.append(PhyloXML.Property("1200", "NOAA:depth", "clade", "xsd:integer", unit=p.pick([None, "METRIC:m"])))
            clade.width = p.pick([None, 2.0])
            clade.node_id = PhyloXML.Id("n" + str(p.int(1, 99)))
            info["extras"] = (clade.distributions[0].desc, clade.distributions[0].points[0].lat, clade.distributions[0].points[0].alt, clade.references[0].doi,
                              clade.properties[0].value, clade.properties[0].unit, clade.width, clade.node_id.value)
        if p.int(0, 4) == 0:
            clade.binary_characters = PhyloXML.BinaryCharacters(type="parsimony inferred", gained_count=1, gained=["Cofilin_ADF"], present=["a", "b"])
            info["binary"] = (["Cofilin_ADF"], ["a", "b"])
        if info:
            added[clade.name] = info
    return added, aligned, seq_len


def annotations(tree):
    out = {}
    for clade in tree.get_terminals():
        info = {}
        if clade.taxonomies:
            t = clade.taxonomies[0]
            info["taxonomy"] = (t.id.value if t.id else None, t.id.provider if t.id else None, t.code, t.scientific_name, list(t.common_names), t.rank)
        if clade.sequences:
            info["sequence"] = str(clade.sequences[0].mol_seq.value) if clade.sequences[0].mol_seq else None
        if clade.confidences:
            info["confidences"] = [(c.value, c.type) for c in clade.confidences]
        if clade.color is not None:
            info["color"] = clade.color.to_hex()
        if clade.events is not None:
            info["events"] = (clade.events.type, clade.events.duplications, clade.events.speciations, clade.events.losses)
        if clade.date is not None:
            info["date"] = (clade.date.value, clade.date.unit, clade.date.desc, clade.date.minimum, clade.date.maximum)
        if clade.distributions:
            d = clade.distributions[0]
            info["extras"] = (d.desc, d.points[0].lat, d.points[0].alt, clade.references[0].doi if clade.references else None,
                              clade.properties[0].value if clade.properties else None, clade.properties[0].unit if clade.properties else None, clade.width,
                              clade.node_id.value if clade.node_id else None)
        if clade.binary_characters is not None:
            info["binary"] = (list(clade.binary_characters.gained), list(clade.binary_characters.present))
        if info:
            out[clade.name] = info
    return out


def mode_phyloxml(p):
    tree, tips = build(p, PhyloXML)
    tree.name = p.pick([None, "my tree", "a<b"])
    tree.description = p.pick([None, "made by the harness"])
    later = []  # (sequence record read back, original record): compared last, after the checks on the tree
    added, aligned, seq_len = decorate(p, tree, tips, later)
    if p.int(0, 3) == 0:
        tree.clade_relations.append(PhyloXML.CladeRelation("network_connection", "n1", "n2", distance=p.pick([None, 0.5])))
        tree.sequence_relations.append(PhyloXML.SequenceRelation("orthology", "s1", "s2"))
    if p.int(0, 3) == 0:
        tree.confidences.append(PhyloXML.Confidence(0.9, type="posterior"))
    harness.note("annotations", added)
    harness.code("# tree: a PhyloXML.Phylogeny with the annotations listed above", "handle = io.StringIO()", "Phylo.write(tree, handle, 'phyloxml')",
                 "handle.seek(0)", "back = Phylo.read(handle, 'phyloxml')", imports=IMPORTS)
    before = edges(tree)
    container = tree.to_phyloxml_container() if p.bool() else tree
    handle = io.StringIO()
    with harness.rejects(strict=True) as r:
        count = Phylo.write(container, handle, "phyloxml")
    if not r.ok:
        return
    harness.attach("tree.xml", handle.getvalue())
    check(count == 1, "Phylo.write does not report one tree written", "phyloxml: count written", 1, count)
    handle.seek(0)
    back = Phylo.read(handle, "phyloxml")
    check(same_edges(before, edges(back)), "A tree written as phyloXML reads back with other tips or branch lengths", "phyloxml: tree kept", before, edges(back))
    got = annotations(back)
    check(got == added, "A phyloXML annotation is lost or changed when the tree is written and read back", "phyloxml: annotations kept", added, got)
    check((back.name, back.description, back.rooted) == (tree.name, tree.description, True), "The name, description or rooting of a phyloXML tree changes when "
          "it is written and read back", "phyloxml: tree attributes", (tree.name, tree.description, True), (back.name, back.description, back.rooted))
    check(len(back.clade_relations) == len(tree.clade_relations) and len(back.sequence_relations) == len(tree.sequence_relations)
          and len(back.confidences) == len(tree.confidences), "Relations or confidences of a phyloXML tree are lost when it is written and read back",
          "phyloxml: relations kept")
    # The shortcuts for the common case of one value.
    for clade in back.get_terminals()[:3]:
        for attr, values in (("confidence", clade.confidences), ("taxonomy", clade.taxonomies)):
            if len(values) <= 1:
                check(getattr(clade, attr) is (values[0] if values else None), f"Clade.{attr} is not the clade's only {attr}", f"phyloxml: {attr} shortcut")
    clade = back.get_terminals()[0]
    clade.confidence = 0.25
    check([c.value for c in clade.confidences] == [0.25], "Setting Clade.confidence does not leave exactly that confidence", "phyloxml: set confidence", [0.25],
          [c.value for c in clade.confidences])
    del clade.confidence
    check(clade.confidences == [] and clade.confidence is None, "Deleting Clade.confidence leaves a confidence", "phyloxml: delete confidence")
    back.confidence = PhyloXML.Confidence(0.5, type="bootstrap")
    check(back.confidence.value == 0.5 and len(back.confidences) == 1, "Setting Phylogeny.confidence does not leave exactly that confidence",
          "phyloxml: tree confidence")
    events = PhyloXML.Events(duplications=2)
    events["losses"] = 1
    check(dict(events.items()) == {"duplications": 2, "losses": 1} and "losses" in events and len(events) == 2 and list(events.keys()) == list(events),
          "Events does not act as the mapping of its counts", "phyloxml: events mapping", {"duplications": 2, "losses": 1}, dict(events.items()))
    del events["losses"]
    check(events.losses is None and list(events.values()) == [2], "Deleting a count from Events leaves it set", "phyloxml: events delete")
    # The alignment of the tree's sequences.
    seqs = [(c.name, info["sequence"]) for c in tree.get_terminals() for info in [added.get(c.name, {})] if "sequence" in info]
    if aligned and seqs:
        with harness.rejects(strict=True) as r:
            alignment = tree.to_alignment() if p.bool() else tree.alignment
        if r.ok:
            rows = [str(getattr(row, "seq", row)) for row in alignment]  # to_alignment gives records, .alignment gives rows
            flagged = [s for (name, s), c in zip(seqs, [c for c in tree.get_terminals() if c.sequences]) if c.sequences[0].mol_seq.is_aligned]
            if any(all(s[i] == "-" for s in flagged) for i in range(seq_len)):
                return  # an Alignment cannot hold a column of gaps only
            check(rows == flagged, "Phylogeny.alignment does not hold the tree's aligned sequences, in tip order", "phyloxml: alignment rows", flagged, rows)
    with harness.rejects():
        str(back), repr(back), back.to_phyloxml_container()[0], len(back.to_phyloxml_container()), str(clade.taxonomy), str(clade.date)
    for got_record, record in later:
        check(len(got_record.features) == len(record.features), "A sequence loses or gains domains on the way into and out of a phyloXML Sequence",
              "phyloxml: seqrecord domains", len(record.features), len(got_record.features))
        check((got_record.id, got_record.name) == (record.id, record.name), "A sequence changes its id or name on the way into and out of a phyloXML "
              "Sequence", "phyloxml: seqrecord names", (record.id, record.name), (got_record.id, got_record.name))


# --------------------------------------------------------------------------- formats


def mode_formats(p):
    tree, tips = build(p)
    fmt = p.pick(["newick", "newick", "nexus", "nexml", "cdao", "phyloxml"])
    harness.feature("format", fmt)
    kwargs = {}
    internal_names = False
    if fmt in ("newick", "nexus"):
        if p.bool():
            kwargs["plain"] = harness.setting("plain", p.bool(), False)
        if p.int(0, 3) == 0:
            kwargs["format_branch_length"] = harness.setting("format_branch_length", p.pick(["%1.5f", "%1.2e", "%.8g"]), "%1.5f")
        if p.int(0, 3) == 0:
            kwargs["branch_length_only"] = harness.setting("branch_length_only", True, False)
        if p.int(0, 3) == 0:
            kwargs["confidence_as_branch_length"] = harness.setting("confidence_as_branch_length", True, False)
        if p.int(0, 3) == 0:
            kwargs["max_confidence"] = p.pick([1.0, 100])
        if p.int(0, 3) == 0:
            kwargs["format_confidence"] = "%1.1f"
    if kwargs.get("confidence_as_branch_length") and p.int(0, 3) != 3:
        for clade in tree.find_clades():
            clade.confidence = p.pick([0.5, 80.0])
    elif p.int(0, 2) == 0:
        for clade in tree.get_nonterminals()[1:]:
            clade.confidence = p.pick([None, 0.5, 80.0])
    if p.int(0, 4) == 0 and fmt in ("newick", "nexus", "phyloxml"):
        internal_names = True
        for i, clade in enumerate(tree.get_nonterminals()[1:]):
            clade.name = f"inner{i}"
    text0 = tree.format("newick").strip()
    harness.note("tree", text0)
    lengths = [clade.branch_length for clade in tree.find_clades()]
    unset = [f"for clade, length in zip(tree.find_clades(), {lengths!r}):  # Newick text shows a missing length as 0", "    clade.branch_length = length"] if None in lengths else []
    harness.code(f"tree = Phylo.read(io.StringIO({text0!r}), 'newick')", *(["\n".join(unset)] if unset else []), *([f"Phylo.write(tree, 'tree.rdf', 'cdao', **{kwargs!r})", "back = Phylo.read('tree.rdf', 'cdao')", "print([(tip.name, tip.branch_length) for tip in back.get_terminals()])"] if fmt == "cdao" else
                   ["handle = io.StringIO()", f"Phylo.write(tree, handle, {fmt!r}, **{kwargs!r})", "handle.seek(0)", f"print(Phylo.read(handle, {fmt!r}))"]), imports=IMPORTS)
    before = edges(tree)
    folder = tempfile.mkdtemp(prefix="biofuzz-phylo-") if fmt == "cdao" else None  # the CDAO writer needs a file with a name
    try:
        handle = os.path.join(folder, "tree.rdf") if folder else io.StringIO()
        with harness.rejects(strict=True) as r:
            Phylo.write(tree, handle, fmt, **kwargs)
        if not r.ok:
            return
        written = open(handle).read() if folder else handle.getvalue()
        harness.attach("written.txt", written)
        with harness.rejects(strict=True) as r:
            back = Phylo.read(handle if folder else io.StringIO(written), fmt)
        if not r.ok:
            check(False, f"Biopython cannot read the {fmt} file that it wrote", f"{fmt}: written file readable", got=f"{type(r.error).__name__}: {r.error}"[:200])
    finally:
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
    tips_back = sorted(t.name for t in back.get_terminals())
    check(tips_back == sorted(tips), f"A tree written as {fmt} reads back with other tips", f"{fmt}: tips kept", sorted(tips), tips_back)
    lossy = kwargs.get("plain") or kwargs.get("confidence_as_branch_length") or internal_names
    if not lossy:
        tol = {"%1.2e": 0.01, "%1.5f": 2e-5}.get(kwargs.get("format_branch_length", "%1.5f"), 1e-6) if fmt in ("newick", "nexus") else 1e-6
        # Newick, NEXUS and CDAO have no way to leave a branch length out: they write 0.
        want = before if fmt in ("phyloxml", "nexml") else [(t, 0.0 if length is None else length) for t, length in before]
        got = edges(back)
        if fmt in ("newick", "nexus") and tol >= 1e-5:  # rounded to the format's digits
            ok = [x for x, _ in got] == [x for x, _ in want] and all(
                (a is None) == (b is None) and (a is None or abs(a - b) <= max(tol, tol * abs(a))) for (_, a), (_, b) in zip(want, got))
        else:
            ok = same_edges(want, got)
        check(ok, f"A tree written as {fmt} reads back with other groups of tips or branch lengths", f"{fmt}: tree kept", want, got)
    if fmt == "newick" and not kwargs:
        out = io.StringIO()
        other = p.pick(["nexus", "phyloxml", "nexml"])
        with harness.rejects(strict=True) as r:
            Phylo.convert(io.StringIO(written), "newick", out, other)
        if r.ok:
            out.seek(0)
            again = Phylo.read(out, other)
            check(sorted(t.name for t in again.get_terminals()) == sorted(tips), f"Phylo.convert from newick to {other} changes the tips",
                  "convert: tips kept", sorted(tips), sorted(t.name for t in again.get_terminals()))


# --------------------------------------------------------------------------- tools


def mode_tools(p):
    tree, tips = build(p)
    text0 = tree.format("newick").strip()
    harness.note("tree", text0)
    start = f"tree = Phylo.read(io.StringIO({text0!r}), 'newick')"
    op = p.pick(["networkx", "ascii", "draw", "color", "reroot", "prune", "find", "randomized", "index", "igraph"])
    harness.feature("tool", op)
    clades = list(tree.find_clades())
    if op == "networkx":
        harness.code(start, "graph = Phylo.to_networkx(tree)", "print(graph.number_of_nodes(), graph.number_of_edges())", imports=IMPORTS)
        graph = Phylo.to_networkx(tree)
        check(graph.number_of_nodes() == len(clades) and graph.number_of_edges() == len(clades) - 1, "to_networkx does not give one node per clade and one "
              "edge per branch", "networkx: size", (len(clades), len(clades) - 1), (graph.number_of_nodes(), graph.number_of_edges()))
        weights = sorted(d["weight"] for _, _, d in graph.edges(data=True))
        want = sorted(1.0 if c.branch_length is None else c.branch_length for c in clades if c is not tree.root)
        check(np.allclose(weights, want), "The edge weights of to_networkx are not the branch lengths", "networkx: weights", want, weights)
    elif op == "igraph":
        parent = {}
        for number, clade in enumerate(clades):
            clade.tag = number
            for child in clade:
                parent[id(child)] = number
        some = p.bool()
        marked = [c for c in clades if p.bool()] if some else []
        for clade in marked:
            clade.mark = f"m{clade.tag}"
        names = ["tag", "branch_length"] + (["mark"] if some else []) + (["absent"] if p.bool() else [])
        harness.code(start, "for number, clade in enumerate(tree.find_clades()): clade.tag = number",
                     *([f"for clade in tree.find_clades():\n    if clade.tag in {[c.tag for c in marked]!r}: clade.mark = f'm{{clade.tag}}'"] if some else []),
                     f"graph = Phylo.to_igraph(tree, vertex_attributes={names!r}, edge_attributes={names!r})",
                     "print(graph.vs['tag'], graph.get_edgelist(), {name: graph.es[name] for name in graph.es.attributes()})", imports=IMPORTS)
        graph = Phylo.to_igraph(tree, vertex_attributes=names, edge_attributes=names)
        check(graph.vcount() == len(clades) and graph.ecount() == len(clades) - 1, "to_igraph does not give one vertex per clade and one edge per branch",
              "igraph: size", (len(clades), len(clades) - 1), (graph.vcount(), graph.ecount()))
        tags = graph.vs["tag"]
        check(sorted(tags) == list(range(len(clades))), "to_igraph does not give each clade one vertex", "igraph: vertices", list(range(len(clades))), sorted(tags))
        links = sorted((tags[a], tags[b]) for a, b in graph.get_edgelist())
        want = sorted((parent[id(c)], c.tag) for c in clades if id(c) in parent)
        check(links == want, "The edges of to_igraph do not join each clade to its parent", "igraph: edges", want, links)
        by_tag = {c.tag: c for c in clades}
        for name in ("tag", "branch_length"):
            got = [(tags[b], value) for (a, b), value in zip(graph.get_edgelist(), graph.es[name])]
            want = [(tags[b], getattr(by_tag[tags[b]], name)) for a, b in graph.get_edgelist()]
            check(got == want, f"to_igraph puts the clade property '{name}' on another edge than the branch of the clade", "igraph: edge property", want, got)
            got = [(tag, value) for tag, value in zip(tags, graph.vs[name])]
            want = [(tag, getattr(by_tag[tag], name)) for tag in tags]
            check(got == want, f"to_igraph puts the clade property '{name}' on another vertex than the clade", "igraph: vertex property", want, got)
        check("absent" not in graph.vs.attributes() and "absent" not in graph.es.attributes(), "to_igraph stores a property that no clade holds",
              "igraph: unknown property is ignored")
        if marked:
            got = [(tag, value) for tag, value in zip(tags, graph.vs["mark"])]
            want = [(tag, getattr(by_tag[tag], "mark", None)) for tag in tags]
            check(got == want, "to_igraph puts a property that only some clades hold on other vertices", "igraph: partial vertex property", want, got)
        if any(c is not tree.root for c in marked):
            got = [(tags[b], value) for (a, b), value in zip(graph.get_edgelist(), graph.es["mark"])]
            want = [(tags[b], getattr(by_tag[tags[b]], "mark", None)) for a, b in graph.get_edgelist()]
            check(got == want, "to_igraph puts a property that only some clades hold on the edges of other clades", "igraph: partial edge property",
                  want, got)
    elif op == "ascii":
        width = harness.setting("column_width", p.pick([80, 80, 40, 120, 20]), 80)
        harness.code(start, f"Phylo.draw_ascii(tree, column_width={width})", imports=IMPORTS)
        out = io.StringIO()
        with harness.rejects(strict=True) as r:
            Phylo.draw_ascii(tree, file=out, column_width=width)
        if r.ok:
            missing = [t for t in tips if t not in out.getvalue()]
            check(not missing, "draw_ascii leaves a tip out of the drawing", "ascii: every tip drawn", tips, missing)
    elif op == "draw":
        for clade in tree.get_nonterminals()[1:]:
            clade.confidence = p.pick([None, 0.5, 80, 97.0])
        kw = {}
        if p.bool():
            kw["show_confidence"] = p.bool()
        branch_labels = p.pick([None, "dict", "function"])
        if branch_labels == "dict":
            kw["branch_labels"] = {c: "b" for c in clades[1:3]}
        elif branch_labels == "function":
            kw["branch_labels"] = lambda c: None if c.branch_length is None else f"{c.branch_length:.1f}"
        label_colors = p.pick([None, "dict", "function"])
        if label_colors == "dict":
            kw["label_colors"] = {tips[0]: "red"}
        elif label_colors == "function":
            kw["label_colors"] = lambda label: "green"
        if p.int(0, 3) == 0:
            kw["axvline"] = {"x": 0.5}
        if p.int(0, 3) == 0:
            tree.root.color = "gray"
            tree.get_terminals()[0].width = 3
        harness.code(start, f"Phylo.draw(tree, do_show=False)  # options: {sorted(kw)}", imports=IMPORTS)
        figure, axes = plt.subplots()
        try:
            with harness.rejects(strict=True) as r:
                Phylo.draw(tree, do_show=False, axes=axes, **kw)
            if r.ok:
                texts = [t.get_text().strip() for t in axes.texts]
                missing = [t for t in tips if t not in texts]
                check(not missing, "Phylo.draw leaves a tip without its label", "draw: every tip labelled", tips, missing)
        finally:
            plt.close(figure)
    elif op == "color":
        rgb = (p.int(0, 255), p.int(0, 255), p.int(0, 255))
        color = BaseTree.BranchColor(*rgb)
        harness.code(f"color = BaseTree.BranchColor{rgb}", "print(BaseTree.BranchColor.from_hex(color.to_hex()))", imports=["from Bio.Phylo import BaseTree"])
        back = BaseTree.BranchColor.from_hex(color.to_hex())
        check((back.red, back.green, back.blue) == rgb and color.to_rgb() == rgb, "A BranchColor changes when it is written as hex text and read back",
              "color: hex round trip", rgb, (back.red, back.green, back.blue))
        clade = clades[-1]
        for value in (color.to_hex(), rgb, color, "red", None):
            clade.color = value
            want = None if value is None else (255, 0, 0) if value == "red" else rgb
            got = None if clade.color is None else clade.color.to_rgb()
            check(got == want, "Setting Clade.color gives another colour than the value", "color: setter", want, got)
        with harness.rejects(strict=True):
            str(color), repr(color), BaseTree.BranchColor.from_name(p.pick(["blue", "salmon", "k"]))
            clade.color = p.pick(["#12", "#gggggg", (1, 2), 300, "notacolour"])
    elif op == "reroot":
        for clade in tree.find_clades():
            if clade.branch_length is None and clade is not tree.root:
                clade.branch_length = 1.0
        text0 = tree.format("newick").strip()
        targets = [c for c in clades if c is not tree.root]
        picked = [targets[p.int(0, len(targets) - 1)] for _ in range(p.int(1, 2))]
        names = [[t.name for t in c.get_terminals()] for c in picked]
        total = tree.total_branch_length()
        kw = {"outgroup_branch_length": p.pick([0.0, 0.05])} if p.int(0, 3) == 0 else {}
        harness.code(f"tree = Phylo.read(io.StringIO({text0!r}), 'newick')", f"outgroup = [tree.common_ancestor(*names) for names in {names}]",
                     f"tree.root_with_outgroup(*outgroup, **{kw!r})", "print(tree.total_branch_length())", imports=IMPORTS)
        with harness.rejects(strict=True) as r:
            tree.root_with_outgroup(*picked, **kw)
        if r.ok:
            after = sorted(t.name for t in tree.get_terminals())
            check(after == sorted(tips), "root_with_outgroup changes the tips of the tree", "reroot: tips kept", sorted(tips), after)
            check(abs(tree.total_branch_length() - total) < 1e-9 * max(1.0, total), "root_with_outgroup changes the total branch length of the tree",
                  "reroot: total length kept", total, tree.total_branch_length())
    elif op == "prune":
        order = list(tips)
        harness.code(start, "tree.prune(tip)  # for each tip but the last two", imports=IMPORTS)
        while len(order) > 2:
            name = order.pop(p.int(0, len(order) - 1))
            how = p.pick(["name", "clade", "dict"])
            with harness.rejects(strict=True) as r:
                tree.prune(name if how == "name" else next(tree.find_clades(name=name)) if how == "clade" else {"name": name})
            if not r.ok:
                return
            got = sorted(t.name for t in tree.get_terminals())
            check(got == sorted(order), "prune removes another tip than the one asked for, or leaves it", "prune: tips left", sorted(order), got)
    elif op == "find":
        cut = p.pick([1, 12])  # a keyword filter compares numbers that are integers
        harness.code(start, f"print(list(tree.find_clades(branch_length={cut})))", imports=IMPORTS)
        want = [c for c in clades if c.branch_length == cut]
        got = list(tree.find_clades(branch_length=cut))
        check(got == want, "find_clades(branch_length=x) does not return the clades with that branch length", "find: by attribute", len(want), len(got))
        got = list(tree.find_clades(lambda c: c.name is not None, terminal=True, order=p.pick(["preorder", "postorder", "level"])))
        check(sorted(c.name for c in got) == sorted(tips), "find_clades with a function and terminal=True does not return the tips", "find: by function")
        got = list(tree.find_elements(BaseTree.Clade, terminal=False))
        check(len(got) == len(tree.get_nonterminals()), "find_elements with a class and terminal=False does not return the inner clades", "find: by class",
              len(tree.get_nonterminals()), len(got))
        got = list(tree.find_clades({"name": tips[0]})) + list(tree.find_clades(tips[0])) + list(tree.find_clades(name=tips[0][:2] + ".*"))
        check(len(got) == 3 and all(c.name == tips[0] for c in got), "find_clades by name, by dictionary and by pattern disagree", "find: by name", 3, len(got))
        tip = got[0]
        check(tree.is_parent_of(tip) and tree.root.is_parent_of(name=tips[0]) and not tip.is_parent_of(tree.root.clades[0]) or tip is tree.root.clades[0],
              "is_parent_of gives the wrong answer for a tip and the root", "find: is_parent_of")
    elif op == "randomized":
        taxa = p.pick([3, 5, 9, ["a", "b", "c", "d"]])
        length = p.pick([1.0, None, 0.5])
        harness.code(f"print(BaseTree.Tree.randomized({taxa!r}, branch_length={length!r}))", imports=["from Bio.Phylo import BaseTree"])
        random.seed(p.int(0, 5))
        made = BaseTree.Tree.randomized(taxa, branch_length=length, branch_stdev=p.pick([None, 0.1]))
        n = taxa if isinstance(taxa, int) else len(taxa)
        check(made.count_terminals() == n, "Tree.randomized gives another number of tips than asked for", "randomized: tips", n, made.count_terminals())
        check(made.is_bifurcating(), "Tree.randomized gives a tree that is not bifurcating", "randomized: bifurcating")
    else:
        inner = tree.root
        harness.code(start, "print(tree.root[0], tree.root[:], len(tree.root))", imports=IMPORTS)
        check(inner[0] is inner.clades[0] and inner[-1] is inner.clades[-1] and inner[:] == inner.clades and len(inner) == len(inner.clades)
              and list(inner) == inner.clades and bool(inner), "Indexing a clade does not give its child clades", "index: children")
        check(format(tree, "newick") == tree.format("newick") and tree.is_terminal() == (len(tips) == 1), "format(tree, 'newick') differs from "
              "tree.format('newick')", "index: format")


# --------------------------------------------------------------------------- consensus


def mode_consensus(p):
    random.seed(p.int(0, 7))
    n, length = p.int(3, 6), p.int(4, 10)
    rows = ["".join(p.pick("ACGT") for _ in range(length)) for _ in range(n)]
    msa = MultipleSeqAlignment([SeqRecord(Seq(row), id=TIPS[i]) for i, row in enumerate(rows)])
    harness.note("alignment", rows)
    imports = ["from Bio.Align import MultipleSeqAlignment", "from Bio.Phylo import Consensus", "from Bio.Phylo.TreeConstruction import DistanceCalculator, "
               "DistanceTreeConstructor", "from Bio.Seq import Seq", "from Bio.SeqRecord import SeqRecord"]
    make = f"msa = MultipleSeqAlignment([SeqRecord(Seq(row), id=name) for name, row in zip({TIPS[:n]!r}, {rows!r})])"
    op = p.pick(["bootstrap", "trees", "consensus", "support", "bits"])
    harness.feature("consensus", op)
    times = p.int(1, 4)
    method = harness.setting("tree method", p.pick(["nj", "upgma"]), "nj")
    constructor = DistanceTreeConstructor(DistanceCalculator("identity"), method)
    columns = {"".join(row[i] for row in rows) for i in range(length)}
    if op == "bootstrap":
        harness.code(make, f"for replicate in Consensus.bootstrap(msa, {times}):", "    print(replicate)", imports=imports)
        replicates = list(Consensus.bootstrap(msa, times))
        check(len(replicates) == times, "bootstrap gives another number of replicates than asked for", "bootstrap: count", times, len(replicates))
        for rep in replicates:
            check(len(rep) == n and rep.get_alignment_length() == length, "A bootstrap replicate has another shape than the alignment", "bootstrap: shape",
                  (n, length), (len(rep), rep.get_alignment_length()))
            bad = [rep[:, i] for i in range(length) if rep[:, i] not in columns]
            check(not bad, "A bootstrap replicate holds a column that is not a column of the alignment", "bootstrap: columns", sorted(columns), bad)
            check([r.id for r in rep] == TIPS[:n], "A bootstrap replicate changes the names or the order of the sequences", "bootstrap: names", TIPS[:n],
                  [r.id for r in rep])
    elif op == "trees":
        harness.code(make, f"trees = list(Consensus.bootstrap_trees(msa, {times}, DistanceTreeConstructor(DistanceCalculator('identity'), {method!r})))",
                     imports=imports)
        with harness.rejects(strict=True) as r:
            trees = list(Consensus.bootstrap_trees(msa, times, constructor))
        if r.ok:
            check(len(trees) == times, "bootstrap_trees gives another number of trees than asked for", "bootstrap trees: count", times, len(trees))
            for tree in trees:
                got = sorted(t.name for t in tree.get_terminals())
                check(got == sorted(TIPS[:n]), "A bootstrap tree does not hold every sequence of the alignment once", "bootstrap trees: tips", sorted(TIPS[:n]), got)
    elif op == "consensus":
        which = harness.setting("consensus", p.pick(["majority_consensus", "strict_consensus", "adam_consensus"]), "majority_consensus")
        harness.code(make, f"tree = Consensus.bootstrap_consensus(msa, {times}, DistanceTreeConstructor(DistanceCalculator('identity'), {method!r}), "
                     f"Consensus.{which})", imports=imports)
        with harness.rejects(strict=True) as r:
            tree = Consensus.bootstrap_consensus(msa, times, constructor, getattr(Consensus, which))
        if r.ok:
            got = sorted(t.name for t in tree.get_terminals())
            check(got == sorted(TIPS[:n]), "A bootstrap consensus tree does not hold every sequence of the alignment once", "bootstrap consensus: tips",
                  sorted(TIPS[:n]), got)
    elif op == "support":
        with harness.rejects(strict=True) as r:
            tree = constructor.build_tree(msa)
        if not r.ok:
            return
        copies = [copy.deepcopy(tree) for _ in range(times)]
        harness.code(make, f"tree = DistanceTreeConstructor(DistanceCalculator('identity'), {method!r}).build_tree(msa)",
                     f"print(Consensus.get_support(tree, [tree] * {times}))", imports=imports)
        supported = Consensus.get_support(tree, copies, len_trees=p.pick([None, times]))
        values = [c.confidence for c in supported.get_nonterminals() if c.confidence is not None]
        check(all(abs(v - 100.0) < 1e-9 for v in values), "A tree does not get 100% support from copies of itself", "support: copies of the tree", 100.0, values)
        check(Consensus._equal_topology(tree, copies[0]), "_equal_topology says that a tree and its copy differ", "support: equal topology")
    else:
        width = p.int(1, 10)
        a, b = "".join(p.pick("01") for _ in range(width)), "".join(p.pick("01") for _ in range(width))
        x, y = Consensus._BitString(a), Consensus._BitString(b)
        harness.code(f"x, y = Consensus._BitString({a!r}), Consensus._BitString({b!r})", "print(x & y, x | y, x ^ y, x.contains(y), x.independent(y), "
                     "x.iscompatible(y))", imports=["from Bio.Phylo import Consensus"])
        ia, ib = int(a, 2), int(b, 2)
        fmt = lambda v: format(v, f"0{width}b")  # noqa: E731
        got = (str(x & y), str(x | y), str(x ^ y), str(a & y), str(a | y), str(a ^ y))  # also with plain text on the left
        want = (fmt(ia & ib), fmt(ia | ib), fmt(ia ^ ib)) * 2
        check(got == want, "_BitString and, or, xor differ from the same operations on integers", "bits: operators", want, got)
        check(x.contains(y) == (ia & ib == ib) and x.independent(y) == (ia & ib == 0) and x.iscompatible(y) == (ia & ib in (0, ia, ib)),
              "_BitString contains, independent or iscompatible differ from their definitions", "bits: relations",
              (ia & ib == ib, ia & ib == 0, ia & ib in (0, ia, ib)), (x.contains(y), x.independent(y), x.iscompatible(y)))
        check(x.index_one() == [i for i, c in enumerate(a) if c == "1"] and x.index_zero() == [i for i, c in enumerate(a) if c == "0"]
              and str(Consensus._BitString.from_bool([c == "1" for c in a])) == a and repr(x).count(a) == 1,
              "_BitString index_one, index_zero or from_bool differ from the text", "bits: positions")


# --------------------------------------------------------------------------- NEXUS matrices


def nexus_text(p, names, rows, sets=True):
    n, length = len(rows), len(rows[0])
    lines = ["#NEXUS", "begin data;", f"  dimensions ntax={n} nchar={length};", "  format datatype=dna missing=? gap=-;", "  matrix"]
    lines += [f"  {name}  {row}" for name, row in zip(names, rows)] + ["  ;", "end;"]
    info = {"charsets": {}, "taxsets": {}, "partition": None}
    if sets and length >= 4:
        cut = p.int(1, length - 1)
        info["charsets"] = {"first": list(range(cut)), "second": list(range(cut, length))}
        lines += ["begin sets;", f"  charset first = 1-{cut};", f"  charset second = {cut + 1}-{length};"]
        if p.bool():
            info["taxsets"] = {"some": names[:2]}
            lines.append(f"  taxset some = {' '.join(names[:2])};")
        if p.bool():
            info["partition"] = "genes"
            lines.append("  charpartition genes = one: first, two: second;")
        lines.append("end;")
    return "\n".join(lines) + "\n", info


def matrix_of(nex):
    return {name: str(nex.matrix[name]) for name in nex.taxlabels}


def mode_nexus(p):
    n, length = p.int(2, 5), p.int(2, 10)
    names = TIPS[:n]
    rows = ["".join(p.pick("ACGTACGT-?N") for _ in range(length)) for _ in range(n)]
    text, info = nexus_text(p, names, rows)
    labels = {i: f"site{i + 1}" for i in range(length) if p.bool()} if p.bool() else {}  # names of some columns
    if labels:
        text = text.replace("  matrix\n", "  charlabels " + ", ".join(f"{i + 1} {x}" for i, x in labels.items()) + ";\n  matrix\n", 1)
    harness.attach("matrix.nex", text)
    imports = ["import io", "from Bio.Nexus import Nexus"]
    harness.code("nex = Nexus.Nexus(open('matrix.nex').read())", imports=imports)
    nex = Nexus.Nexus(text)
    model = dict(zip(names, rows))
    check(matrix_of(nex) == model and nex.nchar == length and nex.ntax == n, "A NEXUS matrix is read with other letters than the file holds", "nexus: read",
          model, matrix_of(nex))
    check({k: list(v) for k, v in nex.charsets.items()} == info["charsets"], "The character sets of a NEXUS file are read with other positions",
          "nexus: charsets read", info["charsets"], dict(nex.charsets))
    op = p.pick(["write", "write", "combine", "insert_gap", "crop", "export", "add", "columns", "terminal", "partitions", "bootstrap"])
    harness.feature("nexus", op)
    if op == "write":
        delete = [names[i] for i in range(n) if p.int(0, 4) == 0][: n - 1]
        exclude = [i for i in range(length) if p.int(0, 4) == 0][: length - 1]
        kw = {"interleave": p.bool(), "blocksize": p.pick([None, 3, 100]), "append_sets": p.bool(), "mrbayes": p.int(0, 3) == 0, "omit_NEXUS": False,
              "codons_block": p.bool(), "comment": p.pick([None, "made by the harness"]), "interleave_by_partition": False}
        if info["partition"] and p.int(0, 3) == 0:
            kw["interleave_by_partition"], kw["interleave"] = "genes", False
        harness.code("out = io.StringIO()", f"nex.write_nexus_data(out, delete={delete!r}, exclude={exclude!r}, **{kw!r})",
                     "print(Nexus.Nexus(out.getvalue()).matrix)")
        out = io.StringIO()
        with harness.rejects(strict=True) as r:
            nex.write_nexus_data(out, delete=delete, exclude=exclude, **kw)
        if not r.ok:
            return
        harness.attach("written.nex", out.getvalue())
        with harness.rejects(strict=True) as r:
            back = Nexus.Nexus(out.getvalue())
        if not r.ok:
            check(False, "Biopython cannot read the NEXUS file that write_nexus_data wrote", "nexus: written file readable", got=str(r.error)[:200])
        want = {name: "".join(c for i, c in enumerate(row) if i not in exclude) for name, row in model.items() if name not in delete}
        check(matrix_of(back) == want, "write_nexus_data writes other letters than the matrix without the deleted taxa and excluded columns",
              "nexus: written matrix", want, matrix_of(back))
        kept = [i for i in range(length) if i not in exclude]
        want_labels = {kept.index(i): x for i, x in labels.items() if i in kept}
        if want_labels:
            check(back.charlabels == want_labels, "The names of the columns that write_nexus_data writes do not point at the same columns after columns are excluded", "nexus: written column names", want_labels, back.charlabels)
        if kw["append_sets"] and not kw["mrbayes"]:
            kept = [i for i in range(length) if i not in exclude]
            want_sets = {k: [kept.index(i) for i in v if i in kept] for k, v in info["charsets"].items()}
            want_sets = {k: v for k, v in want_sets.items() if v}
            got_sets = {k: list(v) for k, v in back.charsets.items()}
            check(got_sets == want_sets, "The character sets that write_nexus_data writes do not point at the same columns after columns are excluded",
                  "nexus: written charsets", want_sets, got_sets)
    elif op == "combine":
        length2 = p.int(1, 6)
        rows2 = ["".join(p.pick("ACGT-") for _ in range(length2)) for _ in range(n)]
        shared = p.int(1, n)
        names2 = names[:shared] + [f"extra{i}" for i in range(n - shared)]
        text2, _ = nexus_text(p, names2, rows2, sets=p.bool())
        harness.attach("second.nex", text2)
        harness.code("second = Nexus.Nexus(open('second.nex').read())", "print(Nexus.combine([('a', nex), ('b', second)]).matrix)")
        other = Nexus.Nexus(text2)
        with harness.rejects(strict=True) as r:
            both = Nexus.combine([("a", nex), ("b", other)])
        if not r.ok:
            return
        model2 = dict(zip(names2, rows2))
        want = {name: model.get(name, "?" * length) + model2.get(name, "?" * len(rows2[0])) for name in dict.fromkeys(names + names2)}
        check(matrix_of(both) == want, "Nexus.combine does not join each taxon's sequences end to end, with '?' for a taxon that one matrix lacks",
              "nexus: combine", want, matrix_of(both))
        check(list(both.charsets.get("a", [])) == list(range(length)) and list(both.charsets.get("b", [])) == list(range(length, length + len(rows2[0]))),
              "Nexus.combine does not add a character set for the columns of each matrix", "nexus: combine charsets")
        if labels:
            check(both.charlabels == labels, "Nexus.combine changes the names of the columns of the first matrix", "nexus: combine column names", labels, both.charlabels)
        if "first" in info["charsets"]:
            check(list(both.charsets.get("a.first", [])) == info["charsets"]["first"], "Nexus.combine changes a character set of the first matrix",
                  "nexus: combine keeps sets", info["charsets"]["first"], list(both.charsets.get("a.first", [])))
    elif op == "insert_gap":
        pos, count, left = p.int(0, length), p.int(1, 3), p.bool()
        harness.code(f"nex.insert_gap({pos}, n={count}, leftgreedy={left})", "print(nex.matrix, nex.charsets)")
        with harness.rejects(strict=True) as r:
            nex.insert_gap(pos, n=count, leftgreedy=left)
        if not r.ok:
            return
        if labels:
            moved = {i + count * (i >= pos): x for i, x in labels.items()}
            check(nex.charlabels == moved, "After insert_gap the names of the columns point at other columns than before", "nexus: insert_gap column names", moved, nex.charlabels)
        want = {name: row[:pos] + "-" * count + row[pos:] for name, row in model.items()}
        check(matrix_of(nex) == want, "insert_gap does not put the gap columns at the position asked for", "nexus: insert_gap letters", want, matrix_of(nex))
        for name, cols in info["charsets"].items():
            got = sorted(nex.charsets[name])
            old_letters = ["".join(model[t][i] for t in names) for i in cols]
            new_letters = ["".join(want[t][i] for t in names) for i in got if not all(want[t][i] == "-" for t in names) or i < pos or i >= pos + count]
            new_letters = ["".join(want[t][i] for t in names) for i in got if not (pos <= i < pos + count)]
            check(new_letters == old_letters, "After insert_gap a character set points at other columns than before", "nexus: insert_gap charsets",
                  old_letters, new_letters)
    elif op == "crop":
        delete = [names[i] for i in range(n) if p.int(0, 3) == 0]
        exclude = [i for i in range(length) if p.int(0, 3) == 0]
        harness.code(f"print(nex.crop_matrix(delete={delete!r}, exclude={exclude!r}))")
        got = {k: str(v) for k, v in nex.crop_matrix(delete=delete, exclude=exclude).items()}
        want = {name: "".join(c for i, c in enumerate(row) if i not in exclude) for name, row in model.items() if name not in delete}
        check(got == want, "crop_matrix does not return the matrix without the deleted taxa and excluded columns", "nexus: crop_matrix", want, got)
    elif op == "export":
        folder = tempfile.mkdtemp(prefix="biofuzz-nexus-")
        try:
            kind = p.pick(["fasta", "phylip"])
            path = os.path.join(folder, "matrix.nex")
            harness.code(f"print(open(nex.export_{kind}('out.txt')).read())")
            if kind == "fasta":
                out = nex.export_fasta(path + ".fas", width=p.pick([70, 3, 1000]))
                got = {rec.id: str(rec.seq) for rec in SeqIO.parse(out, "fasta")}
                check(got == model, "export_fasta writes other sequences than the matrix holds", "nexus: export_fasta", model, got)
            else:
                out = nex.export_phylip(path)
                lines = open(out).read().split("\n")
                check(lines[0].split() == [str(n), str(length)], "export_phylip writes another size than the matrix has", "nexus: export_phylip header",
                      [str(n), str(length)], lines[0].split())
                got = [line.split()[-1] for line in lines[1:] if line.strip()]
                check(got == rows, "export_phylip writes other sequences than the matrix holds", "nexus: export_phylip rows", rows, got)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    elif op == "add":
        seq = "".join(p.pick("ACGT") for _ in range(p.int(1, length + 3)))
        name = p.pick(["newtaxon", names[0]])
        harness.code(f"nex.add_sequence({name!r}, {seq!r})", "print(nex.matrix)")
        with harness.rejects(strict=True) as r:
            nex.add_sequence(name, seq)
        if r.ok:
            width = max(length, len(seq))
            new = [t for t in nex.taxlabels if t not in names]
            check(len(new) == 1 and new[0].startswith(name) and nex.ntax == n + 1, "add_sequence does not add exactly one taxon, under the given name or a "
                  "unique form of it", "nexus: add_sequence name", name, new)
            want = {k: v + ("?" if len(seq) <= length else "-") * (width - length) for k, v in model.items()}
            want[new[0]] = seq + "?" * (width - len(seq))
            check(matrix_of(nex) == want and nex.nchar == width, "add_sequence does not bring the new sequence and the matrix to the same length",
                  "nexus: add_sequence", want, matrix_of(nex))
    elif op == "columns":
        missing_too = p.bool()
        harness.code(f"print(nex.gaponly(include_missing={missing_too}), nex.constant())")
        got = sorted(nex.gaponly(include_missing=missing_too))
        allowed = "-?" if missing_too else "-"
        want = [i for i in range(length) if all(row[i] in allowed for row in rows)]
        check(got == want, "gaponly does not return the columns that hold only gaps", "nexus: gaponly", want, got)
        with harness.rejects(strict=True) as r:
            got = sorted(nex.constant())
        if r.ok:
            plain = [i for i in range(length) if len({row[i] for row in rows}) == 1 and rows[0][i] in "ACGT"]
            varied = [i for i in range(length) if len({row[i] for row in rows if row[i] in "ACGT"}) > 1]
            check(set(plain) <= set(got) and not set(got) & set(varied), "constant() misses a column where every taxon has the same base, or returns a "
                  "column where two taxa have different bases", "nexus: constant", plain, got)
    elif op == "terminal":
        harness.code("nex.terminal_gap_to_missing()", "print(nex.matrix)")
        with harness.rejects(strict=True) as r:
            nex.terminal_gap_to_missing(skip_n=p.bool())
        if r.ok:
            for name, row in model.items():
                got = str(nex.matrix[name])
                inner = row.strip("-?Nn")
                at = row.find(inner) if inner else 0
                check(len(got) == length and got[at:at + len(inner)] == inner, "terminal_gap_to_missing changes letters inside the sequence",
                      "nexus: terminal gaps keep the sequence", row, got)
                lead = row[:len(row) - len(row.lstrip("-"))]
                check("-" not in got[:len(lead)], "terminal_gap_to_missing leaves a gap at the start of a sequence", "nexus: terminal gaps replaced", row, got)
    elif op == "partitions":
        if not info["partition"]:
            return
        folder = tempfile.mkdtemp(prefix="biofuzz-nexus-")
        try:
            harness.code("print(nex.write_nexus_data_partitions(filename='part', charpartition=nex.charpartitions['genes']))")
            with harness.rejects(strict=True) as r:
                written = nex.write_nexus_data_partitions(filename=os.path.join(folder, "part"), charpartition=nex.charpartitions["genes"],
                                                          interleave=p.bool(), blocksize=p.pick([None, 4]))
            if r.ok:
                for (label, path), cols in zip(sorted(written.items()), [info["charsets"]["first"], info["charsets"]["second"]]):
                    back = Nexus.Nexus(open(path).read())
                    want = {name: "".join(row[i] for i in cols) for name, row in model.items()}
                    check(matrix_of(back) == want, "write_nexus_data_partitions writes a partition with other columns than its character set",
                          "nexus: partition files", want, matrix_of(back))
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    else:
        random.seed(p.int(0, 5))
        harness.code("print(nex.bootstrap())")
        with harness.rejects(strict=True) as r:
            got = {k: str(v) for k, v in nex.bootstrap().items()}
        if r.ok:
            columns = {"".join(row[i] for row in rows) for i in range(length)}
            made = {"".join(got[name][i] for name in names) for i in range(len(got[names[0]]))}
            check(set(got) == set(names) and all(len(v) == length for v in got.values()) and made <= columns,
                  "Nexus.bootstrap returns a matrix with a column that the matrix does not have, or of another size", "nexus: bootstrap", sorted(columns),
                  sorted(made))


# --------------------------------------------------------------------------- NEXUS trees


def taxa_of(tree):
    return sorted(tree.get_taxa())


def mode_nexus_tree(p):
    n = p.int(3, 7)
    topo = shape(p, n)
    with_support = p.bool()
    count = [0]

    def gen(values):
        while True:
            count[0] += 1
            yield p.pick(values)

    text = newick(topo, gen([0.1, 0.25, 1.0, 2.5]), support=gen([50, 80, 100]) if with_support else None)
    names = TIPS[:n]
    harness.note("tree", text)
    imports = ["from Bio.Nexus import Trees"]
    harness.code(f"tree = Trees.Tree({text!r})", imports=imports)
    with harness.rejects(strict=True) as r:
        tree = Trees.Tree(text)
    if not r.ok:
        return
    check(taxa_of(tree) == sorted(names), "A Newick tree is read by Bio.Nexus.Trees with other taxa than the text holds", "nexus tree: taxa read",
          sorted(names), taxa_of(tree))
    op = p.pick(["text", "prune", "reroot", "unroot", "measure", "randomize", "genera", "consensus", "support", "compatible", "show"])
    harness.feature("nexus tree", op)
    total = tree.sum_branchlength(node=tree.root) if op in ("reroot", "unroot", "measure") else None
    if op == "text":
        kw = {"support_as_branchlengths": p.bool(), "branchlengths_only": p.bool(), "plain": p.bool(), "plain_newick": p.bool(),
              "ladderize": p.pick([None, "left", "right", "LEFT"])}
        harness.code(f"print(tree.to_string(**{kw!r}))")
        with harness.rejects(strict=True) as r:
            out = tree.to_string(**kw)
        if not r.ok:
            return
        body = out if kw["plain_newick"] else out.split("=", 1)[1].strip()
        with harness.rejects(strict=True) as r:
            back = Trees.Tree(body)
        if not r.ok:
            check(False, "Bio.Nexus.Trees cannot read the text that Tree.to_string wrote", "nexus tree: text readable", got=out)
        check(taxa_of(back) == sorted(names), "Tree.to_string writes a tree with other taxa", "nexus tree: text keeps taxa", sorted(names), taxa_of(back))
        if not kw["plain"] and not kw["support_as_branchlengths"]:
            a = sorted(round(tree.node(i).data.branchlength, 6) for i in tree.all_ids())
            b = sorted(round(back.node(i).data.branchlength, 6) for i in back.all_ids())
            check(a == b, "Tree.to_string writes a tree with other branch lengths", "nexus tree: text keeps branch lengths", a, b)
        with harness.rejects():
            str(tree)
    elif op == "prune":
        left = list(names)
        harness.code("tree.prune(taxon)  # one taxon after the other", "print(tree.get_taxa())")
        while len(left) > 2:
            taxon = left.pop(p.int(0, len(left) - 1))
            with harness.rejects(strict=True) as r:
                tree.prune(taxon)
            if not r.ok:
                return
            check(taxa_of(tree) == sorted(left), "Tree.prune removes another taxon than the one asked for, or leaves it", "nexus tree: prune", sorted(left),
                  taxa_of(tree))
            check(tree.count_terminals() == len(left) and tree.is_bifurcating() in (True, False), "After Tree.prune the tree counts another number of terminals",
                  "nexus tree: prune count", len(left), tree.count_terminals())
    elif op in ("reroot", "unroot"):
        outgroup = [names[p.int(0, n - 1)]] if op == "reroot" else None
        harness.code(f"tree.root_with_outgroup({outgroup!r})" if op == "reroot" else "tree.unroot()", "print(tree.to_string(plain=False))")
        with harness.rejects(strict=True) as r:
            if op == "reroot":
                result = tree.root_with_outgroup(outgroup)
            else:
                tree.unroot()
        if not r.ok:
            return
        check(taxa_of(tree) == sorted(names), f"Tree.{'root_with_outgroup' if op == 'reroot' else 'unroot'} changes the taxa of the tree",
              f"nexus tree: {op} keeps taxa", sorted(names), taxa_of(tree))
        if op == "reroot" and result != -1:
            after = tree.sum_branchlength(node=tree.root)
            check(abs(after - total) < 1e-9, "Tree.root_with_outgroup changes the total branch length of the tree", "nexus tree: reroot keeps length", total, after)
            check(any(tree.get_taxa(child) == outgroup for child in tree.node(tree.root).succ), "After Tree.root_with_outgroup the outgroup is not a child of "
                  "the root", "nexus tree: outgroup at root", outgroup, [tree.get_taxa(c) for c in tree.node(tree.root).succ])
    elif op == "measure":
        a, b = tree.search_taxon(names[0]), tree.search_taxon(names[p.int(1, n - 1)])
        harness.code(f"a, b = tree.search_taxon({names[0]!r}), tree.search_taxon({tree.node(b).data.taxon!r})",
                     "print(tree.distance(a, b), tree.distance(b, a), tree.common_ancestor(a, b))")
        d1, d2 = tree.distance(a, b), tree.distance(b, a)
        check(abs(d1 - d2) < 1e-12, "Tree.distance depends on the order of its two nodes", "nexus tree: distance symmetric", d1, d2)
        mrca = tree.common_ancestor(a, b)
        want = tree.sum_branchlength(root=mrca, node=a) + tree.sum_branchlength(root=mrca, node=b)
        check(abs(d1 - want) < 1e-9, "Tree.distance is not the path length through the common ancestor", "nexus tree: distance", want, d1)
        check(tree.is_monophyletic(tree.get_taxa(mrca)) == mrca and tree.is_monophyletic([names[0]]) == a, "is_monophyletic does not return the node above "
              "exactly the given taxa", "nexus tree: is_monophyletic", mrca, tree.is_monophyletic(tree.get_taxa(mrca)))
        check(tree.is_terminal(a) and not tree.is_internal(a) and tree.is_internal(tree.root) and tree.has_support() == with_support,
              "is_terminal, is_internal or has_support give the wrong answer", "nexus tree: node kinds")
        tree.set_subtree(mrca)
        tree.is_preterminal(tree.node(a).prev)
        nodes = tree.split(parent_id=a, n=2, branchlength=1.0)
        check(len(nodes) == 2 and tree.count_terminals() == n + 1, "Tree.split does not replace a terminal with two new terminals", "nexus tree: split",
              n + 1, tree.count_terminals())
    elif op == "randomize":
        random.seed(p.int(0, 5))
        ntax, taxon_list = p.pick([(4, None), (None, ["a", "b", "c"]), (6, None), (3, ["a", "b", "c"])])
        harness.code(f"t = Trees.Tree(); t.randomize(ntax={ntax}, taxon_list={taxon_list}); print(t)")
        made = Trees.Tree()
        with harness.rejects(strict=True) as r:
            made.randomize(ntax=ntax, taxon_list=taxon_list, branchlength=p.pick([1.0, 0.5]), branchlength_sd=p.pick([None, 0.1]), bifurcate=p.bool())
        if r.ok:
            want = ntax or len(taxon_list)
            check(made.count_terminals() == want, "Tree.randomize gives another number of taxa than asked for", "nexus tree: randomize", want,
                  made.count_terminals())
    elif op == "genera":
        genus = ["Homo sapiens", "Homo erectus", "Pan troglodytes", "Pan paniscus", "Mus musculus", "Gallus gallus", "Danio rerio"]
        text2 = newick(topo, gen([0.1, 1.0]), names=[g.replace(" ", "_") for g in genus])
        harness.code(f"tree = Trees.Tree({text2!r})", "tree.collapse_genera()", "print(tree.get_taxa())")
        tree2 = Trees.Tree(text2)
        with harness.rejects(strict=True) as r:
            tree2.collapse_genera()
        if r.ok:
            used = genus[:n]
            species_left = taxa_of(tree2)
            lost = sorted({g.split()[0] for g in used} - {t.replace("_", " ").split()[0] for t in species_left})
            check(not lost, "collapse_genera removes every taxon of a genus", "nexus tree: collapse_genera keeps each genus", [], lost)
    elif op == "consensus":
        copies = [Trees.Tree(text) for _ in range(p.int(1, 3))]
        threshold = p.pick([0.5, 0.75, 1.0])
        harness.code(f"print(Trees.consensus([Trees.Tree({text!r})] * {len(copies)}, threshold={threshold}))")
        with harness.rejects(strict=True) as r:
            cons = Trees.consensus(copies, threshold=threshold, outgroup=p.pick([None, names[0]]))
        if r.ok:
            check(taxa_of(cons) == sorted(names), "The consensus of copies of one tree has other taxa than the tree", "nexus tree: consensus taxa",
                  sorted(names), taxa_of(cons))
            groups = lambda t: sorted(sorted(t.get_taxa(i)) for i in t.all_ids() if t.node(i).succ and i != t.root)  # noqa: E731
            base = Trees.Tree(text)
            want = [g for g in groups(base) if len(g) < n]
            got = [g for g in groups(cons) if len(g) < n]
            if not (p.int(0, 0) or cons.node(cons.root).succ and len(cons.node(cons.root).succ) != len(base.node(base.root).succ)):
                check(got == want, "The consensus of copies of one tree has other groups than the tree", "nexus tree: consensus groups", want, got)
    elif op == "support":
        other = Trees.Tree(text)
        harness.code(f"other = Trees.Tree({text!r})", "tree.merge_with_support(bstrees=[other, other], threshold=0.5)", "print(tree)")
        with harness.rejects(strict=True) as r:
            tree.branchlength2support() if p.int(0, 3) == 0 else None
            tree.convert_absolute_support(p.pick([1, 100]))
            tree.merge_with_support(bstrees=[other] * p.int(1, 3), threshold=0.5, outgroup=p.pick([None, names[0]]))
        if r.ok:
            check(taxa_of(tree) == sorted(names), "merge_with_support changes the taxa of the tree", "nexus tree: merge_with_support taxa", sorted(names),
                  taxa_of(tree))
    elif op == "compatible":
        other = Trees.Tree(text)
        harness.code(f"other = Trees.Tree({text!r})", "print(tree.is_identical(other), tree.is_compatible(other, 0.5))")
        check(tree.is_identical(other), "is_identical says that two trees read from the same text differ", "nexus tree: is_identical")
        with harness.rejects(strict=True) as r:
            conflict = tree.is_compatible(other, p.pick([0.5, 0.0, 80]), strict=p.bool())
        if r.ok:
            check(not conflict, "is_compatible reports a conflict between two trees read from the same text", "nexus tree: is_compatible", [], conflict)
    else:
        harness.code("tree.display()")
        with contextlib.redirect_stdout(io.StringIO()) as out, harness.rejects(strict=True) as r:
            tree.display()
        if r.ok:
            missing = [t for t in names if t not in out.getvalue()]
            check(not missing, "Tree.display leaves a taxon out of its table", "nexus tree: display", names, missing)


# --------------------------------------------------------------------------- PAML

PAML_VALUES = [0, 1, 2, 5, 0.4, 1.5, None, 3.0]


PAML_PROGRAM = """import sys
folder = __file__.rsplit('/', 1)[0]
target = None
for line in open(sys.argv[1]):
    if line.split('=')[0].strip() in ('outfile', 'out_file'):
        target = line.split('=', 1)[1].strip()
open(target, 'w').write(open(folder + '/reply.txt').read())
sys.exit(int(open(folder + '/code.txt').read()))
"""


def paml_run(p):
    """``run`` of the three PAML wrappers with a stand-in program that writes a results file from Biopython's own test data. No PAML program is needed."""
    kind = p.pick(["codeml", "baseml", "yn00"])
    harness.feature("paml run", kind)
    module = {"codeml": codeml, "baseml": baseml, "yn00": yn00}[kind]
    cls = {"codeml": codeml.Codeml, "baseml": baseml.Baseml, "yn00": yn00.Yn00}[kind]
    sources = sorted(glob.glob(os.path.join(harness.upstream("Tests", "PAML", "Results"), kind, "**", "*.out"), recursive=True))
    if not sources:
        return
    source = sources[p.int(0, len(sources) - 1)]
    folder = tempfile.mkdtemp(prefix="biofuzz-paml-run-")
    cwd = os.getcwd()
    try:
        tools, work = os.path.join(folder, "tools"), os.path.join(folder, p.pick(["work", "new folder"]))
        os.makedirs(tools)
        if work.endswith("work"):
            os.makedirs(work)
        program = os.path.join(tools, kind)
        with open(program, "w") as fh:
            fh.write(f"#!{sys.executable} -S\n" + PAML_PROGRAM)
        os.chmod(program, 0o755)
        shutil.copy(source, os.path.join(tools, "reply.txt"))
        case = p.pick(["ok", "ok", "ok", "fails", "no alignment file", "no tree", "no control file", "not parsed"])
        if case == "no tree" and kind == "yn00":
            case = "ok"
        code = p.pick([1, 2, 77]) if case == "fails" else 0
        open(os.path.join(tools, "code.txt"), "w").write(str(code))
        ali, tree_file, out = os.path.join(folder, "aln.phy"), os.path.join(folder, "tree.nwk"), os.path.join(folder, "results.out")
        open(ali, "w").write("x\n")
        open(tree_file, "w").write("(a,b);\n")
        kw = {"alignment": ali, "working_dir": work, "out_file": out}
        if kind != "yn00" and case != "no tree":
            kw["tree"] = tree_file
        tool = cls(**kw)
        if case == "no alignment file":  # the file goes away between the constructor and the run
            os.remove(ali)
        ctl = os.path.join(folder, "missing.ctl") if case == "no control file" else None
        harness.note("case", dict(program=kind, case=case, exit_code=code, results=os.path.relpath(source, harness.upstream("Tests", "PAML", "Results"))))
        harness.code(f"tool = {kind}.{cls.__name__}(alignment='aln.phy', working_dir={os.path.basename(work)!r}, out_file='results.out'{'' if 'tree' not in kw else ', tree=' + repr('tree.nwk')})",
                     f"results = tool.run(command='./tools/{kind}'{', ctl_file=' + repr('missing.ctl') if ctl else ''}{', parse=False' if case == 'not parsed' else ''})"
                     f"  # the stand-in program writes a results file and exits with code {code}", imports=[f"from Bio.Phylo.PAML import {kind}"])
        expected = {"fails": "PamlError", "no alignment file": "FileNotFoundError", "no tree": "ValueError", "no control file": "FileNotFoundError"}.get(case)
        try:
            results = tool.run(command=program, ctl_file=ctl, parse=case != "not parsed")
            outcome = "accepted"
        except (ValueError, OSError, _paml.PamlError) as e:
            results, outcome = None, type(e).__name__
        here = os.getcwd()
        os.chdir(cwd)
        check(outcome == (expected or "accepted"), f"{cls.__name__}.run gives {outcome} where {expected or 'a result'} is documented ({case})", "paml run: outcome", expected or "accepted", outcome)
        check(here == cwd, f"{cls.__name__}.run leaves the process in another working directory ({case})", "paml run: working directory restored", cwd, here)
        if outcome != "accepted":
            return
        if case == "not parsed":
            check(results is None and os.path.exists(out), "run(parse=False) returns results or writes no file", "paml run: parse=False")
            return
        want = module.read(source)
        check(repr(results) == repr(want), f"{cls.__name__}.run returns other results than reading the file that the program wrote", "paml run: results", sorted(map(str, want))[:6], sorted(map(str, results or {}))[:6])
        check(os.path.isdir(work) and os.path.exists(os.path.join(work, os.path.basename(tool.ctl_file))), "run does not write its control file in the working directory", "paml run: control file", got=os.listdir(work) if os.path.isdir(work) else None)
    finally:
        os.chdir(cwd)
        shutil.rmtree(folder, ignore_errors=True)


def mode_paml(p):
    first = p.int(0, 3)
    if first == 1:
        paml_run(p)
        return
    if first == 0:
        df = p.pick([1, 2, 3, 5, 10, 40, 0, 2.5])
        # Mostly small statistics: a large one takes the continued-fraction branch, and an endless loop there would use the whole time limit.
        stat = p.pick([0.0, 0.5, 1.5, 2.0, -1.0, 1e-9]) if p.int(0, 7) else p.pick([3.84, 10.0, 55.5, 200.0])
        harness.code(f"print(chi2.cdf_chi2({df}, {stat}))", imports=["from Bio.Phylo.PAML import chi2"])
        with harness.rejects(strict=True) as r:
            got = chi2.cdf_chi2(df, stat)
        check(r.ok == (df >= 1 and stat >= 0), "cdf_chi2 accepts degrees of freedom below 1 or a negative statistic, or refuses valid values",
              "chi2: arguments")
        if r.ok:
            want = float(stats.chi2.sf(stat, df))
            check(abs(got - want) < 1e-6, "cdf_chi2 gives another p-value than the chi-squared distribution", "chi2: p-value", want, got)
        return
    kind = p.pick(["codeml", "baseml", "yn00"])
    harness.feature("paml", kind)
    cls = {"codeml": codeml.Codeml, "baseml": baseml.Baseml, "yn00": yn00.Yn00}[kind]
    folder = tempfile.mkdtemp(prefix="biofuzz-paml-")
    try:
        ali, tree_file, out = os.path.join(folder, "aln.phy"), os.path.join(folder, "tree.nwk"), os.path.join(folder, "results.out")
        for path in (ali, tree_file):
            open(path, "w").write("x\n")
        tool = cls(alignment=ali, working_dir=folder, out_file=out) if kind == "yn00" else cls(alignment=ali, tree=tree_file, working_dir=folder, out_file=out)
        options = {}
        for name in sorted(tool.get_all_options() if isinstance(tool.get_all_options(), dict) else dict(tool.get_all_options())):
            if p.int(0, 2) == 0 and name not in ("model_options", "NSsites"):  # model_options is written only as a part of "model"; NSsites is a list
                options[name] = p.pick(PAML_VALUES)
        if kind != "yn00" and p.int(0, 3) == 0:
            options["NSsites"] = p.pick([[0], [0, 1, 2], [7, 8]]) if kind == "codeml" else options.get("NSsites")
            options = {k: v for k, v in options.items() if k != "NSsites" or kind == "codeml"}
        harness.note("options", options)
        harness.code(f"tool = {kind}.{cls.__name__}(alignment='aln.phy', {'' if kind == 'yn00' else 'tree=' + repr('tree.nwk') + ', '}working_dir='.', "
                     "out_file='results.out')", f"tool.set_options(**{options!r})", "tool.ctl_file = 'tool.ctl'", "tool.write_ctl_file()",
                     f"other = {kind}.{cls.__name__}()", "other.read_ctl_file('tool.ctl')", "print(other.get_all_options())",
                     imports=[f"from Bio.Phylo.PAML import {kind}"])
        with harness.rejects(strict=True) as r:
            tool.set_options(**options)
        if not r.ok:
            return
        for name, value in options.items():
            check(tool.get_option(name) == value, "get_option does not return the value that set_options stored", "paml: get_option", value,
                  tool.get_option(name))
        tool.ctl_file = os.path.join(folder, "tool.ctl")
        with harness.rejects(strict=True) as r:
            tool.write_ctl_file()
        if not r.ok:
            return
        harness.attach("tool.ctl", open(tool.ctl_file).read())
        other = cls()
        with harness.rejects(strict=True) as r:
            other.read_ctl_file(tool.ctl_file)
        if not r.ok:
            check(False, f"{cls.__name__} cannot read the control file that it wrote", "paml: control file readable", got=str(r.error)[:200])
        want = {k: v for k, v in dict(tool.get_all_options()).items() if v is not None}
        got = {k: v for k, v in dict(other.get_all_options()).items() if v is not None}

        def norm(v):
            if isinstance(v, list):
                return [norm(x) for x in v]
            try:
                return float(v)
            except (TypeError, ValueError):
                return str(v)
        check({k: norm(v) for k, v in got.items()} == {k: norm(v) for k, v in want.items()}, f"A {kind} control file reads back with other options than "
              "were written", "paml: control file options", want, got)
        check(os.path.basename(other.alignment) == "aln.phy" and os.path.basename(other.out_file) == "results.out", "A PAML control file reads back with "
              "another alignment or output file", "paml: control file paths", ("aln.phy", "results.out"), (other.alignment, other.out_file))
        with contextlib.redirect_stdout(io.StringIO()):
            tool.print_options()
    finally:
        shutil.rmtree(folder, ignore_errors=True)


MODES = {"phyloxml": mode_phyloxml, "formats": mode_formats, "tools": mode_tools, "consensus": mode_consensus, "nexus": mode_nexus,
         "nexus_tree": mode_nexus_tree, "paml": mode_paml}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(list(MODES))
    harness.feature("mode", mode)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        MODES[mode](p)


def seeds():
    return [bytes([(j * 41 + i * 13 + k * 7) % 256 for k in range(10 + 8 * j)]) + bytes([mode]) for mode in range(len(MODES)) for j in range(12) for i in range(2)]


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, time_limit=10)
