#!/usr/bin/env python3
"""Fuzz options and methods of Biopython that no other target sets.

The last byte of the input picks the mode:

1. ``batch``: a ``RestrictionBatch`` after additions, removals and splits against a plain set, and its search against each enzyme.
2. ``filters``: the filters of ``Analysis``, alone and applied to the result of another filter, against their definitions.
3. ``nexus``: ``Bio.Nexus.Trees.Tree``: preterminal nodes, support values, node comments and support written as branch lengths.
4. ``newick``: options of the Newick parser and writer: confidence from values or comments, names, branch lengths only, plain.
5. ``scores``: the thresholds of ``ScoreDistribution`` against all words of the motif length.
6. ``consensus``: ``calculate_consensus`` with ``identity`` and ``setcase`` against the counts.
7. ``surface``: ``ShrakeRupley`` with another probe and radii: the area of single and of touching atoms.
8. ``align``: ``CEAligner`` with several window sizes and gap limits finds a moved copy of a structure again.
9. ``kcluster``: k-means from given clusters gives the same result every time.
10. ``melting``: corrections for DMSO and formamide, and ``Tm_GC(userset=)`` against the formulas.
11. ``names``: ``seq1`` and ``seq3`` with a custom map undo each other.
12. ``index``: ``SeqIO.index_db`` over several files gives the records of all of them.
"""

import io
import itertools
import math
import os
import shutil
import tempfile
import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("Bio"):
    from Bio import Phylo, SeqIO, motifs
    from Bio.Cluster import kcluster
    from Bio.motifs.thresholds import ScoreDistribution
    from Bio.Nexus import Trees
    from Bio.PDB.cealign import CEAligner
    from Bio.PDB.SASA import ShrakeRupley
    from Bio.PDB.StructureBuilder import StructureBuilder
    from Bio.Restriction import Analysis, RestrictionBatch
    from Bio.Restriction import Restriction
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord
    from Bio.SeqUtils import MeltingTemp, seq1, seq3

warnings.filterwarnings("ignore")
TMP = tempfile.mkdtemp(prefix="biofuzz-options-")
ENZYMES = ["EcoRI", "EcoRV", "KpnI", "SmaI", "BamHI", "PstI", "AluI", "HaeIII", "HindIII", "TaqI", "MboI", "SacI"]


def names(enzymes):
    return sorted(str(e) for e in enzymes)


def dna(p, sites, low=30, high=120):
    """Random DNA with some recognition sites in it."""
    out = []
    for _ in range(p.int(2, 6)):
        out.append("".join(p.pick("ACGT") for _ in range(p.int(low // 6, high // 6))))
        out.append(getattr(Restriction, p.pick(sites)).site)
    return "".join(c for c in "".join(out) if c in "ACGT")


def mode_batch(p):
    first = sorted({p.pick(ENZYMES) for _ in range(p.int(1, 5))})
    text = dna(p, ENZYMES)
    seq = Seq(text)
    batch, model = RestrictionBatch(first), set(first)
    harness.code(f"from Bio.Restriction import RestrictionBatch\nfrom Bio.Seq import Seq\n\nseq = Seq({text!r})\nbatch = RestrictionBatch({first})")
    for _ in range(p.int(1, 4)):
        step = p.pick(["search", "add", "remove", "split", "lambdasplit"])
        harness.feature("batch", step)
        if step == "search":
            harness.code("cuts = {str(enzyme): sites for enzyme, sites in batch.search(seq).items()}")
            cuts = {str(e): v for e, v in batch.search(seq).items()}
            want = {n: getattr(Restriction, n).search(seq) for n in sorted(model)}
            harness.code("cuts = dict(sorted(cuts.items()))\nprint(cuts)")
            harness.check(cuts == want, "RestrictionBatch.search gives the results of an earlier search after enzymes were added or removed", check="search after a change",
                          expected=want, got=dict(sorted(cuts.items())), priority=harness.HIGH, why="The batch remembers the last sequence but not the enzymes. A new enzyme is reported as missing, without an error, although it cuts the sequence.")
        elif step == "add":
            name = p.pick(ENZYMES)
            harness.code(f"batch.add({name!r})")
            batch.add(name)
            model.add(name)
        elif step == "remove" and len(model) > 1:
            name = p.pick(sorted(model))
            harness.code(f"batch.remove({name!r})")
            batch.remove(name)
            model.remove(name)
        elif step in ("split", "lambdasplit"):
            kind = p.pick(["Blunt", "Ov5", "Ov3"])
            klass = getattr(Restriction, kind)
            want = [n for n in sorted(model) if issubclass(getattr(Restriction, n), klass)]
            call = f"batch.split(Restriction.{kind})" if step == "split" else f"batch.lambdasplit(lambda enzyme: issubclass(enzyme, Restriction.{kind}))"
            harness.code(f"from Bio.Restriction import Restriction\n\nfound = sorted(str(enzyme) for enzyme in {call})\nprint(found)")
            part = batch.split(klass) if step == "split" else batch.lambdasplit(lambda e: issubclass(e, klass))
            harness.check(names(part) == want, "RestrictionBatch.split and lambdasplit always return an empty batch", check="split of a batch", expected=want, got=names(part), priority=harness.HIGH,
                          why="Both methods are documented to return the enzymes that fit. They store the result in an attribute that the set does not read.")
    harness.check(names(batch) == sorted(model), "A RestrictionBatch holds other enzymes than were added", check="enzymes of a batch", expected=sorted(model), got=names(batch), why="A batch is a set of enzymes.")


def mode_filters(p):
    chosen = sorted({p.pick(ENZYMES) for _ in range(p.int(2, 6))})
    text = dna(p, chosen)
    analysis = Analysis(RestrictionBatch(chosen), Seq(text), linear=True)
    full = {str(e): v for e, v in analysis.full().items()}
    start = p.int(1, len(text) - 2)
    end = p.int(start + 1, len(text) - 1)
    number = p.int(0, 2)
    kind = lambda n, name: issubclass(getattr(Restriction, n), getattr(Restriction, name))
    inside = lambda v: [s for s in v if start <= s < end]
    rules = {
        "blunt": ((), lambda n, v: kind(n, "Blunt")),
        "overhang5": ((), lambda n, v: kind(n, "Ov5")),
        "overhang3": ((), lambda n, v: kind(n, "Ov3")),
        "with_sites": ((), lambda n, v: bool(v)),
        "without_site": ((), lambda n, v: not v),
        "with_N_sites": ((number,), lambda n, v: len(v) == number),
        "with_number_list": (([number, number + 1],), lambda n, v: len(v) in (number, number + 1)),
        "between": ((start, end), lambda n, v: bool(inside(v))),
        "only_between": ((start, end), lambda n, v: bool(v) and len(inside(v)) == len(v)),
        "outside": ((start, end), lambda n, v: len(inside(v)) < len(v)),
        "only_outside": ((start, end), lambda n, v: bool(v) and not inside(v)),
        "do_not_cut": ((start, end), lambda n, v: not inside(v)),
    }
    one, two = p.pick(sorted(rules)), p.pick(sorted(rules))
    harness.code(f"from Bio.Restriction import Analysis, RestrictionBatch\nfrom Bio.Seq import Seq\n\nanalysis = Analysis(RestrictionBatch({chosen}), Seq({text!r}), linear=True)")
    arguments = lambda name: ", ".join(map(repr, rules[name][0]))
    first = getattr(analysis, one)(*rules[one][0])
    want = {n: v for n, v in full.items() if rules[one][1](n, v)}
    got = {str(e): v for e, v in first.items()}
    harness.feature("filters", one, two, bool(want))
    harness.check(got == want, f"Analysis.{one} gives other enzymes than its description", check=f"filter {one}", expected=names(want), got=names(got), why="The filters are documented one by one.")
    both = getattr(analysis, two)(*rules[two][0], dct=first)
    want = sorted(n for n, v in want.items() if rules[two][1](n, v))
    text1, text2 = arguments(one), arguments(two)
    harness.code(f"first = analysis.{one}({text1})\nboth = sorted(str(enzyme) for enzyme in analysis.{two}({text2}{', ' if text2 else ''}dct=first))\nprint(both)")
    if two == "do_not_cut" and first:
        harness.check(names(both) == want, "Analysis.do_not_cut(dct=) adds enzymes that are not in the results it was given", check="do_not_cut of a result", expected=want, got=names(both), priority=harness.MID,
                      why="With `dct`, a filter works on earlier results. The enzymes without a site are taken from the whole analysis instead.")
        return
    harness.check(names(both) == want, "A filter of Analysis that gets an empty result returns enzymes of the whole analysis", check="filter of an empty result", expected=want, got=names(both), priority=harness.MID,
                  why="Filters are combined by passing the result of one to the next. When no enzyme passes the first filter, the second one starts again from all enzymes.")


def newick(p, node, form):
    """Newick text of nested lists, with a value for each inner node, and the groups with their values."""
    if isinstance(node, str):
        return f"{node}:1.5"
    inside = ",".join(newick(p, child, form) for child in node[1:])
    return f"({inside})" + form(node)


def tree_of(p, tips):
    """A random tree as nested lists: [number, child, child, ...]."""
    nodes, count = list(tips), 0
    while len(nodes) > 3:
        count += 1
        size = p.int(2, 3) if len(nodes) > 4 else 2
        parts = [nodes.pop(p.int(0, len(nodes) - 1)) for _ in range(size)]
        nodes.append([count, *parts])
    return [0, *nodes]


def leaves(node):
    return [node] if isinstance(node, str) else [t for child in node[1:] for t in leaves(child)]


def inner(node):
    return [] if isinstance(node, str) else [node, *(n for child in node[1:] for n in inner(child))]


def mode_nexus(p):
    shape = tree_of(p, [f"t{i}" for i in range(p.int(3, 8))])
    values = {n[0]: p.int(1, 99) for n in inner(shape)}
    comment = p.bool()
    form = lambda n: "" if not n[0] else f"[&c={n[0]}]:{n[0]}.25" if comment else f"{values[n[0]]}:{n[0]}.25"
    text = newick(p, shape, form) + ";"
    harness.code(f"from Bio.Nexus import Trees\n\ntree = Trees.Tree({text!r})")
    tree = Trees.Tree(text)
    where = {tuple(sorted(tree.get_taxa(i))): i for i in tree.all_ids()}
    harness.feature("nexus", comment, len(where))
    if comment:
        harness.code("written = tree.to_string(plain=False, ignore_comments=False)\nprint(written)")
        written = tree.to_string(plain=False, ignore_comments=False)
        missing = [f"[&c={n[0]}]" for n in inner(shape) if n[0] and f"[&c={n[0]}]" not in written]
        harness.check(not missing, "Tree.to_string(ignore_comments=False) never writes the comments of the nodes", check="nexus tree: comments written", expected="every comment", got=written, priority=harness.MID,
                      why="The option exists to keep the comments. The writer reads another attribute than the parser fills, so annotations are lost on saving.")
        return
    for node in inner(shape):
        if not node[0]:
            continue
        data = tree.node(where[tuple(sorted(leaves(node)))]).data
        harness.check(data.support == values[node[0]] and data.branchlength == node[0] + 0.25, "A Nexus tree reads another support value or branch length", check="nexus tree: values", why="The text states both.")
    written = tree.to_string(support_as_branchlengths=True, plain_newick=True)
    again = Trees.Tree(written, values_are_support=True)
    for node in inner(shape):
        if node[0]:
            tips = tuple(sorted(leaves(node)))
            found = [again.node(i).data.support for i in again.all_ids() if tuple(sorted(again.get_taxa(i))) == tips]
            harness.check(found == [values[node[0]]], "Support written as branch lengths reads back as another value", check="nexus tree: support as branch lengths", expected=values[node[0]], got=found, why="The two options belong together.")
    for tips, number in where.items():
        node = tree.node(number)
        want = bool(node.succ) and all(not tree.node(n).succ for n in node.succ)
        got = tree.is_preterminal(number)
        if want != got:
            harness.code(f"node = next(i for i in tree.all_ids() if sorted(tree.get_taxa(i)) == {list(tips)})\nfound = tree.is_preterminal(node)\nprint(found)")
        harness.check(want == got, "Nexus Tree.is_preterminal is wrong for every node: tips count as preterminal, and nodes with only tips below do not", check="nexus tree: preterminal", expected=want, got=got, priority=harness.MID,
                      why="The documentation says: true if all successors of a node are terminal ones. The test for a terminal node is the wrong way round.")


def mode_newick(p):
    shape = tree_of(p, [f"t{i}" for i in range(p.int(3, 8))])
    values = {n[0]: p.int(1, 99) for n in inner(shape)}
    kind = p.pick(["values", "comments", "plain", "lengths"])
    form = {
        "values": lambda n: "" if not n[0] else f":{values[n[0]]}",
        "comments": lambda n: "" if not n[0] else f"in{n[0]}:{n[0]}.5[{values[n[0]]}]",
    }.get(kind, lambda n: "" if not n[0] else f"{values[n[0]]}:{n[0]}.5")
    text = newick(p, shape, form) + ";"
    options = {"values": {"values_are_confidence": True}, "comments": {"comments_are_confidence": True}}.get(kind, {})
    tree = Phylo.read(io.StringIO(text), "newick", **options)
    where = {tuple(sorted(t.name for t in c.get_terminals())): c for c in tree.get_nonterminals()}
    harness.feature("newick", kind)
    for node in inner(shape):
        if not node[0]:
            continue
        clade = where[tuple(sorted(leaves(node)))]
        want = (values[node[0]], None if kind == "values" else node[0] + 0.5, f"in{node[0]}" if kind == "comments" else None)
        harness.check((clade.confidence, clade.branch_length, clade.name) == want, "The Newick parser gives another confidence, branch length or name with this option", check=f"newick: {kind}", expected=want,
                      got=(clade.confidence, clade.branch_length, clade.name), why="The option says what the numbers mean.")
    if kind in ("plain", "lengths"):
        out = io.StringIO()
        Phylo.write(tree, out, "newick", **({"plain": True} if kind == "plain" else {"branch_length_only": True}))
        again = Phylo.read(io.StringIO(out.getvalue()), "newick")
        groups = lambda t: sorted((tuple(sorted(x.name for x in c.get_terminals())), None if kind == "plain" else c.branch_length or 0) for c in t.find_clades())
        want = [(g, None if kind == "plain" else b) for g, b in groups(tree)]
        harness.check(groups(again) == want and all(c.confidence is None for c in again.find_clades()), "A tree written with this option reads back with other groups, lengths or confidences", check=f"newick: written {kind}", why="The option leaves out one kind of value only.")


def mode_scores(p):
    length = p.int(2, 4)
    words = ["".join(p.pick("ACGT") for _ in range(length)) for _ in range(p.int(3, 8))]
    motif = motifs.create([Seq(w) for w in words])
    motif.pseudocounts = p.pick([0.5, 1.0])
    if p.bool():
        motif.background = {"A": 0.3, "C": 0.2, "G": 0.2, "T": 0.3}
    background, pssm, precision = motif.background, motif.pssm, 60
    if max(0, pssm.max) - min(0, pssm.min) < 0.1:
        return  # every letter is as frequent as in the background
    if p.int(0, 5) == 5:
        harness.code(f"from Bio import motifs\nfrom Bio.motifs.thresholds import ScoreDistribution\nfrom Bio.Seq import Seq\n\nmotif = motifs.create([Seq(word) for word in {words}])\ndistribution = ScoreDistribution(motif)")
        try:
            ScoreDistribution(motif, precision=20)
        except AttributeError as error:
            harness.check(False, "ScoreDistribution(motif) always fails: it calls methods that motifs do not have", check="score distribution of a motif", expected="a distribution", got=f"AttributeError: {error}",
                          priority=harness.MID, why="The motif is the first argument of the class. Only the form with a scoring matrix works.")
        return
    distribution = pssm.distribution(background=background, precision=precision)
    table = []
    for word in itertools.product("ACGT", repeat=length):
        score = sum(pssm[c][i] for i, c in enumerate(word))
        chance = math.prod(background[c] for c in word)
        table.append((score, chance, chance * 2**score))
    scores, null, signal = np.array(table).T
    slack = (length + 1) * distribution.step
    above = lambda t: null[scores >= t].sum()
    below = lambda t: signal[scores < t].sum()
    kind = p.pick(["fpr", "fnr", "balanced", "patser"])
    rate = p.pick([0.01, 0.1, 0.3])
    harness.feature("scores", kind, rate, length)
    if kind in ("fpr", "patser"):
        rate = rate if kind == "fpr" else 2 ** -pssm.mean(background)
        t = distribution.threshold_fpr(rate) if kind == "fpr" else distribution.threshold_patser()
        fine = above(t - slack) >= rate - 1e-9 and above(t + slack) <= rate + 1e-9
    elif kind == "fnr":
        t = distribution.threshold_fnr(rate)
        fine = below(t + slack) >= rate - 1e-9 and below(t - slack) <= rate + 1e-9
    else:
        share = p.pick([0.5, 1.0, 10.0])
        t, fpr = distribution.threshold_balanced(share, return_rate=True)
        fine = above(t - slack) * share >= below(t - slack) - 1e-9 and above(t + slack) * share <= below(t + slack) + 1e-9
        fine = fine and above(t + slack) - 1e-9 <= fpr <= above(t - slack) + 1e-9 and t == distribution.threshold_balanced(share)
    harness.check(fine, f"threshold_{kind} is not the score with this error rate", check=f"threshold {kind}", expected=rate, got=(t, float(above(t)), float(below(t))), why="All words of the motif length give the exact rates.")


def mode_consensus(p):
    length, count = p.int(3, 10), p.int(2, 9)
    words = ["".join(p.pick("ACGT") for _ in range(length)) for _ in range(count)]
    counts = motifs.create([Seq(w) for w in words]).counts
    options = {"identity": p.pick([0, 0.5, 0.7, 1.0]), "setcase": p.pick([None, 0.25, 0.75])}
    want = []
    for column in zip(*words):
        letter = max("ACGT", key=lambda c: (column.count(c), -ord(c)))
        most = column.count(letter)
        want.append("N" if most < options["identity"] * count else letter if most > (options["setcase"] or 0.5) * count else letter.lower())
    got = str(counts.calculate_consensus(**options))
    harness.feature("consensus", *options.values())
    harness.check(got == "".join(want), "calculate_consensus differs from the rule in its documentation", check="consensus options", expected="".join(want), got=got, why="Both limits are fractions of the column.")


def structure(coordinates, element="C", name="CA"):
    builder = StructureBuilder()
    builder.init_structure("s")
    builder.init_model(0)
    builder.init_chain("A")
    builder.init_seg("    ")
    for i, xyz in enumerate(coordinates):
        builder.init_residue("GLY", " ", i + 1, " ")
        builder.init_atom(name, np.array(xyz, "f"), 0.0, 1.0, " ", f" {name} ", i + 1, element)
    return builder.get_structure()


def mode_surface(p):
    probe, radius = p.pick([1.0, 1.4, 2.0]), p.pick([None, 1.2, 2.5])
    points = p.pick([100, 400, 960])
    surface = ShrakeRupley(probe_radius=probe, n_points=points, radii_dict=None if radius is None else {"C": radius})
    r = (radius or 1.7) + probe
    distance = p.int(1, 60) / 10
    pair = structure([[0, 0, 0], [distance, 0, 0]])
    surface.compute(pair, level="S")
    want = 2 * (4 * math.pi * r * r - (2 * math.pi * r * (r - distance / 2) if distance < 2 * r else 0))
    harness.feature("surface", probe, radius, distance < 2 * r)
    harness.check(abs(pair.sasa - want) <= 8 * math.pi * r * r * 4 / math.sqrt(points) / 4 + 1e-6, "ShrakeRupley gives another area for two atoms than the formula of two spheres", check="surface of two atoms", expected=want, got=float(pair.sasa),
                  why="The area of two equal spheres that cut each other is known exactly.")


def mode_align(p):
    window, gap = p.pick([4, 6, 8]), p.pick([0, 5, 30])
    rng = np.random.default_rng(p.int(0, 2**16))
    size = p.int(2 * window + 4, 40)
    turn = np.radians(100) * np.arange(size)
    coordinates = np.stack([2.3 * np.cos(turn), 2.3 * np.sin(turn), 1.5 * np.arange(size)], 1) + rng.normal(0, 1.0, (size, 3))
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    q *= np.linalg.det(q)
    fixed, moved = structure(coordinates), structure(coordinates @ q + rng.normal(0, 20, 3))
    aligner = CEAligner(window_size=window, max_gap=gap)
    aligner.set_reference(fixed)
    aligner.align(moved, final_optimization=p.bool())
    after = np.array([a.coord for a in moved.get_atoms()])
    error = float(np.abs(after - coordinates).max())
    harness.feature("align", window, gap)
    harness.check(aligner.rms < 0.01 and error < 0.05, "CEAligner does not put a moved copy of a structure back on it", check="moved copy", expected=0.0, got=(float(aligner.rms), error), why="Equal structures align over their whole length.")


def mode_kcluster(p):
    rng = np.random.default_rng(p.int(0, 2**16))
    count, k = p.int(15, 40), p.int(2, 3)
    data = rng.normal(size=(count, p.int(2, 5)))
    start = np.array([i % k for i in range(count)])
    transpose = p.bool()
    given = data.T if transpose else data
    runs = [kcluster(given, nclusters=k, transpose=transpose, initialid=start.copy(), dist="e", method="a") for _ in range(2)]
    harness.feature("kcluster", k, transpose)
    harness.check(np.array_equal(runs[0][0], runs[1][0]) and runs[0][1] == runs[1][1], "kcluster from given clusters gives another result on a second run", check="kcluster repeats", why="The documentation calls this form fully deterministic.")


def mode_melting(p):
    base, dmso, formamide = 60 + p.int(0, 200) / 10, p.int(0, 10), p.int(0, 50)
    factor, second, method = p.pick([0.5, 0.65, 0.75]), p.pick([0.6, 0.72]), p.pick([1, 2])
    gc = p.int(20, 80)
    amount = formamide if method == 1 else formamide / 10
    got = MeltingTemp.chem_correction(base, DMSO=dmso, fmd=amount, DMSOfactor=factor, fmdfactor=second, fmdmethod=method, GC=gc)
    want = base - factor * dmso + (-second * amount if method == 1 else (0.453 * gc / 100 - 2.88) * amount)
    harness.check(abs(got - want) < 1e-9, "chem_correction differs from its formula", check="chemical correction", expected=want, got=got, why="The two formulas are in the documentation.")
    text = "".join(p.pick("ACGT") for _ in range(p.int(12, 40)))
    a, b, c, d = 80.0 + p.int(0, 5), 0.4, 500 + p.int(0, 200), 1
    got = MeltingTemp.Tm_GC(text, userset=(a, b, c, d), valueset=0, saltcorr=0)
    percent = 100 * sum(x in "GC" for x in text) / len(text)
    harness.feature("melting", method)
    harness.check(abs(got - (a + b * percent - c / len(text))) < 1e-9, "Tm_GC(userset=) differs from its formula", check="own values", expected=a + b * percent - c / len(text), got=got, why="Tm = A + B(%GC) - C/N.")


def mode_names(p):
    own = {"*": p.pick(["Stp", "End"]), "Z": "Glz"}
    text = "".join(p.pick("ACDEFGHIKLMNPQRSTVWY*Z") for _ in range(p.int(1, 30)))
    three = seq3(text, custom_map=own, undef_code="Und")
    back = seq1(three, custom_map={v: k for k, v in own.items()}, undef_code="?")
    harness.feature("names", len(set(text)) > 10)
    harness.check(back == text and len(three) == 3 * len(text), "seq1 does not undo seq3 with the same custom map", check="three letters and back", expected=text, got=back, why="The map names each letter once.")
    broken = seq1("Qqq" + three, custom_map={v: k for k, v in own.items()}, undef_code="?")
    harness.check(broken == "?" + text, "seq1 does not use undef_code for an unknown name", check="unknown name", expected="?" + text, got=broken, why="The option is documented.")


def mode_index(p):
    kind = p.pick(["fasta", "fastq"])
    records, files = {}, []
    for f in range(p.int(1, 3)):
        path = os.path.join(TMP, f"part{f}.{kind}")
        part = []
        for i in range(p.int(1, 5)):
            text = "".join(p.pick("ACGT") for _ in range(p.int(1, 90)))
            record = SeqRecord(Seq(text), id=f"r{f}_{i}", description="")
            record.letter_annotations["phred_quality"] = [p.int(0, 40)] * len(text)
            part.append(record)
            records[record.id] = record
        SeqIO.write(part, path, kind)
        files.append(path)
    index = os.path.join(TMP, "all.idx")
    if os.path.exists(index):
        os.remove(index)
    harness.feature("index", kind, len(files))
    why = "One index over several files is the purpose of index_db."
    for again in range(2):  # the second time from the saved index
        db = SeqIO.index_db(index, filenames=files, format=kind) if not again or p.bool() else SeqIO.index_db(index)
        harness.check(sorted(db) == sorted(records) and len(db) == len(records), "index_db over several files does not list every record", check="index: names", expected=sorted(records), got=sorted(db), why=why)
        for name, record in records.items():
            found = db[name]
            harness.check(str(found.seq) == str(record.seq) and (kind == "fasta" or found.letter_annotations == record.letter_annotations), "index_db gives another record for this name", check="index: records", why=why)
            harness.check(db.get_raw(name).decode() == record.format(kind), "index_db.get_raw gives other text than the file holds", check="index: raw text", why=why)
        db.close()


MODES = ["batch", "filters", "nexus", "newick", "scores", "consensus", "surface", "align", "kcluster", "melting", "names", "index"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
    shutil.rmtree(TMP, ignore_errors=True)
