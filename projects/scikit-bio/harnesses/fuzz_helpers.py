#!/usr/bin/env python3
"""Fuzz the small functions of scikit-bio that other work rests on: shortcuts, searches, compressed files and power analysis.

Checks:

1. ``pair_align_nucl`` and its relatives equal the general function with the documented settings.
2. ``find_with_regex`` gives the places where the groups of Python's own matches lie.
3. Compressed files, file paths and lists of lines give the same sequences, with and without the name of the format.
4. Power analysis draws the promised numbers of samples from the right groups, and reports the share of small p-values.
5. Counts of the inner nodes of a tree are the sums of their tips, and the index of a tree names the right children.
"""

import bz2
import gzip
import io
import re
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from skgen import equal, exact, ids, mutate, rng, sequence, tree

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import skbio
    from skbio import DNA, Protein, TreeNode
    from skbio.alignment import multi_align, multi_align_nucl, multi_align_prot, pair_align, pair_align_nucl, pair_align_prot
    from skbio.stats.power import subsample_paired_power, subsample_power

WHY = "Other steps take these results as they are."


def shortcuts(p, gen):
    """The defaults of BLASTN and BLASTP"""
    kind = p.pick(["DNA", "Protein"])
    settings = {"sub_score": (2, -3), "gap_cost": (5, 2)} if kind == "DNA" else {"sub_score": "BLOSUM62", "gap_cost": (11, 1)}
    base = sequence(gen, p.int(10, 60), kind)
    rows = [base, *(mutate(gen, base, kind) for _ in range(p.int(1, 3)))]
    options = {"mode": p.pick(["global", "local"])} if len(rows) == 2 else {}
    if len(rows) == 2:
        short, general = (pair_align_nucl, pair_align_prot)[kind == "Protein"], pair_align
        harness.code(f"a, b = {rows!r}", f"print({short.__name__}(a, b, **{options!r}).score)", f"print(pair_align(a, b, **{ {**settings, **options}!r}).score)", imports=[f"from skbio.alignment import {short.__name__}, pair_align"])
        a, b = short(*map({"DNA": DNA, "Protein": Protein}[kind], rows), **options), general(*map({"DNA": DNA, "Protein": Protein}[kind], rows), **settings, **options)
        equal(a.score, b.score, "The shortcut gives another score than the documented settings", "alignment shortcut: score", WHY)
    else:
        short = (multi_align_nucl, multi_align_prot)[kind == "Protein"]
        harness.code(f"rows = {rows!r}", f"print({short.__name__}(rows))", f"print(multi_align(rows, **{settings!r}))", imports=[f"from skbio.alignment import {short.__name__}, multi_align"])
        made = [{"DNA": DNA, "Protein": Protein}[kind](r) for r in rows]
        a, b = short(made), multi_align(made, **settings)
        exact(str(a), str(b), "The shortcut gives another alignment than the documented settings", "alignment shortcut: alignment", WHY)


PATTERNS = ["(ATG)", "(TATA+)", "(A+)(C+)", "(ATG)|(TAG)", "(GC)|(CG)", "(A{2,})", "(C[AG]G)(T)?", "([AG]{3,})"]


def regex(p, gen):
    text, pattern = sequence(gen, p.int(20, 80)), p.pick(PATTERNS)
    skip = sorted({int(x) for x in gen.integers(0, len(text), size=p.int(0, 4))}) if p.bool() else []
    harness.code(f"s = DNA({text!r})", f"found = [[x.start, x.stop] for x in s.find_with_regex({pattern!r}, ignore={skip or None})]", "print(found)", imports=["from skbio import DNA"])
    keep = [i for i in range(len(text)) if i not in skip]
    want = [[keep[m.start(g)], keep[m.end(g) - 1] + 1] for m in re.finditer(pattern, "".join(text[i] for i in keep)) for g in range(1, re.compile(pattern).groups + 1) if m.group(g)]  # a group that takes no part has no place
    found = [[int(x.start), int(x.stop)] for x in DNA(text).find_with_regex(pattern, ignore=skip or None)]
    exact(found, want, "find_with_regex gives places where the pattern does not match", "find_with_regex: places", "A motif is reported at a place where it is not.", priority=harness.MID)


def sources(p, gen):
    """The same records from every kind of source"""
    names = ids(p.int(1, 6))
    rows = [sequence(gen, int(gen.integers(5, 200))) for _ in names]
    text = "".join(f">{i}\n{s}\n" for i, s in zip(names, rows))
    pack, place = p.pick(["gzip", "bz2", None]), p.pick(["path", "text path", "bytes", "list"])
    if place == "list":
        pack = None
    options = {"compression": pack} if pack else {}
    harness.feature(pack, place)
    unpack = {"gzip": gzip.decompress, "bz2": bz2.decompress, None: bytes}[pack]
    with tempfile.TemporaryDirectory() as folder:
        file = {"path": Path(folder) / "x.fna", "text path": f"{folder}/x.fna", "bytes": io.BytesIO(), "list": []}[place]
        records = f"(DNA(s, {{'id': i, 'description': ''}}) for s, i in zip({rows!r}, {names!r}))"
        harness.code("file = " + {"bytes": "io.BytesIO()", "list": "[]"}.get(place, "tempfile.mkdtemp() + '/x.fna'"), f"skbio.io.write({records}, format='fasta', into=file{''.join(f', {k}={v!r}' for k, v in options.items())})", {"bytes": "raw = file.getvalue()", "list": "raw = ''.join(file).encode()"}.get(place, "raw = open(file, 'rb').read()"), *(["content = zlib.decompressobj(31).decompress(raw).decode()", "print(content)"] if pack == "gzip" else ["print(raw)"]), imports=["import io", "import tempfile", "import zlib", "import skbio", "from skbio import DNA"])
        skbio.io.write((DNA(s, {"id": i, "description": ""}) for s, i in zip(rows, names)), format="fasta", into=file, **options)
        raw = "".join(file).encode() if place == "list" else file.getvalue() if place == "bytes" else Path(file).read_bytes()
        if pack == "gzip":
            exact(zlib.decompressobj(31).decompress(raw).decode(), text, "A file written with compression='gzip' lost its content", "sources: written gzip file", "The results are gone, and nothing says so.", priority=harness.HIGH)
        exact(unpack(raw).decode(), text, "The file has other text than the records", "sources: written text", WHY)
        back = list(skbio.io.read(file if place != "bytes" else io.BytesIO(raw), format="fasta", constructor=DNA))
        exact([[str(s), s.metadata["id"]] for s in back], [list(x) for x in zip(rows, names)], "A source gives other sequences than were written", "sources: sequences", WHY)


def reading(p, gen):
    """Compressed files of other programs, with and without the name of the format"""
    names = ids(p.int(1, 6))
    rows = [sequence(gen, int(gen.integers(5, 3000))) for _ in names]
    pack = p.pick(["gzip", "bz2"])
    raw = {"gzip": gzip.compress, "bz2": bz2.compress}[pack]("".join(f">{i}\n{s}\n" for i, s in zip(names, rows)).encode())
    if pack == "gzip" and p.bool():  # bgzip and cat give files of several gzip members
        raw = b"".join(gzip.compress(f">{i}\n{s}\n".encode()) for i, s in zip(names, rows))
    which = p.int(1, len(names))
    harness.code(f"raw = {raw!r}" if len(raw) < 2000 else f"raw = ...  # {len(raw)} bytes", f"print(DNA.read(io.BytesIO(raw), seq_num={which}))", imports=["import io", "from skbio import DNA"])
    exact(skbio.io.sniff(io.BytesIO(raw))[0], "fasta", "The format of a compressed file is not recognized", "reading: sniff", WHY)
    exact(str(DNA.read(io.BytesIO(raw), seq_num=which)), rows[which - 1], "A compressed file gives another sequence", "reading: sequence", WHY)
    exact([str(s) for s in skbio.io.read(io.BytesIO(raw), format="fasta", constructor=DNA)], rows, "A compressed file gives other sequences", "reading: sequences", WHY)


def power(p, gen):
    """Every call of the test is written down, so the counts and the reported share are known"""
    groups = p.int(2, 3)
    mode = p.pick(["ind", "matched"])
    sizes = [p.int(20, 40)] * groups if mode == "matched" else [p.int(20, 40) for _ in range(groups)]
    samples = [np.arange(n) + 1000 * i for i, n in enumerate(sizes)]
    ratio = None if mode == "matched" or p.bool() else np.array([1.0, *(p.pick([0.5, 1.0, 1.5]) for _ in range(groups - 1))])
    options = {"draw_mode": mode, "ratio": None if ratio is None else ratio.tolist(), "max_counts": p.pick([15, 25, 50]), "counts_interval": 5, "num_iter": 8, "num_runs": 2, "seed": p.int(0, 99), "alpha_pwr": p.pick([0.05, 0.3])}
    seen, luck = [], np.random.default_rng(options["seed"])

    def test(drawn):
        seen.append(([np.asarray(x).copy() for x in drawn], float(luck.random())))
        return seen[-1][1]

    harness.code("seen = []", f"samples = [np.arange(n) + 1000 * i for i, n in enumerate({sizes})]", "luck = np.random.default_rng(1)", "def test(drawn):", "    seen.append(([list(x) for x in drawn], float(luck.random())))", "    return seen[-1][1]", f"power, counts = subsample_power(test, samples, **{options!r})", "print(power, counts, seen[1:])", imports=["import numpy as np", "from skbio.stats.power import subsample_power"])
    result, counts = subsample_power(test, samples, **options)
    calls = seen[1:]  # the first call only finds out how many p-values the test gives
    want = np.zeros((2, len(counts)))
    i = 0
    for c, count in enumerate(counts):
        for run in range(2):
            batch = calls[i:i + 8]
            i += 8
            want[run, c] = np.mean([v < options["alpha_pwr"] for _, v in batch])
            for drawn, _ in batch:
                expected = [int(np.round(count * r)) for r in (ratio if ratio is not None else np.ones(groups))]
                exact([len(x) for x in drawn], expected, "The test gets another number of samples than the sample size says", "subsample_power: size", WHY)
                harness.check(all(len(set(x.tolist())) == len(x) and set(x.tolist()) <= set(s.tolist()) for x, s in zip(drawn, samples)), "A sample is drawn twice or from another group", check="subsample_power: draw", why=WHY)
                if mode == "matched":
                    harness.check(all(np.array_equal(x % 1000, drawn[0]) for x in drawn), "Matched samples are drawn from other pairs", check="subsample_power: pairs", why=WHY)
    equal(np.asarray(result).reshape(want.shape), want, "The power is not the share of p-values below alpha", "subsample_power: power", WHY)


def paired_power(p, gen):
    n = p.int(60, 100)
    meta = pd.DataFrame({"treatment": [["drug", "placebo"][i % 2] for i in range(n)], "sex": [["F", "M"][int(x)] for x in gen.integers(0, 2, size=n)], "site": [["A", "B", "C"][int(x)] for x in gen.integers(0, 3, size=n)]}, ids(n))
    control = p.pick([["sex"], ["sex", "site"]])
    options = {"max_counts": 21, "counts_interval": 5, "num_iter": 6, "num_runs": 2, "seed": p.int(0, 99)}
    seen = []

    def test(drawn):
        seen.append([list(x) for x in drawn])
        return 0.01 if len(seen) % 3 else 0.5

    harness.code("seen = []", f"meta = pd.DataFrame({meta.to_dict('list')!r}, {ids(n)!r})", "def test(drawn):", "    seen.append([list(x) for x in drawn])", "    return 0.01 if len(seen) % 3 else 0.5", f"print(subsample_paired_power(test, meta, 'treatment', {control!r}, **{options!r}))", "print(seen)", imports=["import pandas as pd", "from skbio.stats.power import subsample_paired_power"])
    _, counts = subsample_paired_power(test, meta, "treatment", list(control), **options)
    calls = seen[-len(counts) * 12:]
    for i, (a, b) in enumerate(calls):
        exact([len(a), len(b)], [int(counts[i // 12])] * 2, "The test gets another number of pairs than the sample size says", "subsample_paired_power: size", WHY)
        harness.check(len(set(a)) == len(a) and len(set(b)) == len(b), "A sample is drawn twice", check="subsample_paired_power: draw", why=WHY)
        exact([meta.loc[a, "treatment"].unique().tolist(), meta.loc[b, "treatment"].unique().tolist()], [["drug"], ["placebo"]], "A sample stands in the other group", "subsample_paired_power: groups", WHY)
        exact(meta.loc[a, control].values.tolist(), meta.loc[b, control].values.tolist(), "The samples of a pair differ in a control column", "subsample_paired_power: pairs", WHY)


def on_trees(p, gen):
    taxa = ids(p.int(3, 10), "t")
    model = tree(gen, taxa, multifurcations=p.pick([0.0, 0.3]))
    harness.code(f"tree = TreeNode.read([{model.newick() + ';'!r}])", "print(tree.index_tree())", imports=["from skbio import TreeNode"])
    made = TreeNode.read([model.newick() + ";"])
    counts = {t: int(x) for t, x in zip(taxa, gen.integers(0, 5, size=len(taxa))) if x}
    if counts:
        found = made.observed_node_counts(counts)
        for node in made.traverse():
            below = [t.name for t in node.tips()] or [node.name]
            exact(int(found.get(node, 0)), sum(counts.get(t, 0) for t in below), "The count of a node is not the sum of its tips", "observed_node_counts", WHY)
    exact(made.is_bifurcating(), all(len(n.children) <= 2 for n in model.walk()), "is_bifurcating is wrong", "is_bifurcating", WHY)
    index, children = made.index_tree()
    exact(sorted((index[a].id, index[b].id, index[c].id) for a, b, c in children.tolist()), sorted((n.id, n.children[0].id, n.children[-1].id) for n in made.traverse() if n.children), "index_tree names other children", "index_tree", WHY)


MODES = [shortcuts, regex, sources, reading, power, paired_power, on_trees]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
