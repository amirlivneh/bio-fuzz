#!/usr/bin/env python3
"""Fuzz options of scikit-bio functions that the other targets leave at their defaults.

Checks:

1. ``DNA.translate`` in every reading frame and genetic code equals a codon-by-codon translation.
2. ``to_definites`` replaces exactly the letters that its options name.
3. ``to_indices`` with a wildcard or with observed letters decodes to the sequence.
4. A compact symmetric matrix with its own diagonal answers like the full matrix.
5. Weighted means, standard deviations and scaled columns follow their formulas.
6. ``traverse`` visits every node in the documented order.
7. ``vlr`` with ``robust`` leaves out the samples with a zero.
8. Protein embeddings lose exactly the rows that ``clip_head`` and ``clip_tail`` name.
9. Metadata files keep the column types and missing-value terms that the caller asks for.
"""

import tempfile
from pathlib import Path

import numpy as np
from skgen import equal, exact, ids, rng, sequence, tree

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import DNA, GeneticCode, Protein, TreeNode
    from skbio.embedding import ProteinEmbedding
    from skbio.metadata import SampleMetadata
    from skbio.stats.composition import vlr
    from skbio.stats.distance import SymmetricMatrix
    from skbio.stats.ordination import mean_and_std, scale

WHY = "Other steps take these results as they are."
PAIRS = str.maketrans("ACGT", "TGCA")


def translate(p, gen):
    text, code, frame = sequence(gen, p.int(9, 90)), p.pick([1, 2, 4, 11]), p.pick([1, 2, 3, -1, -2, -3])
    harness.code(f"found = str(DNA({text!r}).translate({code}, reading_frame={frame}))", "print(found)", imports=["from skbio import DNA"])
    table = GeneticCode.from_ncbi(code)
    letters = str(table._amino_acids)
    strand = text if frame > 0 else text[::-1].translate(PAIRS)
    strand = strand[abs(frame) - 1:]
    want = "".join(letters[sum("TCAG".index(c) * 4 ** (2 - i) for i, c in enumerate(strand[k:k + 3]))] for k in range(0, len(strand) - 2, 3))
    exact(str(DNA(text).translate(code, reading_frame=frame)), want, "translate gives another protein than the table of the genetic code", "translate: reading frame", WHY, priority=harness.HIGH)


def definites(p, gen):
    base = sequence(gen, p.int(10, 60), "Protein", degenerate=0.1, gaps=0.05)
    text = "".join(gen.choice(list("UO")) if gen.random() < 0.1 else c for c in base)
    how, extra = p.pick(["wild", "gap", "del"]), p.bool()
    harness.code(f"found = str(Protein({text!r}).to_definites({how!r}, noncanonical={extra}))", "print(found)", imports=["from skbio import Protein"])
    new = {"wild": "X", "gap": "-", "del": ""}[how]
    want = "".join(new if c in "BZJX" or (extra and c in "UO") else c for c in text)
    exact(str(Protein(text).to_definites(how, noncanonical=extra)), want, "to_definites replaces other letters than its options say", "to_definites", WHY)


def indices(p, gen):
    text = sequence(gen, p.int(10, 60), "DNA", degenerate=p.pick([0, 0.1]), gaps=p.pick([0, 0.1]))
    if p.bool():
        harness.code(f"found = DNA({text!r}).to_indices(alphabet='TGCAN').tolist()", "print(found)", imports=["from skbio import DNA"])
        found = DNA(text).to_indices(alphabet="TGCAN").tolist()
        exact(found, [None if c == "-" else "TGCAN".index(c if c in "TGCA" else "N") for c in text], "to_indices puts a letter at another place of the alphabet", "to_indices: wildcard", WHY)
    else:
        harness.code(f"index, codes = DNA({text!r}).to_indices(return_codes=True)", "found = ''.join('-' if i is None else chr(codes[i]) for i in index.tolist())", "print(found)", imports=["from skbio import DNA"])
        index, codes = DNA(text).to_indices(return_codes=True)
        exact("".join("-" if i is None else chr(codes[i]) for i in index.tolist()), text, "The indices and codes do not give the sequence back", "to_indices: codes", WHY)


def compact(p, gen):
    n = p.int(3, 9)
    full = np.round(gen.random((n, n)), 3)
    full = full + full.T
    names = ids(n)
    packed = full[np.triu_indices(n, 1)]
    harness.code(f"m = SymmetricMatrix({packed.tolist()}, {names!r}, diagonal={np.diag(full).tolist()}, condensed=True)", imports=["from skbio.stats.distance import SymmetricMatrix"])
    m = SymmetricMatrix(packed, names, diagonal=np.diag(full), condensed=True)
    step = p.pick(["full", "filter", "within", "between", "copy"])
    pick = [int(i) for i in gen.permutation(n)[: p.int(2, n)]]
    chosen = [names[i] for i in pick]
    why = "A compact matrix must hold the same values as the full one."
    if step in ("full", "copy", "filter"):
        call = {"full": "m", "copy": "m.copy()", "filter": f"m.filter({chosen!r})"}[step]
        harness.code(f"found = {call}.redundant_form().tolist()", "print(found)")
        made = {"full": lambda: m, "copy": m.copy, "filter": lambda: m.filter(chosen)}[step]()
        equal(made.redundant_form(), full[np.ix_(pick, pick)] if step == "filter" else full, f"A compact symmetric matrix gives other values ({step})", f"compact matrix: {step}", why, priority=harness.HIGH)
    elif step == "within":
        harness.code(f"found = m.within({chosen!r})['value'].tolist()", "print(found)")
        rows = sorted(pick)
        equal(m.within(chosen)["value"], full[np.ix_(rows, rows)].ravel(), "within gives other values for a compact matrix", "compact matrix: within", why)
    else:
        a, b = sorted(pick), sorted({int(i) for i in gen.integers(0, n, 3)})
        harness.code(f"found = m.between({[names[i] for i in a]}, {[names[i] for i in b]}, allow_overlap=True)['value'].tolist()", "print(found)")
        equal(m.between([names[i] for i in a], [names[i] for i in b], allow_overlap=True)["value"], full[np.ix_(a, b)].ravel(), "between gives other values for overlapping groups", "compact matrix: between", why)


def moments(p, gen):
    a = np.round(gen.normal(3, 2, size=(p.int(4, 12), p.int(2, 6))), 3)
    axis, ddof = p.pick([0, 1, None]), p.pick([0, 1])
    size = a.size if axis is None else a.shape[axis]
    w = np.round(gen.uniform(0.1, 2, a.shape if axis is None else size), 3) if p.bool() else None
    harness.code(f"a, w = np.array({a.tolist()}), {None if w is None else w.tolist()}", imports=["import numpy as np", "from skbio.stats.ordination import mean_and_std, scale"])
    weights = np.ones(a.shape if axis is None else size) if w is None else w
    mean = np.average(a, axis=axis, weights=weights)
    centered = a - (mean if axis in (0, None) else mean[:, None])
    std = np.sqrt(np.average(centered**2, axis=axis, weights=weights) * size / (size - ddof))
    if axis == 0 and p.bool():
        center, spread = p.pick([(True, True), (True, False), (False, True)])
        harness.code(f"found = scale(a, weights=w, with_mean={center}, with_std={spread}, ddof={ddof}).tolist()", "print(found)")
        equal(scale(a, weights=w, with_mean=center, with_std=spread, ddof=ddof), (centered if center else a) / (std if spread else 1), "scale differs from its formula", "scale", WHY)
        return
    harness.code(f"found = [x.tolist() for x in mean_and_std(a, axis={axis}, weights=w, ddof={ddof})]", "print(found)")
    got = mean_and_std(a, axis=axis, weights=w, ddof=ddof)
    equal(np.concatenate([np.ravel(x) for x in got]), np.concatenate([np.ravel(mean), np.ravel(std)]), "mean_and_std differs from its formula", "mean_and_std", WHY)


def walk(p, gen):
    text = tree(gen, ids(p.int(4, 15)), multifurcations=p.pick([0, 0.4])).newick() + ";"
    made = TreeNode.read([text])
    before, after, own = p.bool(), p.bool(), p.bool()

    def visit(node, top=True):
        shown = own or not top
        if not node.children:
            return [id(node)]
        inner = [x for c in node.children for x in visit(c, False)]
        return ([id(node)] if before and shown else []) + inner + ([id(node)] if after and shown else [])

    harness.note("tree", text)
    found = [id(n) for n in made.traverse(self_before=before, self_after=after, include_self=own)]
    exact(found == visit(made), True, "traverse visits nodes in another order", "traverse", WHY)


def zeros(p, gen):
    x, y = gen.poisson(3, (2, p.int(12, 30))).tolist()
    ddof = p.pick([0, 1])
    both = [(a, b) for a, b in zip(x, y) if a and b]
    if len(both) < 4:
        return
    harness.code(f"found = float(vlr({x}, {y}, ddof={ddof}, robust=True))", "print(found)", imports=["from skbio.stats.composition import vlr"])
    equal(vlr(x, y, ddof=ddof, robust=True), np.var([np.log(a / b) for a, b in both], ddof=ddof), "The robust variance of log ratios does not leave out the zeros", "vlr: robust", WHY)


def clip(p, gen):
    text = sequence(gen, p.int(5, 30), "Protein")
    head, tail = p.bool(), p.bool()
    values = np.round(gen.normal(size=(len(text) + head + tail, 3)), 3)
    harness.code(f"found = ProteinEmbedding({values.tolist()}, {text!r}, clip_head={head}, clip_tail={tail}).embedding.tolist()", "print(found)", imports=["from skbio.embedding import ProteinEmbedding"])
    equal(ProteinEmbedding(values, text, clip_head=head, clip_tail=tail).embedding, values[int(head): len(values) - int(tail)], "The embedding loses other rows", "ProteinEmbedding: clip", WHY)


def columns(p, gen):
    names = ids(p.int(3, 10))
    term = p.pick(["not collected", "missing", "not applicable"])
    numbers = [term if gen.random() < 0.3 else str(int(gen.integers(0, 50))) for _ in names]
    words = [term if gen.random() < 0.3 else str(gen.choice(["gut", "skin"])) for _ in names]
    if set(numbers) == {term} or set(words) == {term}:
        return
    text = "id\tage\tsite\n" + "".join(f"{i}\t{a}\t{b}\n" for i, a, b in zip(names, numbers, words))
    kind = p.pick(["categorical", "numeric"])
    options = {"column_types": {"age": kind}, "column_missing_schemes": {"age": "INSDC:missing", "site": "INSDC:missing"}}
    harness.code("path = 'metadata.tsv'", f"open(path, 'w').write({text!r})", f"m = SampleMetadata.load(path, **{options!r})", "found = [[None if v != v else v for v in m.to_dataframe()[c].tolist()] for c in ('age', 'site')]", "print(found)", imports=["from skbio.metadata import SampleMetadata"])
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "metadata.tsv"
        path.write_text(text)
        m = SampleMetadata.load(str(path), **options)
    found = [[None if v != v else v for v in m.to_dataframe()[c].tolist()] for c in ("age", "site")]
    want = [[None if v == term else (float(v) if kind == "numeric" else v) for v in numbers], [None if v == term else v for v in words]]
    exact(found, want, "A metadata file loses the types or missing values that the caller asked for", "metadata: column types", WHY)


MODES = [translate, definites, indices, compact, moments, walk, zeros, clip, columns]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
