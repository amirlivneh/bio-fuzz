#!/usr/bin/env python3
"""Fuzz settings of scikit-bio functions that no other target changes.

Checks:

1. ``permdisp`` of a distance matrix equals the ANOVA of the distances to the group centers, for few and many samples. The default
   keeps 10 axes, as documented, so ``dimensions=0`` asks for all axes of a larger matrix.
2. ``paired_subsamples(strict_match=False)`` also matches samples whose control value is missing.
3. ``ca``, ``cca``, ``rda``, ``pca`` and ``pcoa`` give the same numbers in every output format.
4. ``align_score`` reads every gap character that the caller names.
5. ``append`` and ``extend`` of an alignment keep the rows, and ``reset_index`` numbers them again.
6. ``translate`` of RNA with another genetic code equals the codon table, in all six frames.
7. ``to_regex(within_capture=True)`` finds the same places as a plain scan.
8. ``multi_align(keep_distmat=True)`` and ``pair_align(keep_matrices=True)`` change only what is returned.
"""

import re

import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from skgen import DEGENERATE, aligned, equal, exact, ids, rng, sequence

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import DNA, RNA, DistanceMatrix, GeneticCode, TabularMSA
    from skbio.alignment import align_score, multi_align, pair_align
    from skbio.stats.distance import permdisp
    from skbio.stats.ordination import ca, cca, pca, pcoa, rda
    from skbio.stats.power import paired_subsamples

WHY = "The caller chose this setting, so the result must follow it."


def mode_dispersion(p, gen):
    n = p.pick([p.int(6, 9), p.int(12, 24)])
    points = np.round(gen.normal(size=(n, n)), 2)
    group = np.arange(n) % 2
    points[group == 1] *= p.pick([1.0, 1.5, 2.0])
    distances = np.sqrt(((points[:, None] - points[None]) ** 2).sum(-1))
    seed = p.int(0, 99)
    axes = {} if n <= 10 else {"dimensions": 0}
    harness.code(
        f"points = np.array({points.tolist()})",
        "distances = np.sqrt(((points[:, None] - points[None]) ** 2).sum(-1))",
        f"group = {group.tolist()}",
        f"found = float(permdisp(DistanceMatrix(distances), group, test='centroid', permutations=9, seed={seed}{', dimensions=0' if axes else ''})['test statistic'])",
        "print(found)",
        imports=["import numpy as np", "from skbio import DistanceMatrix", "from skbio.stats.distance import permdisp"],
    )
    away = [np.linalg.norm(points[group == g] - points[group == g].mean(0), axis=1) for g in (0, 1)]
    want = float(f_oneway(*away)[0])
    try:
        found = float(permdisp(DistanceMatrix(distances), group.tolist(), test="centroid", permutations=9, seed=seed, **axes)["test statistic"])
    except ValueError as error:
        found = f"ValueError: {error}"
    harness.check(isinstance(found, float) and np.isclose(found, want, rtol=1e-4, atol=1e-6), "permdisp gives another F value than the distances to the group centers", check="permdisp: all axes", expected=want, got=found,
                  why="PERMDISP tells whether two groups spread differently.")


def mode_missing(p, gen):
    pairs = p.int(3, 7)
    control = [f"c{i}" for i in range(pairs)]
    names = ids(2 * pairs)
    lost = p.int(0, pairs - 1)
    values = [None if i // 2 == lost else control[i // 2] for i in range(2 * pairs)]
    treatment = ["x", "y"] * pairs
    harness.code(f"meta = pd.DataFrame({{'treatment': {treatment}, 'patient': {values}}}, index={names})", "pairs = paired_subsamples(meta, 'treatment', ['patient'], strict_match=False)", "found = sorted(str(name) for group in pairs for name in group)", "print(found)",
                 imports=["import pandas as pd", "from skbio.stats.power import paired_subsamples"])
    meta = pd.DataFrame({"treatment": treatment, "patient": values}, index=names)
    strict = sorted(str(x) for g in paired_subsamples(meta, "treatment", ["patient"], strict_match=True) for x in g)
    exact(strict, sorted(n for n, v in zip(names, values) if v), "paired_subsamples matches a sample with a missing value", "paired_subsamples: strict", WHY)
    loose = sorted(str(x) for g in paired_subsamples(meta, "treatment", ["patient"], strict_match=False) for x in g)
    exact(loose, sorted(names), "paired_subsamples(strict_match=False) still leaves out samples with a missing value", "paired_subsamples: missing values match", WHY, priority=harness.LOW)


def mode_formats(p, gen):
    n, m = p.int(5, 8), p.int(3, 5)
    x = pd.DataFrame(gen.integers(1, 40, (n, m)).astype(float), index=ids(n), columns=ids(m, "f"))
    y = pd.DataFrame(np.round(gen.normal(size=(n, 2)), 2), index=x.index, columns=["u", "v"])
    points = x.to_numpy()
    dm = DistanceMatrix(np.sqrt(((points[:, None] - points[None]) ** 2).sum(-1)), list(x.index))
    name = p.pick(["ca", "cca", "rda", "pca", "pcoa"])
    call = {"ca": lambda **k: ca(x, **k), "cca": lambda **k: cca(x, y, **k), "rda": lambda **k: rda(x, y, **k), "pca": lambda **k: pca(x, **k), "pcoa": lambda **k: pcoa(dm, **k)}[name]
    other = p.pick(["numpy", "polars"])
    first, second = call(output_format="pandas"), call(output_format=other)
    harness.note("call", f"{name}(..., output_format={other!r})")
    for part in ("samples", "features", "eigvals", "proportion_explained"):
        a, b = getattr(first, part), getattr(second, part)
        if a is None or b is None:
            exact(b is None, a is None, f"{name} leaves out {part} in one format", "ordination formats: parts", WHY)
            continue
        if other == "polars" and a.ndim == 2 and a.shape[0] == a.shape[1]:
            continue  # the table_formats target checks square tables
        b = b.to_numpy() if hasattr(b, "to_numpy") else np.asarray(b)
        equal(np.asarray(b, float), a.to_numpy(float), f"{name} gives other {part} as {other}", "ordination formats: values", WHY, atol=1e-7)
    exact(list(first.samples.index), list(x.index), f"{name} loses the names of the samples", "ordination formats: names", WHY)


def mode_gaps(p, gen):
    a, b = aligned(gen, 2, p.int(5, 25), gaps=0.2)
    harness.note("rows", (a, b))
    mixed = "".join("." if c == "-" and gen.random() < 0.5 else c for c in a)
    scores, cost = (p.pick([1, 2]), -p.pick([1, 3])), p.pick([2, (3, 1)])
    ends = p.bool()
    harness.code(f"print(align_score(({mixed!r}, {b!r}), {scores}, {cost}, free_ends={ends}, gap_chars='-.'), align_score(({a!r}, {b!r}), {scores}, {cost}, free_ends={ends}))", imports=["from skbio.alignment import align_score"])
    equal(align_score((mixed, b), scores, cost, free_ends=ends, gap_chars="-."), align_score((a, b), scores, cost, free_ends=ends), "Another gap character changes the score of an alignment", "align_score: gap characters", WHY)


def mode_rows(p, gen):
    width = p.int(2, 6)
    rows = [sequence(gen, width) for _ in range(p.int(1, 3))]
    msa, want, labels = TabularMSA([DNA(r) for r in rows]), list(rows), list(range(len(rows)))
    steps = []
    for _ in range(p.int(1, 5)):
        new = [sequence(gen, width) for _ in range(p.int(1, 3))]
        kind = p.pick(["append", "extend", "extend msa"])
        if p.bool():
            option, labels = {"reset_index": True}, None
        elif kind == "append":
            option = {"index": f"n{len(want)}"}
        else:
            option = {"index": [f"n{len(want) + i}" for i in range(len(new))]}
        if kind == "append":
            new = new[:1]
            msa.append(DNA(new[0]), **option)
        elif kind == "extend":
            msa.extend([DNA(r) for r in new], **option)
        else:
            msa.extend(TabularMSA([DNA(r) for r in new]), **option)
        want += new
        fresh = [f"n{len(want) - len(new) + i}" for i in range(len(new))]
        labels = list(range(len(want))) if labels is None else labels + fresh
        steps.append((kind, new, option))
    harness.note("rows", rows)
    harness.note("steps", steps)
    exact([str(r) for r in msa], want, "Adding rows changes the rows of an alignment", "rows: values", WHY)
    exact(list(msa.index), labels, "Adding rows gives other row labels", "rows: labels", WHY)


def mode_codes(p, gen):
    text = sequence(gen, p.int(3, 30), "RNA")
    number = p.pick([1, 2, 4, 5, 11])
    code = GeneticCode.from_ncbi(number)
    harness.code(f"rna = RNA({text!r})", f"print(rna.translate(genetic_code={number}), [str(x) for x in rna.translate_six_frames(genetic_code={number})])", imports=["from skbio import RNA"])
    table = dict(zip((a + b + c for a in "UCAG" for b in "UCAG" for c in "UCAG"), str(code._amino_acids)))

    def read(s):
        return "".join(table[s[i : i + 3]] for i in range(0, len(s) - 2, 3))

    exact(str(RNA(text).translate(genetic_code=number)), read(text), "RNA.translate does not follow the genetic code", "RNA: genetic code", WHY)
    turned = text[::-1].translate(str.maketrans("ACGU", "UGCA"))
    want = [read(s[i:]) for s in (text, turned) for i in range(3)]
    exact([str(x) for x in RNA(text).translate_six_frames(genetic_code=number)], want, "Six-frame translation does not follow the genetic code", "RNA: six frames", WHY)


def mode_pattern(p, gen):
    motif, text = sequence(gen, p.int(2, 4), degenerate=0.4), sequence(gen, p.int(10, 60))
    harness.code(f"pattern = DNA({motif!r}).to_regex(within_capture=True)", f"print(pattern.pattern, [m.group(1) for m in pattern.finditer({text!r})])", imports=["from skbio import DNA"])
    pattern = DNA(motif).to_regex(within_capture=True)
    choices = [DEGENERATE["DNA"].get(c, c) if isinstance(DEGENERATE.get("DNA"), dict) else "".join(sorted(DNA.degenerate_map.get(c, {c}))) for c in motif]
    places = [i for i in range(len(text) - len(motif) + 1) if all(text[i + j] in c for j, c in enumerate(choices))]
    found = [i for i in range(len(text)) if pattern.match(text, i)]
    exact(found, places, "The pattern of a sequence matches other places", "to_regex: places", WHY)
    exact(re.compile(pattern).groups, 1, "The pattern has no capture group", "to_regex: group", WHY)


def mode_keep(p, gen):
    texts = [sequence(gen, p.int(4, 14)) for _ in range(p.int(3, 5))]
    harness.note("sequences", texts)
    one = pair_align(texts[0], texts[1], sub_score=(1, -1), gap_cost=p.pick([2, (3, 1)]), keep_matrices=True)
    harness.check(len(one.matrices) > 0 and one.matrices[0].shape == (len(texts[0]) + 1, len(texts[1]) + 1), "The kept matrix has another size than the sequences", check="pair_align: kept matrix", expected=(len(texts[0]) + 1, len(texts[1]) + 1), got=[m.shape for m in one.matrices], why=WHY)
    plain, kept = multi_align([DNA(x) for x in texts]), multi_align([DNA(x) for x in texts], keep_distmat=True)
    exact(np.asarray(kept.path.to_bits()).tolist(), np.asarray(plain.path.to_bits()).tolist(), "Keeping the distances changes the alignment", "multi_align: kept distances", WHY)
    exact(kept.distmat.shape, (len(texts), len(texts)), "The kept distance matrix has another size", "multi_align: distance matrix", WHY)


MODES = ["dispersion", "missing", "formats", "gaps", "rows", "codes", "pattern", "keep"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
