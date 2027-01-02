#!/usr/bin/env python3
"""Fuzz scikit-bio's ``DistanceMatrix`` and ``PairwiseMatrix``: selection, order, storage and files.

Each input is a matrix of 3 to 12 objects, stored in full or as one triangle ("condensed"). A plain NumPy array is the reference.
Checks:

1. Filtering, permuting, renaming, transposing and copying give the values that NumPy indexing gives.
2. ``between``, ``within``, ``to_series``, ``to_data_frame`` and ``condensed_form`` name the right pair for each value.
3. A matrix built from objects and a function has the function's values.
4. The full and the condensed storage behave the same.
5. A matrix written as text (delimited or PHYLIP, both layouts) and read again is the same.
"""

import io

import numpy as np
from scipy.spatial.distance import squareform
from skgen import equal, exact, ids, rng, text

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import DistanceMatrix
    from skbio.stats.distance import PairwiseMatrix, SymmetricMatrix

IMPORTS = ["import io", "import numpy as np", "from skbio import DistanceMatrix", "from skbio.stats.distance import PairwiseMatrix, SymmetricMatrix"]
WHY = "The names tell which samples a distance belongs to. A value under another name gives a wrong result everywhere after it."


def draw(p, gen, kinds=("DistanceMatrix", "DistanceMatrix", "DistanceMatrix", "PairwiseMatrix", "SymmetricMatrix")):
    kind = p.pick(list(kinds))
    n = p.int(3, 12)
    digits = p.pick([2, 6, 15])
    data = np.round(gen.random((n, n)) * p.pick([1, 100]), digits)
    if kind != "PairwiseMatrix":
        data = np.triu(data) + np.triu(data, 1).T
    if kind == "DistanceMatrix":
        np.fill_diagonal(data, 0)
    names = [str(x) for x in gen.permutation(ids(n, p.pick(["s", "sample.", "S_"])))]
    options = {}
    if kind != "PairwiseMatrix":
        options["condensed"] = harness.setting("condensed", p.bool(), False)
    extra = "".join(f", {k}={v!r}" for k, v in options.items())
    harness.code(f"dm = {kind}({text(data)}, {names!r}{extra})", imports=IMPORTS)
    cls = {"DistanceMatrix": DistanceMatrix, "PairwiseMatrix": PairwiseMatrix, "SymmetricMatrix": SymmetricMatrix}[kind]
    return cls(data.copy(), names, **options), data, names


def full(m):
    return np.asarray(m.redundant_form())


def select(p, gen):
    dm, data, names = draw(p, gen)
    n = len(names)
    pick = gen.permutation(n)[: p.int(1, n)]
    chosen = [names[i] for i in pick]
    harness.code(f"part = dm.filter({chosen!r})", "print(part.ids, part.redundant_form().tolist())")
    part = dm.filter(chosen)
    exact(list(part.ids), chosen, "filter gives other names or another order", "matrix filter: names", WHY)
    equal(full(part), data[np.ix_(pick, pick)], "filter gives other values than indexing", "matrix filter: values", WHY)
    asked = [*chosen, "absent"]
    harness.code(f"part = dm.filter({asked!r}, strict=False)", "print(part.redundant_form().tolist())")
    equal(full(dm.filter(asked, strict=False)), data[np.ix_(pick, pick)], "filter(strict=False) gives other values than indexing", "matrix filter: not strict", WHY)
    harness.code("print(dm.T.redundant_form().tolist())", f"print(dm[{chosen[0]!r}].tolist(), dm[{chosen[0]!r}, {names[0]!r}])")
    equal(full(dm.T), data.T, "the transposed matrix has other values", "matrix transpose", WHY)
    equal(dm[chosen[0]], data[pick[0]], "indexing by name gives another row", "matrix index: row", WHY)
    equal(float(dm[chosen[0], names[0]]), float(data[pick[0], 0]), "indexing by two names gives another value", "matrix index: value", WHY)
    equal(full(dm), data, "a selection changed the matrix itself", "matrix unchanged", WHY)
    harness.check(dm.copy() == dm, "a copy is not equal to the matrix", check="matrix copy", expected=True, got=False, why=WHY)


def reorder(p, gen):
    dm, data, names = draw(p, gen, ("DistanceMatrix", "SymmetricMatrix"))
    seed = p.int(0, 999)
    order = np.random.default_rng(seed).permutation(len(names))
    want = data[np.ix_(order, order)]
    harness.code(f"order = np.random.default_rng({seed}).permutation({len(names)})", f"print(order.tolist(), dm.permute(seed={seed}).redundant_form().tolist())")
    moved = dm.permute(seed=seed)
    equal(full(moved), want, "permute does not move rows and columns together", "matrix permute", WHY)
    exact(list(moved.ids), names, "permute also moves the names", "matrix permute: names", WHY)
    harness.code(f"print(dm.permute(condensed=True, seed={seed}).tolist())")
    equal(dm.permute(condensed=True, seed=seed), want[np.triu_indices(len(names), 1)], "permute(condensed=True) differs from the permuted matrix", "matrix permute: condensed", WHY)
    new = {name: f"new_{i}" for i, name in enumerate(names)}
    some = dict(list(new.items())[: p.int(1, len(names))])
    harness.code(f"dm.rename({some!r}, strict=False)", "print(dm.ids)")
    dm.rename(some, strict=False)
    exact(list(dm.ids), [some.get(x, x) for x in names], "rename gives other names", "matrix rename", WHY)
    equal(float(dm[dm.ids[0], dm.ids[-1]]), float(data[0, -1]), "a value is not found under its new name", "matrix rename: values", WHY)


def pairs(p, gen):
    dm, data, names = draw(p, gen, ("DistanceMatrix", "DistanceMatrix", "PairwiseMatrix"))
    at = {x: i for i, x in enumerate(names)}
    order = [names[int(i)] for i in gen.permutation(len(names))]
    cut = p.int(1, len(names) - 1)
    a, b = order[:cut], order[cut:]

    def rows(frame):
        return [(i, j, float(v)) for i, j, v in frame.values.tolist()]

    harness.code(f"print(dm.between({a!r}, {b!r}).values.tolist())", f"print(dm.within({a!r}).values.tolist())")
    exact(sorted(rows(dm.between(a, b))), sorted((x, y, float(data[at[x], at[y]])) for x in a for y in b), "between gives other values for the pairs", "matrix between", WHY)
    exact(sorted(rows(dm.within(a))), sorted((x, y, float(data[at[x], at[y]])) for x in a for y in a), "within gives other values for the pairs", "matrix within", WHY)
    harness.code("print(dm.to_data_frame().to_dict())")
    frame = dm.to_data_frame()
    exact((list(frame.index), list(frame.columns)), (names, names), "to_data_frame gives other names", "matrix to_data_frame: names", WHY)
    equal(frame.to_numpy(), data, "to_data_frame gives other values", "matrix to_data_frame", WHY)
    if isinstance(dm, DistanceMatrix):
        harness.code("print(list(dm.to_series().items()))", "print(dm.condensed_form().tolist())")
        want = [((names[i], names[j]), float(data[i, j])) for i in range(len(names)) for j in range(i + 1, len(names))]
        exact([(tuple(k), float(v)) for k, v in dm.to_series().items()], want, "to_series gives other values for the pairs", "matrix to_series", WHY)
        equal(dm.condensed_form(), squareform(data), "condensed_form differs from SciPy", "matrix condensed_form", WHY)


def rebuilt(p, gen):
    """A matrix built from another matrix, with other names or another diagonal"""
    old, data, names = draw(p, gen)
    triangle = bool(np.allclose(data, data.T))
    kinds = {"PairwiseMatrix": PairwiseMatrix}
    if triangle:
        kinds["SymmetricMatrix"] = SymmetricMatrix
        if not np.diag(data).any():
            kinds["DistanceMatrix"] = DistanceMatrix
    kind = p.pick(list(kinds))
    options, want = {}, data.copy()
    if p.bool():
        names = [f"new{i}" for i in range(len(names))]
        options["ids"] = names
    if kind != "PairwiseMatrix":
        options["condensed"] = harness.setting("condensed", p.bool(), False)
        if kind == "SymmetricMatrix" and getattr(old, "_flags", {}).get("CONDENSED") and p.bool():  # refused for a full matrix
            value = np.round(gen.random(len(names)), 3)
            options["diagonal"] = value
            np.fill_diagonal(want, value)
    harness.setting("built from", type(old).__name__, None)
    extra = "".join(f", {k}={text(v) if k == 'diagonal' else repr(v)}" for k, v in options.items())
    harness.code(f"new = {kind}(dm{extra})", "print(new.ids, new.redundant_form().tolist())")
    new = kinds[kind](old, **options)
    exact(list(new.ids), names, f"{kind} of another matrix has other names", "matrix of another matrix: names", WHY)
    equal(full(new), want, f"{kind} of another matrix has other values", "matrix of another matrix", WHY)


def _gap(a, b):
    return abs(a - b)


def _ratio(a, b):
    return a / b


def build(p, gen):
    values = np.round(gen.uniform(1, 50, p.int(3, 10)), 3).tolist()
    names = ids(len(values))
    if p.bool():
        options = {"condensed": harness.setting("condensed", p.bool(), False), "validate": harness.setting("validate", p.bool(), True)}
        harness.code(f"dm = DistanceMatrix.from_iterable({values!r}, metric=lambda a, b: abs(a - b), keys={names!r}, {', '.join(f'{k}={v!r}' for k, v in options.items())})", "print(dm.redundant_form().tolist())", imports=IMPORTS)
        dm, metric = DistanceMatrix.from_iterable(values, metric=_gap, keys=names, **options), _gap
    else:
        harness.code(f"dm = PairwiseMatrix.from_iterable({values!r}, metric=lambda a, b: a / b, keys={names!r})", "print(dm.redundant_form().tolist())", imports=IMPORTS)
        dm, metric = PairwiseMatrix.from_iterable(values, metric=_ratio, keys=names), _ratio
    equal(full(dm), [[metric(a, b) for b in values] for a in values], "from_iterable gives other values than the function", "matrix from_iterable", WHY)
    exact(list(dm.ids), names, "from_iterable gives other names", "matrix from_iterable: names", WHY)


def files(p, gen):
    fmt = p.pick(["lsmat", "lsmat", "phylip_dm", "phylip_dm"])
    dm, data, names = draw(p, gen, ("DistanceMatrix",) if fmt == "phylip_dm" else ("DistanceMatrix", "PairwiseMatrix", "SymmetricMatrix"))
    write, read = {}, {}
    if fmt == "lsmat":
        write["delimiter"] = harness.setting("delimiter", p.pick(["\t", ",", ";"]), "\t")
    else:
        write["layout"] = harness.setting("layout", p.pick(["lower", "square"]), "lower")
    if p.bool():
        read = {"format": fmt, **write}
    cls = type(dm)
    harness.code("out = io.StringIO()", f"dm.write(out, format={fmt!r}, {', '.join(f'{k}={v!r}' for k, v in write.items())})", "out.seek(0)",
                 f"again = {cls.__name__}.read(out{''.join(f', {k}={v!r}' for k, v in read.items())})", "print(again.ids, again.redundant_form().tolist())")
    out = io.StringIO()
    dm.write(out, format=fmt, **write)
    out.seek(0)
    again = cls.read(out, **read)
    exact(list(again.ids), names, f"a matrix written as {fmt} and read again has other names", f"{fmt}: names", WHY)
    equal(full(again), data, f"a matrix written as {fmt} and read again has other values", f"{fmt}: values", WHY, rtol=1e-9)


MODES = [select, select, reorder, pairs, build, files, files, rebuilt]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
