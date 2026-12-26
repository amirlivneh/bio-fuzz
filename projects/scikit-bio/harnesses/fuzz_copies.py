#!/usr/bin/env python3
"""Fuzz that scikit-bio objects survive ``pickle`` and ``copy``.

Every parallel run (``multiprocessing``, ``joblib``, Dask) sends its objects through ``pickle``. Each input builds a
distance matrix, an ordination, a tree, a table of sample metadata, a sequence or an alignment, may save it to a
file or give a sequence annotated features first, and compares the pickled or copied object with the original.
"""

import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import DNA, RNA, DistanceMatrix, Protein, SampleMetadata, TabularMSA, TreeNode
    from skbio.stats.ordination import pcoa

warnings.filterwarnings("ignore")
IMPORTS = ["import copy", "import io", "import pickle", "import numpy as np", "import pandas as pd", "from skbio import DNA, RNA, DistanceMatrix, Protein, SampleMetadata, TabularMSA, TreeNode", "from skbio.stats.ordination import pcoa"]
WAYS = ["pickle.loads(pickle.dumps(item))", "copy.copy(item)", "copy.deepcopy(item)"]
WHY = "A parallel run pickles its arguments and results. It stops here, or works with other data."


def table(item) -> list:
    """What an object holds, as plain values."""
    kind = type(item).__name__
    if kind == "DistanceMatrix":
        return [list(item.ids), np.round(item.data, 6).tolist()]
    if kind == "OrdinationResults":
        return [np.round(item.samples.to_numpy(), 6).tolist(), list(item.samples.index)]
    if kind == "TreeNode":
        return [str(item)]
    if kind == "SampleMetadata":
        return [item.to_dataframe().to_csv()]
    if kind == "TabularMSA":
        return [[str(row) for row in item], [str(x) for x in item.index]]
    features = sorted((list(map(list, i.bounds)), sorted(i.metadata.items())) for i in item.interval_metadata.query()) if item.has_interval_metadata() else []
    return [str(item), sorted(item.metadata.items()) if item.has_metadata() else [], features]


def build(p, gen, kind):
    """Source code of one object."""
    n = p.int(3, 6)
    names = [f"s{i}" for i in range(n)]
    points = np.round(gen.random((n, 3)), 2)
    distances = np.abs(points[:, None] - points[None]).sum(-1).round(3).tolist()
    letters = {"DNA": "ACGT", "RNA": "ACGU", "Protein": "ACDEFGHIKLMNPQRSTVWY"}
    if kind == "matrix":
        return f"DistanceMatrix(np.array({distances}), {names})", ""
    if kind == "ordination":
        return f"pcoa(DistanceMatrix(np.array({distances}), {names}), dimensions=2)", ""
    if kind == "tree":
        text = names[0]
        for name in names[1:]:
            text = f"({text}:{p.int(1, 9)},{name}:{p.int(1, 9)})"
        return f"TreeNode.read([{text + ';'!r}])", "newick"
    if kind == "metadata":
        return f"SampleMetadata(pd.DataFrame({{'depth': {gen.integers(1, 99, n).astype(float).tolist()}}}, index=pd.Index({names}, name='id')))", ""
    name = p.pick(list(letters))
    rows = ["".join(gen.choice(list(letters[name]), 12)) for _ in range(n)]
    if kind == "alignment":
        return f"TabularMSA([{', '.join(f'{name}({r!r})' for r in rows)}], index={names})", "fasta"
    return f"{name}({rows[0]!r}, metadata={{'id': 's0'}})", "fasta"


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gen = np.random.default_rng(p.int(0, 65535))
    kind = p.pick(["matrix", "ordination", "tree", "metadata", "sequence", "sequence", "alignment"])
    source, form = build(p, gen, kind)
    way = p.pick(WAYS)
    # str() of a tree writes it too, so a tree always counts as written.
    before = p.pick({"sequence": ["", "save", "feature"], "tree": ["save"], "metadata": [""]}.get(kind, ["", "save"]))
    lines = [f"item = {source}"]
    if before == "feature":
        start = p.int(0, 8)
        lines.append(f"item.interval_metadata.add([({start}, {start + p.int(1, 4)})], metadata={{'gene': 'abc'}})")
    elif before == "save":
        lines.append(f"item.write(io.StringIO(){f', format={form!r}' if form else ''})")
    harness.feature("copy", kind, way.split("(")[0], before)
    harness.code(*lines, f"other = {way}", "print(other)", imports=IMPORTS)
    names = {}
    exec("\n".join([*IMPORTS, *lines]), names)  # noqa: S102 -- source from build above
    want = table(names["item"])
    label = {"": "a new object", "save": "after a write", "feature": "with features"}[before]
    try:
        found = table(eval(way, names))  # noqa: S307 -- one of WAYS
    except (AttributeError, TypeError) as e:
        found = f"{type(e).__name__}: {e}"
    harness.check(want == found, f"{way.split('(')[0]} fails or changes the object ({label})", check=f"copies: {way.split('.')[0]}, {label}", expected=want, got=found, why=WHY, priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(7, per=20))
