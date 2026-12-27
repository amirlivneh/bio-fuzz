#!/usr/bin/env python3
"""Fuzz scikit-bio with numbers as names of samples, features and groups, such as the default index of pandas.

Each input runs one step twice: with a table whose rows, columns and groups have text as names, and with the same table
with numbers as names. The names carry no meaning, so the values must be the same.
"""

import io
import warnings

import numpy as np
import pandas as pd

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import skbio
    from skbio.diversity import alpha_diversity, beta_diversity
    from skbio.stats import composition, distance, ordination
    from skbio.tree import nj, upgma

warnings.filterwarnings("ignore")
IMPORTS = ["import io", "import numpy as np", "import pandas as pd", "import skbio", "from skbio.diversity import alpha_diversity, beta_diversity",
           "from skbio.stats import composition, distance, ordination", "from skbio.tree import nj, upgma"]
WHY = "A pandas table has numbers as row names by default. A valid table stops the analysis or gives other values."
MATRIX = "matrix = beta_diversity('braycurtis', table)"
SAVE = "\ntext = io.StringIO()\n{}.write(text)\ntext.seek(0)"
# name of the check, code before ``value``, code for ``value``
STEPS = [
    ("save a distance matrix or its tree", MATRIX + SAVE.format("matrix"), "skbio.DistanceMatrix.read(text).data"),
    ("save a distance matrix or its tree", MATRIX + "\ntree = {tree}(matrix)" + SAVE.format("tree"), "sorted(node.length or 0 for node in skbio.TreeNode.read(text).tips())"),
    ("save an ordination", MATRIX + "\nresult = ordination.pcoa(matrix, dimensions=3)" + SAVE.format("result"), "skbio.OrdinationResults.read(text).samples.abs()"),
    ("beta_diversity", MATRIX, "matrix.data"),
    ("filter", MATRIX, "matrix.filter(list(table.index[2:6])).data"),
    ("to_data_frame", MATRIX, "matrix.to_data_frame().loc[table.index[::-1], table.index]"),
    ("alpha_diversity", "", "alpha_diversity('shannon', table).loc[table.index[::-1]]"),
    ("group tests", MATRIX, "distance.{test}(matrix, groups.to_frame('group'), 'group', permutations=0)['test statistic']"),
    ("mantel", MATRIX, "distance.mantel(matrix, beta_diversity('euclidean', table), permutations=0)[0]"),
    ("bioenv", MATRIX, "distance.bioenv(matrix, table.iloc[:, :3].astype(float).set_axis(['x', 'y', 'z'], axis=1))['correlation']"),
    ("ancom", "", "composition.ancom(table + 1, groups)[0]['W']"),
    ("dirmult_ttest", "", "composition.dirmult_ttest(table + 1, groups, groups.iloc[1], groups.iloc[0], draws=4, seed=0)['T-statistic']"),
    ("rda", "", "ordination.rda(table.astype(float), table.iloc[:, :2].astype(float)).samples.abs()"),
]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    name, before, value = p.pick(STEPS)
    size, seed = p.int(8, 20), p.int(0, 999)
    fill = {"tree": p.pick(["nj", "upgma"]), "test": p.pick(["permanova", "anosim", "permdisp"])}
    if fill["test"] == "permdisp" and name == "group tests":
        size = max(size, 12)  # permdisp needs more samples than its 10 dimensions
    first = p.pick([0, 1, 100])
    harness.feature("names", name, fill["tree"] if "{tree}" in before else "", fill["test"] if "group" in name else "")
    values, code = [], []
    for kind in ("text", "numbers"):
        rows = f"[f's{{i}}' for i in range({size})]" if kind == "text" else f"range({first}, {first + size})"
        columns = "[f'f{i}' for i in range(6)]" if kind == "text" else "range(6)"
        code = [
            f"rng = np.random.default_rng({seed})", f"table = pd.DataFrame(rng.poisson(5, ({size}, 6)) + 1, index={rows}, columns={columns})",
            f"groups = pd.Series({['a', 'b'] if kind == 'text' else [1, 2]} * {size}, dtype={"object" if kind == "text" else "int"})[:{size}].set_axis(table.index)", *before.format(**fill).splitlines(), f"value = {value.format(**fill)}",
        ]
        space = {"io": io, "np": np, "pd": pd, "skbio": skbio, "alpha_diversity": alpha_diversity, "beta_diversity": beta_diversity, "composition": composition, "distance": distance, "ordination": ordination, "nj": nj, "upgma": upgma}
        try:
            exec("\n".join(code), space)  # noqa: S102 -- source from the lines above
        except Exception as e:  # noqa: BLE001 -- a step that works for text has to work for numbers
            if kind == "text":
                raise
            harness.code(*code, imports=IMPORTS)
            harness.check(False, f"{name} fails when the samples have numbers as names", check=f"number names: {name}", expected="the values for samples named by text", got=repr(e)[:200], why=WHY, priority=harness.MID)
        values.append(np.asarray(space["value"], dtype=float))
    harness.code(*code, "print(value)", imports=IMPORTS)
    a, b = values
    harness.check(a.shape == b.shape and np.allclose(a, b, rtol=1e-4, atol=1e-6, equal_nan=True), f"{name} gives other values when the samples have numbers as names", check=f"number names: {name}", expected=a.ravel()[:6].tolist(), got=b.ravel()[:6].tolist(), why=WHY, priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(STEPS), per=8))
