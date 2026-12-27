#!/usr/bin/env python3
"""Fuzz that arrays taken from a view of an AnnData object work in pandas and NumPy like any other array.

``adata[cells].obsm["X_umap"][:, 0]`` is an array with a class of its own. Each input takes such a piece from a
view (matrix, layers, annotation arrays, pairwise arrays), gives it to a common pandas or NumPy function, and compares
the result with the one for a plain array with the same values.
"""

import warnings

import numpy as np
import pandas as pd

from biofuzz import harness

with harness.instrumented_imports("anndata"):
    import anndata as ad

warnings.filterwarnings("ignore")
WHY = "Taking some cells and putting one of their columns in a table is everyday work. The values get lost without an error."
IMPORTS = ["import anndata as ad", "import numpy as np", "import pandas as pd"]
COLUMNS = ["view.X[:, 0]", "view.layers['scaled'][:, 1]", "view.obsm['X_umap'][:, 0]", "view.obsp['distances'][:, 0]"]
TABLES = ["view.X", "view.layers['scaled']", "view.obsm['X_umap']"]
# Each use of a column: the lines that end by binding `found`.
STORE = ["table = pd.DataFrame(index=view.obs_names)\ntable['value'] = values\nfound = table['value']",
         "table = pd.DataFrame(index=view.obs_names).assign(value=values)\nfound = table['value']",
         "table = view.obs.copy()\ntable['value'] = values\nfound = table['value']",
         "table = view.obs.copy()\ntable.insert(0, 'value', values)\nfound = table['value']",
         "table = view.obs.copy()\ntable.loc[:, 'value'] = values\nfound = table['value']"]
USE = ["found = pd.Series(values, index=view.obs_names)", "found = pd.DataFrame({'value': values}, index=view.obs_names)['value']", "found = np.concatenate([values, values])", "found = np.where(values > 1, values, 0)",
       "found = pd.Series(np.arange(len(values))).groupby(np.round(values)).sum()", "found = np.argsort(values, kind='stable')", "found = pd.cut(values, [-1, 1, 5, 1000], labels=False)", "found = np.unique(np.round(values))",
       "found = pd.Series(range(5000)).isin(values)"]
WHOLE = ["found = pd.DataFrame(values, index=view.obs_names)", "found = np.vstack([values, values])", "found = np.corrcoef(values)", "found = values - values.mean(axis=0)", "found = values @ values.T", "found = np.median(values, axis=1)"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    kind = p.pick(["store", "store", "use", "whole"])
    n, m = p.int(5, 9), p.int(3, 5)
    cells = sorted({p.int(0, n - 1) for _ in range(6)} | {1, 3})
    seed = p.int(0, 999)
    source = p.pick(TABLES if kind == "whole" else COLUMNS)
    use = p.pick({"store": STORE, "use": USE, "whole": WHOLE}[kind])
    selector = p.pick([f"{cells}", f"np.isin(np.arange({n}), {cells})", f"[f'cell_{{i}}' for i in {cells}]"])
    lines = [f"rng = np.random.default_rng({seed})", f"adata = ad.AnnData(rng.random(({n}, {m})) * 5)", f"adata.obs_names = [f'cell_{{i}}' for i in range({n})]", f"adata.obs['batch'] = ['a', 'b'] * {n // 2} + ['a'] * {n % 2}",
             "adata.layers['scaled'] = adata.X * 2", f"adata.obsm['X_umap'] = rng.random(({n}, 2)) * 9", f"adata.obsp['distances'] = rng.random(({n}, {n}))", f"view = adata[{selector}]"]
    harness.feature("values", source.split("[")[0], use.split("\n")[-2] if "\n" in use else use)
    harness.code(*lines, f"values = {source}", *use.split("\n"), "found = np.asarray(found).tolist()", "print(found)", imports=IMPORTS)
    space = {"ad": ad, "np": np, "pd": pd}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    results = []
    for text in (f"np.array({source})", source):
        exec(f"values = {text}\n{use}", space)  # noqa: S102 -- one of the lists above
        results.append(np.asarray(space["found"]).tolist())
    want, found = results
    same = np.shape(want) == np.shape(found) and np.allclose(np.asarray(want, float), np.asarray(found, float), equal_nan=True)
    harness.check(same, "A column of a view becomes NaN when it is stored in a pandas table" if kind == "store" else "An array of a view gives another result than a plain array with the same values",
                  check="values of a view: stored in a table" if kind == "store" else "values of a view", expected=want, got=found, why=WHY, priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=25))
