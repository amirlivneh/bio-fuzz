#!/usr/bin/env python3
"""Fuzz Scanpy with cell annotations in pandas' nullable types.

``DataFrame.convert_dtypes()`` gives ``Int64``, ``Float64`` and ``boolean`` columns, and anndata reads ``Int64`` and
``boolean`` columns back from its own files. Such a column without missing values holds the same data as an ordinary column,
so masks, covariates, groups and colors must give the same result.
"""

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing()
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

import anndata as ad  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
IMPORTS = ["import numpy as np", "import pandas as pd", "import scipy.sparse as sp", "import anndata as ad", "import scanpy as sc"]
PLOT_IMPORTS = [*IMPORTS, "import matplotlib.pyplot as plt"]
SCATTER = "(plt.gcf().canvas.draw(), plt.gcf().axes[0].collections[0].get_facecolor())[1]"
DOTS = "np.concatenate([np.ravel(c.get_array()) for x in plt.gcf().axes for c in x.collections if c.get_array() is not None]).astype(float)"
# name: (the statements that use `cells`, the expression of the result, whether it needs matplotlib)
CALLS = {
    "combat": (["sc.pp.combat(cells, key='site', covariates=['{number}'])"], "cells.X", False),
    "combat by flag": (["sc.pp.combat(cells, key='treated')"], "cells.X", False),
    "regress_out": (["sc.pp.regress_out(cells, ['{number}'])"], "cells.X", False),
    "scale": (["sc.pp.scale(cells, mask_obs='treated')"], "cells.X", False),
    "obs_df": (["frame = sc.get.obs_df(cells, ['{number}', 'treated', 'g1'])"], "frame.to_numpy(dtype=float)", False),
    "morans_i": (["graph = sp.csr_matrix(np.eye(len(cells), k=1) + np.eye(len(cells), k=-1))", "score = sc.metrics.morans_i(graph, cells.obs['{number}'])"], "np.atleast_1d(score)", False),
    "aggregate": (["groups = sc.get.aggregate(cells, 'treated', 'mean')"], "groups.layers['mean']", False),
    "embedding by number": (["cells.obsm['X_pca'] = cells.X[:, :2]", "sc.pl.pca(cells, color='{number}', show=False)"], SCATTER, True),
    "embedding by flag": (["cells.obsm['X_pca'] = cells.X[:, :2]", "sc.pl.pca(cells, color='treated', show=False)"], SCATTER, True),
    "embedding with mask": (["cells.obsm['X_pca'] = cells.X[:, :2]", "sc.pl.pca(cells, color='g1', mask_obs='treated', show=False)"], SCATTER, True),
    "dotplot": (["sc.pl.dotplot(cells, ['g0', 'g1'], groupby='treated', show=False)"], DOTS, True),
    "scatter": (["sc.pl.scatter(cells, 'age', 'g1', color='{number}', show=False)"], DOTS, True),
}
CHECKS = {"combat by flag": "combat"}
WHY = "The types come from pandas and from anndata's own files, so users meet them without a choice."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    name = p.pick(list(CALLS))
    number, n, genes, seed = p.pick(["age", "purity"]), 2 * p.int(10, 30), p.int(4, 10), p.int(0, 999)
    calls, result, plot = CALLS[name]
    setup = [
        f"rng = np.random.default_rng({seed})",
        f"X = np.log1p(rng.poisson(3, ({n}, {genes}))).astype('float32')",
        f"obs = pd.DataFrame({{'age': rng.integers(20, 80, {n}), 'purity': rng.random({n}), 'treated': np.arange({n}) % 3 == 0, 'site': pd.Categorical(np.arange({n}) % 2 * 1)}}, index=[f'c{{i}}' for i in range({n})])",
        "obs['site'] = obs['site'].cat.rename_categories(['north', 'south'])",
        f"var = pd.DataFrame(index=[f'g{{i}}' for i in range({genes})])",
        "nullable = obs.astype({'age': 'Int64', 'purity': 'Float64', 'treated': 'boolean'})",
    ]
    calls = [line.format(number=number) for line in calls]
    harness.feature("nullable columns", name, number)
    harness.note("function", name)
    space = {"np": np, "pd": pd, "sp": sp, "ad": ad, "sc": sc, "plt": plt}
    exec("\n".join(setup), space)  # noqa: S102 -- source from the lines above
    out = {}
    check = f"nullable columns: {CHECKS.get(name, name)}"
    for table in ("obs", "nullable"):
        lines = [f"cells = ad.AnnData(X.copy(), obs={table}, var=var)", *calls, f"{'expected' if table == 'obs' else 'result'} = {result}"]
        if plot:
            lines.insert(0, "plt.close('all')")
        if table == "obs":
            harness.code(*setup, *lines, imports=PLOT_IMPORTS if plot else IMPORTS)
            exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
        else:
            harness.code(*lines)
            try:
                exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
            except Exception as e:  # noqa: BLE001 -- the same call worked with ordinary columns
                harness.check(False, f"{name} fails when the cell annotations have pandas' nullable types", check=check, expected="the result for ordinary columns", got=repr(e)[:200], why=WHY, priority=harness.MID)
        out[table] = np.asarray(space["expected" if table == "obs" else "result"], dtype=float)
    plt.close("all")
    same = out["obs"].shape == out["nullable"].shape and np.allclose(out["obs"], out["nullable"], rtol=1e-4, atol=1e-4, equal_nan=True)
    harness.check(same, f"{name} gives another result when the cell annotations have pandas' nullable types", check=f"{check} result", expected=out["obs"].ravel()[:8].tolist(), got=out["nullable"].ravel()[:8].tolist(), why=WHY, priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(CALLS), per=6))
