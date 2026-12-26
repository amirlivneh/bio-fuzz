#!/usr/bin/env python3
"""Fuzz Scanpy with the forms in which a count matrix arrives: whole numbers or floats, dense or sparse.

Raw counts are int64 or int32 after a merge, float32 from ``read_10x_h5``, and sparse as ``csr_matrix``,
``csc_matrix`` or the newer ``csr_array``. The result must not depend on it.

1. ``chunked``: ``log1p`` and ``sqrt`` with ``chunked=True`` vs NumPy, also for whole-number counts.
2. ``root``: ``dpt`` with the expression of the root cell (``xroot``) equals ``dpt`` with its index (``iroot``).
3. ``forms``: preprocessing and marker gene functions for each form vs the same counts as dense float64.
"""

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
WHY = "The counts are the same in every form of the matrix, so the result must be the same."
IMPORTS = ["import numpy as np", "import pandas as pd", "import scanpy as sc", "import scipy.sparse as sp"]
FORMS = ["np.array(counts, dtype=np.int64)", "np.array(counts, dtype=np.int32)", "np.array(counts, dtype=np.float32)", "sp.csr_matrix(counts, dtype=np.float32)", "sp.csr_matrix(counts, dtype=np.int64)",
         "sp.csc_matrix(counts, dtype=np.float64)", "sp.csr_array(counts, dtype=np.float64)", "sp.csc_array(counts, dtype=np.float32)"]


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def table(gen, cells, genes) -> np.ndarray:
    counts = gen.negative_binomial(2, 0.3, (cells, genes))
    counts[: cells // 2, : genes // 3] *= 3  # marker genes of the first group
    counts[:, 0] += 1  # no empty cell
    counts[0] += 1  # no empty gene
    return counts


def dense(x) -> np.ndarray:
    return np.asarray(x.toarray() if sp.issparse(x) else x, dtype=float)


def mode_chunked(p, gen):
    counts = table(gen, p.int(4, 12), p.int(3, 6))
    form, size = p.pick(FORMS), p.int(2, 6)
    name, base = p.pick([("log1p", None), ("log1p", 2), ("sqrt", None)])
    option = f", base={base}" if base else ""
    want = np.sqrt(counts) if name == "sqrt" else np.log1p(counts) / (np.log(base) if base else 1)
    harness.code(f"counts = np.array({counts.tolist()})", f"adata = sc.AnnData({form})", f"sc.pp.{name}(adata, chunked=True, chunk_size={size}{option})",
                 "found = (adata.X.toarray() if sp.issparse(adata.X) else adata.X).tolist()", "print(found)", imports=IMPORTS)
    adata = sc.AnnData(eval(form))  # noqa: S307 -- one of FORMS
    getattr(sc.pp, name)(adata, chunked=True, chunk_size=size, **({"base": base} if base else {}))
    found = dense(adata.X)
    harness.check(np.allclose(want, found, rtol=1e-4, atol=1e-5), f"{name} with chunked=True cuts the values of whole-number counts to whole numbers", check="chunked: whole-number counts", expected=want.tolist(), got=found.tolist(),
                  why="chunked=True only saves memory. Without it the values are right. Every later step works on data that lost most of its information.")


def mode_root(p, gen):
    cells = p.int(20, 30)
    counts = np.log1p(table(gen, cells, 8)).round(3)
    form, root = p.pick(["np.array(counts)", "sp.csr_matrix(counts)", "sp.csc_matrix(counts)", "sp.csr_array(counts)"]), p.int(0, cells - 1)
    harness.code(f"counts = np.array({counts.tolist()})", "def pseudotime(key, value):", f"    adata = sc.AnnData({form})", "    sc.pp.neighbors(adata, n_neighbors=8, use_rep='X')", "    sc.tl.diffmap(adata, n_comps=6)", "    adata.uns[key] = value",
                 "    sc.tl.dpt(adata, n_dcs=6)", "    return adata.obs['dpt_pseudotime'].tolist()", f"want = pseudotime('iroot', {root})", f"found = pseudotime('xroot', counts[{root}])", "print(found)", imports=IMPORTS)
    results = []
    for key, value in (("iroot", root), ("xroot", counts[root])):
        adata = sc.AnnData(eval(form))  # noqa: S307
        sc.pp.neighbors(adata, n_neighbors=8, use_rep="X")
        sc.tl.diffmap(adata, n_comps=6)
        adata.uns[key] = value
        sc.tl.dpt(adata, n_dcs=6)
        results.append(adata.obs["dpt_pseudotime"].to_numpy(dtype=float))
    want, found = results
    same = np.array_equal(np.isfinite(want), np.isfinite(found)) and np.allclose(want[np.isfinite(want)], found[np.isfinite(want)], atol=1e-3)
    harness.check(same, "dpt with the expression of the root cell gives another pseudotime than with its index", check="dpt: xroot", expected=want.tolist(), got=found.tolist(), why=WHY)


STEPS = {
    "normalize_total": ("sc.pp.normalize_total(adata, target_sum=100)", "adata.X"),
    "normalize_total, highly expressed": ("sc.pp.normalize_total(adata, target_sum=100, exclude_highly_expressed=True, max_fraction=0.3)", "adata.X"),
    "log1p": ("sc.pp.log1p(adata)", "adata.X"),
    "qc metrics": ("sc.pp.calculate_qc_metrics(adata, percent_top=[3], inplace=True)", "np.hstack([adata.obs[['total_counts', 'n_genes_by_counts', 'pct_counts_in_top_3_genes']], adata.var[['mean_counts', 'pct_dropout_by_counts']].T.to_numpy().repeat(len(adata) // 2 + 1, 0)[:len(adata)]])"),
    "scale": ("sc.pp.scale(adata, zero_center=False)", "adata.X"),
    "scale, centered": ("sc.pp.scale(adata, max_value=2)", "adata.X"),
    "regress_out": ("adata.obs['depth'] = counts.sum(1).astype(float)\nsc.pp.regress_out(adata, 'depth')", "adata.X"),
    "Pearson residuals": ("sc.experimental.pp.normalize_pearson_residuals(adata)", "adata.X"),
    "variable genes": ("sc.experimental.pp.highly_variable_genes(adata, n_top_genes=3)", "adata.var[['residual_variances', 'means']]"),
    "aggregate": ("groups = sc.get.aggregate(adata, 'group', ['mean', 'var', 'sum', 'count_nonzero'])", "sp.hstack([sp.csr_matrix(groups.layers[k]) for k in ('mean', 'var', 'sum', 'count_nonzero')]).toarray()"),
    "marker genes": ("sc.pp.log1p(adata)\nsc.tl.rank_genes_groups(adata, 'group', method='wilcoxon', pts=True)", "np.hstack([adata.uns['rank_genes_groups']['pts'], sc.get.rank_genes_groups_df(adata, 'a').set_index('names').loc[adata.var_names, ['scores', 'pvals', 'logfoldchanges']]])"),
    "filtered marker genes": ("sc.pp.log1p(adata)\nsc.tl.rank_genes_groups(adata, 'group', method='wilcoxon')\nsc.tl.filter_rank_genes_groups(adata, min_fold_change=0.5)",
                              "np.array([sorted(str(x) for x in adata.uns['rank_genes_groups_filtered']['names'][k]) for k in 'ab']) == 'nan'"),
}


def mode_forms(p, gen):
    counts = table(gen, 2 * p.int(5, 9), p.int(6, 9))
    name, form = p.pick(list(STEPS)), p.pick(FORMS)
    steps, result = STEPS[name]
    harness.feature("form", name, form)
    lines = ["adata = sc.AnnData({form})", "adata.obs['group'] = pd.Categorical(np.repeat(['a', 'b'], len(adata) // 2))", *steps.split("\n"), f"result = {result}"]
    harness.code(f"counts = np.array({counts.tolist()})", *[f"{line.format(form=form) if i == 0 else line}" for i, line in enumerate(lines)], "found = result.toarray() if sp.issparse(result) else np.asarray(result)",
                 *[f"{line.format(form='counts.astype(float)') if i == 0 else line}" for i, line in enumerate(lines)], "want = np.asarray(result)", "print(np.abs(found.astype(float) - want.astype(float)).max())", imports=IMPORTS)

    def run(kind):
        names = {"np": np, "pd": pd, "sc": sc, "sp": sp, "counts": counts}
        exec(compile("\n".join(line.format(form=kind) if i == 0 else line for i, line in enumerate(lines)), "steps", "exec"), names)  # noqa: S102 -- STEPS above
        return dense(names["result"])

    want, found = run("counts.astype(float)"), run(form)
    scale = max(1.0, float(np.nanmax(np.abs(want), initial=0)))
    harness.check(np.allclose(want, found, rtol=2e-3, atol=2e-3 * scale, equal_nan=True), f"{name} depends on the form of the count matrix", check=f"forms: {name}", expected=want.round(4).tolist(), got=found.round(4).tolist(), why=WHY)


MODES = ["chunked", "root", "forms", "forms", "forms", "forms"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=20))
