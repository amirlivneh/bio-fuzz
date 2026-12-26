#!/usr/bin/env python3
"""Fuzz scanpy on Dask arrays: every function must give the answer it gives in memory.

Data sets that do not fit in memory are processed as Dask arrays, chunk by chunk. Each input
draws a count matrix, how it is cut into chunks (one chunk, even or uneven rows, split columns)
and whether the chunks are dense or sparse, the settings preset, and one function with fuzzed
settings. The function runs on the Dask array and on the same matrix in memory:

1. ``normalize_total`` (``target_sum``, ``exclude_highly_expressed``), ``log1p`` (``base``),
   ``sqrt``, ``normalize_shifted_clr`` and ``scale`` (``zero_center``, ``max_value``): the matrix.
2. ``filter_cells`` / ``filter_genes`` (each threshold): the cells and genes kept, and the counts.
3. ``calculate_qc_metrics``: every column of ``obs`` and ``var``.
4. ``highly_variable_genes`` (``seurat``, ``cell_ranger``; ``n_top_genes`` or cutoffs): means,
   dispersions and the genes flagged.
5. ``pca`` (``covariance_eigh``; ``zero_center``, ``mask_var``): the variances and, up to sign,
   the coordinates and loadings.
6. ``sc.get.aggregate`` (sum, mean, var, count_nonzero; ``mask``): every layer.

The result must also still be lazy where the documentation promises it (a Dask array, not a
matrix loaded into memory).
"""

import warnings

import dask
import dask.array as da
import numpy as np
import pandas as pd
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc
    import scanpy.preprocessing._pca._dask  # noqa: F401 - loaded on first use otherwise, which is too late for coverage
    import scanpy.preprocessing._pca._kernels  # noqa: F401

import scgen  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
dask.config.set(scheduler="synchronous")  # one process per fuzzing worker, and tracebacks that end in scanpy


def close(a, b, rtol=1e-4, atol=1e-5):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def v1():
    return scgen.preset() == "scanpy-v1"


def computed(x):
    x = x.compute() if hasattr(x, "compute") else x
    return scgen.dense(x).astype(np.float64)


def chunked(p, X):
    """The matrix as a Dask array, and the line of code that builds it."""
    n, m = X.shape
    rows = p.pick(["one", "even", "uneven", "small"])
    if rows == "one":
        rc = (n,)
    elif rows == "even":
        size = p.int(1, n)
        rc = tuple([size] * (n // size) + ([n % size] if n % size else []))
    elif rows == "uneven":
        cut = p.int(1, max(1, n - 1))
        rc = (cut, n - cut) if n - cut else (n,)
    else:
        rc = tuple([4] * (n // 4) + ([n % 4] if n % 4 else []))
    cc = (m,)
    if p.int(0, 4) == 4 and m > 1:
        cut = p.int(1, m - 1)
        cc = (cut, m - cut)
    blocks = p.pick(["dense", "csr", "csc"]) if cc == (m,) else "dense"
    arr = da.from_array(X, chunks=(rc, cc))
    src = f"x = da.from_array(X, chunks=({rc!r}, {cc!r}))"
    if blocks != "dense":
        kind = sp.csr_matrix if blocks == "csr" else sp.csc_matrix
        arr = arr.map_blocks(kind, meta=kind((0, 0), dtype=X.dtype))
        src += f".map_blocks(sp.{kind.__name__}, meta=sp.{kind.__name__}((0, 0), dtype=X.dtype))"
    harness.feature("chunks", rows, len(cc), blocks)
    return arr, src, blocks


def matrix_function(p, name):
    kw = {}
    if name == "normalize_total":
        if p.bool():
            kw["target_sum"] = p.pick([1.0, 1e4, 50.0])
        if p.bool():
            kw["exclude_highly_expressed"] = True
            kw["max_fraction"] = p.pick([0.05, 0.2, 0.9])
    elif name == "log1p" and p.bool():
        kw["base"] = p.pick([2, 10])
    elif name == "normalize_shifted_clr":
        kw["alpha"] = p.pick([1.0, 0.5, 0.05])
    elif name == "scale":
        kw["zero_center"] = p.bool()
        if p.bool():
            kw["max_value"] = p.pick([1.0, 10.0])
    return kw


def compare_frames(a, b, what):
    diffs = []
    for col in a.columns:
        if col not in b.columns:
            diffs.append(f"{what}[{col!r}] is missing on Dask")
        elif pd.api.types.is_numeric_dtype(a[col].dtype) or pd.api.types.is_bool_dtype(a[col].dtype):
            if not close(a[col].to_numpy(float), b[col].to_numpy(float), rtol=1e-3, atol=1e-4):
                diffs.append(f"{what}[{col!r}]: in memory {a[col].to_numpy()[:6].tolist()}, on Dask {b[col].to_numpy()[:6].tolist()}")
    return diffs


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    preset = harness.setting("preset", p.pick(["scanpy-v1", "scanpy-v2-preview"]), "scanpy-v1")
    name = p.pick(["normalize_total", "log1p", "sqrt", "normalize_shifted_clr", "scale", "filter_cells", "filter_genes", "calculate_qc_metrics",
                   "highly_variable_genes", "pca", "aggregate"])
    harness.feature("function", name)
    mem, lines = scgen.adata(p, groups=True, min_n=4, max_n=30, min_m=3, max_m=14, storages=("dense",), dtypes=("float64", "float32"))
    X = np.asarray(mem.X)
    arr, src, blocks = chunked(p, X)
    if blocks != "dense":
        mem.X = sp.csr_matrix(X) if blocks == "csr" else sp.csc_matrix(X)
    lazy = mem.copy()
    lazy.X = arr
    harness.code(*lines, "X = adata.X", src, "lazy = adata.copy()", "lazy.X = x", f"sc.settings.preset = {preset!r}",
                 imports=[*scgen.IMPORTS, "import dask.array as da"])
    harness.note("data", f"{mem.n_obs} cells x {mem.n_vars} genes, chunks {arr.chunks}, {blocks} blocks")
    old = scgen.preset()
    scgen.use_preset(preset)
    try:
        run(p, name, mem, lazy)
    finally:
        scgen.use_preset(old)


def both(call, mem, lazy, text):
    """Run ``call`` in memory and on Dask. Returns (results, ok); a refusal on either side ends the input."""
    harness.code(text.replace("{a}", "adata") + "  # in memory", text.replace("{a}", "lazy") + "  # on Dask")
    res_mem = res_lazy = None
    try:
        with harness.rejects(strict=True) as r1:
            res_mem = call(mem)
        with harness.rejects(strict=True) as r2:
            res_lazy = call(lazy)
    except IndexError as e:
        if "_nth_highest" in harness.classify(e)[1]:  # the cell_ranger gene selection on a few genes: the hvg target reports it
            return (None, None), False
        raise
    if r1.ok and not r2.ok:
        harness.feature("dask_only_refusal", type(r2.error).__name__)
    return (res_mem, res_lazy), r1.ok and r2.ok


def run(p, name, mem, lazy):
    n, m = mem.shape
    group = "group" if v1() else "obs.group"
    if name in ("normalize_total", "log1p", "sqrt", "normalize_shifted_clr", "scale"):
        kw = matrix_function(p, name)
        harness.note(name, kw)
        _, ok = both(lambda a: getattr(sc.pp, name)(a, **kw), mem, lazy, f"sc.pp.{name}({{a}}, **{kw!r})")
        if not ok:
            return
        harness.check(isinstance(lazy.X, da.Array), f"sc.pp.{name} loads a Dask array into memory", check=f"dask {name} stays lazy",
                      expected="a dask array", got=type(lazy.X).__name__, why="A data set that is on Dask because it does not fit in memory would exhaust the memory.")
        want, got = computed(mem.X), computed(lazy.X)
        harness.check(close(got, want), f"sc.pp.{name} on a Dask array differs from the result in memory", check=f"dask {name}", expected=want, got=got,
                      why="The same data must give the same numbers however it is stored.")
    elif name in ("filter_cells", "filter_genes"):
        option = p.pick(["min_counts", "max_counts", "min_genes", "max_genes"] if name == "filter_cells" else ["min_counts", "max_counts", "min_cells", "max_cells"])
        kw = {option: p.int(0, 30)}
        harness.note(name, kw)
        _, ok = both(lambda a: getattr(sc.pp, name)(a, **kw), mem, lazy, f"sc.pp.{name}({{a}}, **{kw!r})")
        if not ok:
            return
        harness.check(list(lazy.obs_names) == list(mem.obs_names) and list(lazy.var_names) == list(mem.var_names),
                      f"sc.pp.{name} keeps other cells or genes on a Dask array than in memory", check=f"dask {name} selection",
                      expected=(list(mem.obs_names)[:8], list(mem.var_names)[:8]), got=(list(lazy.obs_names)[:8], list(lazy.var_names)[:8]))
        diffs = compare_frames(mem.obs, lazy.obs, "obs") + compare_frames(mem.var, lazy.var, "var")
        harness.check(not diffs, f"sc.pp.{name} stores other counts on a Dask array than in memory", check=f"dask {name} counts", got="; ".join(diffs)[:1200])
    elif name == "calculate_qc_metrics":
        kw = {"percent_top": None, "inplace": True}
        if p.bool():
            mem.var["mt"] = lazy.var["mt"] = [j % 3 == 0 for j in range(m)]
            kw["qc_vars"] = ["mt" if v1() else "var.mt"]
            harness.code("adata.var['mt'] = lazy.var['mt'] = [j % 3 == 0 for j in range(adata.n_vars)]")
        if p.bool():
            kw["log1p"] = p.bool()
        harness.note(name, kw)
        _, ok = both(lambda a: sc.pp.calculate_qc_metrics(a, **kw), mem, lazy, f"sc.pp.calculate_qc_metrics({{a}}, **{kw!r})")
        if not ok:
            return
        lazy.obs = lazy.obs.apply(lambda c: c.compute() if hasattr(c, "compute") else c)
        diffs = compare_frames(mem.obs, lazy.obs, "obs") + compare_frames(mem.var, lazy.var, "var")
        harness.check(not diffs, "calculate_qc_metrics on a Dask array differs from the result in memory", check="dask qc metrics", got="; ".join(diffs)[:1200],
                      why="Cells are filtered by these numbers.")
    elif name == "highly_variable_genes":
        flavor = harness.setting("flavor", p.pick(["seurat", "cell_ranger"]), "seurat")
        kw = {"flavor": flavor}
        if p.bool():
            kw["n_top_genes"] = p.int(1, m)
        elif p.bool():
            kw["min_mean"], kw["max_mean"], kw["min_disp"] = p.pick([0.0125, 0.0, 0.5]), p.pick([3, 10]), p.pick([0.5, 0.0])
        if p.bool():
            kw["n_bins"] = max(p.int(1, 20), 5)
        for a in (mem, lazy):
            sc.pp.log1p(a)
        harness.note(name, kw)
        harness.code("sc.pp.log1p(adata)", "sc.pp.log1p(lazy)")
        (df_mem, df_lazy), ok = both(lambda a: sc.pp.highly_variable_genes(a, inplace=False, **kw), mem, lazy, f"df = sc.pp.highly_variable_genes({{a}}, inplace=False, **{kw!r})")
        if not ok or df_mem is None or df_lazy is None:
            return
        diffs = compare_frames(df_mem[["means", "dispersions"]], df_lazy, "result")
        harness.check(not diffs, "highly_variable_genes computes other means or dispersions on a Dask array than in memory", check="dask hvg statistics",
                      got="; ".join(diffs)[:1200])
        norm_mem, norm_lazy = df_mem["dispersions_norm"].to_numpy(float), df_lazy["dispersions_norm"].to_numpy(float)
        if not diffs and close(norm_mem, norm_lazy, rtol=1e-6, atol=1e-9):  # the flags follow these scores; tiny differences flip a cutoff
            harness.check(list(df_mem["highly_variable"]) == list(df_lazy["highly_variable"]), "highly_variable_genes flags other genes on a Dask array than in memory",
                          check="dask hvg flags", expected=list(df_mem["highly_variable"]), got=list(df_lazy["highly_variable"]),
                          why="The flagged genes are the only ones later steps look at.")
    elif name == "pca":
        kmax = min(n, m) - 1
        if kmax < 1:
            return
        kw = {"n_comps": p.int(1, kmax), "svd_solver": "covariance_eigh", "zero_center": True}
        if p.bool():
            mask = np.array([p.bool() for _ in range(m)])
            if mask.sum() > kw["n_comps"]:
                kw["mask_var"] = mask
        shown = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in kw.items()}
        harness.note(name, shown)
        for a in (mem, lazy):
            sc.pp.log1p(a)
        harness.code("sc.pp.log1p(adata)", "sc.pp.log1p(lazy)")
        _, ok = both(lambda a: sc.pp.pca(a, **kw), mem, lazy, f"sc.pp.pca({{a}}, **{shown!r})")
        if not ok:
            return
        key, load = ("X_pca", "PCs") if v1() else ("pca", "pca")
        var_mem, var_lazy = np.asarray(mem.uns["pca"]["variance"], float), np.asarray(lazy.uns["pca"]["variance"], float)
        scale = float(var_mem.max()) if var_mem.size else 0.0
        # Every component kept must differ from the next one, also from the first one that is not kept.
        D = np.asarray(scgen.dense(mem.X), dtype=float)
        D = D[:, kw["mask_var"]] if "mask_var" in kw else D
        spectrum = np.linalg.svd(D - D.mean(0) if kw.get("zero_center", True) else D, compute_uv=False) ** 2 / max(D.shape[0] - 1, 1)
        gaps = np.abs(np.diff(np.concatenate([spectrum, [0.0]])[: var_mem.size + 1]))
        if var_mem.size and gaps.size == var_mem.size and gaps.min() > 1e-3 * (scale + 1e-12):  # distinct components: each is defined up to its sign
            s_mem, s_lazy = computed(mem.obsm[key]), computed(lazy.obsm[key])
            tol = 1e-3 * (1 + np.abs(s_mem).max())
            harness.check(close(np.abs(s_lazy), np.abs(s_mem), rtol=1e-2, atol=tol), "pca on a Dask array gives other coordinates than in memory", check="dask pca coordinates",
                          expected=np.abs(s_mem), got=np.abs(s_lazy))
            harness.check(close(np.abs(computed(lazy.varm[load])), np.abs(computed(mem.varm[load])), rtol=1e-2, atol=1e-3),
                          "pca on a Dask array gives other loadings than in memory", check="dask pca loadings")
        harness.check(close(var_lazy, var_mem, rtol=1e-3, atol=1e-6 * (1 + scale)), "pca on a Dask array reports other variances than in memory", check="dask pca variance",
                      expected=var_mem, got=var_lazy, why="PCA is the input of the neighbor graph, clustering and every embedding.")
    else:
        funcs = [f for f in ["sum", "mean", "var", "count_nonzero"] if p.bool()] or ["sum"]
        kw = {"func": funcs}
        if p.bool():
            kw["mask"] = np.array([p.bool() for _ in range(n)])
        shown = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in kw.items()}
        harness.note(name, shown)
        (out_mem, out_lazy), ok = both(lambda a: sc.get.aggregate(a, by=group, **kw), mem, lazy, f"out = sc.get.aggregate({{a}}, by={group!r}, **{shown!r})")
        if not ok:
            return
        harness.check(list(out_lazy.obs_names) == list(out_mem.obs_names), "aggregate returns other groups on a Dask array than in memory", check="dask aggregate groups",
                      expected=list(out_mem.obs_names), got=list(out_lazy.obs_names))
        diffs = [f"{f}: in memory {np.round(computed(out_mem.layers[f]), 4).tolist()}, on Dask {np.round(computed(out_lazy.layers[f]), 4).tolist()}"
                 for f in funcs if not close(computed(out_lazy.layers[f]), computed(out_mem.layers[f]), rtol=1e-4, atol=1e-5)]
        harness.check(not diffs, "sc.get.aggregate on a Dask array differs from the result in memory", check="dask aggregate", got="; ".join(diffs)[:1500],
                      why="Pseudobulk sums and means feed differential expression between conditions.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: scgen.seeds(2, 11))
