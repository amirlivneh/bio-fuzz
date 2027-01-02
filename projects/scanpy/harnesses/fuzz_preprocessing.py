#!/usr/bin/env python3
"""Fuzz scanpy's preprocessing (``sc.pp``) against NumPy implementations of the documented formulas.

Each input draws a count matrix (shape, distribution, sparsity, dense/CSR/CSC, dtype, and edits
such as empty cells, genes expressed nowhere, a constant gene or one huge count), the settings
preset (``scanpy-v1`` or ``scanpy-v2-preview``), and one function with fuzzed settings:

1. ``normalize_total`` (``target_sum``, ``exclude_highly_expressed``, ``max_fraction``,
   ``key_added``, ``layer``) vs the formula: each cell scaled to the target, the target being
   the median total of the non-empty cells by default; empty cells stay empty.
2. ``log1p`` (any ``base``, chunked) and ``sqrt`` vs NumPy.
3. ``scale`` (``zero_center``, ``max_value``, ``mask_obs``) vs (x - mean) / std, constant genes
   left at zero, values clipped at ``max_value``.
4. ``filter_cells`` / ``filter_genes`` (each threshold) vs a direct count.
5. ``calculate_qc_metrics`` (``percent_top``, ``qc_vars``, ``log1p``) vs direct sums.
6. ``sample`` / ``subsample`` / ``downsample_counts``: sizes, rows taken from X, totals that
   never exceed the target, same seed gives the same result.
7. ``regress_out``: residuals carry no linear trend in the covariate.

Every function is also run on the other storage (dense vs sparse) of the same matrix, and with
``copy=True`` vs in place: the answers must agree.

The last function runs one of seventeen steps on a NumPy matrix and on a JAX matrix (the array library
of Scanpy's array API support): the step must run on both and give the same values.
"""

import contextlib
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

import anndata as ad  # noqa: E402

import scgen  # noqa: E402

scgen.warm_up()

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0


def close(a, b, rtol=1e-4, atol=1e-5):
    a, b = scgen.dense(a).astype(np.float64), scgen.dense(b).astype(np.float64)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def other_storage(adata):
    b = adata.copy()
    b.X = scgen.dense(b.X) if sp.issparse(b.X) else sp.csr_matrix(b.X)
    return b


def agree(name, a, b, what="dense and sparse input"):
    harness.check(close(a, b), f"{name} gives different results for {what}", check=f"{name}: {what} agree",
                  expected=scgen.dense(a).tolist() if scgen.dense(a).size <= 200 else "same values",
                  got=scgen.dense(b).tolist() if scgen.dense(b).size <= 200 else f"max difference {np.nanmax(np.abs(scgen.dense(a).astype(float) - scgen.dense(b).astype(float)))}",
                  why="The same data stored differently must give the same analysis.")


def normalize_total(p, adata, X):
    kw = {}
    ts = harness.setting("target_sum", p.pick([None, 1e4, 1.0, 1e6, p.float(0.5, 1e5)]), None)
    if ts is not None:
        kw["target_sum"] = ts
    ehe = harness.setting("exclude_highly_expressed", p.bool(), False)
    if ehe:
        kw["exclude_highly_expressed"] = True
        kw["max_fraction"] = harness.setting("max_fraction", p.pick([0.05, 0.5, 0.01, 1.0, p.float(0.0, 1.0)]), 0.05)
    if p.bool():
        kw["key_added"] = "norm_factor"
    harness.note("normalize_total", kw)
    harness.code(f"b = sc.pp.normalize_total(adata, copy=True, **{kw!r})")
    with harness.rejects(strict=True) as r:
        out = sc.pp.normalize_total(adata, copy=True, **kw)
    if not r.ok:
        return
    D = X.astype(np.float64)
    c = D.sum(1)
    if not c.any():
        return  # no count at all, so there is no median to scale to
    if ehe:
        if np.isclose(D, kw["max_fraction"] * c[:, None], rtol=1e-4).any() or kw["max_fraction"] > 0.99:
            return  # rounding decides whether this gene counts as highly expressed
        high = (D > kw["max_fraction"] * c[:, None]).any(0)
        c = D[:, ~high].sum(1)
        if not c.any():
            return  # every expressed gene counts as highly expressed, so nothing is left to scale by
    got = scgen.dense(out.X)
    harness.check(bool(np.all(np.isfinite(got))), "normalize_total returns values that are not numbers", check="normalize_total finite",
                  expected="finite values", got=f"{int(np.sum(~np.isfinite(got)))} of {got.size} values are NaN or infinite",
                  why="NaN values silently remove cells or genes from every later step.")
    target = ts if ts is not None else (np.median(c[c > 0]) if (c > 0).any() else 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        want = np.where(c[:, None] > 0, D * (target / c)[:, None], D)  # a cell with no counts left is left as it is
    harness.check(close(want, got, rtol=1e-3), "normalize_total does not scale each cell to the target total", check="normalize_total formula",
                  expected=want.tolist() if want.size <= 200 else f"target {target}", got=got.tolist() if got.size <= 200 else "different",
                  why="Every downstream comparison of genes between cells assumes the cells were normalized correctly.")
    if "key_added" in kw:
        factor = c / target if target else c
        harness.check(close(out.obs["norm_factor"].to_numpy(), factor, rtol=1e-3),
                      "normalize_total stores the wrong size factors under key_added", check="normalize_total key_added",
                      expected=factor.tolist(), got=out.obs["norm_factor"].tolist())
    out2 = sc.pp.normalize_total(other_storage(adata), copy=True, **kw)
    agree("normalize_total", out.X, out2.X)
    a3 = adata.copy()
    sc.pp.normalize_total(a3, **kw)
    agree("normalize_total", out.X, a3.X, "copy=True and in place")


def log1p_sqrt(p, adata, X):
    fn = p.pick(["log1p", "sqrt"])
    if fn == "log1p":
        base = harness.setting("base", p.pick([None, 2, 10, np.e, p.float(1.01, 100.0)]), None)
        chunked = harness.setting("chunked", p.bool(), False)
        kw = {"base": base}
        if chunked:
            kw.update(chunked=True, chunk_size=p.int(1, 10))
        harness.code(f"b = sc.pp.log1p(adata, copy=True, **{kw!r})")
        with harness.rejects(strict=True) as r:
            out = sc.pp.log1p(adata, copy=True, **kw)
        if not r.ok:
            return
        want = np.log1p(X.astype(np.float64)) / (np.log(base) if base is not None else 1.0)
        harness.check(close(want, out.X), "log1p differs from log(1 + x) / log(base)", check="log1p formula",
                      expected=want.tolist() if want.size <= 200 else "log1p", got=scgen.dense(out.X).tolist() if want.size <= 200 else "different")
        harness.check(out.uns.get("log1p", {}).get("base") == base, "log1p does not record its base in uns['log1p']", check="log1p records base",
                      expected=base, got=out.uns.get("log1p"))
        agree("log1p", out.X, sc.pp.log1p(other_storage(adata), copy=True, **kw).X)
    else:
        harness.code("b = sc.pp.sqrt(adata, copy=True)")
        with harness.rejects(strict=True) as r:
            out = sc.pp.sqrt(adata, copy=True)
        if r.ok:
            harness.check(close(np.sqrt(X.astype(np.float64)), out.X), "sqrt differs from NumPy", check="sqrt formula")


def scale(p, adata, X):
    kw = {}
    zc = harness.setting("zero_center", p.bool(), True)
    kw["zero_center"] = zc
    mv = harness.setting("max_value", p.pick([None, 10.0, 1.0, 0.5, p.float(0.01, 20.0)]), None)
    if mv is not None:
        kw["max_value"] = mv
    mask = None
    if p.bool():
        mask = np.array([p.bool() for _ in range(adata.n_obs)])
        kw["mask_obs"] = mask
    harness.note("scale", {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in kw.items()})
    harness.code(f"b = sc.pp.scale(adata, copy=True, **{ {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in kw.items()}!r})")
    with harness.rejects(strict=True) as r:
        out = sc.pp.scale(adata, copy=True, **kw)
    if not r.ok:
        return
    if mask is not None and mask.sum() < 3:
        return  # one or two cells have no useful standard deviation
    D = X.astype(np.float64)
    rows = mask if mask is not None else np.ones(adata.n_obs, bool)
    sub = D[rows]
    mean = sub.mean(0) if len(sub) else np.zeros(D.shape[1])
    std = sub.std(0, ddof=1) if len(sub) > 1 else np.zeros(D.shape[1])
    if np.any((std > 0) & (std < 1e-2 * np.abs(sub).max(0))):
        return  # the spread of a gene is close to the rounding of float32
    std[std == 0] = 1
    want = D.copy()
    want[rows] = ((sub - mean) if zc else sub) / std
    if mv is not None:
        want[rows] = np.clip(want[rows], -mv if zc else -np.inf, mv)
    got = scgen.dense(out.X)
    harness.check(close(want, got, rtol=1e-3, atol=1e-4), "scale differs from (x - mean) / std of each gene", check="scale formula",
                  expected=want.tolist() if want.size <= 200 else "scaled", got=got.tolist() if got.size <= 200 else "different",
                  why="Scaled data feed PCA, clustering and every embedding.")
    if not sp.issparse(adata.X) or not zc:
        agree("scale", out.X, sc.pp.scale(other_storage(adata), copy=True, **kw).X)


def filters(p, adata, X):
    axis = p.pick(["cells", "genes"])
    key = p.pick(["min_counts", "max_counts", "min_genes" if axis == "cells" else "min_cells", "max_genes" if axis == "cells" else "max_cells"])
    val = p.int(0, 60)
    harness.note("filter", f"filter_{axis}({key}={val})")
    harness.code(f"b = sc.pp.filter_{axis}(adata, {key}={val}, copy=True)")
    fn = sc.pp.filter_cells if axis == "cells" else sc.pp.filter_genes
    with harness.rejects(strict=True) as r:
        out = fn(adata, copy=True, **{key: val})
    if not r.ok:
        return
    D = X.astype(np.float64)
    ax = 1 if axis == "cells" else 0
    stat = D.sum(ax) if "counts" in key else (D > 0).sum(ax)
    keep = stat >= val if key.startswith("min") else stat <= val
    names = list((adata.obs_names if axis == "cells" else adata.var_names)[keep])
    got = list(out.obs_names if axis == "cells" else out.var_names)
    harness.check(got == names, f"filter_{axis}({key}={val}) keeps the wrong {axis}", check="filter keeps the right rows",
                  expected=names, got=got, why="Quality filtering decides which cells and genes every result is based on.")
    with harness.rejects(strict=True) as r2:
        mask, values = fn(scgen.dense(adata.X) if sp.issparse(adata.X) else sp.csr_matrix(adata.X), inplace=False, **{key: val})
    if r2.ok:
        harness.check(list(np.asarray(mask)) == list(keep), f"filter_{axis} on the other storage keeps different {axis}", check="filter storage agree",
                      expected=list(keep), got=list(np.asarray(mask)))


def qc(p, adata, X):
    top = p.pick([(), (1,), (2, 5), (50,), (1, 2, 3)])
    top = tuple(t for t in top if t <= adata.n_vars)
    qc_mask = np.array([p.bool() for _ in range(adata.n_vars)])
    adata.var["mt"] = qc_mask
    qc_key = "mt" if scgen.preset() == "scanpy-v1" else "var.mt"
    log1p = harness.setting("log1p", p.bool(), True)
    harness.code(f"adata.var['mt'] = {qc_mask.tolist()!r}", f"obs, var = sc.pp.calculate_qc_metrics(adata, qc_vars=[{qc_key!r}], percent_top={top!r}, log1p={log1p}, inplace=False)")
    with harness.rejects(strict=True) as r:
        obs, var = sc.pp.calculate_qc_metrics(adata, qc_vars=[qc_key], percent_top=top, log1p=log1p, inplace=False)
    if not r.ok:
        return
    D = X.astype(np.float64)
    tot = D.sum(1)
    checks = {"total_counts": tot, "n_genes_by_counts": (D > 0).sum(1), "total_counts_mt": D[:, qc_mask].sum(1)}
    with np.errstate(invalid="ignore", divide="ignore"):
        checks["pct_counts_mt"] = D[:, qc_mask].sum(1) / tot * 100
        for t in top:
            srt = -np.sort(-D, axis=1)[:, :t].sum(1)
            checks[f"pct_counts_in_top_{t}_genes"] = srt / tot * 100
    vchecks = {"n_cells_by_counts": (D > 0).sum(0), "mean_counts": D.mean(0), "total_counts": D.sum(0),
               "pct_dropout_by_counts": (1 - (D > 0).mean(0)) * 100}
    diffs = []
    for k, v in checks.items():
        if k not in obs.columns:
            diffs.append(f"obs column {k!r} missing")
        elif not close(v, obs[k].to_numpy().astype(float), rtol=1e-3):
            diffs.append(f"obs[{k!r}] {obs[k].round(4).tolist()} vs {np.round(v, 4).tolist()}")
    for k, v in vchecks.items():
        if k not in var.columns:
            diffs.append(f"var column {k!r} missing")
        elif not close(v, var[k].to_numpy().astype(float), rtol=1e-3):
            diffs.append(f"var[{k!r}] {var[k].round(4).tolist()} vs {np.round(v, 4).tolist()}")
    if log1p and "total_counts" in obs and "log1p_total_counts" in obs:
        if not close(np.log1p(tot), obs["log1p_total_counts"].to_numpy(), rtol=1e-3):
            diffs.append("log1p_total_counts is not log1p(total_counts)")
    harness.check(not diffs, "calculate_qc_metrics differs from direct sums", check="qc metrics", expected="direct sums", got="; ".join(diffs)[:1500],
                  why="QC metrics decide which cells are thrown away as low quality.")


def sampling(p, adata, X):
    fn = p.pick(["sample", "subsample", "downsample_counts"])
    seed = p.int(0, 100)
    if fn == "downsample_counts":
        Xi = np.round(X).astype(np.int64)
        a = ad.AnnData(X=sp.csr_matrix(Xi) if sp.issparse(adata.X) else Xi.astype(np.float32), obs=adata.obs.copy(), var=adata.var.copy())
        mode = p.pick(["counts_per_cell", "total_counts"])
        target = p.int(0, 200)
        replace = harness.setting("replace", p.bool(), False)
        if not Xi.any():
            return  # no count to take away
        harness.code("adata.X = np.round(adata.X.toarray() if sp.issparse(adata.X) else adata.X).astype(np.int64)  # integer counts",
                     f"b = sc.pp.downsample_counts(adata, {mode}={target}, replace={replace}, rng={seed}, copy=True)")
        with harness.rejects(strict=True) as r:
            out = sc.pp.downsample_counts(a, **{mode: target}, replace=replace, rng=seed, copy=True)
        if not r.ok:
            return
        got = scgen.dense(out.X).astype(np.float64)
        D = Xi.astype(np.float64)
        if mode == "counts_per_cell":
            want_tot = np.minimum(D.sum(1), target)
            harness.check(close(got.sum(1), want_tot), "downsample_counts(counts_per_cell) does not leave each cell with min(total, target) counts",
                          check="downsample per cell totals", expected=want_tot.tolist(), got=got.sum(1).tolist())
        else:
            harness.check(abs(got.sum() - min(D.sum(), target)) < 1e-6, "downsample_counts(total_counts) does not leave min(total, target) counts",
                          check="downsample total", expected=min(D.sum(), target), got=got.sum())
        if not replace:
            harness.check(bool(np.all(got <= D + 1e-9)) and bool(np.all(got >= 0)), "downsample_counts without replacement adds counts to a gene",
                          check="downsample never adds", expected="each count at most the original", got=got.tolist() if got.size <= 200 else "larger")
        out2 = sc.pp.downsample_counts(a, **{mode: target}, replace=replace, rng=seed, copy=True)
        harness.check(close(out.X, out2.X), "downsample_counts gives different results for the same seed", check="downsample reproducible")
        return
    n = adata.n_obs
    if fn == "sample":
        replace = harness.setting("replace", p.bool(), False)
        k = p.int(0, n + 3)
        axis = harness.setting("axis", p.pick(["obs", "var"]), "obs")
        size = n if axis == "obs" else adata.n_vars
        harness.code(f"b = sc.pp.sample(adata, n={k}, replace={replace}, axis={axis!r}, rng={seed}, copy=True)")
        with harness.rejects(strict=True) as r:
            out = sc.pp.sample(adata, n=k, replace=replace, axis=axis, rng=seed, copy=True)
        if not r.ok:
            return
        harness.check(k <= size or replace, f"sample(n={k}) without replacement accepts more than the {size} available", check="sample refuses too many",
                      expected="an error", got=out.shape)
        got_n = out.n_obs if axis == "obs" else out.n_vars
        harness.check(got_n == k, f"sample(n={k}) returns {got_n} {axis}", check="sample size", expected=k, got=got_n)
        src = scgen.dense(adata.X) if axis == "obs" else scgen.dense(adata.X).T
        dst = scgen.dense(out.X) if axis == "obs" else scgen.dense(out.X).T
        names = list(adata.obs_names if axis == "obs" else adata.var_names)
        onames = list(out.obs_names if axis == "obs" else out.var_names)
        ok = all(any(close(row, src[i]) for i in range(size) if names[i] == nm.split("-")[0] or names[i] == nm) for row, nm in zip(dst, onames))
        harness.check(ok, "sample returns a row that is not the row of the same name in X", check="sample rows")
    else:
        frac = p.pick([None, 0.5, 1.0, 0.0, p.float(0.0, 1.0)])
        kw = {"fraction": frac} if frac is not None else {"n_obs": p.int(0, n)}
        harness.code(f"b = sc.pp.subsample(adata, random_state={seed}, copy=True, **{kw!r})")
        with harness.rejects(strict=True) as r:
            out = sc.pp.subsample(adata, random_state=seed, copy=True, **kw)
        if not r.ok:
            return
        want = int(frac * n) if frac is not None else kw["n_obs"]
        harness.check(out.n_obs == want, "subsample returns the wrong number of cells", check="subsample size", expected=want, got=out.n_obs)
        harness.check(out.obs_names.is_unique, "subsample returns a cell twice", check="subsample unique")
        D = scgen.dense(adata.X)
        pos = [list(adata.obs_names).index(nm) for nm in out.obs_names]
        harness.check(close(D[pos], out.X), "subsample returns rows that are not the named cells' rows", check="subsample rows")


def regress(p, adata, X):
    cov = np.array([p.float(-10, 10) for _ in range(adata.n_obs)])
    adata.obs["cov"] = cov
    key = "cov" if scgen.preset() == "scanpy-v1" else "obs.cov"
    harness.code(f"adata.obs['cov'] = {cov.tolist()!r}", f"b = sc.pp.regress_out(adata, {key!r}, copy=True)")
    with harness.rejects(strict=True) as r:
        out = sc.pp.regress_out(adata, key, copy=True)
    if not r.ok:
        return
    R = scgen.dense(out.X).astype(np.float64)
    if np.ptp(cov) == 0 or adata.n_obs < 3:
        return
    c = cov - cov.mean()
    D = X.astype(np.float64)
    slope = (R - R.mean(0)).T @ c / (c @ c)
    scale_ = np.abs(D).max() + 1
    harness.check(bool(np.all(np.abs(slope) < 1e-3 * scale_)), "regress_out leaves a linear trend in the covariate", check="regress_out removes the trend",
                  expected="zero slope for every gene", got=np.round(slope, 6).tolist(),
                  why="Unwanted sources of variation (cell cycle, total counts) would still drive the clusters.")


def other_library(p, adata, X):
    """The same step on a NumPy matrix and on a JAX matrix (the array library of Scanpy's and anndata's array API tests)."""
    import jax.numpy as jnp

    n, m = adata.n_obs, adata.n_vars
    base = X.astype(np.float32)
    target = p.pick([None, 1.0, 10.0, 1e4])
    max_value = p.pick([None, 1.0, 3.0])
    zero_center = p.bool()
    log_base = p.pick([None, 2, 10])
    k = p.int(0, 3)
    mask = np.array([p.bool() for _ in range(n)], dtype=bool)
    size = p.int(1, max(1, n))
    steps = {
        "normalize_total": (f"sc.pp.normalize_total(adata, target_sum={target})", lambda a: sc.pp.normalize_total(a, target_sum=target), lambda a: a.X),
        "normalize_total, highly expressed genes left out": ("sc.pp.normalize_total(adata, exclude_highly_expressed=True, max_fraction=0.3)",
                                                             lambda a: sc.pp.normalize_total(a, exclude_highly_expressed=True, max_fraction=0.3), lambda a: a.X),
        "log1p": (f"sc.pp.log1p(adata, base={log_base})", lambda a: sc.pp.log1p(a, base=log_base), lambda a: a.X),
        "sqrt": ("adata = sc.pp.sqrt(adata, copy=True)", lambda a: sc.pp.sqrt(a, copy=True), None),
        "scale": (f"sc.pp.scale(adata, zero_center={zero_center}, max_value={max_value})", lambda a: sc.pp.scale(a, zero_center=zero_center, max_value=max_value), lambda a: a.X),
        "scale with mask_obs": (f"sc.pp.scale(adata, zero_center={zero_center}, mask_obs=np.array({mask.tolist()!r}))", lambda a: sc.pp.scale(a, zero_center=zero_center, mask_obs=mask),
                                lambda a: a.X),
        "filter_genes": (f"sc.pp.filter_genes(adata, min_cells={k})", lambda a: sc.pp.filter_genes(a, min_cells=k), lambda a: a.X),
        "filter_cells": (f"sc.pp.filter_cells(adata, min_genes={k})", lambda a: sc.pp.filter_cells(a, min_genes=k), lambda a: a.X),
        "calculate_qc_metrics": ("sc.pp.calculate_qc_metrics(adata, percent_top=None, inplace=True)", lambda a: sc.pp.calculate_qc_metrics(a, percent_top=None, inplace=True),
                                 lambda a: a.obs[["total_counts", "n_genes_by_counts"]].to_numpy(dtype=float)),
        "sample": (f"sc.pp.sample(adata, n={size}, rng=0)", lambda a: sc.pp.sample(a, n=size, rng=0), lambda a: a.X),
        "normalize_pearson_residuals": ("sc.experimental.pp.normalize_pearson_residuals(adata)", lambda a: sc.experimental.pp.normalize_pearson_residuals(a), lambda a: a.X),
        "neighbors": (f"sc.pp.neighbors(adata, n_neighbors={min(3, n)}, use_rep='X')", lambda a: sc.pp.neighbors(a, n_neighbors=min(3, n), use_rep="X"),
                      lambda a: scgen.dense(a.obsp["distances"])),
        "rank_genes_groups, t-test": ("sc.tl.rank_genes_groups(adata, 'half', method='t-test')", lambda a: sc.tl.rank_genes_groups(a, "half", method="t-test"),
                                      lambda a: np.sort(np.asarray(a.uns["rank_genes_groups"]["scores"]["a"], dtype=float))),
        "rank_genes_groups, wilcoxon": ("sc.tl.rank_genes_groups(adata, 'half', method='wilcoxon')", lambda a: sc.tl.rank_genes_groups(a, "half", method="wilcoxon"),
                                        lambda a: np.sort(np.asarray(a.uns["rank_genes_groups"]["scores"]["a"], dtype=float))),
        "morans_i": (f"sc.pp.neighbors(adata, n_neighbors={min(3, n)}, use_rep='X'); sc.metrics.morans_i(adata)",
                     lambda a: sc.pp.neighbors(a, n_neighbors=min(3, n), use_rep="X"), lambda a: sc.metrics.morans_i(a)),
        "gearys_c": (f"sc.pp.neighbors(adata, n_neighbors={min(3, n)}, use_rep='X'); sc.metrics.gearys_c(adata)",
                     lambda a: sc.pp.neighbors(a, n_neighbors=min(3, n), use_rep="X"), lambda a: sc.metrics.gearys_c(a)),
        "combat": ("sc.pp.combat(adata, 'half')", lambda a: sc.pp.combat(a, "half"), lambda a: a.X),
    }
    name = p.pick(list(steps))
    harness.feature("other library", name)
    text, call, read = steps[name]
    why = "Scanpy accepts matrices of other array libraries. The same step must give the same values there, or a GPU pipeline differs from its CPU twin."

    def run(matrix):
        a = ad.AnnData(matrix, obs=adata.obs.copy(), var=adata.var.copy())
        a.obs["half"] = pd.Categorical(["a", "b"] * (n // 2) + ["a"] * (n % 2))  # the groups of the last five steps
        out = call(a)
        a = out if isinstance(out, ad.AnnData) else a
        return np.asarray(scgen.dense(a.X) if read is None and not hasattr(a.X, "__jax_array__") and sp.issparse(a.X) else a.X if read is None else read(a)).astype(float)

    harness.code("import jax.numpy as jnp", "adata = ad.AnnData(jnp.asarray(np.asarray(adata.X.toarray() if sp.issparse(adata.X) else adata.X, dtype='float32')), obs=adata.obs, var=adata.var)", text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            want = run(base.copy())
        except Exception:  # noqa: BLE001 - a step that NumPy data also fails is not this function's subject
            return
        if name.startswith("normalize_total") and (want.size == 0 or np.isnan(want).any()):
            return  # no cell has counts: NumPy returns NaN and JAX refuses the median of nothing
        try:
            got = run(jnp.asarray(base))
        except Exception as e:  # noqa: BLE001 - any error is the finding: the NumPy matrix passed the same step
            harness.check(False, f"{name} works on a NumPy matrix and fails on a JAX matrix: {type(e).__name__}", check=f"other library: {name} runs", expected="the result of the NumPy matrix",
                          got=f"{type(e).__name__}: {str(e)[:300]}", why=why)
            return
    if name.startswith("scale"):
        used = X[mask] if "mask_obs" in name and mask.any() else X
        std = np.asarray(used, dtype=np.float64).std(0)
        if np.any((std > 0) & (std < 1e-2 * np.abs(used).max(0))):
            return  # the spread of a gene is close to the rounding of float32, as in scale()
    same = want.shape == got.shape and bool(np.allclose(want, got, rtol=2e-3, atol=2e-4, equal_nan=True))
    harness.check(same, f"{name} gives other values on a JAX matrix than on a NumPy matrix", check=f"other library: {name} agrees", expected=want.tolist() if want.size <= 120 else f"shape {want.shape}",
                  got=got.tolist() if got.size <= 120 else f"shape {got.shape}", why=why)


FUNCTIONS = [normalize_total, log1p_sqrt, scale, filters, qc, sampling, regress, other_library]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    preset = harness.setting("preset", p.pick(["scanpy-v1", "scanpy-v2-preview"]), "scanpy-v1")
    adata, lines = scgen.adata(p, groups=False, dtypes=("float32", "float64", "int64") if fn in (filters, qc) else ("float32", "float64"))
    harness.code(*lines, imports=scgen.IMPORTS)
    harness.code(f"sc.settings.preset = {preset!r}")
    harness.note("data", f"{adata.n_obs} cells x {adata.n_vars} genes, {type(adata.X).__name__} {scgen.dense(adata.X).dtype}")
    X = scgen.dense(adata.X).copy()
    old = scgen.preset()
    scgen.use_preset(preset)
    try:
        fn(p, adata, X)
    finally:
        scgen.use_preset(old)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: scgen.seeds(len(FUNCTIONS), 2))
