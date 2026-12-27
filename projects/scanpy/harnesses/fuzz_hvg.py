#!/usr/bin/env python3
"""Fuzz scanpy's highly variable gene selection and Pearson residuals.

Each input draws count data (log-normalized for the ``seurat`` and ``cell_ranger`` flavors, raw for
``seurat_v3``, ``seurat_v3_paper`` and Pearson residuals), the settings preset, and the
settings: ``flavor``, ``n_top_genes`` or the mean/dispersion cutoffs, ``n_bins``, ``span``,
``batch_key``, ``subset``, ``theta``, ``clip``. Checks:

1. Per-gene statistics vs NumPy: means and dispersions (seurat, on de-logged data), means and
   variances (seurat_v3); Pearson residuals vs (x - mu) / sqrt(mu + mu^2 / theta), clipped.
2. Selection: with ``n_top_genes`` exactly that many genes are flagged when the scores have no
   ties, and every flagged gene scores at least as high as every gene left out; with cutoffs a
   gene is flagged exactly when its mean and normalized dispersion are inside them.
3. Invariances: shuffling the cells, dense vs sparse storage, a batch column with a single
   batch, and ``subset=True`` (keeps exactly the flagged genes) do not change the answer.
"""

import os
import warnings

import numpy as np
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

import scgen  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
# seurat_v3 on a batch with three or fewer non-constant genes crashes the process inside
# scikit-misc's loess (a segmentation fault, found by this target in December 2026). It restarts the
# fuzzer every few seconds, so such inputs are skipped unless this variable is set.
FAIL_ON_LOESS_CRASH = os.environ.get("FUZZ_FAIL_ON_LOESS_CRASH") == "1"


def close(a, b, rtol=1e-3, atol=1e-5):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def _fail(name, diffs, why="The genes picked here are the only genes PCA, clustering and embeddings ever see."):
    harness.check(not diffs, f"highly_variable_genes ({name}): " + (diffs[0].split(":")[0] if diffs else ""), check=f"hvg {name}",
                  expected="independent calculation", got="; ".join(diffs)[:1500], why=why)


def run_hvg(adata, kw):
    return sc.pp.highly_variable_genes(adata, inplace=False, **kw)


def hvg(p, adata, preset):
    flavor = harness.setting("flavor", p.pick(["seurat", "cell_ranger", "seurat_v3", "seurat_v3_paper"]), "seurat")
    counts = scgen.dense(adata.X).astype(np.float64)
    if flavor in ("seurat", "cell_ranger"):
        adata.X = adata.X.log1p() if sp.issparse(adata.X) else np.log1p(adata.X)
        adata.uns["log1p"] = {"base": None}
        harness.code("adata.X = adata.X.log1p() if sp.issparse(adata.X) else np.log1p(adata.X)", "adata.uns['log1p'] = {'base': None}")
    kw = {"flavor": flavor}
    use_top = flavor != "seurat" or p.bool()
    if use_top or flavor in ("seurat_v3", "seurat_v3_paper"):
        kw["n_top_genes"] = p.int(1, adata.n_vars + 2)
    else:
        if p.bool():
            kw["min_mean"] = p.pick([0.0125, 0.0, 0.5])
        if p.bool():
            kw["max_mean"] = p.pick([3.0, 10.0, 1.0])
        if p.bool():
            kw["min_disp"] = p.pick([0.5, 0.0, -1.0])
    if flavor in ("seurat", "cell_ranger") and p.bool():
        kw["n_bins"] = p.pick([20, 20, 10, 5, 50])
    if flavor.startswith("seurat_v3") and p.bool():
        kw["span"] = p.pick([0.3, 0.5, 1.0])
    batch = p.pick([None, "single", "two"])
    if batch:
        adata.obs["batch"] = ["b0"] * adata.n_obs if batch == "single" else [f"b{i % 2}" for i in range(adata.n_obs)]
        kw["batch_key" if preset == "scanpy-v1" else "batch"] = "batch" if preset == "scanpy-v1" else "obs.batch"
        harness.code(f"adata.obs['batch'] = {list(adata.obs['batch'])!r}")
    if flavor.startswith("seurat_v3") and not FAIL_ON_LOESS_CRASH:
        groups = [np.arange(adata.n_obs)] if batch != "two" else [np.arange(0, adata.n_obs, 2), np.arange(1, adata.n_obs, 2)]
        if any((counts[g].var(0) > 0).sum() <= 3 for g in groups):
            return
    harness.note("highly_variable_genes", kw)
    harness.code(f"df = sc.pp.highly_variable_genes(adata, inplace=False, **{kw!r})")
    with harness.rejects(strict=True) as r:
        df = run_hvg(adata, kw)
    if not r.ok:
        return
    diffs = []
    flags = df["highly_variable"].to_numpy().astype(bool)
    if batch is None:
        if flavor == "seurat":
            ex = np.expm1(counts if False else scgen.dense(adata.X).astype(np.float64))
            mean = ex.mean(0)
            var = ex.var(0, ddof=1)
            var[var <= 1e-12 * np.maximum(mean, 1) ** 2] = 0  # a constant gene, up to rounding
            with np.errstate(divide="ignore", invalid="ignore"):
                disp = np.log(var / mean)
                lmean = np.log1p(mean)
            mean_ok = close(lmean, df["means"], rtol=1e-3)
            solid = var > 1e-6 * np.maximum(mean, 1e-12) ** 2  # nearly constant genes: rounding decides the dispersion
            got_d = df["dispersions"].to_numpy(float)
            disp_ok = close(np.where(solid & np.isfinite(disp), disp, 0), np.where(solid & np.isfinite(disp), got_d, 0), rtol=1e-3)
            if not mean_ok:
                diffs.append(f"means: {np.round(df['means'], 4).tolist()} vs {np.round(lmean, 4).tolist()}")
            if not disp_ok:
                diffs.append(f"dispersions: {np.round(df['dispersions'], 4).tolist()} vs {np.round(disp, 4).tolist()}")
        elif flavor.startswith("seurat_v3"):
            if not close(counts.mean(0), df["means"]):
                diffs.append(f"means: {np.round(df['means'], 4).tolist()} vs {np.round(counts.mean(0), 4).tolist()}")
            if not close(counts.var(0, ddof=1), df["variances"], rtol=1e-3):
                diffs.append(f"variances: {np.round(df['variances'], 4).tolist()} vs {np.round(counts.var(0, ddof=1), 4).tolist()}")
    n_top = kw.get("n_top_genes")
    score_col = "variances_norm" if flavor.startswith("seurat_v3") else "dispersions_norm"
    if n_top is not None and score_col in df and batch is None:
        sc_ = df[score_col].to_numpy(dtype=float)
        finite = np.nan_to_num(sc_, nan=-np.inf)
        # Scanpy selects only among the genes that have a score, and warns when there are too few: a gene without counts has none.
        scored = finite if flavor.startswith("seurat_v3") else sc_[~np.isnan(sc_)]
        want_n = min(n_top, len(scored))
        ties = len(np.unique(scored)) < len(scored)
        # A bin whose genes have no spread gives scores of minus infinity, which no selection of real size reaches.
        reached = want_n > 0 and np.sort(scored)[-want_n] == -np.inf
        if not ties and not reached and flags.sum() != want_n:
            diffs.append(f"selection: {int(flags.sum())} genes flagged, n_top_genes={n_top} with {len(scored)} genes that have a score")
        if flags.any() and (~flags).any() and finite[flags].min() < finite[~flags].max() - 1e-9:
            diffs.append(f"selection: a flagged gene scores {finite[flags].min()} but a gene left out scores {finite[~flags].max()}")
    elif n_top is None and batch is None and "dispersions_norm" in df:
        mn, mx = kw.get("min_mean", 0.0125), kw.get("max_mean", 3)
        md = kw.get("min_disp", 0.5)
        m, d = df["means"].to_numpy(float), df["dispersions_norm"].to_numpy(float)
        with np.errstate(invalid="ignore"):
            want = (m > mn) & (m < mx) & (d > md) & (d < np.inf)
        near = np.isclose(m, mn) | np.isclose(m, mx) | np.isclose(d, md)  # rounding decides for these genes
        near |= ~np.isfinite(d)  # equal genes in one bin: their spread is 0 or a rounding error, and Scanpy takes NaN as 0
        if not np.array_equal(want[~near], flags[~near]):
            diffs.append(f"cutoffs: flagged {np.where(flags)[0].tolist()}, the cutoffs pass {np.where(want)[0].tolist()}")
    _fail(flavor, diffs)
    action = p.pick(["shuffle", "storage", "subset", "single_batch"])
    harness.feature("then", action)
    if action == "shuffle" and adata.n_obs > 1:
        perm = np.random.default_rng(p.int(0, 99)).permutation(adata.n_obs)
        harness.code(f"perm = {perm.tolist()!r}", f"df2 = sc.pp.highly_variable_genes(adata[perm].copy(), inplace=False, **{kw!r})")
        df2 = run_hvg(adata[perm].copy(), kw)
        # dispersions_norm depends on the mean bin of each gene, and a mean on a bin edge can move by rounding, so leave it out.
        cols = [c for c in ("means", "dispersions", "variances", "variances_norm") if c in df]
        bad = [c for c in cols if not close(df[c], df2[c], rtol=1e-4, atol=1e-6)]
        # The flags may differ by rounding when a value sits exactly on a cutoff, so compare the statistics.
        harness.check(not bad, f"highly_variable_genes ({flavor}) gives different gene statistics when the cells are shuffled", check="hvg cell order",
                      expected={c: df[c].round(5).tolist() for c in bad}, got={c: df2[c].round(5).tolist() for c in bad},
                      why="The order of cells in a file is arbitrary; it must not change which genes are analyzed.")
    elif action == "storage":
        other = adata.copy()
        other.X = scgen.dense(other.X) if sp.issparse(other.X) else sp.csr_matrix(other.X)
        df2 = run_hvg(other, kw)
        # As with shuffling, bins and cutoffs can flip by rounding, so compare only the gene statistics.
        cols = [c for c in ("means", "dispersions", "variances", "variances_norm") if c in df]
        bad = [c for c in cols if not close(df[c], df2[c], rtol=1e-3, atol=1e-4)]
        harness.check(not bad, f"highly_variable_genes ({flavor}) differs between dense and sparse input", check="hvg storage agree",
                      expected={c: df[c].round(5).tolist() for c in bad}, got={c: df2[c].round(5).tolist() for c in bad})
    elif action == "subset":
        b = adata.copy()
        harness.code("b = adata.copy()", f"sc.pp.highly_variable_genes(b, subset=True, **{kw!r})")
        with harness.rejects(strict=True) as r2:
            sc.pp.highly_variable_genes(b, subset=True, **kw)
        if r2.ok:
            want = list(df.index[df["highly_variable"].to_numpy().astype(bool)])
            harness.check(list(b.var_names) == want, "highly_variable_genes(subset=True) keeps different genes from the ones it flags",
                          check="hvg subset", expected=want, got=list(b.var_names))
    elif action == "single_batch" and batch is None and flavor != "cell_ranger":
        b = adata.copy()
        b.obs["one"] = "b0"
        kw2 = dict(kw, **({"batch_key": "one"} if preset == "scanpy-v1" else {"batch": "obs.one"}))
        harness.code("adata.obs['one'] = 'b0'", f"df2 = sc.pp.highly_variable_genes(adata, inplace=False, **{kw2!r})")
        with harness.rejects(strict=True) as r2:
            df2 = run_hvg(b, kw2)
        if r2.ok:
            harness.check(np.array_equal(df["highly_variable"].to_numpy(), df2["highly_variable"].to_numpy()),
                          f"highly_variable_genes ({flavor}) picks different genes when every cell is in one batch", check="hvg single batch",
                          expected=df.index[df["highly_variable"]].tolist(), got=df2.index[df2["highly_variable"]].tolist())


def pearson(p, adata, preset):
    from scanpy.experimental.pp import highly_variable_genes as pr_hvg, normalize_pearson_residuals

    theta = harness.setting("theta", p.pick([100, 1, 10, 0.5, 1e6]), 100)
    clip = harness.setting("clip", p.pick([None, 0.0, 1.0, 5.0, np.inf]), None)
    counts = scgen.dense(adata.X).astype(np.float64)
    which = p.pick(["normalize", "hvg"])
    if which == "normalize":
        harness.code(f"out = sc.experimental.pp.normalize_pearson_residuals(adata, theta={theta}, clip={clip}, inplace=False)")
        with harness.rejects(strict=True) as r:
            out = normalize_pearson_residuals(adata, theta=theta, clip=clip, inplace=False)
        if not r.ok:
            return
        tot = counts.sum()
        mu = np.outer(counts.sum(1), counts.sum(0)) / tot if tot else np.zeros_like(counts)
        with np.errstate(all="ignore"):
            z = (counts - mu) / np.sqrt(mu + mu ** 2 / theta)
        c = np.sqrt(adata.n_obs) if clip is None else clip
        z = np.clip(z, -c, c)
        got = scgen.dense(out["X"])
        harness.check(close(np.nan_to_num(z), np.nan_to_num(got), rtol=1e-3, atol=1e-4), "normalize_pearson_residuals differs from (x - mu) / sqrt(mu + mu^2 / theta)",
                      check="pearson residuals formula", expected=z.tolist() if z.size <= 200 else "formula", got=got.tolist() if got.size <= 200 else "different",
                      why="Pearson residuals replace normalization and log transform in this workflow.")
    else:
        n_top = p.int(1, adata.n_vars)
        harness.code(f"df = sc.experimental.pp.highly_variable_genes(adata, theta={theta}, clip={clip}, n_top_genes={n_top}, inplace=False)")
        with harness.rejects(strict=True) as r:
            df = pr_hvg(adata, theta=theta, clip=clip, n_top_genes=n_top, inplace=False)
        if not r.ok:
            return
        flags = df["highly_variable"].to_numpy().astype(bool)
        rv = df["residual_variances"].to_numpy(float)
        diffs = []
        if len(np.unique(rv)) == len(rv) and flags.sum() != n_top:
            diffs.append(f"{int(flags.sum())} genes flagged for n_top_genes={n_top}")
        if flags.any() and (~flags).any() and np.nanmin(rv[flags]) < np.nanmax(rv[~flags]) - 1e-9:
            diffs.append("a flagged gene has a lower residual variance than a gene left out")
        _fail("pearson_residuals", diffs)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    preset = harness.setting("preset", p.pick(["scanpy-v1", "scanpy-v2-preview"]), "scanpy-v1")
    fn = p.pick([hvg, hvg, pearson])
    harness.feature("function", fn.__name__)
    adata, lines = scgen.adata(p, groups=False, min_n=3, min_m=3)
    harness.code(*lines, f"sc.settings.preset = {preset!r}", imports=scgen.IMPORTS)
    harness.note("data", f"{adata.n_obs} cells x {adata.n_vars} genes, {type(adata.X).__name__}")
    old = scgen.preset()
    scgen.use_preset(preset)
    try:
        fn(p, adata, preset)
    finally:
        scgen.use_preset(old)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: scgen.seeds(2, 3))
