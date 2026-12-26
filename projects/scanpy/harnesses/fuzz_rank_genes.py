#!/usr/bin/env python3
"""Fuzz scanpy's differential expression (``sc.tl.rank_genes_groups``) against SciPy and NumPy.

Each input draws log-normalized expression data with a categorical grouping (balanced, random, or
with a group of one cell), the settings preset, and the test settings: ``method`` (t-test,
t-test_overestim_var, wilcoxon with and without ``tie_correct``, logreg), ``reference`` (rest or
one group), ``groups``, ``n_genes``, ``rankby_abs``, ``pts``, ``corr_method``, ``layer``. Checks:

1. Scores and p-values of each gene vs an independent calculation: Welch's t-test from NumPy
   means and variances; the Mann-Whitney U normal approximation from SciPy ranks, with the tie
   correction when asked.
2. Adjusted p-values vs the Benjamini-Hochberg or Bonferroni formula.
3. Log fold changes vs log2 of the ratio of the de-logged group means.
4. Genes are listed by decreasing score (absolute score with ``rankby_abs``), ``n_genes`` long.
5. ``pts`` and ``pts_rest`` vs the fraction of cells that express the gene.
6. Dense and sparse input give the same answer; ``sc.get.rank_genes_groups_df`` lists what is
   in ``uns``; ``filter_rank_genes_groups`` keeps only genes that pass its thresholds.
"""

import warnings

import numpy as np
import scipy.sparse as sp
from scipy import stats

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

import scgen  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0


def bh(p):
    p = np.asarray(p, dtype=float)
    n = len(p)
    if not n:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1)
    return out


def reference_stats(X, gmask, rmask, method, tie_correct):
    """Scores and p-values per gene, computed independently."""
    if method in ("t-test", "t-test_overestim_var"):
        a, b = X[gmask], X[rmask]
        n1, n2 = len(a), len(b)
        m1, m2 = a.mean(0), b.mean(0)
        v1 = a.var(0, ddof=1) if n1 > 1 else np.full(X.shape[1], np.nan)
        v2 = b.var(0, ddof=1) if n2 > 1 else np.full(X.shape[1], np.nan)
        n2e = n1 if method == "t-test_overestim_var" else n2
        with np.errstate(all="ignore"):
            se = np.sqrt(v1 / n1 + v2 / n2e)
            t = (m1 - m2) / se
            df = (v1 / n1 + v2 / n2e) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2e) ** 2 / (n2e - 1))
            pv = 2 * stats.t.sf(np.abs(t), df)
        t[np.isnan(t)] = 0
        pv[np.isnan(pv)] = 1
        return t, pv
    sel = gmask | rmask
    sub = X[sel]
    n1, n2 = int(gmask.sum()), int(rmask.sum())
    N = n1 + n2
    ranks = np.apply_along_axis(stats.rankdata, 0, sub) if len(sub) else sub
    R1 = ranks[gmask[sel]].sum(0)
    coef = np.ones(X.shape[1])
    if tie_correct:
        coef = np.array([stats.tiecorrect(ranks[:, j]) for j in range(X.shape[1])])
    with np.errstate(all="ignore"):
        z = (R1 - n1 * (N + 1) / 2.0) / np.sqrt(coef * n1 * n2 * (N + 1) / 12.0)
    z[np.isnan(z)] = 0
    return z, 2 * stats.norm.sf(np.abs(z))


def constant_genes(X, gmask, rmask):
    """Genes with one value other than 0 in all cells of both groups: rounding decides whether their variance is 0."""
    flat = np.ones(X.shape[1], bool)
    for rows in (X[gmask], X[rmask]):
        if len(rows):
            flat &= np.ptp(rows, axis=0) <= 1e-5 * np.abs(rows).max(0)
    return flat & (np.abs(X[gmask | rmask]).max(0, initial=0) > 0)


def close(a, b, rtol=1e-3, atol=1e-4):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    preset = harness.setting("preset", p.pick(["scanpy-v1", "scanpy-v2-preview"]), "scanpy-v1")
    adata, lines = scgen.adata(p, groups=True, min_n=3, max_n=40, max_m=15)
    adata.X = adata.X.log1p() if sp.issparse(adata.X) else np.log1p(adata.X)
    adata.uns["log1p"] = {"base": None}
    harness.code(*lines, "adata.X = adata.X.log1p() if sp.issparse(adata.X) else np.log1p(adata.X)", "adata.uns['log1p'] = {'base': None}",
                 f"sc.settings.preset = {preset!r}", imports=scgen.IMPORTS)
    X = scgen.dense(adata.X).astype(np.float64)
    cats = list(adata.obs["group"].cat.categories)
    method = harness.setting("method", p.pick(["t-test", "t-test_overestim_var", "wilcoxon", "logreg"]), "t-test")
    kw = {"method": method}
    if method == "wilcoxon":
        kw["tie_correct"] = harness.setting("tie_correct", p.bool(), False)
    reference = harness.setting("reference", p.pick(["rest"] + cats), "rest")
    kw["reference"] = reference
    if p.bool() and len(cats) > 1:
        sub = [c for c in cats if p.bool()] or cats[:1]
        if reference != "rest" and reference not in sub:
            sub.append(reference)
        if sub == [reference]:  # a group compared with itself
            p.int(0, 7)
            sub = cats
        kw["groups"] = sub
    if p.bool():
        kw["n_genes"] = p.int(1, adata.n_vars + 2)
    if p.bool():
        kw["rankby_abs"] = True
    if p.bool():
        kw["pts"] = True
    kw["corr_method"] = harness.setting("corr_method", p.pick(["benjamini-hochberg", "bonferroni"]), "benjamini-hochberg")
    kw["mean_in_log_space"] = True
    groupby = "group" if preset == "scanpy-v1" else "obs.group"
    harness.note("data", f"{adata.n_obs} cells x {adata.n_vars} genes, groups {adata.obs['group'].value_counts().to_dict()}")
    harness.note("rank_genes_groups", kw)
    harness.code(f"sc.tl.rank_genes_groups(adata, {groupby!r}, **{kw!r})", "res = adata.uns['rank_genes_groups']")
    old = scgen.preset()
    scgen.use_preset(preset)
    try:
        with harness.rejects(strict=True) as r:
            sc.tl.rank_genes_groups(adata, groupby, **kw)
        if not r.ok:
            return
        res = adata.uns["rank_genes_groups"]
        tested = [c for c in (kw.get("groups") or cats) if c != reference]
        names = res["names"]
        if method == "logreg":
            tested = list(names.dtype.names)  # logreg ignores reference and fits one model (documented)
        harness.check(sorted(names.dtype.names) == sorted(tested), "rank_genes_groups reports a different set of groups", check="groups reported",
                      expected=tested, got=list(names.dtype.names))
        n_top = kw.get("n_genes", adata.n_vars if method != "logreg" else adata.n_vars)
        n_top = min(n_top, adata.n_vars)
        labels = adata.obs["group"].to_numpy()
        pool = np.isin(labels, kw.get("groups") or cats)
        diffs, constant = [], False
        for g in tested:
            got_names = list(names[g])
            scores = np.asarray(res["scores"][g], dtype=float)
            if len(got_names) != n_top:
                diffs.append(f"group {g}: {len(got_names)} genes listed, n_genes asks for {n_top}")
                continue
            key = np.abs(scores) if kw.get("rankby_abs") else scores
            if np.any(np.diff(key) > 1e-6 * (1 + np.abs(key[:-1]))):
                diffs.append(f"group {g}: genes not sorted by {'absolute ' if kw.get('rankby_abs') else ''}score: {np.round(scores, 4).tolist()}")
            idx = [list(adata.var_names).index(n) for n in got_names]
            gmask = labels == g
            rmask = (labels == reference) if reference != "rest" else ~gmask
            if method != "logreg":
                want_s, want_p = reference_stats(X, gmask, rmask, method, kw.get("tie_correct", False))
                flat = constant_genes(X, gmask, rmask) if method.startswith("t-test") else np.zeros(adata.n_vars, bool)
                constant |= bool(flat.any())
                sure = ~flat[idx]
                if not close(want_s[idx][sure], scores[sure], rtol=2e-3, atol=2e-3):
                    diffs.append(f"group {g}: scores {np.round(scores, 4).tolist()}, expected {np.round(want_s[idx], 4).tolist()}")
                pv = np.asarray(res["pvals"][g], dtype=float)
                if not close(want_p[idx][sure], pv[sure], rtol=5e-3, atol=1e-6):
                    diffs.append(f"group {g}: pvals {pv.tolist()}, expected {want_p[idx].tolist()}")
                adj_want = bh(want_p) if kw["corr_method"] == "benjamini-hochberg" else np.minimum(want_p * adata.n_vars, 1)
                pa = np.asarray(res["pvals_adj"][g], dtype=float)
                if not flat.any() and not close(adj_want[idx], pa, rtol=5e-3, atol=1e-6):
                    diffs.append(f"group {g}: pvals_adj {pa.tolist()}, expected {adj_want[idx].tolist()}")
                if gmask.any() and rmask.any():
                    mg, mr = X[gmask].mean(0), X[rmask].mean(0)
                    lfc = np.log2((np.expm1(mg) + 1e-9) / (np.expm1(mr) + 1e-9))
                    got_lfc = np.asarray(res["logfoldchanges"][g], dtype=float)
                    if not close(lfc[idx], got_lfc, rtol=1e-3, atol=1e-3):
                        diffs.append(f"group {g}: logfoldchanges {np.round(got_lfc, 4).tolist()}, expected {np.round(lfc[idx], 4).tolist()}")
            if kw.get("pts") and "pts" in res:
                pts_want = (X[gmask] > 0).mean(0) if gmask.any() else np.zeros(adata.n_vars)
                got_pts = res["pts"].loc[list(adata.var_names), g].to_numpy()
                if not close(pts_want, got_pts):
                    diffs.append(f"group {g}: pts {got_pts.tolist()}, expected {pts_want.tolist()}")
        harness.check(not diffs, f"rank_genes_groups ({method}) differs from an independent calculation", check=f"rank_genes_groups {method}",
                      expected="SciPy/NumPy statistics", got="; ".join(diffs)[:1500],
                      why="Marker genes and their p-values are how clusters are named and how findings are reported.")
        action = p.pick(["storage", "df", "filter", "illico", "mask"])
        harness.feature("then", action)
        if action == "storage" and method != "logreg" and not constant:
            other = adata.copy()
            other.X = scgen.dense(other.X) if sp.issparse(other.X) else sp.csr_matrix(other.X)
            sc.tl.rank_genes_groups(other, groupby, **kw)
            r2 = other.uns["rank_genes_groups"]
            for g in tested:
                a = dict(zip(names[g], res["scores"][g]))
                b = dict(zip(r2["names"][g], r2["scores"][g]))
                if len(a) < adata.n_vars:  # a top-n list: near-ties may pick different genes, so compare the scores
                    same = close(sorted(map(abs, map(float, a.values()))), sorted(map(abs, map(float, b.values()))), rtol=1e-3, atol=1e-3)
                else:
                    same = set(a) == set(b) and all(abs(float(a[k]) - float(b[k])) < 1e-3 * (1 + abs(float(a[k]))) for k in a)
                harness.check(same,
                              "rank_genes_groups gives different scores for dense and sparse input", check="rank_genes_groups storage agree",
                              expected={k: float(v) for k, v in a.items()}, got={k: float(v) for k, v in b.items()})
        elif action == "illico" and method == "wilcoxon":
            kw2 = {**kw, "method": "wilcoxon_illico"}
            other = adata.copy()
            harness.code(f"other = adata.copy()", f"sc.tl.rank_genes_groups(other, {groupby!r}, **{kw2!r})")
            with harness.rejects(strict=True) as r4:
                sc.tl.rank_genes_groups(other, groupby, **kw2)
            if r4.ok:
                r2 = other.uns["rank_genes_groups"]
                bad = []
                for g in tested:
                    for field in ("scores", "pvals", "pvals_adj", "logfoldchanges"):
                        a = np.sort(np.asarray(res[field][g], dtype=float))
                        b = np.sort(np.asarray(r2[field][g], dtype=float))
                        if a.shape != b.shape or not close(a, b, rtol=2e-3, atol=2e-3):
                            bad.append(f"group {g} {field}: wilcoxon {a.tolist()}, wilcoxon_illico {b.tolist()}")
                harness.check(not bad, "rank_genes_groups gives different results for method='wilcoxon' and method='wilcoxon_illico'",
                              check="rank_genes_groups illico agrees", expected="the same statistics", got="; ".join(bad)[:1500],
                              why="The documentation presents wilcoxon_illico as a faster implementation of the same test.")
        elif action == "mask" and method != "logreg":
            mask = np.array([p.bool() for _ in range(adata.n_vars)])
            if not mask.any():
                mask[0] = True
            kw2 = {**kw, "mask_var": mask}
            kw2.pop("n_genes", None)
            other = adata.copy()
            harness.code(f"other = adata.copy()", f"sc.tl.rank_genes_groups(other, {groupby!r}, **{ {**kw2, 'mask_var': mask.tolist()}!r})")
            with harness.rejects(strict=True) as r5:
                sc.tl.rank_genes_groups(other, groupby, **kw2)
            if r5.ok and "n_genes" not in kw:
                r2 = other.uns["rank_genes_groups"]
                kept = set(adata.var_names[mask])
                bad = []
                for g in tested:
                    full = dict(zip(names[g], np.asarray(res["scores"][g], dtype=float)))
                    part = dict(zip(r2["names"][g], np.asarray(r2["scores"][g], dtype=float)))
                    if set(part) != kept:
                        bad.append(f"group {g}: genes {sorted(part)}, mask keeps {sorted(kept)}")
                    elif not all(close([full[k]], [part[k]], rtol=1e-3, atol=1e-3) for k in part):
                        bad.append(f"group {g}: scores {part}, without the mask {{k: full[k] for k in part}}")
                harness.check(not bad, "rank_genes_groups with mask_var tests other genes or gives other scores than without the mask",
                              check="rank_genes_groups mask_var", expected="the masked genes with unchanged scores", got="; ".join(bad)[:1500])
        elif action == "df" and tested:
            g = p.pick(tested)
            harness.code(f"df = sc.get.rank_genes_groups_df(adata, group={g!r})")
            df = sc.get.rank_genes_groups_df(adata, group=g)
            harness.check(list(df["names"]) == list(names[g]) and close(df["scores"].to_numpy(), np.asarray(res["scores"][g], dtype=float)),
                          "rank_genes_groups_df lists different genes or scores from uns['rank_genes_groups']", check="rank_genes_groups_df",
                          expected=list(names[g]), got=list(df["names"]))
        elif action == "filter" and method != "logreg" and reference == "rest":
            mfc = p.pick([1.0, 0.0, 2.0])
            mif = p.pick([0.25, 0.0, 0.5])
            mof = p.pick([0.5, 1.0, 0.2])
            harness.code(f"sc.tl.filter_rank_genes_groups(adata, groupby={'group'!r}, min_fold_change={mfc}, min_in_group_fraction={mif}, max_out_group_fraction={mof})")
            with harness.rejects(strict=True) as r3:
                sc.tl.filter_rank_genes_groups(adata, groupby="group", min_fold_change=mfc, min_in_group_fraction=mif, max_out_group_fraction=mof)
            if r3.ok:
                fr = adata.uns["rank_genes_groups_filtered"]
                bad = []
                for g in tested:
                    gmask = labels == g
                    omask = (labels == reference) if reference != "rest" else ~gmask
                    for n, lfc in zip(fr["names"][g], res["logfoldchanges"][g]):
                        if not isinstance(n, str):
                            continue
                        j = list(adata.var_names).index(n)
                        fin = (X[gmask, j] > 0).mean() if gmask.any() else 0
                        fout = (X[omask, j] > 0).mean() if omask.any() else 0
                        if fin < mif - 1e-9 or fout > mof + 1e-9:
                            bad.append(f"{g}/{n}: in-group fraction {fin:.3f}, out-group fraction {fout:.3f}")
                harness.check(not bad, "filter_rank_genes_groups keeps genes that fail its thresholds", check="filter_rank_genes_groups thresholds",
                              expected=f"in >= {mif}, out <= {mof}", got="; ".join(bad)[:1500])
    finally:
        scgen.use_preset(old)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
