#!/usr/bin/env python3
"""Fuzz Scanpy's trajectory tools and the helpers that other targets do not call.

Each input draws cells along a branching path (so that pseudotime and branch detection have something
to find), the settings preset, and one mode (picked by the last byte):

* ``dpt``: ``neighbors`` (kNN or dense Gaussian kernel), ``diffmap`` and ``dpt`` with fuzzed ``n_dcs``,
  ``n_branchings``, ``min_group_size`` and ``allow_kendall_tau_shift``; the root is given as ``iroot`` or as
  an expression vector ``xroot``. Checks: the eigenvalues are sorted and at most 1; the root has
  pseudotime 0 and all finite values are in [0, 1]; the order is a permutation of the cells; every cell
  has a branch group; shuffling the cells shuffles the pseudotime and nothing else.
* ``paga``: ``paga`` over given groups for both models, on a kNN graph and on a dense graph, with and
  without a velocity graph. Checks: the group graph is symmetric with an empty diagonal; the tree uses
  only edges of the graph; shuffling the cells leaves the group graph unchanged;
  ``paga_compare_paths`` of an object with itself agrees on every step; ``umap(init_pos="paga")`` starts from
  the group positions and returns finite coordinates for every cell.
* ``groups``: ``compute_association_matrix_of_groups`` vs a pandas cross table, for every normalization;
  ``identify_groups``; ``select_groups``.
* ``builtin``: ``sc.datasets.blobs`` (shape, labels, seed), the data sets that ship with Scanpy, and the gene
  network simulator ``sc.tl.sim`` (time points times realizations, finite values, the same data for the same seed).
* ``sample``: ``sc.pp.sample`` on an AnnData and on arrays, by fraction or count, with and without
  replacement, along both axes, with a mask or probabilities. Checks: the size; the picked rows are rows
  of the data; no row twice without replacement; only rows with a nonzero probability.
* ``qc``: ``calculate_qc_metrics`` and ``describe_obs`` / ``describe_var`` with ``qc_vars``, ``percent_top``,
  ``log1p`` and a layer, vs NumPy.
* ``transforms``: ``sc.pp.sqrt`` and ``sc.pp.log1p`` on arrays and AnnData objects (``base``, ``layer``, ``obsm``,
  ``chunked``, ``copy``) vs NumPy; ``top_proportions`` and ``top_segment_proportions`` vs a sort in NumPy.
"""

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

import scgen  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
scgen.warm_up()

MODES = ["dpt", "paga", "groups", "sample", "qc", "transforms", "builtin"]
WHY = "Pseudotime and the graph of cell groups are read as the order of biological events."


def close(a, b, rtol=1e-4, atol=1e-5):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def v1():
    return scgen.preset() == "scanpy-v1"


def col(name):
    """A reference to an ``obs`` column as the active preset spells it."""
    return name if v1() else f"obs.{name}"


def path_data(p):
    """Cells along a path that splits in two, with a group label per stretch of the path."""
    import anndata as ad

    n = p.int(8, 36)
    seed = p.int(0, 999)
    noise = p.pick([0.0, 0.01, 0.05])
    branch_at = p.pick([0.3, 0.5, 0.7, 2.0])  # 2.0: no branch
    k = p.int(2, 4)
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    side = np.where(t > branch_at, (t - branch_at) * (np.arange(n) % 2 * 2 - 1), 0.0)
    X = np.c_[t, side, t ** 2, rng.normal(scale=0.01, size=n)] + rng.normal(scale=noise, size=(n, 4))
    X = np.round(X, 5)
    labels = [str(min(int(x * k), k - 1)) for x in t]  # paga_compare_paths wants groups named "0", "1", ...
    adata = ad.AnnData(X.astype(np.float64), obs=pd.DataFrame({"group": pd.Categorical(labels)}, index=[f"c{i}" for i in range(n)]),
                       var=pd.DataFrame(index=[f"g{j}" for j in range(4)]))
    lines = [f"n, k = {n}, {k}", f"rng = np.random.default_rng({seed})", "t = np.linspace(0, 1, n)",
             f"side = np.where(t > {branch_at}, (t - {branch_at}) * (np.arange(n) % 2 * 2 - 1), 0.0)",
             f"X = np.round(np.c_[t, side, t ** 2, rng.normal(scale=0.01, size=n)] + rng.normal(scale={noise}, size=(n, 4)), 5)",
             "adata = ad.AnnData(X, obs=pd.DataFrame({'group': pd.Categorical([str(min(int(x * k), k - 1)) for x in t])}, "
             "index=[f'c{i}' for i in range(n)]), var=pd.DataFrame(index=[f'g{j}' for j in range(4)]))"]
    return adata, lines


def graph(p, adata):
    """Run ``neighbors`` with a kNN or a dense kernel; return False when Scanpy refuses."""
    knn = harness.setting("knn", p.bool() or p.bool(), True)
    method = harness.setting("method", p.pick(["umap", "gauss"]) if knn else "gauss", "umap")
    k = p.int(2, min(10, adata.n_obs - 1))
    harness.code(f"sc.pp.neighbors(adata, n_neighbors={k}, use_rep='X', method={method!r}, knn={knn})")
    with harness.rejects() as r:  # the neighbors target checks this call
        sc.pp.neighbors(adata, n_neighbors=k, use_rep="X", method=method, knn=knn)
    return r.ok


def shuffled(p, adata):
    perm = np.random.default_rng(p.int(0, 999)).permutation(adata.n_obs)
    return adata[perm].copy(), perm


def mode_dpt(p, adata):
    if not graph(p, adata):
        return
    n = adata.n_obs
    n_comps = p.int(2, min(8, n - 2))
    harness.code(f"sc.tl.diffmap(adata, n_comps={n_comps})")
    with harness.rejects(strict=True) as r:
        sc.tl.diffmap(adata, n_comps=n_comps)
    if not r.ok:
        return
    evals = np.asarray(adata.uns["diffmap_evals"] if "diffmap_evals" in adata.uns else adata.uns["diffmap"]["evals"] if isinstance(adata.uns.get("diffmap"), dict) else [])
    if evals.size:
        harness.check(bool(np.all(np.diff(evals) <= 1e-6)) and bool(evals.max() <= 1 + 1e-4), "diffmap eigenvalues are not sorted or exceed 1",
                      check="diffmap eigenvalues", expected="descending values, at most 1", got=evals.tolist(), why=WHY)
    root = p.int(0, n - 1)
    by_x = p.bool()
    if by_x:
        adata.var["xroot"] = adata.X[root].copy()
        harness.code(f"adata.var['xroot'] = adata.X[{root}].copy()")
    else:
        adata.uns["iroot"] = root
        harness.code(f"adata.uns['iroot'] = {root}")
    base = adata.copy()
    n_dcs = harness.setting("n_dcs", p.pick([10, 2, 3, n_comps]), 10)
    branchings = harness.setting("n_branchings", p.pick([0, 0, 1, 2]), 0)
    group_size = harness.setting("min_group_size", p.pick([0.01, 0.2, 2, 5]), 0.01)
    shift = harness.setting("allow_kendall_tau_shift", p.bool(), True)
    kw = dict(n_dcs=n_dcs, n_branchings=branchings, min_group_size=group_size, allow_kendall_tau_shift=shift)
    harness.code(f"sc.tl.dpt(adata, {', '.join(f'{k}={v!r}' for k, v in kw.items())})", "print(adata.obs)")
    with harness.rejects(strict=True) as r:
        sc.tl.dpt(adata, **kw)
    if not r.ok:
        return
    time = adata.obs["dpt_pseudotime"].to_numpy(dtype=float)
    finite = time[np.isfinite(time)]
    used_root = int(adata.uns["iroot"])
    duplicates_of_root = [i for i in range(n) if np.array_equal(base.X[i], base.X[root])]
    harness.check(not by_x or used_root in duplicates_of_root, "dpt picks another root cell than the one whose expression is xroot",
                  check="dpt root from xroot", expected=duplicates_of_root, got=used_root, why=WHY)
    if not np.isfinite(time).all():  # cells that the graph does not connect to the root have no pseudotime
        return
    harness.check(time[used_root] == 0 and bool(np.all((finite >= 0) & (finite <= 1 + 1e-6))),
                  "dpt pseudotime is not 0 at the root, or leaves [0, 1]", check="dpt pseudotime range",
                  expected="0 at the root, all finite values in [0, 1]", got=time.tolist(), why=WHY)
    if "dpt_groups" in adata.obs:
        harness.check(not adata.obs["dpt_groups"].isna().any(), "dpt leaves cells without a branch group", check="dpt groups cover the cells",
                      expected="a group for every cell", got=adata.obs["dpt_groups"].astype(str).tolist(), why=WHY)
        order = adata.obs["dpt_order_indices"].to_numpy() if "dpt_order_indices" in adata.obs else None
        if order is not None:
            harness.check(sorted(order.tolist()) == list(range(n)), "dpt_order_indices is not a permutation of the cells",
                          check="dpt order is a permutation", expected=list(range(n)), got=order.tolist(), why=WHY)
    if branchings == 0 and not by_x and p.bool():
        other, perm = shuffled(p, base)
        other.uns["iroot"] = int(np.flatnonzero(perm == root)[0])
        with harness.rejects(strict=True) as r:
            sc.tl.dpt(other, **kw)
        if r.ok:
            got = other.obs["dpt_pseudotime"].to_numpy(dtype=float)
            harness.code(f"perm = {perm.tolist()!r}  # the same cells in another order give another pseudotime")
            harness.check(close(got, time[perm], rtol=1e-3, atol=1e-4), "dpt pseudotime changes when the cells are stored in another order",
                          check="dpt does not depend on cell order", expected=time[perm].tolist(), got=got.tolist(), why=WHY)


def mode_paga(p, adata):
    if not graph(p, adata):
        return
    model = harness.setting("model", p.pick(["v1.2", "v1.0"]), "v1.2")
    velocity = p.int(0, 3) == 0
    n = adata.n_obs
    if velocity:
        rng = np.random.default_rng(p.int(0, 99))
        g = sp.csr_matrix(np.round(rng.random((n, n)) * (rng.random((n, n)) < 0.3), 3))
        adata.uns["velocity_graph"] = g
        harness.code(f"adata.uns['velocity_graph'] = sp.csr_matrix(np.array({g.toarray().tolist()!r}))")
    base = adata.copy()
    harness.code(f"sc.tl.paga(adata, {col('group')!r}, model={model!r}, use_rna_velocity={velocity})", "print(adata.uns['paga'])")
    with harness.rejects(strict=True) as r:
        sc.tl.paga(adata, col("group"), model=model, use_rna_velocity=velocity)
    if not r.ok:
        return
    k = len(adata.obs["group"].cat.categories)
    res = adata.uns["paga"]
    if velocity:
        for key in ("transitions_confidence", "transitions_ttest"):
            if key in res:
                got = scgen.dense(res[key])
                harness.check(got.shape == (k, k) and not np.isnan(got.astype(float)).any(), f"paga {key} is not a finite matrix over the groups",
                              check="paga transitions shape", expected=f"a finite {k}x{k} matrix", got=got.tolist(), why=WHY)
        return
    conn = scgen.dense(res["connectivities"]).astype(float)
    tree = scgen.dense(res["connectivities_tree"]).astype(float)
    harness.check(conn.shape == (k, k) and close(conn, conn.T) and bool(np.all(np.diag(conn) == 0)) and bool(np.all(conn >= 0)) and not np.isnan(conn).any(),
                  "paga connectivities are not a symmetric graph over the groups", check="paga graph is symmetric",
                  expected=f"a symmetric {k}x{k} matrix with an empty diagonal", got=conn.tolist(), why=WHY)
    harness.check(bool(np.all((tree != 0) <= ((conn != 0) | (conn.T != 0)))) and int((tree != 0).sum()) <= max(k - 1, 0),
                  "paga's tree uses an edge that the group graph does not have, or has too many edges", check="paga tree is inside the graph",
                  expected="at most k-1 edges of connectivities", got=tree.tolist(), why=WHY)
    with harness.rejects(strict=not v1()) as r:  # under the v2 preset the call raises KeyError '0' (found by the recipes target)
        same = sc.tl.paga_compare_paths(adata, adata)
    if r.ok and v1():
        harness.code("print(sc.tl.paga_compare_paths(adata, adata))")
        steps, paths = same.n_steps, same.n_paths
        if not (isinstance(steps, float) and np.isnan(steps)):
            harness.check(close(same.frac_steps, 1.0) and close(same.frac_paths, 1.0), "paga_compare_paths finds differences between an object and itself",
                          check="paga_compare_paths of an object with itself", expected="frac_steps = frac_paths = 1",
                          got=(same.frac_steps, steps, same.frac_paths, paths), why=WHY)
    if p.int(0, 3) == 0:
        pos = np.random.default_rng(p.int(0, 99)).random((k, 2)).round(3)
        adata.uns["paga"]["pos"] = pos
        harness.code(f"adata.uns['paga']['pos'] = np.array({pos.tolist()!r})", "sc.tl.umap(adata, init_pos='paga', maxiter=5)", "print(adata.obsm)")
        with harness.rejects(strict=True) as r:
            sc.tl.umap(adata, init_pos="paga", maxiter=5)
        if r.ok:
            emb = np.asarray(adata.obsm["X_umap" if "X_umap" in adata.obsm else "umap"], dtype=float)
            harness.check(emb.shape == (adata.n_obs, 2) and bool(np.isfinite(emb).all()), "umap started from PAGA positions returns missing or infinite coordinates",
                          check="umap from paga positions", expected=f"finite coordinates of shape ({adata.n_obs}, 2)", got=emb.tolist(), why=WHY)
    if p.bool():
        other, perm = shuffled(p, base)
        if velocity:
            other.uns["velocity_graph"] = base.uns["velocity_graph"][perm][:, perm]
        with harness.rejects(strict=True) as r:
            sc.tl.paga(other, col("group"), model=model, use_rna_velocity=velocity)
        if r.ok:
            got = scgen.dense(other.uns["paga"]["connectivities"]).astype(float)
            harness.code(f"perm = {perm.tolist()!r}  # adata[perm] gives another group graph")
            harness.check(close(got, conn, rtol=1e-3, atol=1e-5), "paga connectivities change when the cells are stored in another order",
                          check="paga does not depend on cell order", expected=conn.tolist(), got=got.tolist(), why=WHY)


def mode_groups(p, adata):
    n = adata.n_obs
    pred = [f"p{p.int(0, 2)}" for _ in range(n)]
    adata.obs["pred"] = pd.Categorical(pred)
    harness.code(f"adata.obs['pred'] = pd.Categorical({pred!r})")
    what = p.pick(["association", "identify", "select"])
    harness.feature("groups", what)
    table = pd.crosstab(adata.obs["pred"].to_numpy(), adata.obs["group"].to_numpy())
    if what == "association":
        norm = harness.setting("normalization", p.pick(["prediction", "reference"]), "prediction")
        names = harness.setting("max_n_names", p.pick([2, None, 1]), 2)
        threshold = harness.setting("threshold", p.pick([0.01, 0.5, 0.0]), 0.01)
        harness.code(f"res = sc._utils.compute_association_matrix_of_groups(adata, 'pred', 'group', normalization={norm!r}, "
                     f"threshold={threshold}, max_n_names={names})", "print(res)")
        with harness.rejects(strict=True) as r:
            res = sc._utils.compute_association_matrix_of_groups(adata, "pred", "group", normalization=norm, threshold=threshold, max_n_names=names)
        if not r.ok:
            return
        want = table.to_numpy().astype(float)
        want = want / want.sum(1, keepdims=True) if norm == "prediction" else want / want.sum(0, keepdims=True)
        got = np.asarray(res.asso_matrix, dtype=float)
        harness.check(got.shape == want.shape and close(got, want), f"compute_association_matrix_of_groups(normalization={norm!r}) differs from the cross table",
                      check="association matrix equals the cross table", expected=want.tolist(), got=got.tolist(),
                      why="Cluster labels are matched to reference labels with this table.")
    elif what == "identify":
        harness.code("print(sc._utils.identify_groups(adata.obs['group'].values, adata.obs['pred'].values))")
        with harness.rejects(strict=True) as r:
            res = sc._utils.identify_groups(adata.obs["group"].to_numpy(), adata.obs["pred"].to_numpy())
        if not r.ok:
            return
        for g, best in res.items():
            counts = table[g]
            score = {q: min(counts[q] / table.loc[q].sum(), counts[q] / counts.sum()) for q in counts.index if counts[q] > 0}
            harness.check(sorted(best) == sorted(score) and np.isclose(score[best[0]], max(score.values())),
                          "identify_groups does not name the predicted group with the largest overlap first", check="identify_groups best match",
                          expected=sorted(score, key=score.get, reverse=True), got=list(best), why="Cluster labels are matched with this function.")
    else:
        cats = list(adata.obs["group"].cat.categories)
        chosen = [c for c in cats if p.bool()] or "all"
        harness.code(f"names, masks = sc._utils.select_groups(adata, {chosen!r}, 'group')", "print(names, masks)")
        with harness.rejects(strict=True) as r:
            names, masks = sc._utils.select_groups(adata, chosen, "group")
        if not r.ok:
            return
        want_names = cats if chosen == "all" else chosen
        harness.check(list(names) == list(want_names), "select_groups returns other group names than asked for", check="select_groups names",
                      expected=want_names, got=list(names), why="Per-group statistics are computed on these masks.")
        for name, mask in zip(names, masks):
            want = (adata.obs["group"] == name).to_numpy()
            harness.check(np.array_equal(np.asarray(mask, dtype=bool), want), f"select_groups marks other cells than the cells of group {name!r}",
                          check="select_groups masks", expected=want.tolist(), got=np.asarray(mask).tolist(), why="Per-group statistics are computed on these masks.")


def mode_sample(p, adata):
    n, m = adata.shape
    axis = harness.setting("axis", p.pick(["obs", "var", 0, 1]), "obs")
    size = n if axis in ("obs", 0) else m
    replace = harness.setting("replace", p.bool(), False)
    by_n = p.bool()
    count = p.int(0, size + (3 if replace else 0))
    fraction = p.pick([0.0, 0.25, 0.5, 1.0, 1.5 if replace else 0.75])
    kind = p.pick(["anndata_copy", "anndata_inplace", "dense", "csr"])
    seed = p.int(0, 99)
    kw = {"n": count} if by_n else {"fraction": fraction}
    kw.update(rng=seed, replace=replace, axis=axis)
    weights = None
    pmode = p.pick(["none", "mask", "probabilities"])
    if pmode == "mask":
        weights = np.array([p.bool() for _ in range(size)])
        kw["p"] = weights
    elif pmode == "probabilities":
        raw = np.array([p.int(0, 3) for _ in range(size)], dtype=float)
        if raw.sum() > 0:
            weights = raw / raw.sum()
            kw["p"] = weights
    want_size = count if by_n else None
    X = adata.X.copy()
    src_kw = ", ".join(f"{k}={v.tolist() if isinstance(v, np.ndarray) else v!r}" for k, v in kw.items())
    names = list(adata.obs_names if axis in ("obs", 0) else adata.var_names)
    if kind.startswith("anndata"):
        copy = kind == "anndata_copy"
        harness.code(f"out = sc.pp.sample(adata, {src_kw}, copy={copy})", "print((out or adata).shape)")
        with harness.rejects(strict=True) as r:
            out = sc.pp.sample(adata, **kw, copy=copy)
        if not r.ok:
            return
        res = out if copy else adata
        picked = list(res.obs_names if axis in ("obs", 0) else res.var_names)
        idx = [names.index(x) for x in picked]
        sub = np.asarray(res.X)
    else:
        data = X if kind == "dense" else sp.csr_matrix(X)
        harness.code(f"sub, idx = sc.pp.sample({'adata.X' if kind == 'dense' else 'sp.csr_matrix(adata.X)'}, {src_kw})", "print(idx)")
        with harness.rejects(strict=True) as r:
            sub, idx = sc.pp.sample(data, **kw)
        if not r.ok:
            return
        idx = [int(i) for i in np.asarray(idx)]
        sub = scgen.dense(sub)
    why = "Subsampling must return real cells; a wrong row or a wrong size biases every later statistic."
    if want_size is not None:
        harness.check(len(idx) == want_size, "sample returns another number of rows than n", check="sample size", expected=want_size, got=len(idx), why=why)
    else:
        harness.check(abs(len(idx) - fraction * size) <= 1, "sample returns another share of the rows than fraction", check="sample fraction",
                      expected=fraction * size, got=len(idx), why=why)
    harness.check(all(0 <= i < size for i in idx) and (replace or len(set(idx)) == len(idx)), "sample without replacement returns a row twice, or an index outside the data",
                  check="sample indices", expected="unique indices inside the data", got=idx, why=why)
    want = X[idx] if axis in ("obs", 0) else X[:, idx]
    harness.check(sub.shape == want.shape and close(sub, want), "sample returns rows that are not the rows at the returned indices", check="sample rows",
                  expected=want.tolist(), got=np.asarray(sub).tolist(), why=why)
    if weights is not None:
        allowed = set(np.flatnonzero(weights > 0).tolist())
        harness.check(set(idx) <= allowed, "sample picks a row whose probability is zero", check="sample respects p", expected=sorted(allowed),
                      got=idx, why=why)


def mode_qc(p, adata):
    counts, _, src = scgen.counts(p, max_n=12, max_m=8)
    import anndata as ad

    n, m = counts.shape
    a = ad.AnnData(counts, obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]), var=pd.DataFrame(index=[f"g{j}" for j in range(m)]))
    X = scgen.dense(counts).astype(np.float64)
    flags = [p.bool() for _ in range(m)]
    a.var["mt"] = flags
    tops = sorted({p.int(1, m + 2) for _ in range(p.int(0, 3))})
    log1p = harness.setting("log1p", p.bool() or p.bool(), True)
    qc_vars = ["mt"] if p.bool() else []
    use_layer = p.bool()
    if use_layer:
        a.layers["twice"] = a.X * 2
        X = X * 2
    kw = dict(qc_vars=qc_vars, percent_top=tops or None, log1p=log1p, inplace=False)
    if use_layer:
        kw["layer"] = "twice"
    harness.code(*scgen.BUILDER.splitlines(), src, "adata = ad.AnnData(X)", f"adata.var['mt'] = {flags!r}",
                 "adata.layers['twice'] = adata.X * 2" if use_layer else "",
                 f"obs, var = sc.pp.calculate_qc_metrics(adata, {', '.join(f'{k}={v!r}' for k, v in kw.items())})", "print(obs, var)")
    with harness.rejects(strict=True) as r:
        res = sc.pp.calculate_qc_metrics(a, **kw)
        obs, var = res[0], res[1]
    if not r.ok:
        return
    why = "Cells and genes are filtered by these numbers at the start of every analysis."
    total = X.sum(1)
    checks = {"total_counts": total, "n_genes_by_counts": (X != 0).sum(1)}
    if log1p:
        checks["log1p_total_counts"] = np.log1p(total)
    if qc_vars:
        mt = X[:, np.array(flags)].sum(1)
        checks["total_counts_mt"] = mt
        if (total > 0).all():
            checks["pct_counts_mt"] = 100 * mt / total
    for top in tops:
        if top <= m and (total > 0).all():
            checks[f"pct_counts_in_top_{top}_genes"] = 100 * np.sort(X, axis=1)[:, ::-1][:, :top].sum(1) / total
    for name, want in checks.items():
        if name in obs:
            harness.check(close(obs[name].to_numpy(dtype=float), want, rtol=1e-4, atol=1e-4), f"calculate_qc_metrics gives another {name} than NumPy",
                          check=f"qc {name.split('_top_')[0]}", expected=np.asarray(want, dtype=float).tolist(), got=obs[name].tolist(), why=why)
    vchecks = {"n_cells_by_counts": (X != 0).sum(0), "mean_counts": X.mean(0), "total_counts": X.sum(0),
               "pct_dropout_by_counts": 100 * (1 - (X != 0).sum(0) / n)}
    for name, want in vchecks.items():
        if name in var:
            harness.check(close(var[name].to_numpy(dtype=float), want, rtol=1e-4, atol=1e-4), f"calculate_qc_metrics gives another per-gene {name} than NumPy",
                          check=f"qc var {name}", expected=np.asarray(want, dtype=float).tolist(), got=var[name].tolist(), why=why)


def mode_transforms(p, adata):
    from scanpy.preprocessing import _qc

    counts, _, src = scgen.counts(p, max_n=10, max_m=8)
    X = scgen.dense(counts).astype(np.float64)
    n, m = X.shape
    harness.code(*scgen.BUILDER.splitlines(), src)
    what = p.pick(["sqrt", "log1p", "top"])
    harness.feature("transform", what)
    why = "Every later step reads the transformed counts."
    if what == "top":
        top = p.int(1, m + 1)
        data = counts if p.bool() else X
        harness.code(f"from scanpy.preprocessing import _qc; print(_qc.top_proportions({'X' if data is counts else 'np.asarray(X.todense()) if hasattr(X, \'todense\') else X'}, {top}))")
        with harness.rejects(strict=True) as r:
            got = np.asarray(_qc.top_proportions(data, top), dtype=float)
        total = X.sum(1, keepdims=True)
        if r.ok and (total > 0).all() and top <= m:
            want = np.cumsum(np.sort(X, axis=1)[:, ::-1][:, :top], axis=1) / total
            harness.check(close(got, want), "top_proportions differs from the share of the largest counts", check="top_proportions",
                          expected=want.tolist(), got=got.tolist(), why="The share of counts in the top genes is a quality measure of a cell.")
        ns = sorted({p.int(1, m) for _ in range(p.int(1, 3))})
        with harness.rejects(strict=True) as r:
            got = np.asarray(_qc.top_segment_proportions(counts, ns), dtype=float)
        if r.ok and (total > 0).all():
            want = np.stack([np.sort(X, axis=1)[:, ::-1][:, :k].sum(1) for k in ns], axis=1) / total
            harness.code(f"print(_qc.top_segment_proportions(X, {ns}))")
            harness.check(close(got, want), "top_segment_proportions differs from the share of the largest counts", check="top_segment_proportions",
                          expected=want.tolist(), got=got.tolist(), why="The share of counts in the top genes is a quality measure of a cell.")
        return
    import anndata as ad

    container = p.pick(["array", "anndata", "anndata_copy"])
    chunked = harness.setting("chunked", p.int(0, 3) == 0, False)
    chunk = p.int(1, n + 1)
    kw = {}
    if what == "log1p":
        base = harness.setting("base", p.pick([None, None, 2, 10, 1.5]), None)
        if base is not None:
            kw["base"] = base
        want = np.log1p(X) if base is None else np.log1p(X) / np.log(base)
    else:
        want = np.sqrt(X)
    func = getattr(sc.pp, what)
    if container == "array":
        harness.code(f"print(sc.pp.{what}(X, {''.join(f'{k}={v!r}, ' for k, v in kw.items())}copy=True))")
        before = scgen.dense(counts).copy()
        with harness.rejects(strict=True) as r:
            got = func(counts, **kw, copy=True)  # without copy=True, log1p works in place on an array
        if not r.ok:
            return
        harness.check(got is not None and close(scgen.dense(got), want), f"sc.pp.{what} on an array differs from NumPy", check=f"{what} of an array",
                      expected=want.tolist(), got=None if got is None else scgen.dense(got).tolist(), why=why)
        harness.check(np.array_equal(scgen.dense(counts), before), f"sc.pp.{what} changes the array that it was given", check=f"{what} leaves its input",
                      expected=before.tolist(), got=scgen.dense(counts).tolist(), why=why)
        return
    a = ad.AnnData(counts.copy())
    where = "X"
    if what == "log1p":
        where = p.pick(["X", "X", "layer", "obsm"])
        if where == "layer":
            a.layers["raw"] = counts.copy()
            kw["layer"] = "raw"
        elif where == "obsm":
            a.obsm["rep"] = X.copy()
            kw["obsm"] = "rep"
    if chunked and where == "X":
        kw.update(chunked=True, chunk_size=chunk)
    copy = container == "anndata_copy"
    harness.code("adata = ad.AnnData(X.copy()); adata.layers['raw'] = X.copy(); adata.obsm['rep'] = np.asarray(X.todense()) if hasattr(X, 'todense') else X.copy()",
                 f"out = sc.pp.{what}(adata, {', '.join(f'{k}={v!r}' for k, v in kw.items())}, copy={copy})", "print(out or adata, (out or adata).X)")
    with harness.rejects(strict=True) as r:
        out = func(a, **kw, copy=copy)
    if not r.ok:
        return
    res = out if copy else a
    harness.check(res is not None, f"sc.pp.{what}(copy=True) returns nothing", check=f"{what} copy returns an object", expected="an AnnData", got=None, why=why)
    got = scgen.dense(res.X if where == "X" else res.layers["raw"] if where == "layer" else res.obsm["rep"])
    harness.check(close(got, want), f"sc.pp.{what} on an AnnData differs from NumPy", check=f"{what} of an AnnData ({where})", expected=want.tolist(),
                  got=np.asarray(got).tolist(), why=why)
    if where != "X":
        harness.check(close(scgen.dense(res.X), X), f"sc.pp.{what} of a layer or obsm entry also changes X", check=f"{what} leaves X", expected=X.tolist(),
                      got=scgen.dense(res.X).tolist(), why=why)
    if copy:
        harness.check(close(scgen.dense(a.X), X) and (where != "layer" or close(scgen.dense(a.layers["raw"]), X)), f"sc.pp.{what}(copy=True) changes the original object",
                      check=f"{what} copy leaves the original", expected=X.tolist(), got=scgen.dense(a.X).tolist(), why=why)
    if what == "log1p" and where == "X":
        harness.check(res.uns.get("log1p", {}).get("base", "missing") == kw.get("base"), "log1p does not record the base that it used in uns['log1p']",
                      check="log1p records its base", expected=kw.get("base"), got=res.uns.get("log1p"), why="rank_genes_groups reads this base to compute fold changes.")


def mode_builtin(p, adata):
    """The data sets that ship with Scanpy and the gene network simulator behind two of them."""
    why = "Tutorials and tests start from these data sets. A changed shape or label breaks every result that follows."
    what = p.pick(["blobs", "blobs", "simulate", "simulate", "simulate", "shipped"])
    harness.feature("builtin", what)
    if what == "blobs":
        kw = dict(n_variables=p.int(1, 8), n_centers=p.int(1, 6), n_observations=p.int(1, 60), cluster_std=p.pick([1.0, 0.1, 3.0]))
        seed = p.int(0, 50)
        harness.code(f"a = sc.datasets.blobs(rng={seed}, **{kw!r})", "print(a.shape, a.obs['blobs'].value_counts())")
        with harness.rejects(strict=True) as r:
            first = sc.datasets.blobs(rng=seed, **kw)
            second = sc.datasets.blobs(rng=seed, **kw)
            other = sc.datasets.blobs(rng=seed + 1, **kw)
        if not r.ok:
            return
        harness.check(first.shape == (kw["n_observations"], kw["n_variables"]), "blobs returns another shape than asked for", check="blobs shape",
                      expected=(kw["n_observations"], kw["n_variables"]), got=first.shape, why=why)
        labels = set(first.obs["blobs"].astype(str))
        harness.check(labels <= {str(i) for i in range(kw["n_centers"])} and len(labels) == min(kw["n_centers"], kw["n_observations"]),
                      "blobs labels its cells with other centers than the ones asked for", check="blobs labels", expected=min(kw["n_centers"], kw["n_observations"]), got=sorted(labels), why=why)
        harness.check(np.array_equal(first.X, second.X), "blobs gives different data for the same seed", check="blobs seed", expected="equal data", got="different data", why=why)
        if first.X.size >= 4:
            harness.check(not np.array_equal(first.X, other.X), "blobs gives the same data for two seeds", check="blobs other seed", expected="different data", got="equal data", why=why)
        return
    if what == "shipped":
        name = p.pick(["krumsiek11", "toggleswitch", "pbmc68k_reduced"])
        harness.code(f"a = sc.datasets.{name}()", "print(a)")
        with harness.rejects(strict=True) as r:
            data = getattr(sc.datasets, name)()
        if not r.ok:
            return
        want = {"krumsiek11": (640, 11), "toggleswitch": (200, 2), "pbmc68k_reduced": (700, 765)}[name]
        harness.check(data.shape == want and (v1() or data.obs_names.is_unique), f"sc.datasets.{name} has another shape than documented, or repeated cell names",
                      check="shipped data", expected=want, got=data.shape, why=why)
        if name == "krumsiek11":
            counts = data.obs["cell_type"].value_counts().to_dict()
            harness.check(counts == {"progenitor": 320, "Mo": 80, "Ery": 80, "Mk": 80, "Neu": 80}, "krumsiek11 labels its cell types differently than documented",
                          check="krumsiek11 cell types", expected="320 progenitors and 80 per fate", got=counts, why=why)
        return
    model = p.pick(["toggleswitch", "toggleswitch", "krumsiek11"])
    kw = dict(tmax=p.int(2, 30), nrRealizations=p.int(1, 3), step=p.pick([1, 2, 5]), branching=False)
    if p.bool():
        kw["noiseObs"] = p.pick([0.0, 0.01, 0.5])
    if p.bool():
        kw["noiseDyn"] = p.pick([0.0, 0.001, 0.1])
    seed = p.int(0, 30)
    both = p.int(0, 7) == 0
    harness.code(f"a = sc.tl.sim({model!r}, rng={seed}, **{kw!r})", "print(a.shape)")
    if both:
        with harness.rejects(TypeError) as r:
            sc.tl.sim(model, rng=seed, seed=seed, **kw)
        harness.check(not r.ok, "sim accepts a seed and a random generator together", check="sim seed and rng", expected="TypeError", got="data", why=why)
        return
    with harness.rejects(strict=True) as r:
        first = sc.tl.sim(model, rng=seed, **kw)
        second = sc.tl.sim(model, rng=seed, **kw)
    if not r.ok:
        return
    genes = 2 if model == "toggleswitch" else 11
    step = 5 if model == "krumsiek11" else kw["step"]  # the simulator fixes the step of this model
    rows = kw["nrRealizations"] * len(range(0, kw["tmax"], step))
    harness.check(first.shape == (rows, genes), "sim returns another number of time points or genes than tmax, step and the realizations give", check="sim shape",
                  expected=(rows, genes), got=first.shape, why="The simulator makes the reference data for trajectory methods.")
    harness.check(bool(np.all(np.isfinite(first.X))), "sim returns values that are not finite", check="sim finite", expected="finite values", got="NaN or infinite")
    harness.check(np.array_equal(first.X, second.X), "sim gives different data for the same seed", check="sim seed", expected="equal data", got="different data")
    harness.check(first.uns.get("iroot") == 0, "sim does not mark the first cell as the root", check="sim root", expected=0, got=first.uns.get("iroot"))


RUN = {"dpt": mode_dpt, "paga": mode_paga, "groups": mode_groups, "sample": mode_sample, "qc": mode_qc, "transforms": mode_transforms, "builtin": mode_builtin}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode)
    harness.note("mode", mode)
    preset = p.pick(["scanpy-v1", "scanpy-v2-preview"])
    harness.setting("preset", preset, "scanpy-v1")
    with harness.rejects(AttributeError) as r:
        scgen.use_preset(preset)
    if not r.ok:
        return
    adata, lines = path_data(p)
    harness.code(f"sc.settings.preset = {preset!r}", *lines, imports=scgen.IMPORTS)
    RUN[mode](p, adata)


def seeds():
    """Per mode, inputs of several lengths: the last byte picks the mode."""
    fills = [b"", b"\x01" * 30, b"\x02" * 60, bytes(range(1, 90)), bytes((i * 37 + 11) % 251 for i in range(120)),
             bytes((i * 101 + 7) % 256 for i in range(160)), bytes((i * 53 + 3) % 256 for i in range(100))]
    return [fill + bytes([m]) for m in range(len(MODES)) for fill in fills]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
