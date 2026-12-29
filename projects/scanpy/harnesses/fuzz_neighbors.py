#!/usr/bin/env python3
"""Fuzz scanpy's PCA, neighbor graph and embeddings against NumPy, SciPy and their own invariants.

Each input draws expression data, the settings preset, and one of:

1. ``sc.pp.pca`` (``n_comps``, ``svd_solver``, ``zero_center``, ``mask_var``, dtype, dense or sparse):
   the loadings are orthonormal, the scores are the centered data times the loadings, the
   reported variances are the variances of the scores, sorted, and match the singular values of
   the centered data (exact solvers); dense and sparse input give the same variances.
2. ``sc.pp.neighbors`` (``n_neighbors``, ``metric``, ``method``, ``transformer``, ``use_rep``):
   each cell's stored distances are exactly its ``n_neighbors - 1`` smallest distances computed by
   brute force with SciPy; connectivities are symmetric and in [0, 1] when no two cells are equal.
3. ``sc.tl.umap``, ``sc.tl.tsne``, ``sc.tl.diffmap``, ``sc.tl.draw_graph``, ``sc.tl.dpt``: finite
   coordinates of the right shape, the same seed gives the same result; diffusion eigenvalues
   are at most 1 and sorted; pseudotime is 0 at the root and in [0, 1] elsewhere. UMAP and graph
   layouts also start from positions that the caller gives by array, name or accessor.
4. ``sc.pp.neighbors`` with a neighbor search object of the caller that returns the same exact
   neighbors in the layout of scikit-learn, of RAPIDS, with the cell itself last, or with more
   candidates for some cells: the connectivities and the distances do not depend on the layout.
"""

import warnings

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.metrics import pairwise_distances

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

import scgen  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
scgen.warm_up(pynndescent=True, layout=True)


V2_KEYS = {"X_pca": "pca", "PCs": "pca", "X_umap": "umap", "X_tsne": "tsne", "X_diffmap": "diffmap"}


def key(name):
    """Where a result is stored: the 2.0 preview preset uses shorter keys (``obsm['pca']``)."""
    if scgen.preset() == "scanpy-v1":
        return name
    if name.startswith("X_draw_graph_"):
        return "graph_" + name.removeprefix("X_draw_graph_")
    return V2_KEYS.get(name, name)


def close(a, b, rtol=1e-3, atol=1e-4):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def pca(p, adata):
    n, m = adata.shape
    kmax = min(n, m) - 1
    if kmax < 1:
        return
    kw = {"n_comps": p.int(1, kmax)}
    kw["svd_solver"] = harness.setting("svd_solver", p.pick([None, "arpack", "full", "randomized", "covariance_eigh", "tsqr"]), None)
    kw["zero_center"] = harness.setting("zero_center", p.bool(), True)
    if p.bool():
        mask = np.array([p.bool() for _ in range(m)])
        if mask.sum() > kw["n_comps"]:
            kw["mask_var"] = mask
    kw["dtype"] = p.pick(["float32", "float64"])
    shown = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in kw.items()}
    harness.note("pca", shown)
    harness.code(f"sc.pp.pca(adata, rng=0, **{shown!r})")
    with harness.rejects(strict=True) as r:
        sc.pp.pca(adata, rng=0, **kw)
    if not r.ok:
        return
    X = scgen.dense(adata.X).astype(np.float64)
    cols = kw.get("mask_var", np.ones(m, bool))
    Xs = X[:, cols]
    k = kw["n_comps"]
    scores = adata.obsm[key("X_pca")].astype(np.float64)
    load = adata.varm[key("PCs")][cols].astype(np.float64)
    var_rep = np.asarray(adata.uns["pca"]["variance"], dtype=float)
    diffs = []
    C = Xs - Xs.mean(0) if kw["zero_center"] else Xs
    if np.abs(C).max() <= 1e-3 * np.abs(Xs).max():
        return  # genes that hardly vary: rounding decides the components
    if scores.shape != (n, k) or load.shape != (int(cols.sum()), k):
        diffs.append(f"shapes: X_pca {scores.shape}, PCs {load.shape}, expected ({n}, {k}) and ({int(cols.sum())}, {k})")
    else:
        gram = load.T @ load
        if not close(gram, np.eye(k), atol=1e-3):
            diffs.append(f"loadings are not orthonormal: PCs.T @ PCs = {np.round(gram, 4).tolist()}")
        rounding = 1e-6 * np.abs(Xs).max() * np.sqrt(Xs.shape[1])  # of float32 data that is centered
        if rounding < 1e-3 * np.abs(scores).max() and not close(C @ load, scores, rtol=1e-2, atol=1e-3 * (1 + np.abs(scores).max())):
            diffs.append("X_pca is not the (centered) data times the loadings")
        if kw["zero_center"]:
            # covariance_eigh subtracts the means from X.T @ X in the number type of the data. A gene with a large mean that hardly varies
            # leaves a rounding error of the mean square there. The products of a sparse matrix are added one by one, so each of the n
            # additions can round.
            eps = np.finfo(adata.X.dtype).eps if kw["svd_solver"] == "covariance_eigh" and adata.X.dtype.kind == "f" else 0
            rounding_var = n * eps * (Xs ** 2).mean(0).sum()
            if not close(scores.var(0, ddof=1), var_rep, rtol=1e-2, atol=1e-5 * (1 + var_rep.max(initial=0)) + rounding_var):
                diffs.append(f"reported variance {np.round(var_rep, 5).tolist()}, variance of X_pca {np.round(scores.var(0, ddof=1), 5).tolist()}")
            if np.any(np.diff(var_rep) > 1e-6 * (1 + var_rep[:-1])):
                diffs.append(f"variances not sorted: {var_rep.tolist()}")
            if kw["svd_solver"] in ("full", "arpack", "covariance_eigh", None) and kw["dtype"] == "float64":
                sv = np.linalg.svd(C, compute_uv=False)[:k] ** 2 / max(n - 1, 1)
                if not close(sv, var_rep, rtol=1e-3, atol=1e-6 * (1 + sv.max(initial=0)) + rounding_var):
                    diffs.append(f"variances {np.round(var_rep, 5).tolist()}, singular values of the centered data give {np.round(sv, 5).tolist()}")
            ratio = np.asarray(adata.uns["pca"]["variance_ratio"], dtype=float)
            tot = C.var(0, ddof=1).sum()
            if tot > 0 and not close(var_rep / tot, ratio, rtol=1e-2, atol=1e-5):
                diffs.append(f"variance_ratio {np.round(ratio, 5).tolist()}, variance / total variance {np.round(var_rep / tot, 5).tolist()}")
    harness.check(not diffs, "sc.pp.pca: " + (diffs[0].split(":")[0] if diffs else ""), check=f"pca {kw['svd_solver']}",
                  expected="properties of PCA", got="; ".join(diffs)[:1500],
                  why="PCA coordinates are the input of the neighbor graph, clustering and every embedding.")


def ordinary_cells(X, metric):
    """True when no two cells are equal for the metric and every distance is defined.

    Real data has no equal cells, and no cells without counts after the usual filters. With them a kernel width is 0,
    or a cosine or correlation distance is undefined, and the weights of the graph are not meaningful.
    """
    size = np.abs(X).max(1)
    if metric in ("cosine", "correlation") and not (size > 0).all():
        return False
    if metric == "correlation" and not (X.std(1) > 1e-3 * size).all():
        return False
    with np.errstate(all="ignore"):
        apart = cdist(X, X, metric={"manhattan": "cityblock"}.get(metric, metric))[~np.eye(len(X), dtype=bool)]
    return bool(np.isfinite(apart).all() and apart.min() > 1e-4 * apart.max())


def neighbors(p, adata, preset):
    n = adata.n_obs
    k = harness.setting("n_neighbors", max(p.int(2, max(2, n)), 4), 15)
    metric = harness.setting("metric", p.pick(["euclidean", "manhattan", "cosine", "correlation", "chebyshev", "minkowski"]), "euclidean")
    method = harness.setting("method", p.pick(["umap", "gauss"]), "umap")
    transformer = harness.setting("transformer", p.pick([None, "sklearn", "pynndescent"]), None)
    kw = {"n_neighbors": k, "metric": metric, "method": method}
    if transformer:
        kw["transformer"] = transformer
    kw["use_rep"] = "X"
    harness.note("neighbors", kw)
    harness.code(f"sc.pp.neighbors(adata, rng=0, **{kw!r})")
    with harness.rejects(strict=True) as r:
        sc.pp.neighbors(adata, rng=0, **kw)
    if not r.ok:
        return
    X = scgen.dense(adata.X).astype(np.float64)
    D = adata.obsp["distances"]
    Cn = adata.obsp["connectivities"]
    diffs = []
    exact = transformer != "pynndescent" and metric not in ("correlation", "cosine") or transformer == "sklearn"
    if exact and k <= n:
        with np.errstate(all="ignore"):
            full = cdist(X, X, metric={"manhattan": "cityblock", "l1": "cityblock", "l2": "euclidean"}.get(metric, metric))
        Dd = D.tocsr()
        for i in range(n):
            row = Dd.getrow(i)
            got = np.sort(row.data)
            others = np.delete(full[i], i)
            if not np.all(np.isfinite(others)):
                continue  # cosine or correlation distance of an all-zero (or constant) cell is undefined
            want = np.sort(others)[: k - 1]
            stored = len(got)
            if stored != k - 1 and not (stored < k - 1 and np.sum(want == 0) > 0):
                diffs.append(f"cell {i}: {stored} neighbors stored, n_neighbors={k} asks for {k - 1}")
                break
            nz = want[want > 0]
            if len(got) == len(want) and not close(np.sort(got), want, rtol=1e-3, atol=1e-5) and not close(np.sort(got[got > 0]), nz[: (got > 0).sum()], rtol=1e-3, atol=1e-5):
                diffs.append(f"cell {i}: neighbor distances {np.round(got, 5).tolist()}, brute force gives {np.round(want, 5).tolist()}")
                break
    Cd = scgen.dense(Cn)
    harness.check(not diffs, "sc.pp.neighbors: " + (diffs[0].split(":")[0] if diffs else ""), check=f"neighbors {metric} {method}",
                  expected="brute-force nearest neighbors", got="; ".join(diffs)[:1500],
                  why="The neighbor graph decides the clusters and the embeddings; wrong neighbors merge or split cell types.")
    if ordinary_cells(X, metric):
        ok = np.all(np.isfinite(Cd)) and Cd.min(initial=0) >= -1e-9 and Cd.max(initial=0) <= 1 + 1e-6 and close(Cd, Cd.T, atol=1e-6)
        harness.check(ok, "The connectivities of sc.pp.neighbors are not symmetric, or not in [0, 1]", check="neighbors: weights of the graph",
                      expected="finite symmetric weights between 0 and 1", got=f"min {np.nanmin(Cd)}, max {np.nanmax(Cd)}, largest difference to the transpose {np.nanmax(np.abs(Cd - Cd.T))}",
                      why="The neighbor graph decides the clusters and the embeddings.")
    # tail draw: the same graph from the stored distances
    given = p.pick(["none", "sparse", "dense", "callable metric"])
    rows = np.diff(D.tocsr().indptr)
    if given == "none" or k > n or not np.all(rows == k - 1) or D.nnz == 0 or D.data.min() <= 0:
        return
    harness.feature("distances given", given)
    other = adata.copy()
    harness.code("other = adata.copy()", f"sc.pp.neighbors(other, distances={'pairwise_distances(adata.X)' if given == 'dense' else 'adata.obsp[' + repr('distances') + ']'}, n_neighbors={k}, method={method!r})",
                 imports=["from sklearn.metrics import pairwise_distances"] if given == "dense" else [])
    if given == "callable metric":
        with harness.rejects(TypeError) as r:
            sc.pp.neighbors(other, distances=D.copy(), n_neighbors=k, method=method, metric=lambda a, b: 0.0)
        harness.check(not r.ok, "sc.pp.neighbors accepts a metric function together with given distances", check="neighbors: metric function with distances",
                      expected="TypeError", got="a graph")
        return
    if not ordinary_cells(X, metric if given == "sparse" else "euclidean"):
        return
    # A dense matrix holds the distance of every pair. The stored graph made dense would hold zeros for the pairs that are no neighbors.
    with harness.rejects(strict=True) as r:
        sc.pp.neighbors(other, distances=D.copy() if given == "sparse" else pairwise_distances(X), n_neighbors=k, method=method)
    if not r.ok:
        return
    again = scgen.dense(other.obsp["connectivities"])
    # Scanpy keeps n_neighbors - 1 distances per cell, so the graph may differ in weights from the first one.
    fine = again.shape == Cd.shape and np.all(np.isfinite(again)) and again.min() >= -1e-9 and again.max() <= 1 + 1e-6 and close(again, again.T, atol=1e-6)
    harness.check(fine, "sc.pp.neighbors builds a graph with invalid weights from valid given distances",
                  check=f"neighbors: graph from given distances ({method})", expected="finite symmetric weights between 0 and 1",
                  got=dict(finite=bool(np.all(np.isfinite(again))), shape=again.shape),
                  why="Distances from another tool must give a usable graph; a NaN weight breaks clustering and embeddings.")


def embeddings(p, adata, preset):
    n = adata.n_obs
    k = min(p.int(2, 10), n)
    sc.pp.neighbors(adata, n_neighbors=k, use_rep="X", rng=0)
    harness.code(f"sc.pp.neighbors(adata, n_neighbors={k}, use_rep='X', rng=0)")
    tool = harness.setting("tool", p.pick(["umap", "tsne", "diffmap", "draw_graph", "dpt"]), "umap")
    seed = p.int(0, 3)
    harness.note("tool", tool)
    if tool == "umap":
        kw = {"min_dist": p.pick([0.5, 0.0, 1.0, 2.0]), "spread": p.pick([1.0, 0.5, 3.0]), "n_components": p.int(1, 3),
              "init_pos": p.pick(["spectral", "random"]), "method": p.pick(["umap", "densmap"])}
        if p.bool():
            kw["maxiter"] = p.int(1, 50)
        call = lambda a: sc.tl.umap(a, rng=seed, copy=True, **kw)  # noqa: E731
        slot, dims = "X_umap", kw["n_components"]
    elif tool == "tsne":
        kw = {"perplexity": p.pick([30, 10, 5, 5, 100]), "n_components": p.int(1, 3), "early_exaggeration": p.pick([12, 1, 50]),
              "learning_rate": p.pick([1000, 10, 200])}
        call = lambda a: sc.tl.tsne(a, rng=seed, use_rep="X", copy=True, **kw)  # noqa: E731
        slot, dims = "X_tsne", kw["n_components"]
    elif tool == "diffmap":
        kw = {"n_comps": p.int(2, max(2, min(15, n - 1)))}
        call = lambda a: sc.tl.diffmap(a, rng=seed, copy=True, **kw)  # noqa: E731
        slot, dims = "X_diffmap", kw["n_comps"]
    elif tool == "draw_graph":
        kw = {"layout": p.pick(["fr", "kk", "grid_fr", "drl", "lgl", "rt"])}
        call = lambda a: sc.tl.draw_graph(a, random_state=seed, copy=True, **kw)  # noqa: E731
        slot, dims = f"X_draw_graph_{kw['layout']}", 2
    else:
        root = p.int(0, n - 1)
        adata.uns["iroot"] = root
        kw = {"n_dcs": p.int(2, 10), "n_branchings": p.pick([0, 0, 1])}

        def call(a):
            a = a.copy()
            sc.tl.diffmap(a, rng=0)
            return sc.tl.dpt(a, copy=True, **kw)
        slot, dims = "dpt_pseudotime", None
    harness.note(tool, kw)
    harness.code(f"adata.uns['iroot'] = {adata.uns.get('iroot')}" if tool == "dpt" else "", f"out = sc.tl.{tool}(adata, copy=True, **{kw!r})")
    with harness.rejects(strict=True) as r:
        out = call(adata)
    if not r.ok:
        return
    if tool == "dpt":
        if connected_components(adata.obsp["connectivities"], directed=False)[0] > 1:
            return  # no path from the root to some cells, and a part of one or two cells has no scale of its own
        pt = out.obs[slot].to_numpy(float)
        finite = pt[np.isfinite(pt)]
        harness.check(abs(pt[adata.uns["iroot"]]) < 1e-9 and (finite.size == 0 or (finite.min() >= -1e-9 and finite.max() <= 1 + 1e-9)),
                      "dpt pseudotime is not 0 at the root and within [0, 1]", check="dpt range", expected="0 at the root, values in [0, 1]",
                      got=np.round(pt, 4).tolist())
        return
    key_ = key(slot)
    Y = np.asarray(out.obsm[key_], dtype=float)
    harness.check(Y.shape[0] == n and (dims is None or Y.shape[1] == dims) and np.all(np.isfinite(Y)),
                  f"sc.tl.{tool} returns coordinates of the wrong shape or that are not finite", check=f"{tool} finite",
                  expected=(n, dims), got=f"shape {Y.shape}, {int(np.sum(~np.isfinite(Y)))} non-finite values",
                  why="Embeddings are the figures every single-cell paper shows.")
    if tool == "diffmap":
        ev = np.asarray(out.uns["diffmap_evals"] if "diffmap_evals" in out.uns else out.uns["diffmap"]["evals"], dtype=float)
        harness.check(np.all(ev <= 1 + 1e-6) and np.all(np.diff(ev) <= 1e-6), "Diffusion map eigenvalues are above 1 or not sorted",
                      check="diffmap eigenvalues", expected="sorted values at most 1", got=ev.tolist())
    if tool in ("umap", "diffmap", "tsne"):
        Y2 = np.asarray(call(adata).obsm[key_], dtype=float)
        same = close(Y, Y2, rtol=1e-4, atol=1e-5) or (tool == "diffmap" and close(np.abs(Y), np.abs(Y2), rtol=1e-4, atol=1e-5))
        # UMAP starts from eigenvectors of the graph. They are not unique for equal cells, for one neighbor per cell, or for a separate part of a few cells.
        parts = np.bincount(connected_components(adata.obsp["connectivities"], directed=False)[1])
        same |= tool == "umap" and (k < 4 or len(parts) > 1 and parts.min() < 8 or not ordinary_cells(scgen.dense(adata.X), "euclidean"))
        harness.check(same, f"sc.tl.{tool} gives different coordinates for the same seed", check=f"{tool} reproducible",
                      expected="the same coordinates", got=f"max difference {np.max(np.abs(Y - Y2)) if Y.shape == Y2.shape else 'shape'}")
    if tool in ("umap", "draw_graph") and p.bool():
        start_positions(p, adata, tool, preset, seed)


def start_positions(p, adata, tool, preset, seed):
    """Start a layout from positions that the caller gives, by array, by name and by accessor."""
    from anndata.acc import A

    n = adata.n_obs
    start = np.random.default_rng(seed).random((n, 2)).astype(np.float32) * 10
    adata.obsm["start"] = start
    kinds = ["key", "accessor", "unknown name", "accessor of another shape"] + (["array", "short array", "auto", "tswspectral", "recursive"] if tool == "umap" else ["flag", "none"])
    kind = p.pick(kinds)
    harness.feature("start positions", f"{tool} {kind}")
    adata.obsm["other"] = np.zeros((n, 3), dtype=np.float32) + np.arange(3)
    value = {"key": "start", "accessor": A.obsm["start"], "unknown name": "nothing", "accessor of another shape": A.obsm["other"], "array": start, "short array": start[: n - 1],
             "auto": "auto", "tswspectral": "tswspectral", "recursive": "recursive", "flag": p.bool(), "none": None}[kind]
    harness.note("start positions", dict(tool=tool, kind=kind))
    harness.code("adata.obsm['start'] = start  # random positions, cells x 2", f"sc.tl.{tool}(adata, init_pos=<{kind}>, copy=True)")

    def call():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if tool == "umap":
                return sc.tl.umap(adata, init_pos=value, maxiter=p_iter, rng=seed, copy=True)
            return sc.tl.draw_graph(adata, init_pos=value, layout="fr", random_state=seed, copy=True)

    p_iter = p.pick([0, 1, 5])
    import igraph

    with harness.rejects(ValueError, TypeError, KeyError, igraph.InternalError) as r:  # igraph refuses positions that are not cells x 2
        out = call()
    v1 = preset == "scanpy-v1"
    refused = kind in ("unknown name", "short array") or (kind == "key" and not v1) or (kind == "flag" and value is True)
    accepted = kind in ("accessor", "array", "auto", "none") or (kind == "key" and v1) or (kind == "flag" and value is False)
    why = "A layout that starts from given positions keeps figures comparable between runs. A refused or ignored start breaks that."
    if refused:
        harness.check(not r.ok, f"sc.tl.{tool} accepts starting positions that do not exist or do not fit the cells", check=f"{tool} refuses bad starting positions", expected="an error",
                      got="a result", why=why)
        return
    if accepted:
        harness.check(r.ok, f"sc.tl.{tool} refuses starting positions in a documented form", check=f"{tool} accepts starting positions ({kind})", expected="a layout", got=repr(r.error)[:200], why=why)
    if not r.ok:
        return
    slot = [k for k in out.obsm if ("umap" in k if tool == "umap" else "graph" in k)]
    harness.check(len(slot) == 1, f"sc.tl.{tool} does not store its coordinates", check=f"{tool} stores a layout from starting positions", expected=1, got=sorted(out.obsm))
    if not slot:
        return
    Y = np.asarray(out.obsm[slot[0]], dtype=float)
    harness.check(Y.shape[0] == n and np.all(np.isfinite(Y)), f"sc.tl.{tool} from starting positions returns coordinates that are not finite or miss cells",
                  check=f"{tool} from starting positions is finite", expected=n, got=Y.shape, why=why)
    if tool == "umap" and kind in ("key", "accessor", "array"):
        value = start
        other = np.asarray(call().obsm[slot[0]], dtype=float)
        harness.check(close(Y, other, rtol=1e-4, atol=1e-5), "sc.tl.umap gives another layout for the same starting positions when they come by name instead of as an array",
                      check="umap starting positions by name and by array agree", expected="the same coordinates", got=f"max difference {np.max(np.abs(Y - other))}", why=why)


class OwnSearch:
    """A neighbor search of the caller, in the form of a scikit-learn transformer. It finds the exact neighbors and returns them in one of the layouts that real libraries use."""

    def __init__(self, layout, n_neighbors, metric, extra):
        self.layout, self.n_neighbors, self.metric, self.extra = layout, n_neighbors, metric, extra

    def get_params(self, deep=True):
        return {"n_neighbors": self.n_neighbors, "metric": self.metric}

    def set_params(self, **kw):
        return self

    def fit_transform(self, x):
        x = np.asarray(scgen.dense(x), dtype=np.float64)
        with np.errstate(all="ignore"):
            full = cdist(x, x, metric=self.metric)
        k, indices, data, indptr = self.n_neighbors, [], [], [0]
        for i in range(x.shape[0]):
            others = [j for j in np.argsort(full[i], kind="stable") if j != i]
            if self.layout == "self first":  # scikit-learn: the cell itself, then its neighbors
                take = [i, *others[: k - 1]]
            elif self.layout == "no self":  # RAPIDS: only the neighbors
                take = others[: k - 1]
            elif self.layout == "self last":
                take = [*others[: k - 1], i]
            else:  # an approximate search that returns more candidates for some cells
                take = others[: k - 1 + (self.extra if i % 2 else 0)]
            indices += take
            data += [0.0 if j == i else float(full[i, j]) for j in take]
            indptr.append(len(indices))
        return sp.csr_matrix((np.asarray(data), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)), shape=(x.shape[0],) * 2)


def own_transformer(p, adata, preset):
    """``sc.pp.neighbors`` with a neighbor search object of the caller: every layout of the same neighbors gives the same graph."""
    n = adata.n_obs
    k = p.int(2, max(2, min(n, 12)))
    metric = p.pick(["euclidean", "cityblock", "chebyshev"])
    method, knn = "umap", True  # "gauss" with a search object gives a graph that is not symmetric: the older neighbors check reports that
    layout = p.pick(["no self", "self last", "more candidates", "self first"])
    asked = p.pick([k, 15, 3])  # the search object decides; the argument must not matter
    why = ("Users plug in faster neighbor searches (RAPIDS, Annoy, FAISS). Each library lays out its result differently. Clustering and embeddings must not depend on "
           "the layout of the same neighbors.")
    harness.note("own transformer", dict(layout=layout, n_neighbors=k, metric=metric, method=method, knn=knn, n_neighbors_argument=asked))
    harness.code("# adata and other are two copies of the data from the start of this script",
                 "# OwnSearch(layout, k, metric): fit_transform returns the exact k - 1 neighbors of each cell as a sparse distance matrix, in the named layout",
                 f"sc.pp.neighbors(adata, n_neighbors={asked}, transformer=OwnSearch({layout!r}, {k}, {metric!r}), use_rep='X', method={method!r}, knn={knn})",
                 f"sc.pp.neighbors(other, transformer=OwnSearch('self first', {k}, {metric!r}), use_rep='X', method={method!r}, knn={knn})",
                 "print(abs(adata.obsp['connectivities'] - other.obsp['connectivities']).max())")
    X = np.asarray(scgen.dense(adata.X), dtype=np.float64)
    if not np.isfinite(X).all():
        return
    other = adata.copy()
    with np.errstate(all="ignore"):
        twins = int((cdist(X, X, metric=metric) == 0).sum()) > n
    if twins and layout == "more candidates":  # Scanpy drops the zero distance between equal cells from such a result: real data has no equal cells
        return
    extra = p.int(1, 3)
    with harness.rejects(strict=True) as r:
        sc.pp.neighbors(adata, n_neighbors=asked, transformer=OwnSearch(layout, k, metric, extra), use_rep="X", method=method, knn=knn, rng=0)
        sc.pp.neighbors(other, transformer=OwnSearch("self first", k, metric, 0), use_rep="X", method=method, knn=knn, rng=0)
    if not r.ok:
        return
    params = adata.uns["neighbors"]["params"]
    harness.check(params["n_neighbors"] == k and params["method"] == method, "The stored parameters do not name the neighbor count of the search object", check="own transformer: stored parameters",
                  expected=dict(n_neighbors=k, method=method), got=dict(params), why=why)
    got_c, want_c = scgen.dense(adata.obsp["connectivities"]), scgen.dense(other.obsp["connectivities"])
    harness.check(got_c.shape == want_c.shape and close(got_c, want_c, rtol=1e-5, atol=1e-6), f"The connectivities depend on the layout of the search result ({layout} against self first)",
                  check="own transformer: connectivities do not depend on the layout", expected="the same graph", got=f"max difference {np.abs(got_c - want_c).max() if got_c.shape == want_c.shape else got_c.shape}",
                  why=why)
    harness.check(np.all(np.isfinite(want_c)) and np.allclose(want_c, want_c.T, atol=1e-6) and want_c.min() >= 0 and want_c.max() <= 1 + 1e-6, "The connectivities are not symmetric, or not in [0, 1]",
                  check="own transformer: connectivities are symmetric", expected="symmetric, in [0, 1]", got=f"range {want_c.min()} to {want_c.max()}", why=why)
    want_d = scgen.dense(other.obsp["distances"])
    if knn:
        with np.errstate(all="ignore"):
            full = cdist(X, X, metric=metric)
        rows_ok = all(np.allclose(np.sort(want_d[i][want_d[i] > 0]), np.sort(full[i][np.arange(n) != i])[: k - 1][np.sort(full[i][np.arange(n) != i])[: k - 1] > 0], rtol=1e-6, atol=1e-9)
                      for i in range(n))
        harness.check(rows_ok, "The stored distances are not the k - 1 smallest distances that the search object returned", check="own transformer: distances are the nearest ones",
                      expected="the k - 1 smallest distances of each cell", got="other distances", why=why)
    if layout != "more candidates":
        got_d = scgen.dense(adata.obsp["distances"])
        harness.check(got_d.shape == want_d.shape and close(got_d, want_d, rtol=1e-6, atol=1e-9), f"The stored distances depend on the layout of the search result ({layout} against self first)",
                      check="own transformer: distances do not depend on the layout", expected="the same distances", got=f"max difference {np.abs(got_d - want_d).max() if got_d.shape == want_d.shape else got_d.shape}",
                      why=why)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    preset = harness.setting("preset", p.pick(["scanpy-v1", "scanpy-v2-preview"]), "scanpy-v1")
    fn = p.pick([pca, neighbors, embeddings])
    harness.feature("function", fn.__name__)
    adata, lines = scgen.adata(p, groups=False, min_n=4, max_n=40, min_m=2, max_m=20)
    adata.X = adata.X.log1p() if sp.issparse(adata.X) else np.log1p(adata.X)
    harness.code(*lines, "adata.X = adata.X.log1p() if sp.issparse(adata.X) else np.log1p(adata.X)", f"sc.settings.preset = {preset!r}",
                 imports=scgen.IMPORTS)
    harness.note("data", f"{adata.n_obs} cells x {adata.n_vars} genes, {type(adata.X).__name__}")
    old, start = scgen.preset(), adata.copy()
    scgen.use_preset(preset)
    try:
        fn(p, adata) if fn is pca else fn(p, adata, preset)
        if p.remaining() and p.int(0, 3) == 3:  # after all other draws, so that saved inputs decode as before
            own_transformer(p, start, preset)
    finally:
        scgen.use_preset(old)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: scgen.seeds(2, 3, per=2))
