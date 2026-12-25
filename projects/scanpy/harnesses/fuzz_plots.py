#!/usr/bin/env python3
"""Fuzz the plots of the ``scanpy-v2-preview`` preset (``scanpy.plotting``, built on HoloViews).

A plot is data too: each function returns a HoloViews object that holds the numbers it will draw.
Each input draws count data with two categorical columns, a numeric column, an embedding and a graph,
then one plot function with fuzzed arguments. The checks read the numbers back out of the returned
object and compare them with NumPy and pandas on the AnnData; nothing is drawn on screen.

* ``scatter`` and the embedding shortcuts (``pca``, ``umap``, ``tsne``, ``diffmap``): x, y and color
  hold the cells' values in order; a collection of colors gives one plot per color.
* ``heatmap`` (also transposed, over a layer or a graph, with a dendrogram): every (cell, gene) entry
  holds the matrix value.
* ``dotplot`` and ``matrixplot``: every (group, gene) entry holds the aggregate (mean, fraction of
  cells, sum, variance, median) that pandas computes; the totals are the column sums.
* ``violin`` and ``stacked_violin``: each violin holds exactly the values of its group.
* ``tracksplot``: each curve holds the gene's values in cell order.
* ``ranking``: the labels are the entries with the highest and lowest scores, best first.
* ``draw_graph``: one edge per stored entry of the graph, with its weight; one node per cell.
* ``highest_expr_genes``: the genes with the highest mean share of counts, with each cell's share.
* ``highly_variable_genes``, ``embedding_density``, ``scrublet_score_distribution``: the plot holds the
  values that the matching analysis function stored.
"""

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc
    import scanpy.plotting._v2  # noqa: F401 - loaded on first use otherwise, which is too late for coverage

import scgen  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
scgen.use_preset("scanpy-v2-preview")
import holoviews as hv  # noqa: E402

A = sc.pl.hv_init("bokeh", "matplotlib")
scgen.warm_up()

PLOTS = ["scatter", "embedding", "heatmap", "dotplot", "matrixplot", "violin", "stacked_violin", "tracksplot", "ranking",
         "draw_graph", "highest_expr_genes", "highly_variable_genes", "embedding_density", "scrublet", "misc"]
WHY = "The figure shows other numbers than the data holds, so a reader draws the wrong conclusion."
IMPORTS = scgen.IMPORTS + ["import holoviews as hv", "sc.settings.preset = sc.Preset.ScanpyV2Preview", "A = sc.pl.hv_init()"]


def close(a, b, rtol=1e-5, atol=1e-6):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def prepare(p):
    adata, lines = scgen.adata(p, max_n=14, max_m=6)
    n, m = adata.shape
    X = scgen.dense(adata.X).astype(np.float64)
    second = [f"s{p.int(0, 1)}" for _ in range(n)]
    adata.obs["batch"] = pd.Categorical(second)
    adata.obs["depth"] = X.sum(1)
    adata.var["kind"] = pd.Categorical([f"k{j % 2}" for j in range(m)])
    rng = np.random.default_rng(p.int(0, 99))
    emb = np.round(rng.normal(size=(n, 3)), 3)
    graph = np.round(rng.random((n, n)) * (rng.random((n, n)) < 0.3), 3)
    np.fill_diagonal(graph, 0)
    for key in ("pca", "umap", "tsne", "diffmap"):
        adata.obsm[key] = emb * (1 + ("pca", "umap", "tsne", "diffmap").index(key))
    adata.obsp["connectivities"] = sp.csr_matrix(graph)
    adata.layers["counts"] = X * 2 + 1
    adata.varm["PCs"] = np.round(rng.normal(size=(m, 2)), 3)
    lines += [f"adata.obs['batch'] = pd.Categorical({second!r})", "adata.obs['depth'] = np.asarray(adata.X.sum(1)).ravel()",
              "adata.var['kind'] = pd.Categorical([f'k{j % 2}' for j in range(adata.n_vars)])",
              f"emb = np.array({emb.tolist()!r})",
              "for i, key in enumerate(['pca', 'umap', 'tsne', 'diffmap']):", "    adata.obsm[key] = emb * (1 + i)",
              f"adata.obsp['connectivities'] = sp.csr_matrix(np.array({graph.tolist()!r}))",
              "adata.layers['counts'] = (adata.X.toarray() if sp.issparse(adata.X) else adata.X) * 2 + 1",
              f"adata.varm['PCs'] = np.array({adata.varm['PCs'].tolist()!r})"]
    return adata, lines, X


def ref_expr(p, adata):
    """A reference to a vector over the cells, its source and its values."""
    kind = p.pick(["gene", "obs_num", "layer_gene", "obsm"])
    if kind == "gene":
        g = adata.var_names[p.int(0, adata.n_vars - 1)]
        return A.X[:, g], f"A.X[:, {g!r}]", scgen.dense(adata.X)[:, list(adata.var_names).index(g)]
    if kind == "layer_gene":
        g = adata.var_names[p.int(0, adata.n_vars - 1)]
        return A.layers["counts"][:, g], f"A.layers['counts'][:, {g!r}]", adata.layers["counts"][:, list(adata.var_names).index(g)]
    if kind == "obsm":
        j = p.int(0, 2)
        return A.obsm["pca"][:, j], f"A.obsm['pca'][:, {j}]", adata.obsm["pca"][:, j]
    return A.obs["depth"], "A.obs['depth']", adata.obs["depth"].to_numpy()


def ref_cat(p, adata):
    c = p.pick(["group", "batch"])
    return A.obs[c], f"A.obs[{c!r}]", adata.obs[c]


def values(el, dim):
    return np.asarray(el.dimension_values(dim, expanded=True))


def fail(cond, what, expected, got, check=None):
    harness.check(cond, what, check=check or what, expected=expected, got=got, why=WHY)


def plot_scatter(p, adata, X):
    x, xs, xv = ref_expr(p, adata)
    y, ys, yv = ref_expr(p, adata)
    mode = p.pick(["none", "category", "number", "several"])
    kw, kws = {}, ""
    if mode == "category":
        c, cs, cv = ref_cat(p, adata)
        kw, kws = {"color": c}, f", color={cs}"
    elif mode == "number":
        c, cs, cv = ref_expr(p, adata)
        kw, kws = {"color": c}, f", color={cs}"
    elif mode == "several":
        kw, kws = {"color": A.obs[["group", "batch"]]}, ", color=A.obs[['group', 'batch']]"
    harness.code(f"plot = sc.pl.scatter(adata, [{xs}, {ys}]{kws})", "print(plot)")
    with harness.rejects(strict=True) as r:
        plot = sc.pl.scatter(adata, [x, y], **kw)
    if not r.ok:
        return
    parts = list(plot) if mode == "several" else [plot]
    fail(len(parts) == (2 if mode == "several" else 1), "scatter returns another number of plots than colors",
         2 if mode == "several" else 1, len(parts), check="scatter plot count")
    if xs == ys:
        return  # one dimension twice: HoloViews keeps one column
    for part in parts:
        fail(close(values(part, 0), xv) and close(values(part, 1), yv), "scatter holds other x or y values than the cells have",
             [np.asarray(xv, dtype=float).tolist(), np.asarray(yv, dtype=float).tolist()], [values(part, 0).tolist(), values(part, 1).tolist()],
             check="scatter x and y")
    if mode in ("category", "number") and cs not in (xs, ys):
        got = values(plot, 2)
        same = [str(v) for v in got] == [str(v) for v in cv] if mode == "category" else close(got, cv)
        fail(same, "scatter holds other color values than the cells have", list(np.asarray(cv)), got.tolist(), check="scatter color")


def plot_embedding(p, adata, X):
    name = p.pick(["pca", "umap", "tsne", "diffmap"])
    mode = p.pick(["none", "category", "number"])
    kw, kws = {}, ""
    if mode == "category":
        c, cs, cv = ref_cat(p, adata)
        kw, kws = {"color": c}, f"color={cs}"
    elif mode == "number":
        c, cs, cv = ref_expr(p, adata)
        kw, kws = {"color": c}, f"color={cs}"
    harness.code(f"plot = sc.pl.{name}(adata, {kws})", "print(plot)")
    with harness.rejects(strict=True) as r:
        plot = getattr(sc.pl, name)(adata, **kw)
    if not r.ok:
        return
    i, j = (1, 2) if name == "diffmap" else (0, 1)
    emb = adata.obsm[name]
    fail(close(values(plot, 0), emb[:, i]) and close(values(plot, 1), emb[:, j]),
         f"sc.pl.{name} does not hold components {i} and {j} of obsm[{name!r}]", emb[:, [i, j]].tolist(),
         [values(plot, 0).tolist(), values(plot, 1).tolist()], check="embedding plot coordinates")


def _grid(el, vdim):
    """{(first key, second key): value} of a two-key element."""
    a, b, v = values(el, 0), values(el, 1), values(el, vdim)
    return {(str(x), str(y)): float(z) for x, y, z in zip(a, b, v)}


def plot_heatmap(p, adata, X):
    base_name = p.pick(["X", "layer", "graph"])
    base, bs, M = {"X": (A.X, "A.X", X), "layer": (A.layers["counts"], "A.layers['counts']", adata.layers["counts"]),
                   "graph": (A.obsp["connectivities"], "A.obsp['connectivities']", adata.obsp["connectivities"].toarray())}[base_name]
    transpose = harness.setting("transpose", p.bool(), False)
    dend = harness.setting("add_dendrogram", p.pick([False, True, "obs", "var"]), False)
    harness.code(f"plot = sc.pl.heatmap(adata, {bs}, transpose={transpose}, add_dendrogram={dend!r})", "print(plot)")
    with harness.rejects(strict=not dend) as r:  # clustering refuses constant rows inside SciPy
        plot = sc.pl.heatmap(adata, base, transpose=transpose, add_dendrogram=dend)
    if not r.ok:
        return
    hm = plot if isinstance(plot, hv.HeatMap) else next(iter(plot.traverse(lambda x: x, [hv.HeatMap])), None)
    if hm is None:
        return
    got = _grid(hm, 2)
    rows = list(adata.obs_names)
    cols = rows if base_name == "graph" else list(adata.var_names)
    want = {((c, r_) if transpose else (r_, c)): float(M[i, j]) for i, r_ in enumerate(rows) for j, c in enumerate(cols)}
    if base_name == "graph":  # both keys are the cell index, so only the set of values can be read back
        vals = np.sort(values(hm, 2).astype(float))
        fail(close(vals, np.sort(M.ravel())), f"heatmap over {bs} holds other values than the graph", np.sort(M.ravel()).tolist(), vals.tolist(),
             check="heatmap graph values")
        return
    bad = [k for k in want if k not in got or not close(got[k], want[k])]
    fail(not bad and len(got) == len(want), f"heatmap over {bs} holds other values than the matrix",
         {k: want[k] for k in bad[:5]}, {k: got.get(k) for k in bad[:5]} or f"{len(got)} entries for {len(want)}", check="heatmap values")


AGGS = {"mean": lambda g: g.mean(), "sum": lambda g: g.sum(), "count_nonzero": lambda g: g.agg(lambda x: (x != 0).sum()), "var": lambda g: g.var(ddof=1),
        "median": lambda g: g.median()}


def _group_table(adata, M, col, func):
    df = pd.DataFrame(M, index=adata.obs_names, columns=adata.var_names)
    return AGGS[func](df.groupby(adata.obs[col].to_numpy(), observed=True))


def plot_dotplot(p, adata, X):
    col = p.pick(["group", "batch"])
    custom = p.bool()
    funcs = {"color": p.pick(["mean", "sum", "median", "var"]), "size": p.pick(["count_nonzero", "mean", "sum"])} if custom else None
    use_layer = p.bool()
    kw = {}
    if funcs is not None and funcs["color"] != funcs["size"]:
        kw["funcs"] = funcs
    if use_layer:
        kw["use"] = A.layers["counts"]
    used = kw.get("funcs", {"color": "mean", "size": "count_nonzero"})
    M = adata.layers["counts"] if use_layer else X
    harness.code(f"plot = sc.pl.dotplot(adata, A.obs[{col!r}]" + (f", funcs={kw['funcs']!r}" if "funcs" in kw else "") +
                 (", use=A.layers['counts']" if use_layer else "") + ")", "print(plot.data)")
    with harness.rejects(strict=True) as r:
        plot = sc.pl.dotplot(adata, A.obs[col], **kw)
    if not r.ok:
        return
    data = plot.data
    for func in used.values():
        want = _group_table(adata, M, col, func)
        bad = []
        for _, row in data.iterrows():
            w = want.loc[row["group"], row["marker"]]
            if not close(row[func], w, rtol=1e-4, atol=1e-5):
                bad.append(f"{func} of gene {row['marker']} in group {row['group']}: {row[func]!r}, pandas gives {float(w)!r}")
        fail(not bad and len(data) == want.size, f"dotplot holds another {func} per group than pandas computes",
             "the pandas groupby result", "; ".join(bad[:5]) or f"{len(data)} dots for {want.size} entries", check=f"dotplot {func}")


def plot_matrixplot(p, adata, X):
    col = p.pick(["group", "batch"])
    func = harness.setting("func", p.pick(["mean", "sum", "count_nonzero", "var", "median"]), "mean")
    use_layer = p.bool()
    totals = harness.setting("add_totals", p.bool(), False)
    M = adata.layers["counts"] if use_layer else X
    harness.code(f"plot = sc.pl.matrixplot(adata, A.obs[{col!r}], func={func!r}, data={'A.layers[%r]' % 'counts' if use_layer else 'A.X'}, add_totals={totals})",
                 "print(plot)")
    with harness.rejects(strict=True) as r:
        plot = sc.pl.matrixplot(adata, A.obs[col], func=func, data=A.layers["counts"] if use_layer else A.X, add_totals=totals)
    if not r.ok:
        return
    want = _group_table(adata, M, col, func)
    hm = plot if isinstance(plot, hv.HeatMap) else next(iter(plot.traverse(lambda x: x, [hv.HeatMap])), None)
    got = _grid(hm, 2)
    bad = [f"{func} of gene {g} in group {grp}: {got.get((str(grp), str(g)))!r}, pandas gives {float(want.loc[grp, g])!r}"
           for grp in want.index for g in want.columns
           if (str(grp), str(g)) not in got or not close(got[str(grp), str(g)], want.loc[grp, g], rtol=1e-4, atol=1e-5)]
    fail(not bad, f"matrixplot holds another {func} per group than pandas computes", "the pandas groupby result", "; ".join(bad[:5]),
         check=f"matrixplot {func}")
    if totals:
        bars = next(iter(plot.traverse(lambda x: x, [hv.Bars])), None)
        if bars is not None:
            got_t = dict(zip(map(str, values(bars, 0)), values(bars, 1).astype(float)))
            want_t = want.sum(axis=0, skipna=False)
            bad = [f"gene {g}: {got_t.get(str(g))!r}, expected {float(want_t[g])!r}" for g in want.columns
                   if str(g) not in got_t or not close(got_t[str(g)], want_t[g], rtol=1e-4, atol=1e-5)]
            fail(not bad, "matrixplot totals are not the column sums of the plotted values", "the column sums", "; ".join(bad[:5]),
                 check="matrixplot totals")


def plot_violin(p, adata, X):
    v, vs, vv = ref_expr(p, adata)
    form = p.pick(["plain", "by_group", "color", "many_vdims", "many_colors", "both"])
    c, cs, cv = ref_cat(p, adata)
    genes = [adata.var_names[0], adata.var_names[-1]]
    if form == "plain":
        call, src = (lambda: sc.pl.violin(adata, v)), f"sc.pl.violin(adata, {vs})"
    elif form == "by_group":
        call, src = (lambda: sc.pl.violin(adata, v, kdims=[c])), f"sc.pl.violin(adata, {vs}, kdims=[{cs}])"
    elif form == "color":
        call, src = (lambda: sc.pl.violin(adata, v, color=c)), f"sc.pl.violin(adata, {vs}, color={cs})"
    elif form == "many_vdims":
        call, src = (lambda: sc.pl.violin(adata, A.X[:, genes], color=c if p.bool() else None)), f"sc.pl.violin(adata, A.X[:, {genes!r}])"
    elif form == "many_colors":
        call, src = (lambda: sc.pl.violin(adata, v, color=A.obs[["group", "batch"]])), f"sc.pl.violin(adata, {vs}, color=A.obs[['group', 'batch']])"
    else:
        call, src = (lambda: sc.pl.violin(adata, A.X[:, genes], color=A.obs[["group", "batch"]])), f"sc.pl.violin(adata, A.X[:, {genes!r}], color=A.obs[['group', 'batch']])"
    harness.code(f"plot = {src}", "print(plot)")
    with harness.rejects(strict=True) as r:
        plot = call()
    if not r.ok:
        return
    found = list(plot.traverse(lambda x: x, [hv.Violin]))
    want_count = {"plain": 1, "by_group": 1, "color": 1, "many_vdims": 2, "many_colors": 2, "both": 4}[form]
    fail(len(found) == want_count, "violin returns another number of violin plots than asked for", want_count, len(found), check="violin plot count")
    if form in ("plain", "by_group", "color"):
        got = values(found[0], found[0].vdims[0])
        fail(close(np.sort(got.astype(float)), np.sort(np.asarray(vv, dtype=float))), "violin holds other values than the cells have",
             np.sort(np.asarray(vv, dtype=float)).tolist(), np.sort(got.astype(float)).tolist(), check="violin values")
        if form != "plain":
            keys = values(found[0], 0)
            fail([str(k) for k in keys] == [str(k) for k in cv], "violin pairs values with other groups than the cells have",
                 [str(k) for k in cv], [str(k) for k in keys], check="violin groups")


def plot_stacked_violin(p, adata, X):
    xn, yn = p.pick(["group", "batch"]), p.pick(["group", "batch", "kind"])
    xd, yd = A.obs[xn], (A.var[yn] if yn == "kind" else A.obs[yn])
    ysrc = f"A.var[{yn!r}]" if yn == "kind" else f"A.obs[{yn!r}]"
    if p.bool():
        xd, yd = yd, xd
        harness.code(f"plot = sc.pl.stacked_violin(adata, {ysrc}, A.obs[{xn!r}])", "print(plot)")
        swapped = True
    else:
        harness.code(f"plot = sc.pl.stacked_violin(adata, A.obs[{xn!r}], {ysrc})", "print(plot)")
        swapped = False
    with harness.rejects(strict=True) as r:
        plot = sc.pl.stacked_violin(adata, xd, yd)
    if not r.ok:
        return
    bad = []
    for key, violin in plot.data.items():
        a, b = (key[1], key[0]) if swapped else key
        rows = (adata.obs[xn] == a).to_numpy()
        if yn == "kind":
            sub = X[np.ix_(rows, (adata.var[yn] == b).to_numpy())]
        else:
            sub = X[rows & (adata.obs[yn] == b).to_numpy()]
        got = np.sort(values(violin, violin.vdims[0]).astype(float))
        if not close(got, np.sort(sub.ravel())):
            bad.append(f"violin {key!r} holds {got.tolist()}, the data has {np.sort(sub.ravel()).tolist()}")
    fail(not bad, "stacked_violin holds other values than the cells of each group pair have", "the values of each group pair",
         "; ".join(bad[:3]), check="stacked_violin values")


def plot_tracksplot(p, adata, X):
    genes = list(dict.fromkeys(adata.var_names[p.int(0, adata.n_vars - 1)] for _ in range(p.int(1, 3))))
    colored = p.bool()
    harness.code(f"plot = sc.pl.tracksplot(adata, [A.X[:, g] for g in {genes!r}]" + (", color=A.obs['group']" if colored else "") + ")", "print(plot)")
    with harness.rejects(strict=True) as r:
        plot = sc.pl.tracksplot(adata, [A.X[:, g] for g in genes], **({"color": A.obs["group"]} if colored else {}))
    if not r.ok:
        return
    curves = list(plot.traverse(lambda x: x, [hv.Curve]))
    fail(len(plot) == len(genes), "tracksplot returns another number of tracks than genes", len(genes), len(plot), check="tracksplot track count")
    if not colored:
        tracks = {str(getattr(k, "label", k)): c for k, c in plot.items()}  # tracks are sorted by name
        for g in genes:
            curve = next((c for label, c in tracks.items() if repr(g) in label or label == g), None)
            if curve is None:
                continue
            want = X[:, list(adata.var_names).index(g)]
            fail(close(values(curve, 1), want), f"tracksplot holds other values than gene {g} has", want.tolist(), values(curve, 1).tolist(),
                 check="tracksplot values")
    else:
        total = sum(len(c) for c in curves)
        fail(total == adata.n_obs * len(genes), "tracksplot with color loses or repeats cells", adata.n_obs * len(genes), total,
             check="tracksplot colored cell count")


def plot_ranking(p, adata, X):
    j = p.int(0, 1)
    n_points = harness.setting("n_points", p.pick([10, 1, 2, 3]), 10)
    lowest = harness.setting("include_lowest", p.bool(), True)
    scores = adata.varm["PCs"][:, j].copy()
    if p.int(0, 3) == 0:
        scores[p.int(0, len(scores) - 1)] = np.nan
        adata.varm["PCs"][:, j] = scores
        harness.code(f"adata.varm['PCs'][:, {j}] = {scores.tolist()!r}".replace("nan", "np.nan"))
    harness.code(f"plot = sc.pl.ranking(adata, A.varm['PCs'][:, {j}], {n_points}, include_lowest={lowest})", "print(plot.Labels.I.data)")
    with harness.rejects(strict=True) as r:
        plot = sc.pl.ranking(adata, A.varm["PCs"][:, j], n_points, include_lowest=lowest)
    if not r.ok:
        return
    valid = scores[~np.isnan(scores)]
    if len(valid) < 2 * n_points:
        return  # fewer scored genes than labels: top and bottom overlap
    labels = next(iter(plot.traverse(lambda x: x, [hv.Labels])))
    data = labels.data
    top = np.sort(valid)[::-1][:n_points]
    got_top = data["score"].to_numpy()[:n_points]
    fail(close(got_top, top), "ranking does not show the highest scores, best first", top.tolist(), got_top.tolist(), check="ranking top scores")
    names = dict(zip(adata.var_names, scores))
    wrong = [t for t, s in zip(data["text"][:n_points], got_top) if t not in names or not close(names[t], s)]
    fail(not wrong, "ranking labels a score with another gene's name", "each label next to its own score", wrong, check="ranking labels")
    if lowest:
        bottom = np.sort(valid)[:n_points][::-1]
        got_bottom = data["score"].to_numpy()[n_points + 1:]
        fail(close(got_bottom, bottom), "ranking does not show the lowest scores", bottom.tolist(), got_bottom.tolist(), check="ranking bottom scores")


def plot_draw_graph(p, adata, X):
    form = p.pick(["acc", "list"])
    node = p.pick([None, "group", "depth"])
    edge = p.pick(["default", "string", "acc", "wrong"])
    kd = A.obsm["umap"] if form == "acc" else [A.obsm["umap"][:, 0], A.obsm["umap"][:, 1]]
    kw = {}
    if edge == "string":
        kw["edge_vdim"] = "obsp.connectivities"
    elif edge == "acc":
        kw["edge_vdim"] = A.obsp["connectivities"]
    elif edge == "wrong":
        kw["edge_vdim"] = "obsm.umap"
    if node:
        kw["node_vdims"] = [A.obs[node]]
    harness.code(f"plot = sc.pl.draw_graph(adata, A.obsm['umap'], {', '.join(f'{k}={v!r}' for k, v in kw.items())})", "print(plot)")
    with harness.rejects(strict=True) as r:
        plot = sc.pl.draw_graph(adata, kd, **kw)
    if not r.ok:
        return
    g = adata.obsp["connectivities"].tocoo()
    fail(edge != "wrong", "draw_graph accepts an edge reference that is not a graph", "a TypeError", repr(plot), check="draw_graph refuses a non-graph")
    got = sorted(zip(values(plot, 0).astype(int).tolist(), values(plot, 1).astype(int).tolist(), np.round(values(plot, 2).astype(float), 6).tolist()))
    want = sorted(zip(g.row.tolist(), g.col.tolist(), np.round(g.data, 6).tolist()))
    fail(got == want, "draw_graph holds other edges than the graph", want[:8], got[:8], check="draw_graph edges")
    nodes = plot.nodes
    fail(len(nodes) == adata.n_obs and close(values(nodes, 0), adata.obsm["umap"][:, 0]) and close(values(nodes, 1), adata.obsm["umap"][:, 1]),
         "draw_graph places the cells at other coordinates than the embedding", adata.obsm["umap"][:, :2].tolist(),
         [values(nodes, 0).tolist(), values(nodes, 1).tolist()], check="draw_graph nodes")


def plot_highest_expr_genes(p, adata, X):
    n_top = harness.setting("n_top", p.pick([20, 1, 2, 3]), 20)
    use_layer = p.bool()
    symbols = p.pick([None, "kind"])
    M = adata.layers["counts"] if use_layer else X
    kw = {}
    if use_layer:
        kw["use"] = A.layers["counts"]
    if symbols:
        kw["gene_symbols"] = A.var[symbols]
    harness.code(f"plot = sc.pl.highest_expr_genes(adata, {n_top}, {', '.join(f'{k}={v!r}' for k, v in kw.items())})", "print(plot.data)")
    with harness.rejects(strict=True) as r:
        plot = sc.pl.highest_expr_genes(adata, n_top, **kw)
    if not r.ok:
        return
    totals = M.sum(1)
    if (totals == 0).any() or symbols:
        return
    share = 100 * M / totals[:, None]
    means = share.mean(0)
    k = min(n_top, adata.n_vars)
    best = np.sort(means)[::-1][:k]
    data = plot.data
    got_means = data.groupby("gene", sort=False, observed=True)["frac_pct"].mean()
    fail(len(got_means) == k and close(np.sort(got_means.to_numpy())[::-1], best, rtol=1e-4, atol=1e-4),
         "highest_expr_genes does not show the genes with the highest mean share of counts", best.tolist(),
         np.sort(got_means.to_numpy())[::-1].tolist(), check="highest_expr_genes selection")
    for gene, mean in got_means.items():
        want = share[:, list(adata.var_names).index(gene)]
        got = data.loc[data["gene"] == gene, "frac_pct"].to_numpy()
        fail(close(got, want, rtol=1e-4, atol=1e-4), f"highest_expr_genes holds other shares for gene {gene} than the counts give",
             want.tolist(), got.tolist(), check="highest_expr_genes values")


def plot_highly_variable_genes(p, adata, X):
    flavor = p.pick(["seurat", "cell_ranger", "seurat_v3"])
    if flavor == "seurat_v3" and int((X.var(0) > 0).sum()) < 5:
        flavor = "seurat"  # scikit-misc's loess crashes the process on three or fewer varying genes (hvg target)
    harness.code("sc.pp.log1p(adata)" if flavor != "seurat_v3" else "", f"sc.pp.highly_variable_genes(adata, flavor={flavor!r})",
                 "plot = sc.pl.highly_variable_genes(adata)", "print(plot)")
    with harness.rejects() as r:  # the analysis itself is the hvg target's job
        if flavor != "seurat_v3":
            sc.pp.log1p(adata)
        sc.pp.highly_variable_genes(adata, flavor=flavor)
    if not r.ok:
        return
    with harness.rejects(strict=True) as r:
        plot = sc.pl.highly_variable_genes(adata)
    if not r.ok:
        return
    parts = list(plot)
    fail(len(parts) == 2, "highly_variable_genes returns another number of panels than two", 2, len(parts), check="hvg plot panels")
    for part in parts:
        fail(close(values(part, 0), adata.var["means"].to_numpy()), "highly_variable_genes holds other gene means than the analysis stored",
             adata.var["means"].tolist(), values(part, 0).tolist(), check="hvg plot means")
        fail([bool(b) for b in values(part, 2)] == [bool(b) for b in adata.var["highly_variable"]],
             "highly_variable_genes marks other genes than the analysis selected", adata.var["highly_variable"].tolist(),
             [bool(b) for b in values(part, 2)], check="hvg plot selection")


def plot_embedding_density(p, adata, X):
    grouped = p.bool()
    harness.code(f"sc.tl.embedding_density(adata, A.obsm['umap']{', groupby=' + repr('obs.group') if grouped else ''})",
                 f"plot = sc.pl.embedding_density(adata, A.obsm['umap']{', groupby=A.obs[' + repr('group') + ']' if grouped else ''})", "print(plot)")
    with harness.rejects() as r:
        sc.tl.embedding_density(adata, A.obsm["umap"], **({"groupby": "obs.group"} if grouped else {}))
    if not r.ok:
        return
    with harness.rejects(strict=True) as r:
        plot = sc.pl.embedding_density(adata, A.obsm["umap"], **({"groupby": A.obs["group"] if p.bool() else "obs.group"} if grouped else {}))
    if not r.ok:
        return
    key = [c for c in adata.obs.columns if "density" in c]
    if not key:
        return
    scatters = list(plot.traverse(lambda x: x, [hv.Scatter]))
    total = sum(len(s) for s in scatters)
    fail(total == adata.n_obs, "embedding_density shows another number of cells than the data has", adata.n_obs, total, check="embedding_density cell count")
    if not grouped:
        got = values(scatters[0], scatters[0].vdims[-1])
        fail(close(got, adata.obs[key[0]].to_numpy()), "embedding_density holds other densities than the analysis stored",
             adata.obs[key[0]].tolist(), got.tolist(), check="embedding_density values")


def plot_scrublet(p, adata, X):
    n = adata.n_obs
    scores = np.round(np.random.default_rng(p.int(0, 99)).random(n), 3)
    sim = np.round(np.random.default_rng(p.int(0, 99)).random(p.int(1, 20)), 3)
    threshold = p.float(0, 1)
    harness.code(f"adata.obs['doublet_score'] = {scores.tolist()!r}", "adata.obs['predicted_doublet'] = adata.obs['doublet_score'] > 0.5",
                 f"adata.uns['scrublet'] = dict(doublet_scores_sim=np.array({sim.tolist()!r}), threshold={threshold!r})",
                 "plot = sc.pl.scrublet_score_distribution(adata)", "print(plot)")
    adata.obs["doublet_score"] = scores
    adata.obs["predicted_doublet"] = scores > 0.5
    adata.uns["scrublet"] = {"doublet_scores_sim": sim, "threshold": threshold}
    with harness.rejects(strict=True) as r:
        plot = sc.pl.scrublet_score_distribution(adata)
    if not r.ok:
        return
    hists = list(plot.traverse(lambda x: x, [hv.Histogram]))
    fail(len(hists) == 2, "scrublet_score_distribution returns another number of histograms than two", 2, len(hists), check="scrublet plot panels")
    counts = [float(np.nansum(values(h, 1))) for h in hists]
    fail(close(counts[0], n) and close(counts[1], len(sim)), "scrublet_score_distribution counts other numbers of scores than the data holds",
         [n, len(sim)], counts, check="scrublet plot counts")
    lines = list(plot.traverse(lambda x: x, [hv.VLine]))
    fail(bool(lines) and all(close(float(l.data), threshold) for l in lines), "scrublet_score_distribution marks another threshold than the stored one",
         threshold, [float(l.data) for l in lines], check="scrublet plot threshold")


def plot_misc(p, adata, X):
    what = p.pick(["hv_init", "bad_backend", "dogplot", "dot_area", "dir"])
    if what == "hv_init":
        backends = [p.pick(["bokeh", "matplotlib", None]) for _ in range(p.int(0, 2))]
        with harness.rejects(strict=True):
            got = sc.pl.hv_init(*backends)
            fail(got is A, "hv_init does not return the accessor A", "hv_anndata.A", repr(got), check="hv_init returns A")
        hv.extension("bokeh", "matplotlib")
    elif what == "bad_backend":
        with harness.rejects(strict=True) as r:
            sc.pl.hv_init(p.pick(["svg", "", "Bokeh"]))
        fail(not r.ok, "hv_init accepts an unknown backend", "a ValueError", "no error", check="hv_init refuses unknown backends")
        hv.extension("bokeh", "matplotlib")
    elif what == "dogplot":
        with harness.rejects(strict=True):
            sc.pl.dogplot()
    elif what == "dot_area":
        v = np.array([p.float(0, 5) for _ in range(p.int(1, 4))])
        with harness.rejects(strict=True):
            a = np.asarray(sc.pl.dot_area(v), dtype=float)
            order_kept = all((a[i] <= a[j]) == (v[i] <= v[j]) or v[i] == v[j] for i in range(len(v)) for j in range(len(v)))
            fail(a.shape == v.shape and bool(np.all(a[~np.isnan(a)] >= 0)) and (np.isnan(a).any() or order_kept),
                 "dot_area does not grow with the value", "a non-negative area that grows with the value", a.tolist(), check="dot_area order")
    else:
        names = dir(sc.pl)
        fail("scatter" in names and "dot_area" in names, "dir(sc.pl) does not list the plot functions", "scatter and dot_area", names,
             check="dir(sc.pl)")


RUN = {"scatter": plot_scatter, "embedding": plot_embedding, "heatmap": plot_heatmap, "dotplot": plot_dotplot, "matrixplot": plot_matrixplot,
       "violin": plot_violin, "stacked_violin": plot_stacked_violin, "tracksplot": plot_tracksplot, "ranking": plot_ranking,
       "draw_graph": plot_draw_graph, "highest_expr_genes": plot_highest_expr_genes, "highly_variable_genes": plot_highly_variable_genes,
       "embedding_density": plot_embedding_density, "scrublet": plot_scrublet, "misc": plot_misc}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    plot = p.pick(PLOTS)
    harness.feature("mode", plot)
    harness.note("plot", plot)
    scgen.use_preset("scanpy-v2-preview")
    adata, lines, X = prepare(p)
    harness.code(*lines, imports=IMPORTS)
    harness.note("adata", repr(adata))
    RUN[plot](p, adata, X)


def seeds():
    """Per plot, inputs of several lengths: the last byte picks the plot."""
    fills = [b"", b"\x01" * 30, b"\x02" * 60, bytes(range(1, 90)), bytes((i * 37 + 11) % 251 for i in range(120)),
             bytes((i * 101 + 7) % 256 for i in range(160))]
    return [fill + bytes([m]) for m in range(len(PLOTS)) for fill in fills]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
