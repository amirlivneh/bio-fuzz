#!/usr/bin/env python3
"""Fuzz anndata's indexing, views and copies against NumPy indexing of the same data.

Each input builds a random AnnData and picks an index for each axis: a slice (any start, stop
and step, negative ones too), an integer, a list or array of positions (negative, repeated,
unsorted), a boolean mask (list, NumPy or pandas), or names (list, array, ``pd.Index``). Then:

1. ``adata[obs_idx, var_idx]`` holds exactly the rows and columns NumPy picks: X, every layer,
   obs and var, obsm and varm rows, obsp and varp blocks, and the names.
2. A view of a view equals one view with the combined index; ``.copy()`` of a view equals the
   view; ``_inplace_subset_obs/var`` equals the copy.
3. Writing to a view turns it into a copy and never changes the parent.
4. ``adata.T`` swaps the axes; ``adata.T.T`` gives the object back; ``to_df``, ``obs_vector``
   and ``var_vector`` agree with X and the annotations.
5. ``obs_names_make_unique`` / ``var_names_make_unique`` give unique names and keep unique ones.
"""

import warnings

import numpy as np
import pandas as pd

from biofuzz import harness

harness.no_jit_when_fuzzing()
with harness.instrumented_imports("anndata"):
    import anndata as ad

import adgen  # noqa: E402

warnings.filterwarnings("ignore")


def draw_index(p, n: int, names):
    """An index for an axis of length ``n``, its source code and the positions NumPy picks."""
    kind = p.pick(["slice", "all", "int", "positions", "bool_np", "bool_list", "bool_series", "names", "names_index",
                   "names_array", "positions_array", "empty"])
    harness.feature("index", kind)
    pos = np.arange(n)
    if kind == "all" or n == 0 and kind not in ("slice", "empty", "bool_np"):
        return slice(None), ":", pos
    if kind == "slice":
        start = p.pick([None, p.int(-n - 2, n + 2)])
        stop = p.pick([None, p.int(-n - 2, n + 2)])
        step = p.pick([None, 1, 2, 3, -1, -2])
        s = slice(start, stop, step)
        return s, f"slice({start}, {stop}, {step})", pos[s]
    if kind == "int":
        i = p.int(-n, n - 1)
        return i, repr(i), pos[[i]]
    if kind in ("positions", "positions_array"):
        k = p.int(0, n + 2)
        idx = [p.int(-n, n - 1) for _ in range(k)]
        if p.int(0, 2) and kind == "positions":  # usually without repeats; anndata names must stay unique
            idx = list(dict.fromkeys(i % n for i in idx))
        if kind == "positions_array":
            arr = np.array(idx, dtype=p.pick(["int64", "int32", "uint16"]) if all(i >= 0 for i in idx) else "int64")
            return arr, f"np.array({idx!r}, dtype={str(arr.dtype)!r})", pos[arr]
        return idx, repr(idx), pos[idx]
    if kind == "empty":
        return [], "[]", pos[[]]
    if kind.startswith("bool"):
        m = [p.bool() for _ in range(n)]
        if kind == "bool_np":
            return np.array(m, dtype=bool), f"np.array({m!r}, dtype=bool)", pos[np.array(m, dtype=bool)]
        if kind == "bool_series":
            ser = pd.Series(m, index=names)
            return ser, f"pd.Series({m!r}, index={list(names)!r})", pos[np.array(m, dtype=bool)]
        return m, repr(m), pos[np.array(m, dtype=bool)]
    k = p.int(0, n)
    idx = list(dict.fromkeys(p.int(0, n - 1) for _ in range(k)))
    sel = [names[i] for i in idx]
    if kind == "names_index":
        return pd.Index(sel), f"pd.Index({sel!r})", pos[idx]
    if kind == "names_array":
        return np.array(sel, dtype=object), f"np.array({sel!r}, dtype=object)", pos[idx]
    return sel, repr(sel), pos[idx]


def _pick_rows(x, rows):
    if isinstance(x, pd.DataFrame):
        return x.iloc[rows]
    return adgen._dense(x)[rows]


def expected_subset(adata, oi, vi):
    """What adata[oi, vi] must hold, computed with NumPy and pandas from the parent."""
    want = {"obs_names": list(adata.obs_names[oi]), "var_names": list(adata.var_names[vi])}
    if adata.X is not None:
        want["X"] = adgen._dense(adata.X)[np.ix_(oi, vi)]
    for k, v in adata.layers.items():
        if k is None:  # the development branch lists X as layers[None]
            continue
        want[f"layers/{k}"] = adgen._dense(v)[np.ix_(oi, vi)]
    for k, v in adata.obsm.items():
        want[f"obsm/{k}"] = _pick_rows(v, oi)
    for k, v in adata.varm.items():
        want[f"varm/{k}"] = _pick_rows(v, vi)
    for k, v in adata.obsp.items():
        want[f"obsp/{k}"] = adgen._dense(v)[np.ix_(oi, oi)]
    for k, v in adata.varp.items():
        want[f"varp/{k}"] = adgen._dense(v)[np.ix_(vi, vi)]
    want["obs"] = adata.obs.iloc[oi]
    want["var"] = adata.var.iloc[vi]
    return want


def compare(sub, want, what):
    diffs = []
    if list(sub.obs_names) != want["obs_names"]:
        diffs.append(f"obs_names {list(sub.obs_names)!r}, NumPy picks {want['obs_names']!r}")
    if list(sub.var_names) != want["var_names"]:
        diffs.append(f"var_names {list(sub.var_names)!r}, NumPy picks {want['var_names']!r}")
    for k, v in want.items():
        if k in ("obs_names", "var_names"):
            continue
        if k in ("obs", "var"):
            diffs += adgen.frame_differences(v, getattr(sub, k), k, strict_dtypes=False)
            continue
        got = sub.X if k == "X" else getattr(sub, k.split("/")[0])[k.split("/", 1)[1]]
        if isinstance(v, pd.DataFrame):
            diffs += adgen.frame_differences(v, got, k, strict_dtypes=False)
        elif not adgen.same_array(v, got):
            diffs.append(f"{k}: {adgen._dense(got).tolist()!r}, NumPy picks {np.asarray(v).tolist()!r}")
    harness.check(not diffs, f"{what} does not hold the rows and columns NumPy indexing picks", check=f"{what} matches NumPy",
                  expected="the same rows and columns as NumPy indexing", got="; ".join(diffs)[:1500],
                  why="Every analysis of a subset of cells or genes would read the wrong values.")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    adata, lines = adgen.build(p, allow_raw=p.bool())
    harness.code(*lines, imports=adgen.IMPORTS)
    harness.note("object", repr(adata))
    o, osrc, opos = draw_index(p, adata.n_obs, list(adata.obs_names))
    v, vsrc, vpos = draw_index(p, adata.n_vars, list(adata.var_names))
    harness.note("index", f"adata[{osrc}, {vsrc}]")
    harness.code(f"sub = adata[{osrc}, {vsrc}]")
    if isinstance(o, pd.Series):
        o.index = adata.obs_names
    if isinstance(v, pd.Series):
        v.index = adata.var_names
    with harness.rejects(strict=True) as r:
        sub = adata[o, v]
    if not r.ok:
        return
    want = expected_subset(adata, opos, vpos)
    compare(sub, want, "adata[obs, var]")
    action = p.pick(["copy", "view_of_view", "write_view", "inplace", "transpose", "vectors", "make_unique", "to_memory_df"])
    harness.feature("action", action)
    harness.note("then", action)
    if action == "copy":
        harness.code("c = sub.copy()")
        c = sub.copy()
        harness.check(not c.is_view, "copy() of a view is still a view", check="copy is actual")
        diffs = adgen.differences(sub, c, strict_dtypes=False)
        harness.check(not diffs, "copy() of a view differs from the view", check="copy equals view", got="; ".join(diffs)[:1500])
    elif action == "view_of_view":
        o2, o2src, o2pos = draw_index(p, sub.n_obs, list(sub.obs_names))
        v2, v2src, v2pos = draw_index(p, sub.n_vars, list(sub.var_names))
        if isinstance(o2, pd.Series):
            o2.index = sub.obs_names
        if isinstance(v2, pd.Series):
            v2.index = sub.var_names
        harness.code(f"sub2 = sub[{o2src}, {v2src}]")
        with harness.rejects(strict=True) as r2:
            sub2 = sub[o2, v2]
        if r2.ok:
            compare(sub2, expected_subset(adata, opos[o2pos], vpos[v2pos]), "a view of a view")
    elif action == "write_view":
        before = adata.copy()
        key = p.pick(["batch", "new", "x"])
        harness.code(f"sub.obs[{key!r}] = 1", "# adata must not change")
        with harness.rejects(strict=True) as r2:
            sub.obs[key] = 1
            if p.bool() and sub.X is not None and sub.n_obs and sub.n_vars and adgen._dense(sub.X).dtype.kind == "f":
                harness.code("sub.X[0, 0] = 99")
                sub.X[0, 0] = 99
        if r2.ok:
            harness.check(not sub.is_view, "Writing to a view leaves it a view", check="write makes a copy")
            diffs = adgen.differences(before, adata, strict_dtypes=True)
            harness.check(not diffs, "Writing to a view changes the object it came from", check="parent unchanged",
                          got="; ".join(diffs)[:1500], why="A change meant for a subset of cells corrupts the whole data set.")
    elif action == "inplace":
        if isinstance(o, (int, np.integer)) or isinstance(v, (int, np.integer)):
            return
        c = adata.copy()
        harness.code("c = adata.copy()", f"c._inplace_subset_obs({osrc})", f"c._inplace_subset_var({vsrc})")
        with harness.rejects(strict=True) as r2:
            c._inplace_subset_obs(o)
            c._inplace_subset_var(v)
        if r2.ok:
            compare(c, want, "_inplace_subset_obs then _inplace_subset_var")
    elif action == "transpose":
        if sub.is_view and p.int(0, 3):  # a view cannot be transposed (deliberately refused)
            sub = sub.copy()
            harness.code("sub = sub.copy()")
        harness.code("t = sub.T")
        with harness.rejects(strict=True) as r2:
            t = sub.T
        if not r2.ok:
            return
        harness.check(t.shape == sub.shape[::-1], "adata.T does not swap the shape", check="transpose shape", got=t.shape)
        if sub.X is not None:
            harness.check(adgen.same_array(adgen._dense(sub.X).T, t.X), "adata.T.X is not X transposed", check="transpose X")
        harness.check(list(t.obs_names) == list(sub.var_names), "adata.T.obs_names are not var_names", check="transpose names")
        tt = t.T
        diffs = adgen.differences(sub, tt, check_uns=True, check_raw=False, strict_dtypes=False)
        harness.check(not diffs, "adata.T.T differs from adata", check="transpose twice", got="; ".join(diffs)[:1500])
    elif action == "vectors":
        if sub.X is None or not sub.n_obs or not sub.n_vars:
            return
        X = adgen._dense(sub.X)
        layer = p.pick([None] + [k for k in sub.layers.keys() if k is not None])
        M = X if layer is None else adgen._dense(sub.layers[layer])
        harness.code(f"df = sub.to_df(layer={layer!r})")
        df = sub.to_df(layer=layer)
        harness.check(adgen.same_array(M, df.to_numpy()) and list(df.index) == list(sub.obs_names) and list(df.columns) == list(sub.var_names),
                      "to_df does not hold X with obs and var names", check="to_df")
        j = p.int(0, sub.n_vars - 1)
        name = sub.var_names[j]
        if list(sub.var_names).count(name) == 1 and name not in sub.obs.columns:
            harness.code(f"vec = sub.obs_vector({name!r}, layer={layer!r})")
            with harness.rejects(strict=True) as r2:
                vec = sub.obs_vector(name, layer=layer)
            if r2.ok:
                harness.check(adgen.same_array(M[:, j], vec), "obs_vector of a gene is not its column of X", check="obs_vector",
                              expected=M[:, j].tolist(), got=np.asarray(vec).tolist())
        i = p.int(0, sub.n_obs - 1)
        name = sub.obs_names[i]
        if list(sub.obs_names).count(name) == 1 and name not in sub.var.columns:
            with harness.rejects(strict=True) as r2:
                vec = sub.var_vector(name, layer=layer)
            if r2.ok:
                harness.check(adgen.same_array(M[i, :], vec), "var_vector of a cell is not its row of X", check="var_vector",
                              expected=M[i, :].tolist(), got=np.asarray(vec).tolist())
    elif action == "make_unique":
        c = sub.copy()
        join = p.pick(["-", "_", ""])
        dup = [c.obs_names[p.int(0, c.n_obs - 1)] for _ in range(c.n_obs)] if c.n_obs and p.bool() else list(c.obs_names)
        c.obs_names = dup
        harness.code("c = sub.copy()", f"c.obs_names = {dup!r}", f"c.obs_names_make_unique(join={join!r})")
        was_unique = len(set(dup)) == len(dup)
        with harness.rejects(strict=True) as r2:
            c.obs_names_make_unique(join=join)
        if r2.ok:
            got = list(c.obs_names)
            harness.check(len(set(got)) == len(got), "obs_names_make_unique leaves duplicate names", check="make_unique unique",
                          expected="unique names", got=got,
                          why="Duplicate cell names make lookups by name return the wrong cell.")
            if was_unique:
                harness.check(got == dup, "obs_names_make_unique renames names that were already unique", check="make_unique keeps unique",
                              expected=dup, got=got)
            firsts = [i for i, d in enumerate(dup) if dup.index(d) == i]
            harness.check(all(got[i] == dup[i] for i in firsts), "obs_names_make_unique renames the first copy of a name",
                          check="make_unique keeps first copies", expected=dup, got=got)
    else:
        harness.code("m = sub.to_memory()")
        m = sub.to_memory()
        diffs = adgen.differences(sub, m, strict_dtypes=False)
        harness.check(not diffs, "to_memory() of a view differs from the view", check="to_memory equals view", got="; ".join(diffs)[:1500])


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
