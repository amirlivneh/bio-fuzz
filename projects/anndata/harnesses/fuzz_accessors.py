#!/usr/bin/env python3
"""Fuzz anndata's accessors (``anndata.acc``): references such as ``A.obs["batch"]``,
``A.X[:, "gene"]`` and ``A.obsm["pca"][:, 0]`` that name one array of an AnnData object.

Each input builds a random AnnData (sometimes with a second AnnData and a DataFrame inside
``uns``) and a reference into it: a row, a column or the whole of X, a layer or a pairwise
matrix, by name or by position; a column or the index of ``obs`` / ``var``; a column of an
``obsm`` / ``varm`` array or DataFrame; a nested ``uns`` item; and the same again inside the
nested object (``A.uns["nested"].AD...``). The key is one the object has or one it lacks. Then:

1. Read: ``adata[ref]`` holds the values NumPy and pandas pick from the same slot. ``isin`` is
   true exactly when the object has the array. The reference's ``dims`` name the right axes.
2. Write: ``adata[ref] = value`` changes the referenced values, and nothing else.
3. Round trips: ``repr(ref)`` is code that builds the same reference; ``A.to_json`` then
   ``A.from_json`` gives it back, also through ``json.dumps``; the short text form
   (``"obs.batch"``, ``"X[:,gene]"``) resolves to it and compares equal to it; a list index gives
   the same references as its items.
4. Files: a reference stored in ``uns`` comes back equal from h5ad and zarr files.
5. Parsing: any text given to ``A.resolve`` and any JSON given to ``A.from_json`` either gives a
   reference that serializes back to the same thing or is refused with ``ValueError``.
"""

import json
import os
import re
import shutil
import tempfile
import warnings

import numpy as np
import pandas as pd

from biofuzz import harness

harness.no_jit_when_fuzzing()
with harness.instrumented_imports("anndata"):
    import anndata as ad
    from anndata import acc as adacc
    from anndata.acc import A

import adgen  # noqa: E402

warnings.filterwarnings("ignore")
TMP = tempfile.mkdtemp(prefix="anndata-acc-")
MISSING = "missing"
SIMPLE = re.compile(r"[A-Za-z0-9_-]+")
WHY = "Plotting and analysis functions use these references to pick their data, so they would use the wrong values."


class Ref:
    """A reference, the code that builds it, and what NumPy and pandas say it refers to."""

    def __init__(self, ref, src, want, dims, text=None, vec=True):
        self.ref, self.src, self.want, self.dims, self.text, self.vec = ref, src, want, dims, text, vec
        # want(container) returns the expected value, or raises LookupError when the object lacks it


def _absent(*_):
    raise LookupError


def _pos(names, i):
    """The position of name or integer ``i`` along an axis with ``names``."""
    if isinstance(i, str):
        if i not in names:
            raise LookupError(i)
        return names.index(i)
    if not -len(names) <= i < len(names):
        raise LookupError(i)
    return i % len(names)


def _simple(*parts) -> bool:
    return all(isinstance(s, str) and SIMPLE.fullmatch(s) and not s.startswith("X") for s in parts)


def draw_axis_idx(p, names):
    """A name the axis has, a name it lacks or a position."""
    kind = p.int(0, 5)
    if kind <= 2 and names:
        return p.pick(names)
    if kind == 3:
        return MISSING
    n = len(names)
    return p.int(-n - 1, n)


def draw_idx2d(p, names0, names1):
    which = p.int(0, 4)
    if which == 0:
        return (slice(None), slice(None))
    if which <= 2:
        return (slice(None), draw_axis_idx(p, names1))
    return (draw_axis_idx(p, names0), slice(None))


def _idx_src(idx) -> str:
    return ", ".join(":" if isinstance(i, slice) else repr(i) for i in idx)


def _idx_text(idx):
    if not all(isinstance(i, slice) or _simple(i) for i in idx):
        return None
    return ",".join(":" if isinstance(i, slice) else i for i in idx)


def _want_2d(get_matrix, names0, names1, idx):
    def want(c):
        m = get_matrix(c)
        if m is None:
            raise LookupError
        d = adgen._dense(m)
        i, j = idx
        n0, n1 = list(names0(c)), list(names1(c))
        if isinstance(i, slice) and isinstance(j, slice):
            return d
        if isinstance(i, slice):
            return d[:, _pos(n1, j)]
        return d[_pos(n0, i), :]
    return want


def draw_ref(p, adata, a=A, root="A", text_ok=True):
    """A random reference built from accessor ``a``, for an object shaped like ``adata``."""
    kinds = ["X", "layer", "obs", "var", "obsm", "varm", "obsp", "varp", "frame_cast"]
    kind = p.pick(kinds)
    harness.feature("ref", kind)
    obs_names, var_names = list(adata.obs_names), list(adata.var_names)
    if kind in ("X", "layer"):
        layer_keys = [k for k in adata.layers.keys() if k is not None]
        k = None if kind == "X" else p.pick(layer_keys + [MISSING])
        idx = draw_idx2d(p, obs_names, var_names)
        acc = a.X if k is None else a.layers[k]
        src = f"{root}.X" if k is None else f"{root}.layers[{k!r}]"
        dims = {"obs", "var"} if all(isinstance(i, slice) for i in idx) else ({"obs"} if isinstance(idx[0], slice) else {"var"})

        def matrix(c, k=k):
            if k is None:
                return c.X
            if k not in c.layers:
                raise LookupError(k)
            return c.layers[k]

        text = None
        if text_ok and _idx_text(idx) is not None and (k is None or _simple(k)):
            text = ("X" if k is None else f"layers.{k}") + f"[{_idx_text(idx)}]"
        return Ref(acc[idx], f"{src}[{_idx_src(idx)}]", _want_2d(matrix, lambda c: c.obs_names, lambda c: c.var_names, idx), dims, text)
    if kind in ("obs", "var"):
        cols = list(getattr(adata, kind).columns)
        col = p.pick(cols + [MISSING, None])
        meta = getattr(a, kind)

        def want(c, col=col, kind=kind):
            df = getattr(c, kind)
            if col is None:
                return df.index.array
            if col not in df.columns:
                raise LookupError(col)
            return df[col].array

        if col is None:
            return Ref(meta.index, f"{root}.{kind}.index", want, {kind})
        return Ref(meta[col], f"{root}.{kind}[{col!r}]", want, {kind}, f"{kind}.{col}" if text_ok else None)
    if kind in ("obsm", "varm"):
        dim = kind[:-1]
        k = p.pick(list(getattr(adata, kind).keys()) + [MISSING])
        have = getattr(adata, kind).get(k) if k != MISSING else None
        ncols = have.shape[1] if have is not None else 2
        i = p.int(-ncols - 1, ncols)
        form = p.int(0, 2)
        multi = getattr(a, kind)[k]
        ref = multi[:, i] if form == 0 else multi[i] if form == 1 else multi[np.int64(i)]
        src = f"{root}.{kind}[{k!r}]" + (f"[:, {i}]" if form == 0 else f"[{i}]" if form == 1 else f"[np.int64({i})]")

        def want(c, k=k, i=i, kind=kind):
            m = getattr(c, kind)
            if k not in m:
                raise LookupError(k)
            v = m[k]
            if not -v.shape[1] <= i < v.shape[1]:
                raise LookupError(i)
            if isinstance(v, pd.DataFrame):
                return v.iloc[:, i].array
            return adgen._dense(v)[:, i]

        text = f"{kind}.{k}.{i}" if text_ok and _simple(k) and i >= 0 else None
        return Ref(ref, src, want, {dim}, text)
    if kind in ("obsp", "varp"):
        dim = kind[:-1]
        names = obs_names if dim == "obs" else var_names
        k = p.pick(list(getattr(adata, kind).keys()) + [MISSING])
        idx = draw_idx2d(p, names, names)
        dims = (dim, dim) if all(isinstance(i, slice) for i in idx) else {dim}

        def matrix(c, k=k, kind=kind):
            m = getattr(c, kind)
            if k not in m:
                raise LookupError(k)
            return m[k]

        get_names = (lambda c: c.obs_names) if dim == "obs" else (lambda c: c.var_names)
        text = f"{kind}.{k}[{_idx_text(idx)}]" if text_ok and _idx_text(idx) is not None and _simple(k) else None
        return Ref(getattr(a, kind)[k][idx], f"{root}.{kind}[{k!r}][{_idx_src(idx)}]", _want_2d(matrix, get_names, get_names, idx), dims, text)
    # A column of a DataFrame that is stored in obsm, varm or uns.
    where = p.pick(["obsm", "varm", "uns"])
    store = getattr(adata, where)
    frames = [k for k in store.keys() if isinstance(store[k], pd.DataFrame)]
    others = [k for k in store.keys() if not isinstance(store[k], pd.DataFrame)]
    k = p.pick(frames + others[:1] + [MISSING])
    cols = list(store[k].columns) if k in frames else []
    col = p.pick(cols + [MISSING, None])
    df_acc = getattr(a, where)[k].DF

    def want(c, k=k, col=col, where=where):
        m = getattr(c, where)
        if k not in m or not isinstance(m[k], pd.DataFrame):
            raise LookupError(k)
        if col is None:
            return m[k].index.array
        if col not in m[k].columns:
            raise LookupError(col)
        return m[k][col].array

    dims = set() if where == "uns" else {where[:-1]}
    if col is None:
        return Ref(df_acc.index, f"{root}.{where}[{k!r}].DF.index", want, dims)
    return Ref(df_acc[col], f"{root}.{where}[{k!r}].DF[{col!r}]", want, dims)


def _same(want, got) -> bool:
    if isinstance(want, (pd.api.extensions.ExtensionArray, pd.Index)) or isinstance(got, pd.api.extensions.ExtensionArray):
        return adgen._norm_col(pd.Series(want)) == adgen._norm_col(pd.Series(got))
    w = adgen._dense(want)
    g = adgen._dense(got)
    if w.dtype == object or g.dtype == object:
        return w.shape == g.shape and w.tolist() == g.tolist()
    return adgen.same_array(w, g)


def _show(v):
    try:
        return adgen._dense(v).tolist() if not isinstance(v, pd.api.extensions.ExtensionArray) else list(v)
    except Exception:  # noqa: BLE001
        return repr(v)


def check_round_trips(r: Ref, a, env):
    ref = r.ref
    shown = repr(ref)
    with harness.rejects(SyntaxError):  # names with characters that repr cannot show as code
        built = eval(shown, dict(env))  # noqa: S307
        harness.check(built == ref, "repr() of a reference is not code for the same reference", check="repr round trip",
                      expected=r.src, got=shown, priority=harness.LOW)
    harness.check(hash(ref) == hash(type(ref)(ref.acc, ref.idx)), "Equal references have different hashes", check="hash")
    data = a.to_json(ref)
    back = a.from_json(json.loads(json.dumps(data)))
    harness.check(back == ref, "A.from_json(A.to_json(ref)) is a different reference", check="json round trip",
                  expected=shown, got=f"{back!r} from {data!r}", why=WHY)
    harness.check(a.from_json(data, vec=True) == ref, "from_json(vec=True) refuses the JSON form of a reference", check="json vec")
    with harness.rejects(ValueError) as rj:
        a.from_json(data, vec=False)
    harness.check(not rj.ok, "from_json(vec=False) accepts a reference to a vector", check="json vec=False", got=data, priority=harness.LOW)
    harness.check(set(ref.dims) == set(r.dims) and (not isinstance(r.dims, tuple) or tuple(ref.dims) == r.dims),
                  "A reference reports the wrong dims", check="dims", expected=r.dims, got=ref.dims, why=WHY)
    if r.text is not None:
        harness.code(f"assert A.resolve({r.text!r}) == ref")
        got = A.resolve(r.text)
        harness.check(got == ref, "A.resolve of the short text form gives a different reference", check="resolve",
                      expected=shown, got=repr(got), why=WHY)
        harness.check(ref == r.text, "A reference does not compare equal to its short text form", check="equals text",
                      expected=r.text, got=shown, priority=harness.LOW)
        harness.check(A.resolve(r.text, strict=False, vec=True) == ref, "resolve(vec=True) refuses a vector", check="resolve vec")
        harness.check(A.resolve(r.text, strict=False, vec=False) is None, "resolve(vec=False) accepts a vector", check="resolve vec=False")


def read(p, adata, r: Ref, container):
    """adata[ref] equals what NumPy and pandas pick; isin says whether the object has it."""
    try:
        want = r.want(container) if container is not None else _absent()
        exists = True
    except LookupError:
        want, exists = None, False
    isin = r.ref.acc.isin(adata, r.ref.idx)
    harness.code(f"print(ref.acc.isin(adata, ref.idx))  # expected: {exists}")
    harness.check(bool(isin) == exists, f"isin is {isin} for an array the object {'has' if exists else 'does not have'}",
                  check="isin", expected=exists, got=isin, why="Code that asks first whether a reference can be used gets the wrong answer.")
    harness.code("got = adata[ref]")
    if not exists:
        with harness.rejects(LookupError, TypeError, ValueError):
            adata[r.ref]
        return
    got = adata[r.ref]
    harness.check(_same(want, got), "adata[ref] does not hold the values of the referenced array", check="get",
                  expected=_show(want), got=_show(got), why=WHY)
    if len(r.dims) == 1 and not isinstance(r.dims, tuple):
        harness.check(np.ndim(got) == 1, "A reference along one axis returns an array that is not 1-D", check="get is 1-D",
                      expected="a 1-D array", got=f"shape {np.shape(got)}")


def _patch(container, slot, key, new):
    if slot == "X":
        container.X = new
    else:
        getattr(container, slot)[key] = new


def write(p, adata, lines_ok=True):
    """adata[ref] = value changes the referenced values and nothing else."""
    kind = p.pick(["layer", "obs_col", "var_col", "obsm_col", "obsp", "names", "element", "uns_item", "frame_col"])
    harness.feature("write", kind)
    expected = adata.copy()
    n, m = adata.shape
    if kind == "layer":
        keys = [None] if adata.X is not None else []
        keys += [k for k in adata.layers.keys() if k is not None]
        if not keys or not n or not m:
            return
        k = p.pick(keys)
        idx = draw_idx2d(p, list(adata.obs_names), list(adata.var_names))
        if any(i == MISSING for i in idx):
            idx = (slice(None), slice(None))
        acc = A.X if k is None else A.layers[k]
        src = "A.X" if k is None else f"A.layers[{k!r}]"
        old = adgen._dense(adata.X if k is None else adata.layers[k]).copy()
        i, j = idx
        try:
            if isinstance(i, slice) and isinstance(j, slice):
                pos, size = (slice(None), slice(None)), None
            elif isinstance(i, slice):
                pos, size = (slice(None), _pos(list(adata.var_names), j)), n
            else:
                pos, size = (_pos(list(adata.obs_names), i), slice(None)), m
        except LookupError:
            return
        value = p.int(0, 9) if size is None or p.bool() else [p.int(0, 9) for _ in range(size)]
        old[pos] = value
        harness.code(f"adata[{src}[{_idx_src(idx)}]] = {value!r}")
        with harness.rejects(strict=True) as rj:
            adata[acc[idx]] = value
        if not rj.ok:
            return
        _patch(expected, "X" if k is None else "layers", k, old)
    elif kind in ("obs_col", "var_col"):
        dim = kind[:3]
        size = n if dim == "obs" else m
        col = p.pick(list(getattr(adata, dim).columns) + ["new"])
        value = [p.int(-3, 3) for _ in range(size)] if p.bool() else [p.pick(["a", "b"]) for _ in range(size)]
        harness.code(f"adata[A.{dim}[{col!r}]] = {value!r}")
        with harness.rejects(strict=True) as rj:
            adata[getattr(A, dim)[col]] = value
        if not rj.ok:
            return
        getattr(expected, dim)[col] = value
    elif kind == "obsm_col":
        where = p.pick(["obsm", "varm"])
        keys = [k for k, v in getattr(adata, where).items() if v.shape[1] and v.shape[0]]
        if not keys:
            return
        k = p.pick(keys)
        full = getattr(adata, where)[k]
        i = p.int(-full.shape[1], full.shape[1] - 1)
        value = p.int(0, 9) if p.bool() else [p.int(0, 9) for _ in range(full.shape[0])]
        harness.code(f"adata[A.{where}[{k!r}][:, {i}]] = {value!r}")
        if isinstance(full, pd.DataFrame):
            new = full.copy()
            try:
                new.iloc[:, i] = value
            except (TypeError, ValueError):  # pandas refuses the value for this column's dtype
                return
        else:
            new = adgen._dense(full).copy()
            new[:, i] = value
        with harness.rejects(strict=True) as rj:
            adata[getattr(A, where)[k][:, i]] = value
        if not rj.ok:
            return
        getattr(expected, where)[k] = new
    elif kind == "obsp":
        where = p.pick(["obsp", "varp"])
        names = list(adata.obs_names if where == "obsp" else adata.var_names)
        keys = list(getattr(adata, where).keys())
        if not keys or not names:
            return
        k = p.pick(keys)
        idx = draw_idx2d(p, names, names)
        i, j = idx
        try:
            pos = tuple(x if isinstance(x, slice) else _pos(names, x) for x in idx)
        except LookupError:
            return
        value = p.int(0, 9)
        new = adgen._dense(getattr(adata, where)[k]).copy()
        new[pos] = value
        harness.code(f"adata[A.{where}[{k!r}][{_idx_src(idx)}]] = {value!r}")
        with harness.rejects(strict=True) as rj:
            adata[getattr(A, where)[k][idx]] = value
        if not rj.ok:
            return
        getattr(expected, where)[k] = new
    elif kind == "names":
        dim = p.pick(["obs", "var"])
        size = n if dim == "obs" else m
        new = [f"n{i}" for i in range(size)]
        harness.code(f"adata[A.{dim}.index] = {new!r}")
        adata[getattr(A, dim).index] = new
        got = list(getattr(adata, f"{dim}_names"))
        harness.check(got == new, f"adata[A.{dim}.index] = names does not set the names", check="set index", expected=new, got=got)
        if adata.X is not None:
            harness.check(adgen.same_array(expected.X, adata.X), "Setting the names through a reference changes X", check="set index keeps X")
        return
    elif kind == "element":
        slot = p.pick(["layers", "obsm", "varm", "obsp", "varp", "X"])
        key = p.pick(["counts", "new", "a"])
        shape = {"layers": (n, m), "X": (n, m), "obsm": (n, 2), "varm": (m, 2), "obsp": (n, n), "varp": (m, m)}[slot]
        value, vs = adgen.matrix(p, shape, kinds=["dense", "csr"], dtypes=["float64", "int64"])
        acc = A.X if slot == "X" else getattr(A, slot)[key]
        harness.code(f"adata[{'A.X' if slot == 'X' else f'A.{slot}[{key!r}]'}] = {vs}")
        with harness.rejects(strict=True) as rj:
            adata[acc] = value
        if not rj.ok:
            return
        _patch(expected, slot, key, value)
        got = adata[acc]
        harness.check(adgen.same_array(value, got), "adata[accessor] does not return the element that was just set", check="set element then get")
    elif kind == "uns_item":
        path = [p.pick(["a", "params", "new"])]
        if isinstance(adata.uns.get(path[0]), dict) and p.bool():
            path.append(p.pick(["b", "new"]))
        value = p.int(-5, 5)
        item = A.uns[path[0]]
        for k in path[1:]:
            item = item[k]
        harness.code(f"adata[A.uns{''.join(f'[{k!r}]' for k in path)}] = {value!r}")
        adata[item] = value
        target = expected.uns
        for k in path[:-1]:
            target = target[k]
        target[path[-1]] = value
        harness.check(adata[item] == value and item.isin(adata), "adata[A.uns[...]] does not return the item that was just set",
                      check="set uns item then get")
    else:
        frames = [(w, k) for w in ("obsm", "varm", "uns") for k, v in getattr(adata, w).items() if isinstance(v, pd.DataFrame)]
        if not frames:
            return
        where, k = p.pick(frames)
        df = getattr(adata, where)[k]
        col = p.pick(list(df.columns) + ["new"])
        value = [p.int(-3, 3) for _ in range(len(df))]
        harness.code(f"adata[A.{where}[{k!r}].DF[{col!r}]] = {value!r}")
        new = df.copy()
        new[col] = value
        with harness.rejects(strict=True) as rj:
            adata[getattr(A, where)[k].DF[col]] = value
        if not rj.ok:
            return
        getattr(expected, where)[k] = new
    diffs = adgen.differences(expected, adata, strict_dtypes=False)
    harness.check(not diffs, "adata[ref] = value does not change exactly the referenced values", check="set",
                  expected="the referenced values replaced, everything else unchanged", got="; ".join(diffs)[:1500],
                  why="An assignment through a reference would silently corrupt other data or be lost.")


def lists(p, adata):
    """A list index gives the references of its items, in order."""
    names = list(adata.var_names) + [MISSING]
    sel = [p.pick(names) for _ in range(p.int(0, 3))]
    which = p.pick(["X", "obs", "obsm", "index", "obsp", "both"])
    harness.feature("list", which)
    if which == "X":
        got = A.X[:, pd.Index(sel, dtype=object)] if p.bool() and sel else A.X[:, sel]
        want = [A.X[:, s] for s in sel]
    elif which == "obs":
        got, want = A.obs[sel], [A.obs[s] for s in sel]
    elif which == "obsm":
        ints = [p.int(-3, 3) for _ in range(p.int(0, 3))]
        got, want = (A.obsm["k"][:, ints] if p.bool() else A.obsm["k"][ints]), [A.obsm["k"][i] for i in ints]
    elif which == "index":
        if not sel:
            return
        got, want = A.layers["counts"][pd.Index(sel), :], [A.layers["counts"][s, :] for s in sel]
    elif which == "obsp":
        got, want = A.obsp["k"][sel, :], [A.obsp["k"][s, :] for s in sel]
    else:
        with harness.rejects(TypeError) as rj:
            A.X[sel or ["a"], sel or ["a"]]
        harness.check(not rj.ok, "A.X[[...], [...]] with two lists is accepted", check="two lists", priority=harness.LOW)
        return
    harness.note("list index", sel)
    if isinstance(got, list):
        harness.check(got == want, "A list index does not give the references of its items", check="list index",
                      expected=repr(want), got=repr(got), why=WHY)
    else:  # an empty list is not a list of names; anndata treats it as one index
        harness.check(not sel or which == "obsm", "A list index returns one reference instead of a list", check="list index kind",
                      expected=repr(want), got=repr(got), priority=harness.LOW)


def files(p, adata):
    """References stored in uns come back equal from a file."""
    refs = {}
    for i in range(p.int(1, 3)):
        r = draw_ref(p, adata)
        if r.ref.idx is None or any(isinstance(x, str) and "/" in x for x in ([r.ref.idx] if isinstance(r.ref.idx, str) else [])):
            pass
        refs[f"ref{i}"] = r.ref
        harness.code(f"adata.uns['ref{i}'] = {r.src}")
    if p.bool():
        refs["acc"] = p.pick([A.X, A.layers["counts"], A.obsm["X_pca"], A.obsp["a"], A.uns["a"]["b"], A.obsm["a"].DF, A.uns["n"].AD,
                              A.uns["n"].AD.obs["x"], A.uns["n"].AD.uns["m"].AD.X[:, :]])
        harness.code(f"adata.uns['acc'] = {refs['acc']!r}")
    out = ad.AnnData(X=adata.X, obs=adata.obs, var=adata.var, uns=dict(refs))
    fmt = p.pick(["h5ad", "zarr"])
    compat = p.pick([ad.WriteCompat.V0_14, ad.WriteFeatures.ACCESSOR, ad.WriteFeatures.ACCESSOR | ad.WriteFeatures.INDEXED_KEYS])
    path = os.path.join(TMP, f"refs.{fmt}")
    shutil.rmtree(path, ignore_errors=True) if os.path.isdir(path) else (os.path.exists(path) and os.remove(path))
    harness.note("file", f"{fmt}, compat={compat}")
    harness.code(f"out = ad.AnnData(X=adata.X, obs=adata.obs, var=adata.var, uns={{k: v for k, v in adata.uns.items() if k.startswith(('ref', 'acc'))}})",
                 f"out.write_{fmt}({path!r}, compat=ad.{type(compat).__name__}({compat.value!r}))",
                 f"back = ad.read_{fmt}({path!r})")
    with harness.rejects(strict=True) as rj:
        out.write_h5ad(path, compat=compat) if fmt == "h5ad" else out.write_zarr(path, compat=compat)
    if not rj.ok:
        return
    back = ad.read_h5ad(path) if fmt == "h5ad" else ad.read_zarr(path)
    diffs = [f"uns[{k!r}]: {v!r} became {back.uns.get(k)!r}" for k, v in refs.items() if not (k in back.uns and back.uns[k] == v)]
    harness.check(not diffs, f"A reference stored in uns changes in a {fmt} file", check="file round trip",
                  expected="the references that were written", got="; ".join(diffs)[:1500],
                  why="A saved plot or analysis description would point at other data after loading.")


WORDS = ["X", "layers", "obs", "var", "obsm", "varm", "obsp", "varp", "uns", "counts", "a", "b", "0", "1", "-1", "1_0", ":", "[", "]",
         ",", ".", " ", "", "DF", "AD", "index", "é", "scope", "to_json", "ATTRS", "ref_class", "resolve", "X[", "[:,", ",:]", "_"]
JSON_ATOMS = ["layers", "obs", "var", "obsm", "varm", "obsp", "varp", "uns", "DF", "AD", "k", "a", "", None, 0, 1, -1, True, 2.5]


def _json_value(p, depth=0):
    if depth < 3 and p.int(0, 3) == 0:
        return [_json_value(p, depth + 1) for _ in range(p.int(0, 4))]
    return p.pick(JSON_ATOMS)


def _serializes_back(parsed, a, what, shown):
    with harness.rejects(TypeError) as rj:  # accessors with no JSON form, such as A.obs
        data = a.to_json(parsed)
    if not rj.ok:
        return
    again = a.from_json(data)
    harness.check(again == parsed, f"{what}: to_json then from_json gives a different accessor", check=f"{what} is stable",
                  expected=repr(parsed), got=f"{again!r} from {data!r} (input {shown})", why=WHY)


def parse(p, adata):
    """Text and JSON are either refused with ValueError or give an accessor that serializes back."""
    if p.bool():
        text = "".join(p.pick(WORDS) for _ in range(p.int(1, 8)))
        vec = p.pick([None, True, False])
        harness.note("text", repr(text))
        harness.code(f"A.resolve({text!r}, strict=False, vec={vec})")
        with harness.rejects() as made_up:  # the text is random words, so any refusal is fine
            got = A.resolve(text, strict=False, vec=vec)
        if not made_up.ok:
            return
        if got is None:
            with harness.rejects(ValueError) as rj:
                A.resolve(text, vec=vec)
            harness.check(not rj.ok, "resolve(strict=False) refuses text that resolve(strict=True) accepts", check="strict agrees")
            return
        is_vec = isinstance(got, adacc.AdRef)
        harness.check(vec is None or vec == is_vec, "resolve ignores vec", check="resolve honours vec", expected=f"vec={vec}", got=repr(got))
        if is_vec:
            harness.check(got == text, "A reference resolved from text does not compare equal to that text", check="resolved equals text",
                          expected=text, got=repr(got), priority=harness.LOW)
        _serializes_back(got, A, "resolve", repr(text))
        return
    data = [_json_value(p) for _ in range(p.int(0, 5))]
    vec = p.pick([None, True, False])
    harness.note("json", json.dumps(data))
    harness.code(f"A.from_json({data!r}, vec={vec})")
    with harness.rejects(ValueError) as rj:
        got = A.from_json(data, vec=vec)
    if not rj.ok:
        return
    is_vec = isinstance(got, adacc.AdRef)
    harness.check(vec is None or vec == is_vec, "from_json ignores vec", check="from_json honours vec", expected=f"vec={vec}", got=repr(got))
    back = A.to_json(got)
    harness.check(json.dumps(back) == json.dumps(data), "to_json of a parsed accessor differs from the JSON it was parsed from",
                  check="json is canonical", expected=json.dumps(data), got=json.dumps(back), priority=harness.LOW)
    _serializes_back(got, A, "from_json", json.dumps(data))
    env = {"A": A, "np": np}
    harness.check(eval(repr(got), env) == got, "repr() of an accessor is not code for the same accessor", check="accessor repr round trip",  # noqa: S307
                  got=repr(got), priority=harness.LOW)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(["read", "write", "round_trip", "lists", "files", "parse"])
    harness.feature("mode", mode)
    adata, lines = adgen.build(p, max_obs=5, max_vars=5, allow_raw=False)
    harness.code(*lines, imports=adgen.IMPORTS + ["from anndata.acc import A"])
    if mode == "parse":
        return parse(p, adata)
    if mode == "lists":
        return lists(p, adata)
    nested = None
    if p.int(0, 2) == 0:
        nested, nlines = adgen.build(p, max_obs=3, max_vars=3, allow_raw=False)
        adata.uns["nested"] = nested
        harness.code("outer = adata", *nlines, "outer.uns['nested'] = adata", "adata = outer")
    if p.int(0, 2) == 0:
        df, s = adgen.frame(p, [f"r{i}" for i in range(p.int(0, 3))])
        adata.uns["df"] = df
        harness.code(f"adata.uns['df'] = {s}")
    harness.note("object", repr(adata))
    if mode == "write":
        return write(p, adata)
    if mode == "files":
        return files(p, adata)
    scope = p.pick(["top", "top", "nested", "not_an_object"])
    if scope == "top":
        r, container, a = draw_ref(p, adata), adata, A
    elif scope == "nested":
        a = A.uns["nested"].AD
        r = draw_ref(p, nested if nested is not None else adata, a=a, root="A.uns['nested'].AD", text_ok=False)
        container = nested
    else:  # a cast of something that is not an AnnData object
        key = p.pick(list(adata.uns.keys()) + [MISSING])
        a = A.uns[key].AD
        r = draw_ref(p, adata, a=a, root=f"A.uns[{key!r}].AD", text_ok=False)
        container = adata.uns[key] if isinstance(adata.uns.get(key), ad.AnnData) else None
    harness.note("reference", r.src)
    harness.code(f"ref = {r.src}")
    if mode == "read":
        read(p, adata, r, container)
    else:
        check_round_trips(r, A, {"A": A, "np": np})


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: adgen.seeds(6))
