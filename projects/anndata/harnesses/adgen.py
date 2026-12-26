"""Build random AnnData objects from fuzzer input, with the source code that builds them, and compare
two AnnData objects without anndata's own helpers.

Every anndata target shares this module. ``build(p)`` returns ``(adata, src)``: ``src`` is Python
code that builds the same object from literals, so each issue carries a standalone reproducer.
``differences(a, b)`` lists how two objects differ, using NumPy, SciPy and pandas only (the
project's own ``assert_equal`` is under test, so it cannot be the reference).

Objects stay small (at most 9 observations and 7 variables) so the literals stay readable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

IMPORTS = ["import numpy as np", "import pandas as pd", "import scipy.sparse as sp", "import anndata as ad", "import zarr"]

MATRIX_KINDS = ["dense", "csr", "csc", "csr_array", "csc_array", "none"]
DTYPES = ["float32", "float64", "int64", "int32", "uint8", "bool", "float16"]
COLUMN_KINDS = ["float", "int", "bool", "str", "category", "ordered_category", "nullable_int", "nullable_bool",
                "string", "category_with_nan", "float_with_nan", "int_category"]


def _lit(a: np.ndarray) -> str:
    if a.size == 0:
        return f"np.zeros({a.shape!r}, dtype={str(a.dtype)!r})"
    if a.dtype == bool:
        return f"np.array({a.tolist()!r}, dtype=bool)"
    if a.dtype.kind == "f":
        vals = [[None if np.isnan(x) else float(x) for x in row] for row in a] if a.ndim == 2 else \
            [None if np.isnan(x) else float(x) for x in a]
        text = repr(vals).replace("None", "np.nan")
        return f"np.array({text}, dtype={str(a.dtype)!r})"
    return f"np.array({a.tolist()!r}, dtype={str(a.dtype)!r})"


def values(p, shape, dtype: str, nan: bool = False) -> np.ndarray:
    """Small integer-like values with many zeros (count data is sparse), in ``dtype``."""
    n = int(np.prod(shape))
    style = p.int(0, 3)
    if style == 0:
        flat = np.zeros(n)
    elif style == 1:
        flat = np.array([float(p.int(0, 5)) if p.int(0, 2) == 0 else 0.0 for _ in range(n)])
    elif style == 2:
        flat = np.array([float(p.int(-3, 40)) for _ in range(n)])
    else:
        flat = np.array([p.float(-1e3, 1e3) for _ in range(n)])
    if dtype == "bool":
        a = flat.reshape(shape) != 0
    elif dtype in ("uint8",):
        a = np.clip(np.abs(np.round(flat)), 0, 255).astype(dtype).reshape(shape)
    elif dtype.startswith("int"):
        a = np.round(np.clip(flat, -1e6, 1e6)).astype(dtype).reshape(shape)
    else:
        a = flat.astype(dtype).reshape(shape)
        if nan and n:
            a.reshape(-1)[p.int(0, n - 1)] = np.nan
    return a


def matrix(p, shape, kinds=MATRIX_KINDS[:-1], dtypes=DTYPES, nan: bool = True):
    """A matrix of one of ``kinds`` and its source code (``None`` and ``"None"`` for kind none)."""
    kind = p.pick(kinds)
    if kind == "none":
        return None, "None"
    dtype = p.pick(dtypes) if kind == "dense" else p.pick([d for d in dtypes if d != "float16"])
    a = values(p, shape, dtype, nan=nan and p.int(0, 7) == 0)
    if kind == "dense":
        return a, _lit(a)
    ctor = {"csr": sp.csr_matrix, "csc": sp.csc_matrix, "csr_array": sp.csr_array, "csc_array": sp.csc_array}[kind]
    m = ctor(a)
    if p.int(0, 5) == 0 and m.nnz:  # an explicitly stored zero, as after in-place edits
        m.data[0] = 0
        return m, _explicit_zero_src(ctor, a)
    return m, f"sp.{ctor.__name__}({_lit(a)})"


def _explicit_zero_src(ctor, a) -> str:
    return f"_explicit_zero(sp.{ctor.__name__}({_lit(a)}))"


HELPERS = [
    "def _explicit_zero(m):",
    "    m.data[0] = 0  # a stored zero",
    "    return m",
    "",
]


def names(p, n: int, prefix: str) -> list[str]:
    style = p.int(0, 4)
    if style == 0:
        return [f"{prefix}{i}" for i in range(n)]
    if style == 1:  # integer-like names: a classic source of positional/label confusion
        return [str(i) for i in range(n)]
    if style == 2:
        return [str(n - 1 - i) for i in range(n)]
    if style == 3:
        pool = ["a", "b", "c", "A", "é", "x y", "1", "0", "-1", "nan", "True", "_index", "\t", "a.b"]
        out, seen = [], set()
        for i in range(n):
            s = p.pick(pool) + (str(i) if p.bool() else "")
            while s in seen:
                s += "'"
            seen.add(s)
            out.append(s)
        return out
    return [f"{prefix}-{p.int(0, 999)}-{i}" for i in range(n)]


def column(p, n: int, kinds=COLUMN_KINDS):
    """One annotation column and its source code."""
    kind = p.pick(kinds)
    cats = ["a", "b", "c", "d"]
    if kind == "float":
        v = values(p, (n,), "float64")
        return v, _lit(v)
    if kind == "float_with_nan":
        v = values(p, (n,), "float64", nan=True)
        return v, _lit(v)
    if kind == "int":
        v = values(p, (n,), "int64")
        return v, _lit(v)
    if kind == "bool":
        v = values(p, (n,), "bool")
        return v, _lit(v)
    if kind == "str":
        v = [p.pick(cats + ["", "é", "1"]) for _ in range(n)]
        return np.array(v, dtype=object), f"np.array({v!r}, dtype=object)"
    if kind == "string":
        v = [p.pick(cats + [None]) for _ in range(n)]
        return pd.array(v, dtype="string"), f"pd.array({v!r}, dtype='string')"
    if kind in ("category", "ordered_category", "category_with_nan"):
        used = cats[: p.int(1, 4)]
        v = [p.pick(used + ([None] if kind == "category_with_nan" else [])) for _ in range(n)]
        extra = p.bool()  # an unused category
        all_cats = used + (["unused"] if extra else [])
        ordered = kind == "ordered_category"
        c = pd.Categorical(v, categories=all_cats, ordered=ordered)
        return c, f"pd.Categorical({v!r}, categories={all_cats!r}, ordered={ordered})"
    if kind == "int_category":
        v = [p.int(0, 3) for _ in range(n)]
        c = pd.Categorical(v)
        return c, f"pd.Categorical({v!r})"
    if kind == "nullable_int":
        v = [p.pick([0, 1, -5, 7, None]) for _ in range(n)]
        return pd.array(v, dtype="Int64"), f"pd.array({v!r}, dtype='Int64')"
    if kind == "nullable_bool":
        v = [p.pick([True, False, None]) for _ in range(n)]
        return pd.array(v, dtype="boolean"), f"pd.array({v!r}, dtype='boolean')"
    v = [f"2024-01-{p.int(1, 28):02d}" for _ in range(n)]
    return pd.to_datetime(v), f"pd.to_datetime({v!r})"


COLUMN_NAMES = ["batch", "n_counts", "cell_type", "x", "index", "1", "a b", "ÿ", "obs_names", "group"]


def frame(p, index: list[str], kinds=None):
    cols, src, used = {}, [], set()
    for _ in range(p.int(0, 4)):
        name = p.pick(COLUMN_NAMES)
        if name in used:
            continue
        used.add(name)
        v, s = column(p, len(index))
        cols[name] = v
        src.append(f"{name!r}: {s}")
    df = pd.DataFrame(cols, index=pd.Index(index, dtype=object) if index else pd.Index([], dtype=object))
    return df, "pd.DataFrame({" + ", ".join(src) + f"}}, index={index!r})"


def uns_value(p, depth: int = 0):
    kind = p.int(0, 9 if depth < 2 else 6)
    if kind == 0:
        v = p.int(-5, 5)
        return v, repr(v)
    if kind == 1:
        v = p.float(-1e3, 1e3)
        return v, repr(v)
    if kind == 2:
        v = p.pick(["", "x", "é", "a/b"])
        return v, repr(v)
    if kind == 3:
        v = p.bool()
        return v, repr(v)
    if kind == 4:
        a = values(p, (p.int(0, 4),), p.pick(["float64", "int64", "bool"]))
        a = a if a.size else np.ones(1, a.dtype)  # nobody stores an empty array on purpose
        return a, _lit(a)
    if kind == 5:
        v = [p.pick(["a", "b", ""]) for _ in range(p.int(0, 3))] or ["a"]
        return np.array(v, dtype=object), f"np.array({v!r}, dtype=object)"
    if kind == 6:
        a = values(p, (p.int(1, 3), p.int(1, 3)), "float64")
        return a, _lit(a)
    if kind == 7:
        df, s = frame(p, [f"r{i}" for i in range(max(p.int(0, 3), 1))])
        return df, s
    d, src = {}, []
    for _ in range(p.int(0, 3)):
        k = p.pick(["a", "b", "colors", "params", "1", "x y"])
        if k in d:
            continue
        v, s = uns_value(p, depth + 1)
        d[k] = v
        src.append(f"{k!r}: {s}")
    return d, "{" + ", ".join(src) + "}"


def build(p, max_obs: int = 9, max_vars: int = 7, allow_raw: bool = True):
    """A random AnnData and its source code (a list of lines that end by binding ``adata``)."""
    # At least two cells and two genes: findings that need an empty or one-row object are not worth an issue.
    n, m = max(p.int(0, max_obs), 2), max(p.int(0, max_vars), 2)
    obs_names, var_names = names(p, n, "cell"), names(p, m, "gene")
    X, xs = matrix(p, (n, m), kinds=MATRIX_KINDS)
    obs, obs_src = frame(p, obs_names)
    var, var_src = frame(p, var_names)
    lines = [f"X = {xs}", f"obs = {obs_src}", f"var = {var_src}", "adata = ad.AnnData(X=X, obs=obs, var=var)"]
    adata = __import__("anndata").AnnData(X=X, obs=obs, var=var)
    for _ in range(p.int(0, 5)):
        slot = p.pick(["layers", "obsm", "varm", "obsp", "varp", "uns"])
        key = p.pick(["counts", "X_pca", "a", "1", "x y", "spatial"])
        if slot == "layers":
            v, s = matrix(p, (n, m))
        elif slot in ("obsm", "varm"):
            size = n if slot == "obsm" else m
            idx = obs_names if slot == "obsm" else var_names
            if p.int(0, 3) == 0:
                v, s = frame(p, idx)
            else:
                v, s = matrix(p, (size, max(p.int(0, 3), 1)))
        elif slot in ("obsp", "varp"):
            size = n if slot == "obsp" else m
            v, s = matrix(p, (size, size))
        else:
            v, s = uns_value(p)
        getattr(adata, slot)[key] = v
        lines.append(f"adata.{slot}[{key!r}] = {s}")
    if allow_raw and adata.X is not None and p.int(0, 3) == 0:
        keep = [j for j in range(m) if p.bool()]
        rawX, rs = matrix(p, (n, m))
        raw_ad = __import__("anndata").AnnData(X=rawX, obs=pd.DataFrame(index=adata.obs_names), var=adata.var.copy())
        adata.raw = raw_ad
        lines.append(f"adata.raw = ad.AnnData(X={rs}, obs=pd.DataFrame(index=adata.obs_names), var=adata.var.copy())")
        if keep and len(keep) < m:  # raw keeps all genes, the object keeps some (the usual workflow)
            adata = adata[:, keep].copy()
            lines.append(f"adata = adata[:, {keep!r}].copy()")
    if any("_explicit_zero(" in line for line in lines):
        lines = HELPERS + lines
    return adata, lines


# ------------------------------------------------------------------ comparison


def _dense(x):
    if x is None:
        return None
    if type(x).__module__.split(".")[0] == "dask":
        return _dense(x.compute())
    if sp.issparse(x):
        return x.toarray()
    if hasattr(x, "to_memory"):
        return _dense(x.to_memory())
    if hasattr(x, "toarray") and not isinstance(x, np.ndarray):
        return x.toarray()
    return np.asarray(x)


def _is_awkward(x) -> bool:
    return any(c.__module__.split(".")[0] == "awkward" for c in type(x).__mro__)  # anndata's views of them too


def _show(x):
    """A matrix as nested lists, for messages."""
    if _is_awkward(x):
        return x.to_list()
    d = _dense(x)
    return None if d is None else d.tolist()


def same_array(a, b) -> bool:
    if _is_awkward(a) or _is_awkward(b):
        return _is_awkward(a) and _is_awkward(b) and a.to_list() == b.to_list()
    a, b = _dense(a), _dense(b)
    if a is None or b is None:
        return a is None and b is None
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        return bool(np.array_equal(a.astype(np.float64), b.astype(np.float64), equal_nan=True))
    return bool(np.array_equal(a, b))


def _norm_col(s: pd.Series) -> list:
    out = []
    for v in s.tolist():
        if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA or v is pd.NaT:
            out.append("<NA>")
        elif isinstance(v, (np.floating, float, np.integer, int, np.bool_, bool)):
            out.append(float(v))  # dtypes are compared separately
        else:
            out.append(v)
    return out


def frame_differences(a: pd.DataFrame, b: pd.DataFrame, where: str, strict_dtypes: bool = True) -> list[str]:
    out = []
    if list(map(str, a.index)) != list(map(str, b.index)):
        out.append(f"{where}: index {list(a.index)!r} became {list(b.index)!r}")
    if list(a.columns) != list(b.columns):
        out.append(f"{where}: columns {list(a.columns)!r} became {list(b.columns)!r}")
        return out
    for c in a.columns:
        x, y = a[c], b[c]
        if _norm_col(x) != _norm_col(y):
            out.append(f"{where}[{c!r}]: values {x.tolist()!r} became {y.tolist()!r}")
            continue
        xc, yc = isinstance(x.dtype, pd.CategoricalDtype), isinstance(y.dtype, pd.CategoricalDtype)
        if xc and yc:
            if x.cat.ordered != y.cat.ordered:
                out.append(f"{where}[{c!r}]: ordered={x.cat.ordered} became ordered={y.cat.ordered}")
            if strict_dtypes and list(x.cat.categories) != list(y.cat.categories):
                out.append(f"{where}[{c!r}]: categories {list(x.cat.categories)!r} became {list(y.cat.categories)!r}")
        elif strict_dtypes and x.dtype.kind in "biuf" and y.dtype.kind in "biuf" and x.dtype != y.dtype:
            out.append(f"{where}[{c!r}]: dtype {x.dtype} became {y.dtype}")
    return out


def _uns_differences(a, b, where: str) -> list[str]:
    if hasattr(a, "obs_names") and hasattr(a, "uns"):  # an AnnData stored in uns
        if not (hasattr(b, "obs_names") and hasattr(b, "uns")):
            return [f"{where}: an AnnData became {type(b).__name__}"]
        return [f"{where}: {d}" for d in differences(a, b, strict_dtypes=False)]
    if type(a).__module__.startswith("anndata.acc"):  # a reference stored in uns
        return [] if type(b).__module__.startswith("anndata.acc") and a == b else [f"{where}: {a!r} became {b!r}"]
    if isinstance(a, dict):
        if not isinstance(b, dict):
            return [f"{where}: a dict became {type(b).__name__}"]
        if set(a) != set(b):
            return [f"{where}: keys {sorted(a)!r} became {sorted(b)!r}"]
        return [d for k in a for d in _uns_differences(a[k], b[k], f"{where}[{k!r}]")]
    if isinstance(a, pd.DataFrame):
        if not isinstance(b, pd.DataFrame):
            return [f"{where}: a DataFrame became {type(b).__name__}"]
        return frame_differences(a, b, where, strict_dtypes=False)
    if _is_awkward(a):
        return [] if same_array(a, b) else [f"{where}: {_show(a)!r} became {b!r}"]
    if isinstance(a, np.ndarray) and a.dtype == object:
        if list(np.asarray(b).tolist()) != a.tolist():
            return [f"{where}: {a.tolist()!r} became {b!r}"]
        return []
    if isinstance(a, np.ndarray):
        if not same_array(a, b):
            return [f"{where}: {a!r} became {b!r}"]
        return []
    if isinstance(a, float) and isinstance(b, (float, np.floating)):
        return [] if (a == b or (np.isnan(a) and np.isnan(b))) else [f"{where}: {a!r} became {b!r}"]
    if a != b:
        return [f"{where}: {a!r} became {b!r}"]
    return []


def differences(a, b, check_uns: bool = True, check_raw: bool = True, strict_dtypes: bool = True) -> list[str]:
    """How AnnData ``b`` differs from ``a`` (empty when they hold the same data)."""
    out = []
    if a.shape != b.shape:
        return [f"shape {a.shape} became {b.shape}"]
    if list(a.obs_names) != list(b.obs_names):
        out.append(f"obs_names {list(a.obs_names)!r} became {list(b.obs_names)!r}")
    if list(a.var_names) != list(b.var_names):
        out.append(f"var_names {list(a.var_names)!r} became {list(b.var_names)!r}")
    if (a.X is None) != (b.X is None):
        out.append(f"X {'was' if a.X is None else 'was not'} None and became {type(b.X).__name__}")
    elif a.X is not None and not same_array(a.X, b.X):
        out.append(f"X {_dense(a.X).tolist()!r} became {_dense(b.X).tolist()!r}")
    elif a.X is not None and strict_dtypes and _dense(a.X).dtype != _dense(b.X).dtype:
        out.append(f"X dtype {_dense(a.X).dtype} became {_dense(b.X).dtype}")
    out += frame_differences(a.obs, b.obs, "obs", strict_dtypes)
    out += frame_differences(a.var, b.var, "var", strict_dtypes)
    for slot in ("layers", "obsm", "varm", "obsp", "varp"):
        ma, mb = getattr(a, slot), getattr(b, slot)
        ka, kb = {k for k in ma.keys() if k is not None}, {k for k in mb.keys() if k is not None}
        if ka != kb:
            out.append(f"{slot} keys {sorted(ka)!r} became {sorted(kb)!r}")
            continue
        for k in ka:
            va, vb = ma[k], mb[k]
            if isinstance(va, pd.DataFrame):
                if not isinstance(vb, pd.DataFrame):
                    out.append(f"{slot}[{k!r}]: a DataFrame became {type(vb).__name__}")
                else:
                    out += frame_differences(va, vb, f"{slot}[{k!r}]", strict_dtypes)
            elif not same_array(va, vb):
                out.append(f"{slot}[{k!r}]: {_show(va)!r} became {_show(vb)!r}")
    if check_uns:
        out += _uns_differences(dict(a.uns), dict(b.uns), "uns")
    if check_raw:
        if (a.raw is None) != (b.raw is None):
            out.append(f"raw {'was' if a.raw is None else 'was not'} None")
        elif a.raw is not None:
            if list(a.raw.var_names) != list(b.raw.var_names):
                out.append(f"raw.var_names {list(a.raw.var_names)!r} became {list(b.raw.var_names)!r}")
            elif (a.raw.X is None) != (b.raw.X is None):
                out.append(f"raw.X {'was' if a.raw.X is None else 'was not'} None and became {type(b.raw.X).__name__}")
            elif not same_array(a.raw.X, b.raw.X):
                out.append(f"raw.X {_dense(a.raw.X).tolist()!r} became {_dense(b.raw.X).tolist()!r}")
            out += frame_differences(a.raw.var, b.raw.var, "raw.var", strict_dtypes)
    return out


def misaligned(adata) -> list[str]:
    """The parts of an AnnData whose shape or names do not match the object (empty when all match)."""
    n, m = adata.shape
    bad = []
    if list(adata.obs.index) != list(adata.obs_names) or len(adata.obs) != n:
        bad.append("obs")
    if list(adata.var.index) != list(adata.var_names) or len(adata.var) != m:
        bad.append("var")
    if adata.X is not None and tuple(adata.X.shape) != (n, m):
        bad.append(f"X {adata.X.shape}")
    for slot, shape in (("layers", (n, m)), ("obsp", (n, n)), ("varp", (m, m))):
        bad += [f"{slot}[{k!r}] {v.shape}" for k, v in getattr(adata, slot).items() if v is not None and tuple(v.shape) != shape]
    for slot, size, names in (("obsm", n, adata.obs_names), ("varm", m, adata.var_names)):
        for k, v in getattr(adata, slot).items():
            rows = v.shape[0] if hasattr(v, "shape") else len(v)  # Awkward arrays have no shape
            if rows != size:
                bad.append(f"{slot}[{k!r}] {getattr(v, 'shape', rows)}")
            elif isinstance(v, pd.DataFrame) and list(v.index) != list(names):
                bad.append(f"{slot}[{k!r}] index {list(v.index)!r}")
    if adata.raw is not None and adata.raw.X is not None and (adata.raw.X.shape[0] != n or adata.raw.X.shape[1] != len(adata.raw.var_names)):
        bad.append(f"raw.X {adata.raw.X.shape}")
    return bad


def seeds(*counts: int, per: int = 4) -> list[bytes]:
    """Starting inputs for a harness whose first draws select a mode.

    ``counts`` holds the number of options of the first draw, of the second draw, and so on.
    The result has ``per`` inputs of several sizes for each combination, so a short run reaches
    every mode at once. Values are read from the end of an input: the last byte holds the first draw.
    """
    import itertools
    import random

    out = []
    for number, picks in enumerate(itertools.product(*(range(count) for count in counts))):
        for index in range(per):
            rng = random.Random(number * 1000 + index)
            size = (24, 96, 256, 600)[index % 4]
            out.append(bytes(rng.randrange(256) for _ in range(size)) + bytes(reversed(picks)))
    return out
