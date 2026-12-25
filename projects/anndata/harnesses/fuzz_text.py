#!/usr/bin/env python3
"""Fuzz anndata's text readers and writers: ``read_csv``, ``read_text``, ``read_mtx``,
``read_umi_tools`` and ``write_csvs``.

1. A matrix written as delimited text by pandas or by hand (comma, tab, spaces; with or without
   a header row, row names, comment lines, Windows line ends) and read with ``read_csv`` /
   ``read_text`` comes back with the same numbers, cell names and gene names.
2. A matrix written by ``scipy.io.mmwrite`` (real, integer or pattern; general or symmetric)
   and read with ``read_mtx`` equals the matrix.
3. A umi_tools count table written by pandas and read with ``read_umi_tools`` puts each count at
   its cell and gene.
4. ``write_csvs`` writes X, obs, var and obsm that pandas reads back unchanged.
5. Damaged text: any file the readers accept gives an object whose X matches its names.
"""

import gzip
import io
import os
import shutil
import tempfile
import warnings

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing()
with harness.instrumented_imports("anndata"):
    import anndata as ad
    from anndata import io as adio

import adgen  # noqa: E402

warnings.filterwarnings("ignore")
TMP = tempfile.mkdtemp(prefix="anndata-text-")
WORDS = ["cell", "gene", "a", "B", "x_1", "nan", "inf", "1e3", "-", "é", "0x1", "1_000", "True"]


def _names(p, n, prefix):
    style = p.int(0, 2)
    if style == 0:
        return [f"{prefix}{i}" for i in range(n)]
    if style == 1:
        out = []
        for i in range(n):
            s = p.pick(WORDS) + str(i)
            out.append(s)
        return out
    return [str(i + p.int(0, 3) * 10) for i in range(n)]  # numeric-looking names


def _is_float(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def delimited(p):
    n, m = p.int(1, 7), p.int(1, 6)
    dense = adgen.values(p, (n, m), p.pick(["float64", "int64"]))
    rows, cols = _names(p, n, "cell"), _names(p, m, "gene")
    delim = harness.setting("delimiter", p.pick([",", "\t", " ", None]), ",")
    sep = {None: " ", " ": " "}.get(delim, delim)
    header, index = p.bool(), p.bool()
    if index and not header and all(_is_float(r) for r in rows[:1]):
        rows = [f"r{r}" for r in rows]  # a numeric first field reads as data unless a header says otherwise
    # Without a header the last comment line holds the gene names (documented), so write them there.
    comments = [p.pick(["# comment", "#"]) for _ in range(p.int(0, 2))] + ([] if header or not p.bool() else ["# " + " ".join(cols)])
    eol = p.pick(["\n", "\r\n"])
    lines = list(comments)
    if header:
        lines.append(sep.join(([p.pick(["", "id", "index"] if sep not in (" ",) else ["id", "index"])] if index else []) + cols))
    for i in range(n):
        vals = [repr(float(v)) if dense.dtype.kind == "f" else str(int(v)) for v in dense[i]]
        lines.append(sep.join(([rows[i]] if index else []) + vals))
    text = eol.join(lines) + eol
    path = os.path.join(TMP, "m.csv")
    with open(path, "w", newline="") as fh:
        fh.write(text)
    harness.attach("m.csv", text)
    fcn = harness.setting("first_column_names", p.pick([None, True]) if index else p.pick([None, False]), None)
    reader = p.pick(["read_csv", "read_text", "iterator"])
    harness.note("file", {"delimiter": delim, "header": header, "row names": index, "comments": len(comments), "first_column_names": fcn})
    harness.code(f"adata = ad.io.{'read_csv' if reader == 'read_csv' else 'read_text'}('m.csv', delimiter={delim!r}, first_column_names={fcn!r})",
                 imports=["import anndata as ad"])
    if header and _is_float(cols[-1]) or (index and not header and fcn is None and len(rows) == 1):
        return
    if index and fcn is None and any(_is_float(r) for r in rows[:2]):
        return  # row names that read as numbers: only first_column_names=True says they are names
    with harness.rejects(strict=True) as r:
        if reader == "read_csv":
            a = adio.read_csv(path, delimiter=delim, first_column_names=fcn)
        elif reader == "read_text":
            a = adio.read_text(path, delimiter=delim, first_column_names=fcn)
        else:
            a = adio.read_text(iter(text.splitlines(keepends=True)), delimiter=delim, first_column_names=fcn)
    if not r.ok:
        return
    # Header detection is a heuristic on the last field: a gene name that reads as a number is ambiguous.
    if header and _is_float(cols[-1]):
        return
    if any(" " in c for c in cols) and not header:
        return
    harness.check(adgen.same_array(dense.astype(np.float32), adgen._dense(a.X)), "read_text returns different numbers from the file",
                  check="text values", expected=dense.tolist(), got=adgen._dense(a.X).tolist(),
                  why="Expression values read from a text file are the input of every later analysis.")
    if index:
        harness.check(list(a.obs_names) == rows, "read_text returns the wrong cell names", check="text row names", expected=rows, got=list(a.obs_names))
    if header:
        harness.check(list(a.var_names) == cols, "read_text returns the wrong gene names", check="text column names", expected=cols, got=list(a.var_names))


def mtx(p):
    n, m = p.int(0, 7), p.int(0, 7)
    field = harness.setting("field", p.pick(["real", "integer", "pattern"]), "real")
    symmetric = p.bool() and n == m
    dense = adgen.values(p, (n, m), "float64" if field == "real" else "int64")
    if field == "pattern":
        dense = (dense != 0).astype(np.int64)
    if symmetric:
        dense = np.triu(dense) + np.triu(dense, 1).T
    path = os.path.join(TMP, "m.mtx")
    buf = io.BytesIO()
    scipy.io.mmwrite(buf, sp.coo_matrix(dense), field=field, symmetry="symmetric" if symmetric else "general")
    text = buf.getvalue()
    if p.bool():
        path += ".gz"
        text_out = gzip.compress(text)
    else:
        text_out = text
    with open(path, "wb") as fh:
        fh.write(text_out)
    harness.attach("m.mtx", text.decode())
    dtype = harness.setting("dtype", p.pick(["float32", "float64", "int64"]), "float32")
    harness.note("mtx", {"field": field, "symmetric": symmetric, "gzipped": path.endswith(".gz"), "dtype": dtype})
    harness.code(f"adata = ad.io.read_mtx('m.mtx', dtype={dtype!r})", imports=["import anndata as ad"])
    with harness.rejects(strict=True) as r:
        a = adio.read_mtx(path, dtype=dtype)
    if r.ok:
        harness.check(adgen.same_array(dense.astype(dtype), adgen._dense(a.X)), "read_mtx returns a different matrix from the file",
                      check="read_mtx values", expected=dense.tolist(), got=adgen._dense(a.X).tolist(),
                      why="Matrix Market files carry most published single-cell count matrices.")


def umi_tools(p):
    k = p.int(1, 10)
    cells = [p.pick(["AAAC", "CCGT", "TTTA", "GGGA", "1"]) for _ in range(k)]
    genes = [p.pick(["ENSG1", "ENSG2", "geneA", "0"]) for _ in range(k)]
    pairs = list(dict.fromkeys(zip(cells, genes)))
    counts = [p.int(0, 50) for _ in pairs]
    table = pd.DataFrame({"gene": [g for _, g in pairs], "cell": [c for c, _ in pairs], "count": counts})
    path = os.path.join(TMP, "counts.tsv.gz")
    table.to_csv(path, sep="\t", index=False)
    harness.attach("counts.tsv", table.to_csv(sep="\t", index=False))
    harness.code("adata = ad.io.read_umi_tools('counts.tsv.gz')", imports=["import anndata as ad"])
    with harness.rejects(strict=True) as r:
        a = adio.read_umi_tools(path)
    if not r.ok:
        return
    X = adgen._dense(a.X)
    diffs = []
    for (c, g), v in zip(pairs, counts):
        if c not in list(a.obs_names) or g not in list(a.var_names):
            diffs.append(f"cell {c!r} or gene {g!r} is missing")
            continue
        got = X[list(a.obs_names).index(c), list(a.var_names).index(g)]
        if got != v:
            diffs.append(f"count of cell {c!r}, gene {g!r} is {got}, the file says {v}")
    harness.check(not diffs and X.sum() == sum(counts), "read_umi_tools puts counts at the wrong cell or gene", check="umi_tools counts",
                  expected=table.to_dict("records"), got="; ".join(diffs) or f"total {X.sum()}")


def csvs(p):
    adata, lines = adgen.build(p, allow_raw=False)
    harness.code(*lines, imports=adgen.IMPORTS)
    skip = p.bool()
    sep = p.pick([",", "\t", ";"])
    d = os.path.join(TMP, "csvs")
    shutil.rmtree(d, ignore_errors=True)
    harness.code(f"adata.write_csvs('csvs', skip_data={skip}, sep={sep!r})")
    with harness.rejects(strict=True) as r:
        adata.write_csvs(d, skip_data=skip, sep=sep)
    if not r.ok:
        return
    names = list(adata.obs_names) + list(adata.obs.columns)
    if any(sep in str(x) or '"' in str(x) or str(x) != str(x).strip() or not str(x) for x in names):
        return  # names that need quoting: pandas and the writer may legitimately disagree
    obs = pd.read_csv(os.path.join(d, "obs.csv"), sep=sep, index_col=0, keep_default_na=False, dtype=str)
    harness.check(list(obs.index) == list(adata.obs_names) and list(obs.columns) == list(adata.obs.columns),
                  "write_csvs writes obs.csv with the wrong cell names or columns", check="write_csvs obs",
                  expected=(list(adata.obs_names), list(adata.obs.columns)), got=(list(obs.index), list(obs.columns)))
    if not skip and adata.X is not None and adata.n_obs and adata.n_vars:
        src = adgen._dense(adata.X)
        X = pd.read_csv(os.path.join(d, "X.csv"), sep=sep, header=None).to_numpy()
        X = X.astype(src.dtype) if src.dtype.kind == "f" else X  # text holds the shortest digits that give back the stored float
        harness.check(adgen.same_array(src.astype(np.float64), X.astype(np.float64)), "write_csvs writes an X.csv that differs from X",
                      check="write_csvs X", expected=adgen._dense(adata.X).tolist(), got=X.tolist())


def damaged(p):
    text = p.text(2000)
    reader = p.pick(["read_csv", "read_text", "read_mtx"])
    path = os.path.join(TMP, "damaged.txt")
    with open(path, "w", encoding="utf-8", errors="surrogatepass") as fh:
        fh.write(text)
    with harness.rejects() as r:
        a = getattr(adio, reader)(path)
    if r.ok:
        harness.note("reader", reader)
        harness.attach("file", text)
        X = adgen._dense(a.X)
        harness.check(X.shape == (a.n_obs, a.n_vars) == (len(a.obs_names), len(a.var_names)),
                      f"{reader} returns an object whose X does not match its names", check="damaged shape",
                      expected=(len(a.obs_names), len(a.var_names)), got=X.shape)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick([delimited, mtx, umi_tools, csvs, damaged])
    harness.feature("mode", mode.__name__)
    mode(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: adgen.seeds(5))
