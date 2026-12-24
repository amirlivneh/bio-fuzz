#!/usr/bin/env python3
"""Fuzz scanpy's general file reading and writing, its cache, exports and data downloads.

Each input draws a small expression matrix with cell and gene names, the settings preset, and one of:

1. ``sc.read`` of the matrix written as ``csv``, ``tsv``, ``txt``, ``tab``, ``data``, ``mtx``,
   ``mtx.gz``, ``xlsx``, ``h5ad``, ``zarr`` or a GEO ``soft.gz`` file (written with pandas, SciPy,
   openpyxl and gzip): the numbers and the names come back. With ``cache=True`` a second read
   (from the cache file) equals the first, also with each ``cache_compression``. ``ext``,
   ``delimiter`` and ``first_column_names`` are fuzzed; a file name with an unknown ending is refused.
2. ``sc.write`` as ``h5ad``, ``zarr`` or a ``csv`` folder (by path or by key under
   ``settings.writedir``, each compression) and ``sc.read`` of the result: the same object.
3. ``read_params`` / ``write_params``: every value comes back with its type.
4. ``sc.external.exporting.spring_project`` (``cell_groupings``, ``custom_color_tracks``,
   ``subplot_name``, ``overwrite``) and its writers: the counts, the gene list, the coordinates and
   the graph edges in the folder are those of the object; ``write_hdf5_genes``, ``write_hdf5_cells``
   and ``write_sparse_npz`` read back with h5py and SciPy.
5. ``sc.datasets.ebi_expression_atlas`` against an archive made here (no network): counts at their
   cell and gene, the design table joined on the cell names, ``filter_boring`` drops only columns
   that are constant or all different, and the second call reads the saved file.
6. The ``scanpy`` command line (``settings``), ``sc.logging`` at every verbosity (to a log file)
   and ``print_header`` / ``print_versions``: they run and write what they promise.
"""

import contextlib
import gzip
import io
import json
import shutil
import tempfile
import warnings
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc
    import scanpy.cli
    import scanpy.datasets._ebi_expression_atlas as atlas
    import scanpy.external.exporting as exporting
    from scanpy.io import _params

import scgen  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
scgen.warm_up()


def close(a, b, rtol=1e-5, atol=1e-6):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def matrix(adata):
    return np.round(scgen.dense(adata.X).astype(np.float64), 3)


TEXT = {"csv": ",", "tsv": "\t", "txt": " ", "tab": "\t", "data": " "}


def write_text(path, X, obs, var, sep, header, row_names):
    lines = []
    if header:
        lines.append(sep.join(([""] if row_names else []) + var))
    for i, row in enumerate(X):
        lines.append(sep.join(([obs[i]] if row_names else []) + [repr(float(v)) for v in row]))
    text = "\n".join(lines) + "\n"
    if str(path).endswith(".gz"):
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        Path(path).write_text(text)


def write_soft(path, X, obs, var, labels):
    """A GEO DataSet file: subset blocks name the samples of each group, then a table of genes x samples."""
    out = ["^DATABASE = Geo", "^DATASET = GDS0000"]
    for g in sorted(set(labels)):
        out += ["^SUBSET = GDS0000_" + g, f"!subset_description = {g}", "!subset_sample_id = " + ",".join(o for o, lab in zip(obs, labels) if lab == g)]
    out += ["!dataset_table_begin", "\t".join(["ID_REF", "IDENTIFIER"] + obs)]
    for j, gene in enumerate(var):
        out.append("\t".join([f"probe{j}", gene] + [repr(float(v)) for v in X[:, j]]))
    out.append("!dataset_table_end")
    with gzip.open(path, "wt") as f:
        f.write("\n".join(out) + "\n")


def read_any(p, adata, tmp):
    X = matrix(adata)
    n, m = X.shape
    obs = [f"GSM{i}" for i in range(n)]
    var = [f"g{j}" for j in range(m)]
    kind = p.pick(["csv", "tsv", "txt", "tab", "data", "mtx", "mtx.gz", "xlsx", "h5ad", "zarr", "soft.gz", "unknown"])
    harness.feature("format", kind)
    cache = p.bool()
    kw = {"cache": True} if cache else {}
    if cache and p.bool():
        kw["cache_compression"] = p.pick(["gzip", "lzf", None])
    names = True
    path = tmp / f"data.{kind}"
    labels = [str(x) for x in adata.obs["group"]]
    if kind in TEXT:
        sep = TEXT[kind]
        header, names = True, p.bool() or kind == "csv"
        if p.bool() and kind != "data":
            path = tmp / f"data.{kind}.gz"
        write_text(path, X, obs, var, sep, header, names)
        if kind != "csv" and p.bool():
            kw["delimiter"] = sep
        if names and p.bool():
            kw["first_column_names"] = True
        harness.code(f"# data.{kind}: {n} rows of numbers separated by {sep!r}, a header line with the gene names" + (", cell names in the first column" if names else ""))
    elif kind in ("mtx", "mtx.gz"):
        S = sp.coo_matrix(X)
        if kind == "mtx":
            scipy.io.mmwrite(str(path), S)
        else:
            buf = io.BytesIO()
            scipy.io.mmwrite(buf, S)
            with gzip.open(path, "wb") as f:
                f.write(buf.getvalue())
        harness.code(f"scipy.io.mmwrite('data.mtx', sp.coo_matrix(X))  # {kind}")
    elif kind == "xlsx":
        pd.DataFrame(X, index=obs, columns=var).to_excel(path, sheet_name="counts")
        kw["sheet"] = "counts"
        harness.code("pd.DataFrame(X, index=obs, columns=var).to_excel('data.xlsx', sheet_name='counts')")
    elif kind in ("h5ad", "zarr"):
        a = sc.AnnData(X, obs=pd.DataFrame({"group": labels}, index=obs), var=pd.DataFrame(index=var))
        (a.write_h5ad if kind == "h5ad" else a.write_zarr)(path)
        harness.code(f"sc.AnnData(X, obs=..., var=...).write_{kind}('data.{kind}')")
    elif kind == "soft.gz":
        write_soft(path, X, obs, var, labels)
        harness.code("# data.soft.gz: a GEO DataSet file with one subset per group and a genes x samples table")
    else:
        path = tmp / f"data.{p.pick(['json', 'xyz', 'h5ad.bak', 'csvx'])}"
        path.write_text("1,2\n3,4\n")
    if p.int(0, 9) == 9:
        kw["ext"] = p.pick(["csv", "txt", "mtx", "h5ad", "nope"])
    harness.note("read", {"file": path.name, **kw})
    harness.code(f"adata = sc.read({path.name!r}, **{kw!r})")
    with harness.rejects(strict=True) as r:
        got = sc.read(path, **kw)
    if not r.ok:
        return
    harness.check(kind != "unknown" or "ext" in kw, "sc.read accepts a file whose ending names no known format", check="read refuses unknown endings",
                  expected="an error", got=f"{path.name}: {got.shape}")
    if kind == "unknown" or "ext" in kw:
        return
    G = scgen.dense(got.X).astype(np.float64)
    harness.check(close(G, X, rtol=1e-4, atol=1e-4), f"sc.read of a {kind} file returns other numbers than the file holds", check=f"read {kind} values",
                  expected=X, got=G, why="Every analysis starts from the matrix that the reader returns.")
    if kind in ("xlsx", "h5ad", "zarr", "soft.gz") or (kind in TEXT and names):
        harness.check(list(got.obs_names) == obs and list(got.var_names) == var, f"sc.read of a {kind} file returns other cell or gene names than the file holds",
                      check=f"read {kind} names", expected=(obs[:5], var[:5]), got=(list(got.obs_names)[:5], list(got.var_names)[:5]))
    if kind == "soft.gz":
        harness.check(list(got.obs["groups"].astype(str)) == labels, "the SOFT reader pairs a sample with another sample's group", check="read soft groups",
                      expected=labels, got=list(got.obs["groups"].astype(str)))
    if cache:
        harness.code(f"again = sc.read({path.name!r}, **{kw!r})  # from the cache")
        with harness.rejects(strict=True) as r2:
            again = sc.read(path, **kw)
        if r2.ok:
            harness.check(close(scgen.dense(again.X), G, rtol=1e-6) and list(again.obs_names) == list(got.obs_names) and list(again.var_names) == list(got.var_names),
                          "sc.read returns another object from its cache than from the file", check=f"read {kind} cache", expected=G, got=scgen.dense(again.X),
                          why="With cache=True every later session reads the cache file, not the data.")


def write_any(p, adata, tmp):
    X = matrix(adata)
    adata = sc.AnnData(sp.csr_matrix(X) if p.bool() else X, obs=adata.obs.copy(), var=adata.var.copy())
    adata.obs["depth"] = X.sum(1)
    adata.obs["label"] = [f"s{i % 3}" for i in range(adata.n_obs)]  # strings: converted to a categorical on write
    ext = p.pick(["h5ad", "zarr", "csv", "h5"])
    by_key = p.bool() or ext == "h5"  # "h5" is a format name only: a path that ends in .h5 is read as a key
    kw = {}
    if p.bool():
        kw["compression"] = p.pick(["gzip", "lzf", None])
    if kw.get("compression") == "gzip" and p.bool():
        kw["compression_opts"] = p.int(1, 9)
    if p.bool():
        kw["convert_strings_to_categoricals"] = p.bool()
    target = "mydata" if by_key else str(tmp / f"out.{ext}")
    if by_key or p.bool():
        kw["ext"] = ext
    harness.note("write", {"target": "mydata" if by_key else f"out.{ext}", **kw})
    harness.code(f"sc.write({'mydata' if by_key else 'out.' + ext!r}, adata, **{kw!r})")
    with harness.rejects(strict=True) as r:
        sc.write(target, adata, **kw)
    if not r.ok:
        return
    made = sorted(x.name for x in tmp.rglob("*") if x.parent in (tmp, tmp / "write"))
    path = (tmp / "write" / f"mydata.{ext}") if by_key else Path(target)
    if ext == "csv":
        path = path if path.exists() else path.with_suffix("")  # a folder of csv files, named without the ending
    harness.check(path.exists(), "sc.write does not create the file it was asked for", check="write creates the file", expected=path.name, got=made)
    if ext == "csv":
        return
    with harness.rejects(strict=True) as r2:
        back = sc.read(path)
    if not r2.ok:
        return
    harness.check(close(scgen.dense(back.X), X, rtol=1e-6) and list(back.obs_names) == list(adata.obs_names) and list(back.var_names) == list(adata.var_names)
                  and close(back.obs["depth"].to_numpy(float), X.sum(1)) and list(back.obs["label"].astype(str)) == list(adata.obs["label"]),
                  f"an object written with sc.write as {ext} does not read back the same", check=f"write {ext} round trip", expected=X, got=scgen.dense(back.X))


def params(p, adata, tmp):
    values = {}
    for i in range(p.int(0, 6)):
        kind = p.int(0, 5)
        values[f"key{i}"] = [p.int(-1000, 1000), round(p.float(-100, 100), 4), True, False, None, p.pick(["text", "a b", "1e", "x.y", "none", "TRUE"])][kind]
    path = tmp / "params.txt"
    as_header = p.bool()
    harness.note("params", values)
    harness.code("from scanpy.io import _params", f"_params.write_params('params.txt', {values!r})", f"back = _params.read_params('params.txt', as_header={as_header})")
    with harness.rejects(strict=True) as r:
        _params.write_params(path, values)
        if as_header:
            path.write_text("".join("#" + line for line in path.read_text().splitlines(keepends=True)))
        back = _params.read_params(path, as_header=as_header)
    if not r.ok:
        return
    diffs = [f"{k}: wrote {v!r}, read {back.get(k)!r}" for k, v in values.items()
             if k not in back or type(back[k]) is not type(v) or (back[k] != v and not (isinstance(v, float) and abs(back[k] - v) < 1e-9))]
    harness.check(not diffs and set(back) == set(values), "read_params does not return what write_params wrote", check="params round trip", got="; ".join(diffs) or sorted(back))


def spring(p, adata, tmp):
    X = np.round(matrix(adata))
    n, m = X.shape
    adata = sc.AnnData(sp.csr_matrix(X) if p.bool() else X, obs=adata.obs.copy(), var=adata.var.copy())
    which = p.pick(["project", "writers"])
    if which == "writers":
        genes = list(adata.var_names)
        dense = p.bool()
        harness.code("import scanpy.external.exporting as exporting", f"exporting.write_hdf5_genes(X, {genes!r}, 'genes.hdf5')", "exporting.write_hdf5_cells(X, 'cells.hdf5')",
                     "exporting.write_sparse_npz(X, 'counts.npz')")
        S = sp.csc_matrix(X)
        with harness.rejects(strict=True) as r:
            exporting.write_hdf5_genes(S, genes, tmp / "genes.hdf5")
            exporting.write_hdf5_cells(sp.csr_matrix(X), tmp / "cells.hdf5")
            exporting.write_sparse_npz(S if not dense else sp.csr_matrix(X), tmp / "counts.npz", compressed=p.bool())
        if not r.ok:
            return
        harness.check(close(sp.load_npz(tmp / "counts.npz").toarray(), X), "write_sparse_npz does not read back", check="write_sparse_npz", expected=X)
        diffs = []
        with h5py.File(tmp / "genes.hdf5") as f:
            for j, g in enumerate(genes):
                col = np.zeros(n)
                if g in f["counts"]:
                    col[f["cell_ix"][g][:]] = f["counts"][g][:]
                if not close(col, X[:, j]):
                    diffs.append(f"gene {g}: file {col.tolist()[:8]}, data {X[:, j].tolist()[:8]}")
        with h5py.File(tmp / "cells.hdf5") as f:
            for i in range(n):
                row = np.zeros(m)
                if str(i) in f["counts"]:
                    row[f["gene_ix"][str(i)][:]] = f["counts"][str(i)][:]
                if not close(row, X[i]):
                    diffs.append(f"cell {i}: file {row.tolist()[:8]}, data {X[i].tolist()[:8]}")
        harness.check(not diffs, "the SPRING HDF5 files hold other counts than the matrix", check="spring hdf5 counts", got="; ".join(diffs[:4]))
        return
    k = min(p.int(2, 8), n - 1)
    if k < 2:
        return
    rng = np.random.default_rng(p.int(0, 999))
    emb = np.round(rng.normal(size=(n, 2)), 3)
    v1 = scgen.preset() == "scanpy-v1"
    adata.obsm["X_umap" if v1 else "umap"] = emb
    adata.obs["n_counts"] = X.sum(1)
    adata.obs["score"] = np.round(rng.random(n), 3)
    with harness.rejects():
        sc.pp.neighbors(adata, n_neighbors=k, use_rep="X", rng=0)
    if "neighbors" not in adata.uns:
        return
    kw = {}
    if p.bool():
        kw["cell_groupings"] = "group"
    if p.bool():
        kw["custom_color_tracks"] = "score"
    if p.bool():
        kw["subplot_name"] = "sub"
    if p.bool():
        kw["total_counts_key"] = "depth"
        adata.obs["depth"] = X.sum(1) + 1
    out = tmp / "spring"
    harness.note("spring_project", kw)
    harness.code(f"adata.obsm['X_umap'] = np.array({emb.tolist()!r})", f"sc.pp.neighbors(adata, n_neighbors={k}, use_rep='X', rng=0)",
                 f"sc.external.exporting.spring_project(adata, 'spring', 'umap', **{kw!r})")
    with contextlib.redirect_stdout(io.StringIO()), harness.rejects(strict=True) as r:
        exporting.spring_project(adata, out, "umap", **kw)
    if not r.ok:
        return
    sub = out / kw.get("subplot_name", out.name)  # documented: without a name, the subplot is named like the project
    files = sorted(str(x.relative_to(out)) for x in out.rglob("*") if x.is_file())
    need = ["counts_norm.npz", "genes.txt"]
    harness.check(all((out / f).exists() for f in need) and (sub / "coordinates.txt").exists() and (sub / "edges.csv").exists(),
                  "spring_project does not write its counts, gene list, coordinates and edges", check="spring files", expected=need, got=files)
    counts = sp.load_npz(out / "counts_norm.npz").toarray()
    genes = [line.strip() for line in (out / "genes.txt").read_text().splitlines()]
    harness.check(close(counts, X) and genes == list(adata.var_names), "the SPRING folder holds other counts or gene names than the object", check="spring counts",
                  expected=X, got=counts, why="SPRING colors every cell by the counts in this file.")
    rows = [line.split(",") for line in (sub / "coordinates.txt").read_text().splitlines() if line.strip()]
    harness.check(len(rows) == n and [int(x[0]) for x in rows] == list(range(n)), "the SPRING coordinates do not list every cell once", check="spring coordinates",
                  expected=n, got=len(rows))
    edges = {tuple(sorted(map(int, line.split(";")))) for line in (sub / "edges.csv").read_text().splitlines() if line.strip()}
    graph = sp.coo_matrix(adata.obsp["connectivities"])
    want = {tuple(sorted((int(i), int(j)))) for i, j, v in zip(graph.row, graph.col, graph.data) if v != 0 and i != j}
    harness.check(edges == want, "the SPRING edge list is not the neighbor graph of the object", check="spring edges", expected=sorted(want)[:20], got=sorted(edges)[:20])
    if "cell_groupings" in kw:
        cats = json.loads((sub / "categorical_coloring_data.json").read_text())
        harness.check(cats["group"]["label_list"] == [str(x) for x in adata.obs["group"]], "the SPRING cell groupings pair a cell with another cell's group",
                      check="spring groupings", expected=[str(x) for x in adata.obs["group"]][:10], got=cats["group"]["label_list"][:10])
    harness.code(f"sc.external.exporting.spring_project(adata, 'spring', 'umap', overwrite={True}, **{kw!r})")
    with contextlib.redirect_stdout(io.StringIO()), harness.rejects(strict=True):
        exporting.spring_project(adata, out, "umap", overwrite=p.bool(), **kw)


class _Response:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def expression_atlas(p, adata, tmp):
    X = np.round(matrix(adata))
    n, m = X.shape
    cells = [f"cell{i}" for i in range(n)]
    genes = [f"ENSG{j:05d}" for j in range(m)]
    order = np.random.default_rng(p.int(0, 99)).permutation(n)
    design = pd.DataFrame({"Sample Characteristic[organism]": ["Homo sapiens"] * n, "Sample Characteristic[cell type]": [str(x) for x in adata.obs["group"]],
                           "Factor Value[barcode]": [f"bc{i}" for i in range(n)]}, index=pd.Index(cells, name="Assay"))
    mtx = io.BytesIO()
    scipy.io.mmwrite(mtx, sp.coo_matrix(X.T), field=p.pick(["real", "integer"]), symmetry="general")  # the archive stores genes x cells
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("E-FUZZ-1.aggregated_filtered_counts.mtx", mtx.getvalue())
        z.writestr("E-FUZZ-1.aggregated_filtered_counts.mtx_rows", "".join(f"{g}\t{g}\n" for g in genes))
        z.writestr("E-FUZZ-1.aggregated_filtered_counts.mtx_cols", "".join(f"{c}\n" for c in cells))

    def fake_download(url, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if "experiment-design" in url:
            design.iloc[order].to_csv(path, sep="\t")
        else:
            path.write_bytes(archive.getvalue())

    filter_boring = p.bool()
    harness.note("ebi_expression_atlas", {"filter_boring": filter_boring, "cells": n, "genes": m})
    harness.code("# an Expression Atlas archive (genes x cells Matrix Market file, row and column names) and design table are served from memory",
                 f"a = sc.datasets.ebi_expression_atlas('E-FUZZ-1', filter_boring={filter_boring})")
    old = atlas.download, atlas.urlopen, sc.settings.datasetdir
    atlas.download, atlas.urlopen = fake_download, lambda req: _Response()
    sc.settings.datasetdir = tmp / "datasets"
    try:
        with harness.rejects(strict=True) as r:
            a = sc.datasets.ebi_expression_atlas("E-FUZZ-1", filter_boring=filter_boring)
        if not r.ok:
            return
        harness.check(list(a.obs_names) == cells and list(a.var_names) == genes and close(scgen.dense(a.X), X), "ebi_expression_atlas returns other counts than the archive holds",
                      check="expression atlas counts", expected=X, got=scgen.dense(a.X), why="A transposed or shifted matrix gives every cell another cell's expression.")
        col = "Sample Characteristic[cell type]"
        if col in a.obs:
            harness.check(list(a.obs[col].astype(str)) == list(design[col]), "ebi_expression_atlas pairs a cell with another cell's row of the design table",
                          check="expression atlas design", expected=list(design[col])[:10], got=list(a.obs[col].astype(str))[:10])
        if filter_boring:
            keep = [c for c in design.columns if 1 < design[c].nunique() < n]
            harness.check(sorted(a.obs.columns) == sorted(keep), "filter_boring keeps or drops the wrong columns", check="expression atlas filter_boring",
                          expected=sorted(keep), got=sorted(a.obs.columns))
        with harness.rejects(strict=True) as r2:
            b = sc.datasets.ebi_expression_atlas("E-FUZZ-1", filter_boring=filter_boring)
        if r2.ok:
            harness.check(close(scgen.dense(b.X), X) and list(b.obs.columns) == list(a.obs.columns), "ebi_expression_atlas returns another object from its saved file",
                          check="expression atlas saved file", expected=X, got=scgen.dense(b.X))
    finally:
        atlas.download, atlas.urlopen = old[0], old[1]
        sc.settings.datasetdir = old[2]


def console(p, adata, tmp):
    which = p.pick(["settings", "logging", "versions"])
    if which == "settings":
        harness.code("import scanpy.cli", "scanpy.cli.main(['settings'])")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), harness.rejects(strict=True) as r:
            scanpy.cli.main(["settings"])
        if r.ok:
            harness.check("verbosity" in buf.getvalue(), "`scanpy settings` does not print the settings", check="cli settings", got=buf.getvalue()[:300])
    elif which == "logging":
        level = p.pick([0, 1, 2, 3, 4, "error", "warning", "info", "hint", "debug"])
        log = tmp / "log.txt"
        old = sc.settings.verbosity
        harness.code(f"sc.settings.verbosity = {level!r}", "sc.settings.logpath = Path('log.txt')", "sc.logging.info('step', deep='details')")
        try:
            sc.settings.verbosity = level
            sc.settings.logpath = log
            start = sc.logging.info("step one", deep="details")
            sc.logging.hint("a hint", time=start)
            sc.logging.debug("debugging")
            sc.logging.warning("careful")
            sc.logging.error("an error message")
            text = log.read_text() if log.exists() else ""
            numeric = level if isinstance(level, int) else ["error", "warning", "info", "hint", "debug"].index(level)
            harness.check("an error message" in text and (("step one" in text) == (numeric >= 2)) and (("debugging" in text) == (numeric >= 4)),
                          "sc.logging writes messages above the verbosity, or drops messages below it", check="logging follows verbosity",
                          expected=f"verbosity {level!r}", got=text[:400])
        finally:
            sc.settings.logpath = None
            sc.settings.verbosity = old
    else:
        buf = io.StringIO()
        harness.code("sc.logging.print_header()", "sc.logging.print_versions()")
        with harness.rejects(strict=True) as r:
            sc.logging.print_header(file=buf)
            sc.logging.print_version_and_date(file=buf)
        if r.ok:
            harness.check("scanpy" in buf.getvalue(), "print_header does not name scanpy", check="print_header", got=buf.getvalue()[:300])


FUNCTIONS = [read_any, write_any, params, spring, expression_atlas, console]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    preset = harness.setting("preset", p.pick(["scanpy-v1", "scanpy-v2-preview"]), "scanpy-v1")
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    adata, lines = scgen.adata(p, groups=True, min_n=3, max_n=20, min_m=2, max_m=10)
    harness.code(*lines, "X = np.round(adata.X.toarray() if sp.issparse(adata.X) else adata.X, 3)", "obs = [f'GSM{i}' for i in range(X.shape[0])]",
                 "var = list(adata.var_names)", f"sc.settings.preset = {preset!r}", imports=[*scgen.IMPORTS, "import scipy.io"])
    harness.note("data", f"{adata.n_obs} cells x {adata.n_vars} genes")
    tmp = Path(tempfile.mkdtemp(prefix="scfiles-"))
    old = scgen.preset(), sc.settings.cachedir, sc.settings.writedir
    scgen.use_preset(preset)
    sc.settings.cachedir, sc.settings.writedir = tmp / "cache", tmp / "write"
    (tmp / "write").mkdir()
    try:
        fn(p, adata, tmp)
    finally:
        scgen.use_preset(old[0])
        sc.settings.cachedir, sc.settings.writedir = old[1], old[2]
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
