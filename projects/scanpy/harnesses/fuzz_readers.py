#!/usr/bin/env python3
"""Fuzz scanpy's 10x Genomics readers: ``sc.read_10x_mtx`` and ``sc.read_10x_h5``.

Each input draws a count matrix, barcodes, gene ids and symbols (with duplicate symbols, odd
characters), feature types (gene expression mixed with antibody capture and CRISPR guides),
and writes them the way Cell Ranger does, with h5py, SciPy and gzip only:

1. Cell Ranger v3+ folders (``matrix.mtx.gz``, ``features.tsv.gz``, ``barcodes.tsv.gz``, optional
   file prefix, uncompressed variant) and legacy v2 folders (``genes.tsv``).
2. Cell Ranger v3+ HDF5 files (``matrix`` group with a ``features`` subgroup) and legacy v2 HDF5
   files (one group per genome).

The object read back must hold each count at its barcode and gene; ``gex_only`` keeps exactly the
gene expression features; ``var_names`` are the symbols (made unique by suffixes) or the ids;
``gene_ids`` and ``feature_types`` match the file.
"""

import gzip
import io
import os
import shutil
import tempfile
import warnings

import h5py
import numpy as np
import scipy.io
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

import scgen  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
TMP = tempfile.mkdtemp(prefix="scanpy-readers-")
TYPES = ["Gene Expression", "Antibody Capture", "CRISPR Guide Capture", "Custom"]


def make(p):
    X, args, src = scgen.counts(p, min_n=1, max_n=12, min_m=1, max_m=10, storages=("dense",), dtypes=("float64",))
    X = np.round(np.abs(scgen.dense(X))).astype(np.int64)
    n, m = X.shape
    barcodes = [f"{''.join(p.pick('ACGT') for _ in range(6))}-{p.pick([1, 1, 2])}" for _ in range(n)]
    barcodes = list(dict.fromkeys(barcodes))
    while len(barcodes) < n:
        barcodes.append(f"EXTRA{len(barcodes)}-1")
    ids = [f"ENSG{1000 + j}" for j in range(m)]
    pool = ["ACTB", "GAPDH", "MT-CO1", "CD3E", "HLA-A", "Gene 1", "ACTB-1", "é"]
    symbols = [p.pick(pool) for _ in range(m)]
    types = [p.pick(TYPES) if p.int(0, 2) == 0 else "Gene Expression" for _ in range(m)]
    return X, barcodes, ids, symbols, types, src, args


def write_mtx_dir(path, X, barcodes, ids, symbols, types, legacy, compressed, prefix):
    os.makedirs(path)
    buf = io.BytesIO()
    scipy.io.mmwrite(buf, sp.coo_matrix(X.T), field="integer")
    suffix = ".gz" if compressed and not legacy else ""
    opener = (lambda f: gzip.open(f, "wb")) if suffix else (lambda f: open(f, "wb"))
    with opener(os.path.join(path, f"{prefix}matrix.mtx{suffix}")) as fh:
        fh.write(buf.getvalue())
    feats = "genes.tsv" if legacy else "features.tsv"
    with opener(os.path.join(path, f"{prefix}{feats}{suffix}")) as fh:
        rows = [f"{i}\t{s}" + ("" if legacy else f"\t{t}") for i, s, t in zip(ids, symbols, types)]
        fh.write(("\n".join(rows) + "\n").encode())
    with opener(os.path.join(path, f"{prefix}barcodes.tsv{suffix}")) as fh:
        fh.write(("\n".join(barcodes) + "\n").encode())


def write_h5(path, X, barcodes, ids, symbols, types, legacy):
    M = sp.csc_matrix(X.T)  # genes x cells, one column per barcode
    with h5py.File(path, "w") as f:
        if legacy:
            g = f.create_group("GRCh38")
            g["data"], g["indices"], g["indptr"] = M.data.astype(np.int32), M.indices.astype(np.int64), M.indptr.astype(np.int64)
            g["shape"] = np.array(M.shape, dtype=np.int32)
            g["barcodes"] = np.array(barcodes, dtype="S")
            g["genes"] = np.array(ids, dtype="S")
            g["gene_names"] = np.array([s.encode() for s in symbols], dtype=h5py.string_dtype("utf-8"))
        else:
            g = f.create_group("matrix")
            g["data"], g["indices"], g["indptr"] = M.data.astype(np.int32), M.indices.astype(np.int64), M.indptr.astype(np.int64)
            g["shape"] = np.array(M.shape, dtype=np.int32)
            g["barcodes"] = np.array(barcodes, dtype="S")
            ft = g.create_group("features")
            ft["id"] = np.array(ids, dtype="S")
            ft["name"] = np.array([s.encode() for s in symbols], dtype=h5py.string_dtype("utf-8"))
            ft["feature_type"] = np.array(types, dtype="S")
            ft["genome"] = np.array(["GRCh38"] * len(ids), dtype="S")
            ft["_all_tag_keys"] = np.array([b"genome"])


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    X, barcodes, ids, symbols, types, src, args = make(p)
    fmt = harness.setting("format", p.pick(["mtx", "h5"]), "mtx")
    if fmt == "h5":  # Cell Ranger stores HDF5 names as ASCII bytes
        symbols = [s if s.isascii() else "GENE" for s in symbols]
    legacy = harness.setting("legacy", p.bool(), False)
    if legacy:
        types = ["Gene Expression"] * len(ids)
    harness.note("files", {"format": fmt, "legacy": legacy, "cells": len(barcodes), "features": dict(zip(ids, zip(symbols, types)))})
    harness.note("barcodes", barcodes)
    harness.code(*scgen.BUILDER.splitlines(), src, "X = np.round(np.abs(X)).astype(np.int64)  # cells x genes",
                 f"barcodes, ids, symbols, types = {barcodes!r}, {ids!r}, {symbols!r}, {types!r}", imports=scgen.IMPORTS)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    gex_only = harness.setting("gex_only", p.bool(), True)
    if fmt == "mtx":
        compressed = harness.setting("compressed", p.bool(), True)
        prefix = harness.setting("prefix", p.pick([None, "s1_", "patientA."]), None)
        var_names = harness.setting("var_names", p.pick(["gene_symbols", "gene_ids"]), "gene_symbols")
        make_u = harness.setting("make_unique", p.bool(), True)
        path = os.path.join(TMP, "out")
        write_mtx_dir(path, X, barcodes, ids, symbols, types, legacy, compressed, prefix or "")
        harness.code("# matrix.mtx(.gz) is genes x cells; features.tsv(.gz) has id, symbol, type; barcodes.tsv(.gz) one per line",
                     f"adata = sc.read_10x_mtx('out', var_names={var_names!r}, make_unique={make_u}, gex_only={gex_only}, prefix={prefix!r}, compressed={compressed})")
        with harness.rejects(strict=True) as r:
            a = sc.read_10x_mtx(path, var_names=var_names, make_unique=make_u, gex_only=gex_only, prefix=prefix, compressed=compressed)
    else:
        var_names, make_u = "gene_symbols", False  # read_10x_h5 keeps duplicate symbols (documented)
        path = os.path.join(TMP, "out.h5")
        write_h5(path, X, barcodes, ids, symbols, types, legacy)
        harness.code("# HDF5 written as Cell Ranger does: matrix/{data,indices,indptr,shape,barcodes,features/...}",
                     f"adata = sc.read_10x_h5('out.h5', gex_only={gex_only})")
        with harness.rejects(strict=True) as r:
            a = sc.read_10x_h5(path, gex_only=gex_only)
    if not r.ok:
        return
    keep = np.array([t == "Gene Expression" for t in types]) if gex_only else np.ones(len(ids), bool)
    want_X = X[:, keep]
    want_ids = [i for i, k in zip(ids, keep) if k]
    want_sym = [s for s, k in zip(symbols, keep) if k]
    diffs = []
    got_X = scgen.dense(a.X)
    if not (got_X.shape == want_X.shape and np.array_equal(got_X.astype(np.int64), want_X)):
        diffs.append(f"X {got_X.tolist()}, the files hold {want_X.tolist()}")
    if list(a.obs_names) != barcodes:
        diffs.append(f"obs_names {list(a.obs_names)}, barcodes {barcodes}")
    if var_names == "gene_ids":
        if list(a.var_names) != want_ids:
            diffs.append(f"var_names {list(a.var_names)}, ids {want_ids}")
    else:
        got_v = list(a.var_names)
        if make_u:
            ok = len(got_v) == len(want_sym) and len(set(got_v)) == len(got_v) and all(
                g == s or (g.startswith(s + "-") and g[len(s) + 1:].isdigit()) for g, s in zip(got_v, want_sym))
        else:
            ok = got_v == want_sym
        if not ok:
            diffs.append(f"var_names {got_v}, symbols {want_sym}{' made unique' if make_u else ''}")
        if "gene_ids" in a.var and list(a.var["gene_ids"]) != want_ids:
            diffs.append(f"gene_ids {list(a.var['gene_ids'])}, ids {want_ids}")
    if not legacy and "feature_types" in a.var:
        want_t = [t for t, k in zip(types, keep) if k]
        if list(a.var["feature_types"]) != want_t:
            diffs.append(f"feature_types {list(a.var['feature_types'])}, file {want_t}")
    harness.check(not diffs, f"sc.read_10x_{fmt} returns data that differ from the files", check=f"read_10x_{fmt}",
                  expected="the counts, barcodes and features in the files", got="; ".join(diffs)[:1500],
                  why="Most single-cell studies start by reading Cell Ranger output with these functions.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
