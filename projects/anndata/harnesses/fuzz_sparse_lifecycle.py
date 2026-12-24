#!/usr/bin/env python3
"""Fuzz a sparse matrix on disk (``anndata.io.sparse_dataset``) as a sequence of operations.

Each input stores a small CSR or CSC matrix in HDF5 or zarr and runs up to 12 operations on it, in
any order: append a matrix, append an empty one, append the stored matrix to itself, append one with
the wrong size or format, read rows and columns, load it, close and reopen the file, and overwrite
the matrix. ``should_cache_indptr`` is fuzzed too.

The reference is a dense NumPy array. After every operation the dataset has the shape and values of
the reference, and so does the matrix that SciPy builds from the stored ``data``, ``indices`` and
``indptr`` arrays, read without anndata. An append that anndata refused has changed nothing.
"""

import os
import shutil
import tempfile
import warnings

import h5py
import numpy as np
import scipy.sparse as sp
import zarr

from biofuzz import harness, stateful

with harness.instrumented_imports("anndata"):
    from anndata import io as adio

import adgen  # noqa: E402

warnings.filterwarnings("ignore")
TMP = tempfile.mkdtemp(prefix="anndata-sparse-lifecycle-")
DTYPES = ["float32", "float64", "int64", "int32"]
WHY = "Data sets that are built in several appends are silently corrupted on disk."


class SparseLifecycle(stateful.Machine):
    def __init__(self, p):
        self.file = None
        self.store = harness.setting("store", p.pick(["h5", "h5", "h5", "zarr"]), "h5")  # zarr is several times slower
        self.format = harness.setting("format", p.pick(["csr", "csc"]), "csr")
        self.cache = harness.setting("should_cache_indptr", p.pick([True, False]), True)
        self.path = os.path.join(TMP, f"m.{self.store}")
        self.dtype = p.pick(DTYPES)
        self.model = self.values(p, (p.pick([2, 0, 1, 3, 4, 5]), p.pick([2, 0, 1, 3, 4, 5])))
        harness.note("initial matrix", f"{self.format} {self.model.shape} of {self.dtype} in {self.store}")
        harness.code(f"f = {self.opener('w')}", f"write_elem(f, 'm', {self.source(self.model)})", self.dataset_code(),
                     imports=["import h5py", "import numpy as np", "import scipy.sparse as sp", "import zarr",
                              "from anndata.io import sparse_dataset, write_elem"])
        self.open("w")
        adio.write_elem(self.file, "m", self.matrix(self.model))
        self.ds = adio.sparse_dataset(self.file["m"], should_cache_indptr=self.cache)

    # ---------------------------------------------------------------- helpers

    def values(self, p, shape):
        return adgen.values(p, shape, self.dtype) if p.int(0, 3) == 3 else \
            np.array([0 if p.bool() else p.int(1, 40) for _ in range(int(np.prod(shape)))], dtype=self.dtype).reshape(shape)

    def matrix(self, dense, fmt=None):
        return (sp.csr_matrix if (fmt or self.format) == "csr" else sp.csc_matrix)(dense)

    def source(self, dense, fmt=None):
        return f"sp.{fmt or self.format}_matrix({adgen._lit(dense)})"

    def opener(self, mode):
        return f"h5py.File('m.h5', {mode!r})" if self.store == "h5" else f"zarr.open_group('m.zarr', mode={mode!r})"

    def dataset_code(self):
        return f"ds = sparse_dataset(f['m'], should_cache_indptr={self.cache})"

    def open(self, mode):
        self.file = h5py.File(self.path, mode) if self.store == "h5" else zarr.open_group(self.path, mode=mode)

    def close(self):
        if self.file is not None and self.store == "h5":
            self.file.close()
        if self.file is not None:
            shutil.rmtree(self.path) if os.path.isdir(self.path) else os.unlink(self.path)

    def check(self):
        harness.check(tuple(self.ds.shape) == self.model.shape, "sparse_dataset has the wrong shape", check="sparse_dataset shape",
                      expected=self.model.shape, got=tuple(self.ds.shape), why=WHY)
        got = adgen._dense(self.ds.to_memory())
        harness.check(adgen.same_array(self.model, got), "sparse_dataset does not hold the values that were stored and appended",
                      check="sparse_dataset values", expected=self.model.tolist(), got=got.tolist(), why=WHY)
        data, indices, indptr = (np.asarray(self.file["m"][k][...]) for k in ("data", "indices", "indptr"))
        kind = sp.csr_matrix if self.format == "csr" else sp.csc_matrix
        raw = kind((data, indices, indptr), shape=self.model.shape).toarray()
        harness.check(adgen.same_array(self.model, raw), "The stored arrays do not hold the values that were stored and appended",
                      check="stored arrays", expected=self.model.tolist(), got=raw.tolist(), why=WHY)

    def show(self):
        return ["print(ds.shape, ds.to_memory().toarray())"]

    # ---------------------------------------------------------------- operations

    def stack(self, other):
        return (np.vstack if self.format == "csr" else np.hstack)([self.model, other])

    def shape_of(self, k):
        """The shape of ``k`` more rows (CSR) or columns (CSC)."""
        return (k, self.model.shape[1]) if self.format == "csr" else (self.model.shape[0], k)

    @stateful.operation("a")
    def append(self, p):
        if sum(self.model.shape) > 60:
            return stateful.SKIPPED
        more = self.values(p, self.shape_of(p.int(0, 4)))
        harness.code(f"ds.append({self.source(more)})")
        with harness.rejects(strict=True) as r:
            self.ds.append(self.matrix(more))
        if not r.ok:
            return stateful.REFUSED
        self.model = self.stack(more)

    @stateful.operation("s")
    def append_to_itself(self, p):
        if sum(self.model.shape) > 60:
            return stateful.SKIPPED
        harness.code("ds.append(ds)")
        with harness.rejects(strict=True) as r:
            self.ds.append(self.ds)
        if not r.ok:
            return stateful.REFUSED
        self.model = self.stack(self.model)

    @stateful.operation("b")
    def append_a_matrix_that_does_not_fit(self, p):
        shape = list(self.shape_of(p.int(1, 3)))
        fmt = self.format
        if p.bool():
            shape[1 if fmt == "csr" else 0] += p.int(1, 2)
        else:
            fmt = "csc" if fmt == "csr" else "csr"
        other = self.values(p, tuple(shape))
        harness.code("try:", f"    ds.append({self.source(other, fmt)})", "except (AssertionError, ValueError):", "    pass")
        with harness.rejects(AssertionError, ValueError) as r:
            self.ds.append(self.matrix(other, fmt))
        harness.check(not r.ok, "append accepts a matrix of the wrong size or format", check="append refuses a matrix that does not fit",
                      expected="an error", why=WHY)
        return stateful.REFUSED

    @stateful.operation("i")
    def read_a_part(self, p):
        n, m = self.model.shape
        a, b = sorted((p.int(0, n), p.int(0, n)))
        cols = sorted({p.int(0, m - 1) for _ in range(p.int(1, 3))}) if m else []
        key, src = ((slice(a, b), slice(None)), f"{a}:{b}, :") if p.bool() or not cols else ((slice(None), np.array(cols)), f":, np.array({cols})")
        harness.code(f"part = ds[{src}]")
        want = self.model[key]
        with harness.rejects(strict=True) as r:
            got = adgen._dense(self.ds[key])
        if not r.ok:
            return stateful.REFUSED
        harness.check(adgen.same_array(want, got), "Indexing sparse_dataset reads the wrong values", check="indexing in a sequence",
                      expected=want.tolist(), got=got.tolist(), why=WHY)

    @stateful.operation("o")
    def reopen(self, p):
        self.cache = p.pick([True, False])
        harness.code(*(["f.close()"] if self.store == "h5" else []), f"f = {self.opener('r+')}", self.dataset_code())
        if self.store == "h5":
            self.file.close()
        self.open("r+")
        self.ds = adio.sparse_dataset(self.file["m"], should_cache_indptr=self.cache)

    @stateful.operation("w")
    def overwrite(self, p):
        new = self.values(p, (p.int(0, 4), p.int(0, 4)))
        harness.code(f"write_elem(f, 'm', {self.source(new)})", self.dataset_code())
        adio.write_elem(self.file, "m", self.matrix(new))
        self.ds = adio.sparse_dataset(self.file["m"], should_cache_indptr=self.cache)
        self.model = new


if __name__ == "__main__":
    stateful.run(SparseLifecycle, about=__doc__)
