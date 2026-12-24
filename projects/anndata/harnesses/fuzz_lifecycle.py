#!/usr/bin/env python3
"""Fuzz the life cycle of an AnnData object and its ``.h5ad`` files as a sequence of operations.

Each input draws a small object and up to 12 operations, in any order: open a file in memory or
backed (``r`` or ``r+``), write in place or to another file, copy to a file, move the backing file,
load into memory, close the file, edit ``X`` (values, rows, all of it), add, replace and delete
annotations, layers, embeddings and ``raw``, rename cells, subset, and edit a view.

The reference is a model made of NumPy arrays and pandas frames: one for the object and one for each
file. After every operation

1. the object holds exactly what the model holds, whatever the storage and wherever it was read from;
2. every file, read again from a copy, holds what was last written to it: an edit of a backed ``X``
   is in the file, any other edit is there after the next write;
3. an operation that anndata refused has changed neither the object nor a file.
"""

import os
import re
import shutil
import tempfile
import warnings

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from biofuzz import harness, stateful

harness.no_jit_when_fuzzing()
with harness.instrumented_imports("anndata"):
    import anndata as ad

import adgen  # noqa: E402

warnings.filterwarnings("ignore")
TMP = tempfile.mkdtemp(prefix="anndata-lifecycle-")
FILES = ["a.h5ad", "b.h5ad", "c.h5ad"]
DTYPES = ["float32", "float64", "int64", "int32"]
COLUMNS = ["float", "int", "bool", "str", "category", "float_with_nan"]
WHY = "Data is lost or silently wrong after a few ordinary steps, and the object or file is used later as if it were right."


def path(name):
    return os.path.join(TMP, name)


def slot(diffs):
    """The part of the object that the first difference is in. Two parts that go wrong are two bugs."""
    return re.match(r"\w+", diffs[0]).group() if diffs else "data"


class Raw:
    def __init__(self, X, var):
        self.X, self.var = X, var

    @property
    def var_names(self):
        return self.var.index


class Model:
    """What an AnnData object should hold, without anndata."""

    varm, obsp, varp = {}, {}, {}  # not used by this target; `differences` reads them

    def __init__(self, X, obs, var, layers=None, obsm=None, uns=None, raw=None):
        self.X, self.obs, self.var = X, obs, var
        self.layers, self.obsm, self.uns, self.raw = layers or {}, obsm or {}, uns or {}, raw

    shape = property(lambda self: self.X.shape)
    obs_names = property(lambda self: self.obs.index)
    var_names = property(lambda self: self.var.index)

    def subset(self, rows, cols):
        raw = self.raw and Raw(self.raw.X[rows].copy(), self.raw.var.copy())
        return Model(self.X[np.ix_(rows, cols)].copy(), self.obs.iloc[rows].copy(), self.var.iloc[cols].copy(),
                     {k: v[np.ix_(rows, cols)].copy() for k, v in self.layers.items()},
                     {k: v[rows].copy() for k, v in self.obsm.items()}, dict(self.uns), raw)

    def copy(self):
        return self.subset(np.arange(self.shape[0]), np.arange(self.shape[1]))


def open_files():
    """Every HDF5 file this process has open."""
    return [h5py.File(i) for i in h5py.h5f.get_obj_ids(h5py.h5f.OBJ_ALL, h5py.h5f.OBJ_FILE)]


class Lifecycle(stateful.Machine):
    def __init__(self, p):
        self.adata, self.model = None, None
        self.files: dict[str, Model] = {}  # what each file should hold
        self.current = None  # the backing file, or None in memory
        self.mode = "r+"  # how the backing file is open
        self.check_files = False
        self.refused = False  # anndata refused the last operation
        self.wrong_file = ""
        n, m = p.pick([2, 1, 3, 4, 5]), p.pick([2, 1, 3, 4])
        obs_names, var_names = [f"c{i}" for i in range(n)], [f"g{j}" for j in range(m)]
        X, src = adgen.matrix(p, (n, m), kinds=["dense", "csr", "csc"], dtypes=DTYPES, nan=False)
        lines = [f"adata = ad.AnnData(X={src}, obs=pd.DataFrame(index={obs_names!r}), var=pd.DataFrame(index={var_names!r}))"]
        if "_explicit_zero(" in src:
            lines = adgen.HELPERS + lines
        harness.code(*lines, imports=adgen.IMPORTS[:-1])
        harness.note("initial object", f"{n} cells x {m} genes, X is {type(X).__name__} of {X.dtype}")
        self.adata = ad.AnnData(X=X, obs=pd.DataFrame(index=obs_names), var=pd.DataFrame(index=var_names))
        self.model = Model(np.array(adgen._dense(X)), pd.DataFrame(index=obs_names), pd.DataFrame(index=var_names))
        if p.int(0, 3) == 1:
            harness.code("adata.raw = adata.copy()")
            self.adata.raw = self.adata.copy()
            self.model.raw = Raw(self.model.X.copy(), self.model.var.copy())
        mode = p.pick([None, "r+", "r"])
        if mode:  # start with a backed object
            harness.code("adata.write_h5ad('a.h5ad')", f"adata = ad.read_h5ad('a.h5ad', backed={mode!r})")
            self.adata.write_h5ad(path("a.h5ad"))
            self.files["a.h5ad"] = self.model.copy()
            self.adata, self.current, self.mode = ad.read_h5ad(path("a.h5ad"), backed=mode), "a.h5ad", mode

    # ---------------------------------------------------------------- checks

    def check(self):
        self.wrong_file = ""
        if self.check_files:  # first, because a backed object shows what is wrong in its file
            self.check_files = False
            for f in open_files():
                f.flush()
            for name, model in self.files.items():
                self.wrong_file = name
                harness.check(os.path.exists(path(name)), "A file that was written does not exist", check="the file exists", why=WHY)
                shutil.copy(path(name), path("check.h5ad"))
                diffs = adgen.differences(model, ad.read_h5ad(path("check.h5ad")), strict_dtypes=False)
                harness.check(not diffs, "A file does not hold what was written to it", check=f"a file keeps its {'data' if self.refused else slot(diffs)}",
                              expected="no differences", got="; ".join(diffs)[:1500] or None, why=WHY)
            self.wrong_file = ""
        diffs = adgen.differences(self.model, self.adata, strict_dtypes=False)
        where = "a backed object" if self.current else "an object in memory"
        harness.check(not diffs, f"The data of {where} is not what the operations put there", check=f"{where} keeps its {slot(diffs)}",
                      expected="no differences", got="; ".join(diffs)[:1500] or None, why=WHY)

    def show(self):
        if self.wrong_file:
            return ["if adata.isbacked:", "    adata.file.close()", f"found = ad.read_h5ad({self.wrong_file!r})",
                    "print(found, found.to_df(), found.obs, found.raw)"]
        return ["print(adata, adata.isbacked, adata.filename)", "print(adata.X[()] if adata.isbacked else adata.X)", "print(adata.obs)"]

    def close(self):
        for f in open_files():
            f.close()
        for name in [*FILES, "check.h5ad"]:
            if os.path.exists(path(name)):
                os.unlink(path(name))

    # ---------------------------------------------------------------- helpers

    def call(self, code, fn, files=False):
        """Run one call. Returns (accepted, result)."""
        harness.code(code)
        self.check_files = files
        result = None
        with harness.rejects(strict=True) as r:
            result = fn()
        self.refused = not r.ok
        return r.ok, result

    def replace(self, adata, current, mode="r+"):
        """Continue with ``adata``; close the file of the object it replaces."""
        if self.current:
            harness.code("adata.file.close()")
            self.adata.file.close()
        harness.code("adata = new")
        self.adata, self.current, self.mode = adata, current, mode

    def other_file(self, p):
        return p.pick([f for f in FILES if f != self.current])

    def rows(self, p):
        n = self.model.shape[0]
        return sorted({p.int(0, n - 1) for _ in range(p.int(1, n))})

    def values(self, p, shape):
        """Whole numbers that every dtype of X holds exactly."""
        return np.array([p.int(-3, 40) for _ in range(int(np.prod(shape)))], dtype=self.model.X.dtype).reshape(shape)

    # ---------------------------------------------------------------- files

    @stateful.operation("o")
    def open_a_file(self, p):
        if not self.files:
            return stateful.SKIPPED
        name, mode = p.pick(sorted(self.files)), p.pick(["r+", "r", None])
        if name == self.current:  # HDF5 does not open a file twice in different modes
            harness.code("adata.file.close()")
            self.adata.file.close()
        ok, new = self.call(f"new = ad.read_h5ad({name!r}, backed={mode!r})", lambda: ad.read_h5ad(path(name), backed=mode), files=True)
        if not ok:
            return stateful.REFUSED
        if name == self.current:
            self.current = None
        self.replace(new, name if mode else None, mode)
        self.model = self.files[name].copy()

    @stateful.operation("w", blame="a write")
    def write_in_place(self, p):
        if not self.current:
            return stateful.SKIPPED
        ok, _ = self.call("adata.write_h5ad()", lambda: self.adata.write_h5ad(), files=True)
        if not ok:
            return stateful.REFUSED
        self.files[self.current] = self.model.copy()

    @stateful.operation("W", blame="a write")
    def write_to_another_file(self, p):
        name = self.other_file(p)
        ok, _ = self.call(f"adata.write_h5ad({name!r})", lambda: self.adata.write_h5ad(path(name)), files=True)
        if not ok:
            self.files.pop(name, None)  # a refused write may leave part of a new file
            return stateful.REFUSED
        self.files[name] = self.model.copy()
        if self.current:  # a backed object continues with the file it was written to
            self.current = name

    @stateful.operation("c", blame="a write")
    def copy_to_a_file(self, p):
        if not self.current:
            return stateful.SKIPPED
        name = self.other_file(p)
        ok, new = self.call(f"new = adata.copy({name!r})", lambda: self.adata.copy(path(name)), files=True)
        if not ok:
            self.files.pop(name, None)
            return stateful.REFUSED
        self.files[name] = self.model.copy()
        self.replace(new, name, self.mode)

    @stateful.operation("f", blame="a write")
    def set_filename(self, p):
        name = self.other_file(p)

        def move():
            self.adata.filename = path(name)

        ok, _ = self.call(f"adata.filename = {name!r}", move, files=True)
        if not ok:
            self.files.pop(name, None)
            return stateful.REFUSED
        if self.current:
            del self.files[self.current]
        self.files[name] = self.model.copy()
        self.current, self.mode = name, "r+"

    @stateful.operation("n")
    def leave_backed_mode(self, p):
        if not self.current:
            return stateful.SKIPPED

        def forget():
            self.adata.filename = None

        ok, _ = self.call("adata.filename = None", forget, files=True)
        if not ok:
            return stateful.REFUSED
        self.current = None

    @stateful.operation("m")
    def load_into_memory(self, p):
        ok, new = self.call("new = adata.to_memory()", lambda: self.adata.to_memory())
        if not ok:
            return stateful.REFUSED
        self.replace(new, None)

    @stateful.operation("C")
    def close_the_file(self, p):
        if not self.current:
            return stateful.SKIPPED
        self.call("adata.file.close()", lambda: self.adata.file.close(), files=True)

    # ---------------------------------------------------------------- X

    def edit_X(self, code, fn):
        """Assign to part of X. Returns whether it worked."""
        harness.code(code)
        self.check_files = True
        # A file that is open for reading refuses the write from inside h5py.
        read_only = harness.rejects(OSError) if self.current and self.mode == "r" else harness.rejects(strict=True)
        with read_only as r:
            fn()
        self.refused = not r.ok
        return r.ok

    def fixed(self):
        """X is a sparse matrix in a file, whose values anndata does not let anyone assign."""
        return self.current and not isinstance(self.adata.X, h5py.Dataset)

    def edited(self, X):
        """The edit of X worked: a backed X is the file's X."""
        self.model.X = X
        if self.current:
            self.files[self.current].X = X.copy()

    @stateful.operation("x")
    def set_a_value_of_X(self, p):
        if self.fixed():
            return stateful.SKIPPED
        n, m = self.model.shape
        i, j, v = p.int(0, n - 1), p.int(0, m - 1), p.int(-3, 40)

        def edit():
            self.adata.X[i, j] = v

        if not self.edit_X(f"adata.X[{i}, {j}] = {v}", edit):
            return stateful.REFUSED
        X = self.model.X.copy()
        X[i, j] = v
        self.edited(X)

    @stateful.operation("r")
    def set_a_row_of_X(self, p):
        if self.fixed():
            return stateful.SKIPPED
        i, row = p.int(0, self.model.shape[0] - 1), self.values(p, (self.model.shape[1],))

        def edit():
            self.adata.X[i] = row

        if not self.edit_X(f"adata.X[{i}] = {adgen._lit(row)}", edit):
            return stateful.REFUSED
        X = self.model.X.copy()
        X[i] = row
        self.edited(X)

    @stateful.operation("X")
    def replace_X(self, p):
        X = self.values(p, self.model.shape)
        kind = p.pick(["dense", "csr", "csc"])
        value, src = (X.copy(), adgen._lit(X)) if kind == "dense" else \
            (sp.csr_matrix(X), f"sp.csr_matrix({adgen._lit(X)})") if kind == "csr" else (sp.csc_matrix(X), f"sp.csc_matrix({adgen._lit(X)})")

        def edit():
            self.adata.X = value

        ok, _ = self.call(f"adata.X = {src}", edit, files=True)
        if not ok:
            return stateful.REFUSED
        harness.check(self.adata.isbacked == bool(self.current), "Replacing X of a backed object silently turns it into an object in memory",
                      check="a backed object stays backed when X is replaced", expected=f"backed by {self.current}",
                      got=f"isbacked is {self.adata.isbacked}, filename is still {self.current}",
                      why="The file keeps the old X, `write_h5ad()` stops working and `copy(filename)` writes no file.")
        self.edited(X)

    # ---------------------------------------------------------------- annotations

    @stateful.operation("a")
    def set_a_column(self, p):
        axis, name = p.pick(["obs", "var"]), p.pick(["batch", "score"])
        frame = getattr(self.model, axis)
        value, src = adgen.column(p, len(frame), kinds=COLUMNS)

        def edit():
            getattr(self.adata, axis)[name] = value

        self.call(f"adata.{axis}[{name!r}] = {src}", edit)
        frame[name] = value

    @stateful.operation("d")
    def delete_a_column(self, p):
        axis = p.pick(["obs", "var"])
        frame = getattr(self.model, axis)
        if not len(frame.columns):
            return stateful.SKIPPED
        name = p.pick(list(frame.columns))

        def edit():
            del getattr(self.adata, axis)[name]

        self.call(f"del adata.{axis}[{name!r}]", edit)
        del frame[name]

    @stateful.operation("l")
    def set_an_array(self, p):
        slot = p.pick(["layers", "obsm"])
        shape = self.model.shape if slot == "layers" else (self.model.shape[0], p.int(1, 3))
        value, src = adgen.matrix(p, shape, kinds=["dense", "csr", "csc"], dtypes=DTYPES, nan=False)
        if "_explicit_zero(" in src:
            value.eliminate_zeros()
            src = src.replace("_explicit_zero(", "(")
            src = f"sp.{type(value).__name__}({adgen._lit(value.toarray())})"

        def edit():
            getattr(self.adata, slot)["new"] = value

        self.call(f"adata.{slot}['new'] = {src}", edit)
        getattr(self.model, slot)["new"] = np.array(adgen._dense(value))

    @stateful.operation("L")
    def delete_an_array(self, p):
        slot = p.pick(["layers", "obsm"])
        if "new" not in getattr(self.model, slot):
            return stateful.SKIPPED

        def edit():
            del getattr(self.adata, slot)["new"]

        self.call(f"del adata.{slot}['new']", edit)
        del getattr(self.model, slot)["new"]

    @stateful.operation("u")
    def set_uns(self, p):
        key, value = p.pick(["method", "count"]), p.pick(["pca", 3, 2.5, True])

        def edit():
            self.adata.uns[key] = value

        self.call(f"adata.uns[{key!r}] = {value!r}", edit)
        self.model.uns[key] = value

    @stateful.operation("R")
    def set_raw(self, p):
        if self.current:  # raw of a backed object is read from its file
            return stateful.SKIPPED

        def edit():
            self.adata.raw = self.adata.copy()

        ok, _ = self.call("adata.raw = adata.copy()", edit)
        if not ok:
            return stateful.REFUSED
        self.model.raw = Raw(self.model.X.copy(), self.model.var.copy())

    @stateful.operation("D")
    def delete_raw(self, p):
        if self.model.raw is None:
            return stateful.SKIPPED

        def edit():
            del self.adata.raw

        ok, _ = self.call("del adata.raw", edit)
        if not ok:
            return stateful.REFUSED
        self.model.raw = None

    @stateful.operation("N")
    def rename_the_cells(self, p):
        prefix = p.pick(["x", "cell-", "é"])
        names = [f"{prefix}{i}" for i in range(self.model.shape[0])]

        def edit():
            self.adata.obs_names = names

        self.call(f"adata.obs_names = {names!r}", edit)
        self.model.obs.index = pd.Index(names)

    # ---------------------------------------------------------------- views

    @stateful.operation("s")
    def keep_some_cells(self, p):
        rows = self.rows(p)
        cols = np.arange(self.model.shape[1])
        name = None
        if self.current:  # a new file; the operations named "a write" also write over old ones
            unused = [f for f in FILES if f not in self.files]
            if not unused:
                return stateful.SKIPPED
            name = p.pick(unused)
        if name:
            ok, new = self.call(f"new = adata[{rows!r}].copy({name!r})", lambda: self.adata[rows].copy(path(name)), files=True)
        else:
            ok, new = self.call(f"new = adata[{rows!r}].copy()", lambda: self.adata[rows].copy())
        if not ok:
            if name:
                self.files.pop(name, None)
            return stateful.REFUSED
        model = self.model.subset(rows, cols)
        if name:
            self.files[name] = model.copy()
        self.replace(new, name, self.mode)
        self.model = model

    @stateful.operation("v")
    def edit_a_view(self, p):
        """A view becomes an object of its own when it is edited; the object it came from stays."""
        rows = self.rows(p)
        what = p.pick(["obs", "X", "uns"])
        view = self.adata[rows]
        want = self.model.subset(rows, np.arange(self.model.shape[1]))
        harness.code(f"view = adata[{rows!r}]")

        def edit():
            if what == "obs":
                view.obs["seen"] = 1.0
            elif what == "uns":
                view.uns["seen"] = 1
            else:
                view.X = np.zeros(view.shape, dtype=want.X.dtype)

        code = {"obs": "view.obs['seen'] = 1.0", "uns": "view.uns['seen'] = 1", "X": f"view.X = np.zeros(view.shape, dtype={str(want.X.dtype)!r})"}
        ok, _ = self.call(code[what], edit, files=True)
        if not ok:
            return stateful.REFUSED
        if what == "obs":
            want.obs["seen"] = 1.0
        elif what == "uns":
            want.uns["seen"] = 1
        else:
            want.X = np.zeros_like(want.X)
        diffs = adgen.differences(want, view, strict_dtypes=False)
        harness.check(not diffs, "An edited view does not hold its cells and the edit", check=f"edited view ({what})",
                      expected="no differences", got="; ".join(diffs)[:1500] or None, why=WHY)

    @stateful.operation("k")
    def read_in_chunks(self, p):
        size = p.int(1, self.model.shape[0])
        ok, parts = self.call(f"chunks = list(adata.chunked_X({size}))", lambda: [adgen._dense(c) for c, _, _ in self.adata.chunked_X(size)])
        if ok:
            harness.check(adgen.same_array(self.model.X, np.vstack(parts)), "chunked_X does not yield every row once, in order", check="chunked_X",
                          expected=self.model.X.tolist(), got=np.vstack(parts).tolist())


if __name__ == "__main__":
    stateful.run(Lifecycle, about=__doc__)
