#!/usr/bin/env python3
"""Fuzz sequences of scanpy calls on one AnnData object.

Each input draws a small count matrix and up to 12 calls, in any order: ``normalize_total``,
``log1p`` and ``sqrt`` (on ``X`` or on a layer), ``scale``, ``filter_cells``, ``filter_genes``,
subsets (as a copy or as a view), storage changes (dense, CSR, CSC), ``adata.raw``, another
settings preset, calls that must fail, and the analysis steps ``highly_variable_genes``, ``pca``,
``neighbors``, ``rank_genes_groups`` and ``score_genes``.

Checks after every call:

1. ``X``, the layer, ``raw``, the cells and the genes equal a NumPy model that applies the
   documented formulas; the object that a view came from has not changed.
2. An analysis step gives the same result on a new object that is built from the same data. What
   was called before, in which order, and with which settings, must not matter.
3. A call that failed, or that scanpy refused, has left the data, the annotations, the stored
   results and the settings as they were.
"""

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp

from biofuzz import harness, stateful

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

import anndata as ad  # noqa: E402

import scgen  # noqa: E402
from fuzz_rank_genes import reference_stats  # noqa: E402

scgen.warm_up()

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
PRESETS = ["scanpy-v1", "scanpy-v2-preview"]
START_PRESET = scgen.preset()
SLOTS = ["obs", "var", "uns", "obsm", "varm", "obsp", "varp", "layers"]
WHY = "An analysis is a sequence of these calls; every later result is computed from the wrong data."
WHY_HISTORY = "The result of an analysis step depends on what was run before it, so an analysis cannot be reproduced from its data."


def dense(x):
    return scgen.dense(x).astype(np.float64)


def close(a, b, rtol=1e-3, atol=1e-5):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def small(a):
    a = np.asarray(a)
    return a.tolist() if a.size <= 200 else f"{a.shape} values"


class Workflow(stateful.Machine):
    def __init__(self, p):
        self.preset = p.pick(PRESETS)
        self.adata, lines = scgen.adata(p, groups=True, min_n=4, max_n=20, min_m=3, max_m=12)
        harness.code(*lines, f"sc.settings.preset = {self.preset!r}", imports=scgen.IMPORTS)
        harness.note("data", f"{self.adata.n_obs} cells x {self.adata.n_vars} genes, {type(self.adata.X).__name__}")
        scgen.use_preset(self.preset)
        # The model: what the documented formulas make of the counts.
        self.X = dense(self.adata.X)
        self.cells, self.genes = list(self.adata.obs_names), list(self.adata.var_names)
        self.group = list(self.adata.obs["group"])
        self.layer = None
        self.raw = None  # (values, gene names)
        self.log_base = ()  # () until log1p ran on X, then (base,)
        self.parent = None  # (the object that self.adata is a view of, its values)

    def close(self):
        scgen.use_preset(START_PRESET)

    def show(self):
        return ["print(adata)", "print(adata.X)", "print(adata.obs)"]

    # ---------------------------------------------------------------- checks

    def check(self):
        a = self.adata
        harness.check(list(a.obs_names) == self.cells and list(a.var_names) == self.genes, "The object holds the wrong cells or genes",
                      check="cells and genes", expected=(self.cells, self.genes), got=(list(a.obs_names), list(a.var_names)), why=WHY)
        harness.check(list(a.obs["group"]) == self.group, "Cells have the wrong annotation", check="annotation of the cells",
                      expected=self.group, got=list(a.obs["group"]), why=WHY)
        self.same("X", self.X, a.X)
        if self.layer is not None:
            self.same("the layer", self.layer, a.layers["kept"])
        if self.raw is not None:
            harness.check(a.raw is not None and list(a.raw.var_names) == self.raw[1], "adata.raw holds the wrong genes", check="genes of raw", why=WHY)
            self.same("raw", self.raw[0], a.raw.X)
        if self.parent is not None:
            self.same("the object that the view came from", self.parent[1], self.parent[0].X)
        harness.check(scgen.preset() == self.preset, "A call changed the settings preset", check="settings", expected=self.preset, got=scgen.preset(), why=WHY)
        # Each step is checked against its own input. Rounding errors then do not add up over the
        # sequence, where a later division could make them any size.
        self.X = dense(a.X)
        if self.layer is not None:
            self.layer = dense(a.layers["kept"])

    def same(self, what, want, got):
        got = dense(got)
        size = np.abs(want[np.isfinite(want)]).max(initial=0)
        harness.check(close(want, got, atol=1e-5 * (1 + size)), f"{what[0].upper()}{what[1:]} does not hold the expected values", check=f"values of {what}",
                      expected=small(want), got=small(got), why=WHY)

    # ---------------------------------------------------------------- helpers

    def ref(self, axis, name):
        """The name of an annotation, as the current preset wants it."""
        return name if self.preset == "scanpy-v1" else f"{axis}.{name}"

    def stored(self):
        """The names of everything the object stores."""
        return {slot: sorted(map(str, getattr(self.adata, slot).keys())) for slot in SLOTS}

    def call(self, code, fn, strict=True):
        """Run one call. Returns whether scanpy accepted it; one that it refused stores nothing."""
        harness.code(code)
        before = self.stored()
        with harness.rejects(strict=strict) as r:
            fn()
        if not r.ok:
            self.nothing_stored(before)
        return r.ok

    def nothing_stored(self, before):
        after = self.stored()
        harness.check(after == before, "A call that failed has changed what the object stores", check="a failed call stores nothing",
                      expected=before, got=after, why="The object looks as if the step had worked, and later steps use the half-finished result.")

    def target(self, p):
        """X or the layer: (keyword arguments, their source, the model's values)."""
        if self.layer is not None and p.bool():
            return {"layer": "kept"}, ", layer='kept'", self.layer
        return {}, "", self.X

    def store(self, kw, values):
        if kw:
            self.layer = values
        else:
            self.X = values

    def new_object(self):
        """An object with the same data and no history."""
        a = self.adata
        # The same memory layout too: the order in which numbers are added changes their last digits.
        X = a.X.copy() if sp.issparse(a.X) else np.array(a.X, order="K")
        new = ad.AnnData(X=X, obs=pd.DataFrame({"group": pd.Categorical(self.group)}, index=self.cells), var=pd.DataFrame(index=self.genes))
        if self.raw is not None:
            new.raw = ad.AnnData(X=a.raw.X.copy(), obs=pd.DataFrame(index=self.cells), var=pd.DataFrame(index=self.raw[1]))
        if self.log_base:
            new.uns["log1p"] = {"base": self.log_base[0]}
        return new

    def step(self, name, code, fn, read):
        """An analysis step: the result on this object equals the result on a new one.

        An error that a new object gives too does not depend on the sequence. The targets of the
        single functions find those, so here it only ends the step.
        """
        new = self.new_object()
        with harness.rejects() as r:
            fn(new)
        if not self.call(code, lambda: fn(self.adata), strict=False):
            harness.check(not r.ok, f"{name} fails on this object and works on a new one with the same data", check=f"{name} does not depend on earlier calls",
                          expected="a result", got="an error", why=WHY_HISTORY)
            return stateful.REFUSED
        harness.check(r.ok, f"{name} works on this object and fails on a new one with the same data", check=f"{name} does not depend on earlier calls",
                      expected=repr(r.error)[:300], got="a result", why=WHY_HISTORY)
        want, got = read(new), read(self.adata)
        for key in want:
            w, g = np.asarray(want[key]), np.asarray(got[key])
            same = close(w, g, atol=1e-6) if w.dtype.kind in "fiu" else w.tolist() == g.tolist()
            harness.check(same, f"{name} gives another result than on a new object with the same data ({key})",
                          check=f"{name} does not depend on earlier calls", expected=small(w), got=small(g), why=WHY_HISTORY)
        return None

    # ---------------------------------------------------------------- transformations

    @stateful.operation("n")
    def normalize_total(self, p):
        kw, src, X = self.target(p)
        if not np.isfinite(X).all() or X.min() < 0:
            return stateful.SKIPPED
        total, c = p.pick([None, 1e4, 1.0, 100.0]), X.sum(1)
        if not c.any():
            return stateful.SKIPPED  # no counts at all: the median total does not exist
        if not self.call(f"sc.pp.normalize_total(adata, target_sum={total}{src})", lambda: sc.pp.normalize_total(self.adata, target_sum=total, **kw)):
            return stateful.REFUSED
        goal = total if total is not None else np.median(c[c > 0])
        with np.errstate(divide="ignore", invalid="ignore"):
            self.store(kw, np.where(c[:, None] > 0, X * (goal / c)[:, None], X))

    @stateful.operation("l")
    def log1p(self, p):
        kw, src, X = self.target(p)
        if not np.isfinite(X).all() or X.min() < 0:
            return stateful.SKIPPED
        base = p.pick([None, 2, 10])
        if not self.call(f"sc.pp.log1p(adata, base={base}{src})", lambda: sc.pp.log1p(self.adata, base=base, **kw)):
            return stateful.REFUSED
        self.store(kw, np.log1p(X) / (np.log(base) if base else 1.0))
        if not kw:
            self.log_base = (base,)
        got = self.adata.uns.get("log1p")
        want = {"base": self.log_base[0]} if self.log_base else None
        harness.check(got == want, "uns['log1p'] does not describe the logarithm of X", check="log1p records the base of X", expected=want, got=got,
                      why="rank_genes_groups computes fold changes with this base.")

    @stateful.operation("q")
    def sqrt(self, p):
        if not np.isfinite(self.X).all() or self.X.min() < 0:
            return stateful.SKIPPED
        if not self.call("sc.pp.sqrt(adata)", lambda: sc.pp.sqrt(self.adata)):
            return stateful.REFUSED
        self.X = np.sqrt(self.X)

    @stateful.operation("z")
    def scale(self, p):
        kw, src, X = self.target(p)
        if len(X) < 2 or not np.isfinite(X).all():
            return stateful.SKIPPED
        mean, std = X.mean(0), X.std(0, ddof=1)
        if np.any((std > 0) & (std < 1e-2 * np.abs(X).max(0))):
            return stateful.SKIPPED  # the spread of a gene is rounding error
        center, top = p.pick([True, False]), p.pick([None, 10.0, 1.0])
        if not self.call(f"sc.pp.scale(adata, zero_center={center}, max_value={top}{src})",
                         lambda: sc.pp.scale(self.adata, zero_center=center, max_value=top, **kw)):
            return stateful.REFUSED
        out = (X - mean if center else X) / np.where(std == 0, 1, std)
        if top is not None:
            out = np.clip(out, -top if center else -np.inf, top)
        got, flat = dense(self.adata.layers["kept"] if kw else self.adata.X), std == 0
        harness.check(got.shape != out.shape or close(out[:, flat], got[:, flat], atol=1e-3 * (1 + np.abs(X).max())),
                      "scale blows up a gene that has the same value in every cell", check="scale of a constant gene",
                      expected=small(out[:, flat]), got=small(got[:, flat]),
                      why="The documentation says that constant genes stay as they are, or become 0. Rounding error is scaled up instead, and dominates PCA and clustering.")
        self.store(kw, out)

    # ---------------------------------------------------------------- subsets and storage

    def keep(self, rows, cols):
        self.X = self.X[np.ix_(rows, cols)]
        self.cells, self.genes = [self.cells[i] for i in rows], [self.genes[j] for j in cols]
        self.group = [self.group[i] for i in rows]
        if self.layer is not None:
            self.layer = self.layer[np.ix_(rows, cols)]
        if self.raw is not None:
            self.raw = (self.raw[0][rows], self.raw[1])

    @stateful.operation("c")
    def filter_cells(self, p):
        least = p.int(0, 5)
        rows = np.flatnonzero((self.X > 0).sum(1) >= least)
        if len(rows) < 2 or not np.isfinite(self.X).all():
            return stateful.SKIPPED
        if not self.call(f"sc.pp.filter_cells(adata, min_genes={least})", lambda: sc.pp.filter_cells(self.adata, min_genes=least)):
            return stateful.REFUSED
        self.keep(rows, np.arange(len(self.genes)))

    @stateful.operation("g")
    def filter_genes(self, p):
        least = p.int(0, 5)
        cols = np.flatnonzero((self.X > 0).sum(0) >= least)
        if len(cols) < 2 or not np.isfinite(self.X).all():
            return stateful.SKIPPED
        if not self.call(f"sc.pp.filter_genes(adata, min_cells={least})", lambda: sc.pp.filter_genes(self.adata, min_cells=least)):
            return stateful.REFUSED
        self.keep(np.arange(len(self.cells)), cols)

    def some(self, p, n):
        return sorted({p.int(0, n - 1) for _ in range(p.int(2, n))} | {0, n - 1})

    @stateful.operation("s")
    def keep_a_copy_of_some(self, p):
        rows, cols = self.some(p, len(self.cells)), self.some(p, len(self.genes))
        harness.code(f"adata = adata[{rows}, {cols}].copy()")
        self.adata = self.adata[rows, cols].copy()
        self.keep(rows, cols)
        self.parent = None

    @stateful.operation("v")
    def continue_with_a_view(self, p):
        """The calls that follow write to a view, which must leave the object below it alone."""
        if self.adata.is_view:
            return stateful.SKIPPED
        rows, cols = self.some(p, len(self.cells)), self.some(p, len(self.genes))
        harness.code("whole = adata", f"adata = adata[{rows}, {cols}]")
        self.parent = (self.adata, self.X)
        self.adata = self.adata[rows, cols]
        self.keep(rows, cols)

    @stateful.operation("t")
    def change_the_storage(self, p):
        kind = p.pick(["dense", "csr", "csc"])
        X = scgen.dense(self.adata.X)
        harness.code("X = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)",
                     {"dense": "adata.X = X", "csr": "adata.X = sp.csr_matrix(X)", "csc": "adata.X = sp.csc_matrix(X)"}[kind])
        self.adata.X = {"dense": np.array, "csr": sp.csr_matrix, "csc": sp.csc_matrix}[kind](X)

    @stateful.operation("L")
    def keep_X_in_a_layer(self, p):
        harness.code("adata.layers['kept'] = adata.X.copy()")
        self.adata.layers["kept"] = self.adata.X.copy()
        self.layer = self.X.copy()

    @stateful.operation("R")
    def keep_X_in_raw(self, p):
        harness.code("adata.raw = adata.copy()")
        self.adata.raw = self.adata.copy()
        self.raw = (self.X.copy(), list(self.genes))

    @stateful.operation("P")
    def change_the_preset(self, p):
        self.preset = PRESETS[1 - PRESETS.index(self.preset)]
        harness.code(f"sc.settings.preset = {self.preset!r}")
        scgen.use_preset(self.preset)

    # ---------------------------------------------------------------- calls that must fail

    @stateful.operation("E")
    def a_call_that_fails(self, p):
        a = self.adata
        name, fn = p.pick([
            ("sc.pp.normalize_total(adata, exclude_highly_expressed=True, max_fraction=2)",
             lambda: sc.pp.normalize_total(a, exclude_highly_expressed=True, max_fraction=2)),
            ("sc.pp.log1p(adata, layer='missing')", lambda: sc.pp.log1p(a, layer="missing")),
            ("sc.pp.filter_cells(adata, min_genes=1, min_counts=1)", lambda: sc.pp.filter_cells(a, min_genes=1, min_counts=1)),
            ("sc.pp.filter_genes(adata)", lambda: sc.pp.filter_genes(a)),
            ("sc.pp.pca(adata, n_comps=1000)", lambda: sc.pp.pca(a, n_comps=1000)),
            ("sc.pp.neighbors(adata, use_rep='missing')", lambda: sc.pp.neighbors(a, use_rep="missing")),
            ("sc.pp.neighbors(adata, use_rep='X', metric='missing')", lambda: sc.pp.neighbors(a, use_rep="X", metric="missing")),
            ("sc.pp.highly_variable_genes(adata, flavor='missing')", lambda: sc.pp.highly_variable_genes(a, flavor="missing")),
            ("sc.tl.rank_genes_groups(adata, 'missing')", lambda: sc.tl.rank_genes_groups(a, "missing")),
            ("sc.tl.rank_genes_groups(adata, 'group', method='missing')", lambda: sc.tl.rank_genes_groups(a, "group", method="missing")),
            ("sc.tl.score_genes(adata, ['missing'])", lambda: sc.tl.score_genes(a, ["missing"])),
        ])
        harness.code("try:", f"    {name}", "except Exception as e:", "    print(e)")
        before = self.stored()
        with harness.rejects() as r:
            fn()
        harness.check(not r.ok, f"{name} does not fail", check="a call with wrong arguments fails", expected="an error")
        self.nothing_stored(before)
        return stateful.REFUSED

    # ---------------------------------------------------------------- analysis

    def analyzable(self):
        return min(self.X.shape) >= 3 and np.isfinite(self.X).all() and np.abs(self.X).max() < 1e7

    @stateful.operation("h")
    def highly_variable_genes(self, p):
        if not self.analyzable() or self.X.min() < 0 or self.X.max() > 50:  # it takes exp of X
            return stateful.SKIPPED
        flavor, n_top = p.pick(["seurat", "cell_ranger"]), p.pick([None, 2])
        return self.step("highly_variable_genes", f"sc.pp.highly_variable_genes(adata, flavor={flavor!r}, n_top_genes={n_top})",
                         lambda a: sc.pp.highly_variable_genes(a, flavor=flavor, n_top_genes=n_top),
                         lambda a: {k: a.var[k].to_numpy() for k in ("means", "dispersions", "highly_variable")})

    @stateful.operation("p")
    def pca(self, p):
        if not self.analyzable():
            return stateful.SKIPPED
        k = p.int(1, 2)
        if np.ptp(self.X, axis=0).max() <= 1e-6 * np.abs(self.X).max():
            return stateful.SKIPPED  # all cells are equal: there is no variance, and rounding decides whether the solver fails
        everything = np.ones(len(self.genes), bool)  # not only the highly variable genes of an earlier step
        return self.step("pca", f"sc.pp.pca(adata, n_comps={k}, mask_var=np.ones(adata.n_vars, bool), rng=0)",
                         lambda a: sc.pp.pca(a, n_comps=k, mask_var=everything, rng=0),
                         # Not the coordinates: rounding decides the axes of components with equal variance.
                         lambda a: {"variance": np.asarray(a.uns["pca"]["variance"]) / (1 + np.abs(self.X).max() ** 2),
                                    "variance_ratio": a.uns["pca"]["variance_ratio"]})

    @stateful.operation("e")
    def neighbors(self, p):
        if not self.analyzable():
            return stateful.SKIPPED
        k = p.int(2, min(6, len(self.cells)))
        return self.step("neighbors", f"sc.pp.neighbors(adata, n_neighbors={k}, use_rep='X', rng=0)",
                         lambda a: sc.pp.neighbors(a, n_neighbors=k, use_rep="X", rng=0),
                         lambda a: {k: dense(a.obsp[k]) for k in ("distances", "connectivities")})

    @stateful.operation("r")
    def rank_genes_groups(self, p):
        sizes = pd.Series(self.group).value_counts()
        if not self.analyzable() or len(sizes) < 2 or sizes.min() < 2:
            return stateful.SKIPPED
        method = p.pick(["t-test", "wilcoxon"])
        by = self.ref("obs", "group")
        done = self.step("rank_genes_groups", f"sc.tl.rank_genes_groups(adata, {by!r}, method={method!r})",
                         lambda a: sc.tl.rank_genes_groups(a, by, method=method),
                         lambda a: {f"{k} of {g}": a.uns["rank_genes_groups"][k][g] for k in ("names", "scores", "logfoldchanges")
                                    for g in sorted(sizes.index)})
        if done == stateful.REFUSED or self.raw is not None or self.preset != "scanpy-v1":
            return done
        # The new object shares global state, such as a cache, with this one, so compare with the formula too.
        res = self.adata.uns["rank_genes_groups"]
        group = np.array(self.group)
        for g in sorted(sizes.index):
            spread = np.minimum(self.X[group == g].std(0), self.X[group != g].std(0))
            sure = spread > 1e-3 * (1 + np.abs(self.X).max(0))  # genes whose score is not rounding error
            want, _ = reference_stats(self.X, group == g, group != g, method, False)
            got = pd.Series(np.asarray(res["scores"][g], dtype=float), index=res["names"][g]).reindex(self.genes).to_numpy()
            harness.check(close(want[sure], got[sure], rtol=1e-2, atol=1e-2), "rank_genes_groups in a sequence differs from the formula of its method",
                          check=f"rank_genes_groups scores ({method})", expected=small(want), got=small(got), why=WHY)
        return None

    @stateful.operation("m")
    def score_genes(self, p):
        if not self.analyzable():
            return stateful.SKIPPED
        genes = (self.raw[1] if self.raw is not None else self.genes)[:p.int(1, 2)]
        return self.step("score_genes", f"sc.tl.score_genes(adata, {genes}, ctrl_size=2, n_bins=2, rng=0)",
                         lambda a: sc.tl.score_genes(a, genes, ctrl_size=2, n_bins=2, rng=0), lambda a: {"score": a.obs["score"].to_numpy()})


if __name__ == "__main__":
    stateful.run(Workflow, about=__doc__)
