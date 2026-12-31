#!/usr/bin/env python3
"""Fuzz scikit-bio with every kind of table that its documentation lists, as input and as output.

Checks:

1. The same counts as a pandas or polars data frame, a NumPy array, a BIOM table or an AnnData object (dense or sparse) give
   the same diversity, ordination, test or synthetic sample.
2. The ``table_output`` option only changes the kind of table, not the numbers, also in the functions that take the result
   of another function.
"""

import io
import warnings

import anndata
import numpy as np
import pandas as pd
import polars
import scipy.sparse
from skgen import ids, rng, tree

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import skbio
    from skbio import OrdinationResults, Table, TreeNode
    from skbio.diversity import alpha_diversity, beta_diversity
    from skbio.stats.composition import ancom, ancombc, dirmult_ttest, struc_zero
    from skbio.stats.distance import permdisp
    from skbio.stats.ordination import ca, cca, mmvec, pcoa, pcoa_biplot, rda
    from skbio.table import aitchison_mixup, compos_cutmix, mixup, phylomix

IMPORTS = ["import anndata, polars, scipy.sparse", "import numpy as np", "import pandas as pd", "import skbio", "from skbio import Table, TreeNode"]
WHY = "The kind of table is a matter of taste. It must not change a result."

KINDS = {
    "polars": "polars.DataFrame(x, schema=taxa)",
    "numpy": "x",
    "biom": "Table(x.T, taxa, samples)",
    "AnnData": "anndata.AnnData(x, var=pd.DataFrame(index=taxa), obs=pd.DataFrame(index=samples))",
    "sparse AnnData": "anndata.AnnData(scipy.sparse.csr_matrix(x), var=pd.DataFrame(index=taxa), obs=pd.DataFrame(index=samples))",
}
MADE = {
    "polars": lambda x, samples, taxa: polars.DataFrame(x, schema=taxa),
    "numpy": lambda x, samples, taxa: x,
    "biom": lambda x, samples, taxa: Table(x.T, taxa, samples),
    "AnnData": lambda x, samples, taxa: anndata.AnnData(x, var=pd.DataFrame(index=taxa), obs=pd.DataFrame(index=samples)),
    "sparse AnnData": lambda x, samples, taxa: anndata.AnnData(scipy.sparse.csr_matrix(x), var=pd.DataFrame(index=taxa), obs=pd.DataFrame(index=samples)),
}


def numbers(result) -> np.ndarray:
    return np.asarray(result, dtype=float)


def real(result) -> np.ndarray:
    """The eigenvalues, without an extra axis of about 1e-32 that rounding adds or removes"""
    values = numbers(result.eigvals)
    return values[values > 1e-12]


# name: (script, function of (table, tree, taxa, group, environment, metadata))
FUNCTIONS = {
    "alpha_diversity": ("skbio.diversity.alpha_diversity('shannon', table)", lambda t, m: alpha_diversity("shannon", t)),
    "faith_pd": ("skbio.diversity.alpha_diversity('faith_pd', table, tree=tree, taxa=taxa)", lambda t, m: alpha_diversity("faith_pd", t, tree=m["tree"], taxa=m["taxa"])),
    "beta_diversity": ("skbio.diversity.beta_diversity('braycurtis', table).data", lambda t, m: beta_diversity("braycurtis", t).data),
    "ca": ("skbio.stats.ordination.ca(table).eigvals", lambda t, m: real(ca(t))),
    "rda": ("skbio.stats.ordination.rda(table, env).eigvals", lambda t, m: real(rda(t, m["env"]))),
    "cca": ("skbio.stats.ordination.cca(table, env).eigvals", lambda t, m: real(cca(t, m["env"]))),
    "mmvec": ("skbio.stats.ordination.mmvec(table, table, max_iter=3, seed=1).ranks", lambda t, m: mmvec(t, t, max_iter=3, seed=1).ranks),
    "ancom": ("skbio.stats.composition.ancom(table, group)[0]['W']", lambda t, m: ancom(t, m["group"])[0]["W"]),
    "ancombc": ("skbio.stats.composition.ancombc(table, info, 'group').result['W']", lambda t, m: ancombc(t, m["info"], "group").result["W"]),
    "dirmult_ttest": ("skbio.stats.composition.dirmult_ttest(table, group, 'a', 'b', draws=3, seed=1)['T-statistic']", lambda t, m: dirmult_ttest(t, m["group"], "a", "b", draws=3, seed=1)["T-statistic"]),
    "struc_zero": ("skbio.stats.composition.struc_zero(table, info, 'group').astype(float)", lambda t, m: struc_zero(t, m["info"], "group").astype(float)),
    "mixup": ("skbio.table.mixup(table, 3, seed=1)[0]", lambda t, m: mixup(t, 3, seed=1)[0]),
    "aitchison_mixup": ("skbio.table.aitchison_mixup(table, 3, seed=1)[0]", lambda t, m: aitchison_mixup(t, 3, seed=1)[0]),
    "compos_cutmix": ("skbio.table.compos_cutmix(table, 3, labels=[0, 1] * (len(x) // 2), seed=1)[0]", lambda t, m: compos_cutmix(t, 3, labels=[0, 1] * (len(m["group"]) // 2), seed=1)[0]),
    "phylomix": ("skbio.table.phylomix(table, 3, tree=tree, taxa=taxa, seed=1)[0]", lambda t, m: phylomix(t, 3, tree=m["tree"], taxa=m["taxa"], seed=1)[0]),
}


def counts(p, gen):
    n, m = 2 * p.int(3, 6), p.int(4, 9)
    x = gen.poisson(gen.gamma(2, 8, size=m), size=(n, m)).astype(float) + 1
    samples, taxa = ids(n), ids(m, "taxon")
    model = tree(gen, taxa)
    group = ["a", "b"] * (n // 2)
    env = np.round(gen.normal(size=(n, 2)), 3)
    harness.code(f"x = np.array({x.astype(int).tolist()}, dtype=float)", f"samples, taxa, group = {samples!r}, {taxa!r}, {group!r}", f"env = pd.DataFrame({env.tolist()}, samples, ['pH', 'depth'])", "info = pd.DataFrame({'group': group}, samples)", f"tree = TreeNode.read([{model.newick() + ';'!r}])", imports=IMPORTS)
    return x, samples, taxa, {"tree": TreeNode.read([model.newick() + ";"]), "taxa": taxa, "group": group, "env": pd.DataFrame(env, samples, ["pH", "depth"]), "info": pd.DataFrame({"group": group}, samples)}


def close(got, want) -> bool:
    a, b = numbers(got), numbers(want)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True))


def unstable(x, samples, taxa, gen, run, more, want) -> bool:
    """Whether a rounding error in the counts changes the result for the same kind of table too

    The search for the bias in ancombc can have several end points on a small table. The kinds of tables add their numbers
    in another order, so rounding decides where the search ends.
    """
    return any(not close(run(pd.DataFrame(x * (1 + 1e-13 * gen.standard_normal(x.shape)), samples, taxa), more), want) for _ in range(20))


def same(got, want, summary, check, **kw):
    a, b = numbers(got), numbers(want)
    harness.check(close(got, want), summary, check=check, expected=b.tolist(), got=a.tolist(), why=WHY, **kw)


def inputs(p, gen):
    x, samples, taxa, more = counts(p, gen)
    name, kind = p.pick(list(FUNCTIONS)), p.pick(list(KINDS))
    harness.feature(name, kind)
    script, run = FUNCTIONS[name]
    harness.code("table = pd.DataFrame(x, samples, taxa)", f"expected = np.asarray({script}, dtype=float)", f"table = {KINDS[kind]}", f"found = np.asarray({script}, dtype=float).tolist()", "print(found, expected)")
    want = run(pd.DataFrame(x, samples, taxa), more)
    table = MADE[kind](x, samples, taxa)
    if kind == "sparse AnnData":
        # One check for all functions, because one function reads all the tables.
        try:
            run(table, more)
        except TypeError as error:
            harness.check(False, "An AnnData object with a sparse matrix, the usual kind, is refused", check="input: sparse AnnData", expected="the result of the dense matrix", got=f"TypeError: {error}", why="Most AnnData files hold a sparse matrix, and the documentation lists AnnData as a table.")
    found = run(table, more)
    if name == "ancombc" and not close(found, want) and unstable(x, samples, taxa, gen, run, more, want):
        return
    same(found, want, f"{name} gives another result for a table of another kind", f"input: {name}")


PARTS = ("eigvals", "samples", "features", "proportion_explained", "biplot_scores", "sample_constraints")


def outputs(p, gen):
    x, samples, taxa, more = counts(p, gen)
    kind = p.pick(["polars", "numpy"])
    name = p.pick(["pcoa", "ca", "rda", "cca", "mmvec", "mixup", "file"])
    dimensions = p.int(2, len(x))
    calls = {
        "pcoa": (f"skbio.stats.ordination.pcoa(skbio.diversity.beta_diversity('braycurtis', x, samples), dimensions={dimensions})", lambda: pcoa(beta_diversity("braycurtis", x, samples), dimensions=dimensions)),
        "ca": ("skbio.stats.ordination.ca(x)", lambda: ca(x)),
        "rda": ("skbio.stats.ordination.rda(x, env)", lambda: rda(x, more["env"])),
        "cca": ("skbio.stats.ordination.cca(x, env)", lambda: cca(x, more["env"])),
        "mmvec": ("skbio.stats.ordination.mmvec(x, x, max_iter=3, seed=1).ranks", lambda: mmvec(x, x, max_iter=3, seed=1).ranks),
        "mixup": ("skbio.table.mixup(x, 3, seed=1)[0]", lambda: mixup(x, 3, seed=1)[0]),
        "file": ("skbio.stats.ordination.rda(x, env)", lambda: again(rda(x, more["env"]))),
    }
    script, run = calls[name]
    harness.feature(name, kind)
    want = run()
    part = p.pick([a for a in PARTS if getattr(want, a) is not None]) if isinstance(want, OrdinationResults) else None
    pick = f".{part}" if part and name != "file" else ""
    harness.code(f"expected = np.asarray({script}{pick}, dtype=float)", f"skbio.set_config('table_output', {kind!r})", f"found = np.asarray({script}{pick}, dtype=float).tolist()", "print(found, expected)")
    skbio.set_config("table_output", kind)
    try:
        got = run()
    finally:
        skbio.set_config("table_output", "pandas")
    a, b = (getattr(got, part), getattr(want, part)) if part else (got, want)
    square = kind == "polars" and numbers(b).ndim == 2 and len(set(numbers(b).shape)) == 1
    same(a, b, "A square table is turned around: rows and columns are exchanged" if square else f"The option table_output changes the numbers of {name}", "table_output: square polars table" if square else f"table_output: {name}")


def again(result):
    file = io.StringIO()
    result.write(file)
    file.seek(0)
    return OrdinationResults.read(file)


def chained(p, gen):
    """Functions that take an ordination"""
    x, samples, _, more = counts(p, gen)
    kind, name = p.pick(["polars", "numpy"]), p.pick(["pcoa_biplot", "permdisp"])
    size = 3
    calls = {
        "pcoa_biplot": ("skbio.stats.ordination.pcoa_biplot(pcoa, env).features", lambda o: pcoa_biplot(o, more["env"]).features),
        "permdisp": ("skbio.stats.distance.permdisp(pcoa, group, seed=1, permutations=9)['test statistic']", lambda o: permdisp(o, more["group"], seed=1, permutations=9)["test statistic"]),
    }
    script, run = calls[name]
    build = f"pcoa = skbio.stats.ordination.pcoa(skbio.diversity.beta_diversity('braycurtis', x, samples), dimensions={size})"
    harness.code(build, f"expected = np.asarray({script}, dtype=float)", f"skbio.set_config('table_output', {kind!r})", build, f"found = np.asarray({script}, dtype=float).tolist()", "print(found, expected)")
    matrix = beta_diversity("braycurtis", x, samples)
    want = run(pcoa(matrix, dimensions=size))
    skbio.set_config("table_output", kind)
    try:
        found = run(pcoa(matrix, dimensions=size))
    except AttributeError as error:
        # One name for both kinds of table, whose messages differ.
        harness.check(False, f"{name} fails with the ordination that pcoa gives under the option table_output", check=f"table_output: {name}", expected=numbers(want).tolist(), got=f"AttributeError: {error}", why=WHY)
    else:
        same(found, want, f"The option table_output changes the result of {name}", f"table_output: {name}")
    finally:
        skbio.set_config("table_output", "pandas")


MODES = [inputs, inputs, inputs, outputs, outputs, chained]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=20))
