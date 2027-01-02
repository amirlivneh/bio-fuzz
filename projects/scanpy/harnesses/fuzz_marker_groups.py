#!/usr/bin/env python3
"""Fuzz that ``rank_genes_groups`` finds the marker genes that each group really has.

Each input makes two to four groups of cells, each with one gene that only its cells express strongly. Every method
must put the marker of a group first in the table of that group, for each form of the annotation: categories in
any order, plain strings, a subset of the groups, one group as the reference, and a view of a larger object.
"""

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
IMPORTS = ["import numpy as np", "import pandas as pd", "import scanpy as sc", "import scipy.sparse as sp"]
METHODS = ["t-test", "t-test_overestim_var", "wilcoxon", "logreg", "logreg", "wilcoxon_illico"]


def top_gene(adata, name: str, found: str, method: str, reference: str | None) -> str:
    """The gene with the highest statistic of SciPy for one group, against the reference or all other cells.

    Returns ``found`` when that gene shares the highest statistic.
    """
    X = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    X, group = X.astype("float64"), np.asarray(adata.obs["group"]).astype(str)
    cells, others = X[group == name], X[group == reference if reference else group != name]
    if method.startswith("wilcoxon"):
        score = stats.mannwhitneyu(cells, others, method="asymptotic").statistic
    else:  # t-test_overestim_var divides the variance of the other cells by the size of the group
        size = len(cells) if method == "t-test_overestim_var" else len(others)
        score = stats.ttest_ind_from_stats(cells.mean(0), cells.std(0, ddof=1), len(cells), others.mean(0), others.std(0, ddof=1), size, equal_var=False).statistic
    best, genes = np.nanmax(score), [str(g) for g in adata.var_names]
    return found if score[genes.index(found)] >= best - 1e-5 * abs(best) else genes[int(np.nanargmax(score))]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    method = p.pick(METHODS)
    k = p.pick([2, 2, 3, 4])
    seed, sparse = p.int(0, 999), p.bool()
    names = [["naive", "memory", "effector", "exhausted"], ["B", "T", "NK", "DC"]][p.int(0, 1)][:k]
    order = sorted(names, key=lambda n: p.int(0, 99))
    annotation = p.pick(["category", "string", "view"])
    kw = {}
    if method != "logreg" and p.bool():
        kw["reference"] = p.pick(names)
    if k > 2 and p.bool():
        kw["groups"] = [n for n in order if n != kw.get("reference")][:2]
    lines = [
        f"names = {names}",
        f"rng = np.random.default_rng({seed})",
        "group = np.repeat(names, 12)",
        f"counts = rng.poisson(1.0, (len(group), {k + 3}))",
        "for i, name in enumerate(names):",
        "    counts[group == name, i] += rng.poisson(9, 12)  # gene i marks group i",
        "genes = [f'marker_{name}' for name in names] + ['other_1', 'other_2', 'other_3']",
        f"X = np.log1p(counts).astype('float32')",
        f"adata = sc.AnnData({'sp.csr_matrix(X)' if sparse else 'X'}, obs=pd.DataFrame({{'group': group}}), var=pd.DataFrame(index=genes))",
        "adata.obs_names = [f'cell_{i}' for i in range(len(group))]",
    ]
    if annotation != "string":
        lines.append(f"adata.obs['group'] = pd.Categorical(group, categories={order})")
    if annotation == "view":
        lines.append("adata = adata[np.arange(len(group)) % 12 > 1]")
    call = f"sc.tl.rank_genes_groups(adata, 'group', method={method!r}{''.join(f', {a}={b!r}' for a, b in kw.items())})"
    harness.feature("markers", method, k, annotation, *kw)
    harness.code(*lines, call, "table = adata.uns['rank_genes_groups']['names']", "first = {name: str(table[name][0]) for name in table.dtype.names}", "print(first)", imports=IMPORTS)
    space = {"np": np, "pd": pd, "sc": sc, "sp": sp}
    try:
        exec("\n".join([*lines, call]), space)  # noqa: S102 -- source from the lines above
    except KeyError as e:
        harness.check(annotation != "view" or method != "wilcoxon_illico", "wilcoxon_illico fails for a subset of the cells", check="marker genes: illico on a view", expected="a table of marker genes",
                      got=f"KeyError: {e}", why="Every other method takes a view. This one needs adata[cells].copy() first, and the error does not say so.")
        raise
    table = space["adata"].uns["rank_genes_groups"]["names"]
    first = {name: str(table[name][0]) for name in table.dtype.names}
    want = {name: f"marker_{name}" for name in first}
    if first != want and method != "logreg":
        # By chance, another gene can separate two groups of ten cells better than the marker does.
        want = {name: top_gene(space["adata"], name, first[name], method, kw.get("reference")) for name in first}
    two = method == "logreg" and len(kw.get("groups", names)) == 2
    harness.check(first == want, "logreg with two groups lists the genes of the second group under the name of the first" if two else f"rank_genes_groups ({method}) does not put the marker gene of a group first",
                  check="marker genes: logreg, two groups" if two else "marker genes", expected=want, got=first,
                  why="The table names the genes that mark each group. People read cell types from it, and here it names the wrong group.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(METHODS), per=15))
