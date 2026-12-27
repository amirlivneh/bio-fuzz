#!/usr/bin/env python3
"""Fuzz the branches that ``sc.tl.dpt`` finds along a developmental tree.

The cells lie on a tree of straight branches with a little noise. ``dpt_order_indices`` lists the cells by branch group, and within a group by
pseudotime, as the documentation of ``dpt`` says. A cell that belongs to no branch must therefore not carry the name of a branch.
"""

import warnings

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")

with harness.instrumented_imports("scanpy"):
    import anndata as ad  # noqa: F401
    import scanpy as sc  # noqa: F401

warnings.filterwarnings("ignore")
IMPORTS = ["import anndata as ad", "import numpy as np", "import scanpy as sc"]
TREES = {"one fork": [-1, 0, 0], "two forks": [-1, 0, 0, 1, 1], "three forks": [-1, 0, 0, 1, 1, 2, 2]}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    tree = p.pick(list(TREES))
    branchings = p.int(1, 3)
    lines = [
        f"random = np.random.default_rng({p.int(0, 999)})",
        f"per_branch, parents = {p.pick([60, 100])}, {TREES[tree]}  # each branch starts at the end of its parent, -1 is the root",
        "ends, cells = {-1: np.zeros(30)}, []",
        "for branch, parent in enumerate(parents):",
        "    direction = random.normal(size=30)",
        "    direction *= 10 / np.linalg.norm(direction)",
        "    cells.append(ends[parent] + np.sort(random.random(per_branch))[:, None] * direction)",
        "    ends[branch] = ends[parent] + direction",
        f"adata = ad.AnnData((np.vstack(cells) + random.normal(size=(per_branch * len(parents), 30)) * {p.pick([0.3, 0.1])}).astype(np.float32))",
        f"sc.pp.neighbors(adata, n_neighbors={p.pick([15, 10])}, use_rep='X')",
        "sc.tl.diffmap(adata)",
        "adata.uns['iroot'] = 0",
        f"sc.tl.dpt(adata, n_branchings={branchings})",
        "order = adata.obs['dpt_order_indices'].to_numpy()",
        "groups, time = adata.obs['dpt_groups'].astype(str).to_numpy()[order], adata.obs['dpt_pseudotime'].to_numpy()[order]",
        "print(adata.obs['dpt_groups'].value_counts())",
        "# Number of cells in each group that come after a cell with a later pseudotime",
        "found = {str(g): int((time[groups == g] < np.maximum.accumulate(time[groups == g])).sum()) for g in np.unique(groups)}",
        "print('found', found)",
    ]
    harness.code(*lines, imports=IMPORTS)
    space = {}
    try:
        exec("\n".join([*IMPORTS, *(line for line in lines if not line.startswith("print("))]), space)  # noqa: S102 -- source from the lines above
    except ValueError as e:
        if "argmax of an empty sequence" in str(e):  # an empty branch, which the target graph_choice reports
            return
        raise
    if not space["adata"].obs["dpt_pseudotime"].map(lambda v: v < float("inf")).all():
        return
    got = space["found"]
    want = dict.fromkeys(got, 0)
    harness.note("tree", tree)
    harness.setting("n_branchings", branchings, 0)
    harness.feature("branches", tree, branchings, got != want)
    harness.check(got == want, "dpt puts the cells that belong to no branch into group 0, which is a real branch", check="dpt cells without a branch",
                  expected=want, got=got, priority=harness.MID,
                  why="The group names start as an array of zeros, and a cell that no branch covers keeps the 0. Group 0 then mixes one branch with cells from far away in the "
                      "tree, without a warning. dpt_order does not sort these cells by pseudotime, although the documentation says so.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(3, per=8))
