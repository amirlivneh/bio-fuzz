#!/usr/bin/env python3
"""Fuzz where Scanpy reads its input and writes its results: ``use=`` and ``out=``.

Each input runs one function three times on the same counts: from ``X`` with the result returned (``out=True``), from
a layer (``use="layers.counts"``), and with the result written to a place of its own (``out="layers.mine"``, or one
place for each part). The numbers must be the same, and nothing else in the object may change.
"""

import dataclasses
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")
with harness.instrumented_imports("scanpy"):
    import scanpy as sc

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
WHY = "The options only choose where the data comes from and where the result goes."
IMPORTS = ["import numpy as np", "import pandas as pd", "import scanpy as sc", "import scipy.sparse as sp"]
# function, its settings, needs logarithms, and the places for its parts ("" when it has one result)
STEPS = [
    ("sc.pp.normalize_total", "", False, {"normalized": "layers.mine", "norm_factor": "obs.mine"}),
    ("sc.pp.normalize_total", ", exclude_highly_expressed=True, max_fraction=0.4", False, {"normalized": "layers.mine", "norm_factor": "obs.mine"}),
    ("sc.pp.normalize_shifted_clr", "", False, "layers.mine"),
    ("sc.pp.log1p", "", False, "layers.mine"),
    ("sc.pp.log1p", ", base=2", False, "layers.mine"),
    ("sc.pp.sqrt", "", False, "layers.mine"),
    ("sc.pp.scale", ", max_value=2", True, {"scaled": "layers.mine", "mean": "var.mine_mean", "std": "var.mine_std"}),
    ("sc.pp.scale", ", zero_center=False", True, {"scaled": "layers.mine", "mean": "var.mine_mean", "std": "var.mine_std"}),
    ("sc.pp.regress_out", ", keys='depth'", True, "layers.mine"),
    ("sc.pp.combat", ", key='batch'", True, "layers.mine"),
    ("sc.pp.downsample_counts", ", counts_per_cell=15", False, "layers.mine"),
    ("sc.pp.pca", ", n_comps=3", True, {"embedding": "obsm.mine", "loadings": "varm.mine"}),
    ("sc.pp.neighbors", ", n_neighbors=4", True, {"connectivities": "obsp.mine", "distances": "obsp.mine_too"}),
    ("sc.tl.score_genes", ", gene_list=['gene_0', 'gene_1'], ctrl_size=3, n_bins=3", True, "obs.mine"),
    ("sc.tl.score_genes_cell_cycle", ", s_genes=['gene_0', 'gene_1'], g2m_genes=['gene_4', 'gene_5'], n_bins=3", True, {"s_score": "obs.s", "g2m_score": "obs.g2m", "phase": "obs.mine"}),
    ("sc.tl.dendrogram", ", groupby='group'", True, "uns.mine"),
    ("sc.experimental.pp.normalize_pearson_residuals", "", False, "layers.mine"),
    ("sc.pp.highly_variable_genes", ", n_top_genes=5", True, None),
    ("sc.experimental.pp.highly_variable_genes", ", n_top_genes=5", False, None),
    ("sc.tl.rank_genes_groups", ", groupby='group', pts=True", True, None),
]


def flat(value, path="", found=None) -> dict:
    """Every array of a result or an object, by its path."""
    found = {} if found is None else found
    if isinstance(value, sc.AnnData):
        for slot in ("obs", "var"):
            flat(getattr(value, slot), slot, found)
        for slot in ("layers", "obsm", "varm", "obsp", "uns"):
            flat({k: v for k, v in getattr(value, slot).items() if k is not None}, slot, found)
        flat(value.X, "X", found)
    elif isinstance(value, dict) or hasattr(value, "_asdict") or dataclasses.is_dataclass(value):
        items = value if isinstance(value, dict) else value._asdict() if hasattr(value, "_asdict") else {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
        for k, v in items.items():
            flat(v, f"{path}.{k}", found)
    elif isinstance(value, pd.DataFrame):
        for k in value:
            flat(value[k], f"{path}.{k}", found)
    elif isinstance(value, np.ndarray) and value.dtype.names:
        for k in value.dtype.names:
            flat(value[k], f"{path}.{k}", found)
    elif value is not None:
        value = np.asarray(value.toarray() if sp.issparse(value) else value)
        found[path] = value.astype(float) if value.dtype.kind in "fiub" else value.astype(str)
    return found


def differ(a: dict, b: dict) -> list:
    """The paths of ``a`` that ``b`` lacks or holds with other values."""
    return [k for k, v in a.items() if k not in b or v.shape != b[k].shape or not (np.allclose(v, b[k], rtol=1e-3, atol=1e-4, equal_nan=True) if v.dtype.kind == b[k].dtype.kind == "f" else (v == b[k]).all())]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    call, settings, logs, places = p.pick(STEPS)
    form = p.pick(["counts", "counts", "sp.csr_matrix(counts)"])
    if call.endswith("dendrogram"):
        form = "counts"  # sparse data is a known crash (tools target)
    seed, view, parts = p.int(0, 999), p.bool(), p.bool()
    lines = [f"rng = np.random.default_rng({seed})", "counts = (rng.negative_binomial(1, 0.2, (24, 16)) + 1).astype('float32')", *(["counts = np.log1p(counts)"] if logs else []),
             "obs = pd.DataFrame({'depth': rng.random(24), 'batch': pd.Categorical(['x', 'y'] * 12), 'group': pd.Categorical(list('aabbcc') * 4)}, index=[f'cell_{i}' for i in range(24)])",
             "var = pd.DataFrame(index=[f'gene_{i}' for i in range(16)])", f"expected = {call}(sc.AnnData({form}, obs=obs, var=var){settings}, out=True)",
             f"adata = sc.AnnData(rng.random((24, 16), dtype='float32'), obs=obs, var=var, layers={{'counts': {form}}})", *(["adata = adata[:, :]  # a view"] if view else [])]
    mode = p.pick(["use", "out"]) if places else "use"
    if mode == "use":
        place = "True"
    elif isinstance(places, str) or parts or call.endswith("cell_cycle"):  # the cell cycle scores need a place for each part
        place = repr(places)
    else:
        place = repr(next(iter(places.values())))
    last = f"found = {call}(adata{settings}, use='layers.counts', out={place})"
    harness.feature("destination", call, mode, form.split("(")[0], view)
    harness.code(*lines, last, "print(expected, found, adata)", imports=IMPORTS)
    space = {"np": np, "pd": pd, "sc": sc, "sp": sp}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    adata, want = space["adata"], flat(space["expected"])
    before = flat(adata)
    exec(last, space)  # noqa: S102 -- source from the line above
    after = flat(adata)
    name = call.split(".", 1)[1]
    if mode == "use":
        wrong = differ(want, flat(space["found"]))
    else:
        # one place names the others after its key; the first part of the result goes to the place itself
        named = eval(place)  # noqa: S307 -- a literal from STEPS
        named = named if isinstance(named, dict) else {next(iter(places)) if isinstance(places, dict) else "": named}
        wrong = []
        for part, where in named.items():
            slot = {k[len(where):]: v for k, v in after.items() if k == where or k.startswith(where + ".")}
            mine = {k[len("." + part) if part else 0:]: v for k, v in want.items() if not part or k == "." + part}
            wrong += [f"{where}{k}" for k in differ(mine, slot)] or ([] if slot else [where])
    harness.check(not wrong, f"{name} with {mode}= gives other values than from X with the result returned", check=f"destination: {name} {mode}", expected="the same values", got=wrong[:6], why=WHY)
    changed = differ(before, after)
    harness.check(not changed, f"{name} with use= and out= changes other parts of the object", check=f"destination: {name} side effect", expected="an object that keeps its other parts", got=changed[:6], why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(STEPS), per=8))
