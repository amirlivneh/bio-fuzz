#!/usr/bin/env python3
"""Fuzz Scanpy's graph tools on a data set that holds two neighbor graphs.

An analysis often keeps several graphs, for example one before and one after batch correction, and chooses one with
``use="obsp.second"``. Checks:

1. Clusters, embeddings, diffusion maps, PAGA and graph statistics with ``use="obsp.second"`` equal those of a data set
   in which that graph is the only one.
2. Results written to a chosen place (``out=``) equal the ones at the usual place, which stays as it was.
3. Pseudotime from a chosen diffusion map equals pseudotime from the usual one.
"""

import inspect
import warnings

import numpy as np
import scgen
from scipy.sparse.csgraph import connected_components

from biofuzz import harness

harness.no_jit_when_fuzzing("scanpy")

with harness.instrumented_imports("scanpy"):
    import anndata as ad
    import scanpy as sc

sc.settings.verbosity = 0
WHY = "The result looks right, but describes another graph than the one that the user chose."


def data(seed: int, cells: int, groups: int) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    group = np.sort(np.arange(cells) % groups)
    x = rng.normal(size=(cells, 6))
    x[:, 0] += group * 3
    a = ad.AnnData(x.astype(np.float32))
    a.obs["group"] = np.array(list("abcd"))[group]
    a.obs["group"] = a.obs["group"].astype("category")
    a.uns["iroot"] = 0
    return a


def places(name):
    """(script of the call, how to run it, how to read the result) for one tool"""
    return {
        "leiden": ("sc.tl.leiden({a}, flavor='igraph', n_iterations=2, directed=False, rng=0, {o})", lambda a, **o: sc.tl.leiden(a, flavor="igraph", n_iterations=2, directed=False, rng=0, **o), "obs", "leiden"),
        "umap": ("sc.tl.umap({a}, maxiter=10, rng=0, {o})", lambda a, **o: sc.tl.umap(a, maxiter=10, rng=0, **o), "obsm", "X_umap"),
        "draw_graph": ("sc.tl.draw_graph({a}, layout='fr', rng=0, {o})", lambda a, **o: sc.tl.draw_graph(a, layout="fr", rng=0, **o), "obsm", "X_draw_graph_fr"),
        "diffmap": ("sc.tl.diffmap({a}, n_comps=5, rng=0, {o})", lambda a, **o: sc.tl.diffmap(a, n_comps=5, rng=0, **o), "obsm", "X_diffmap"),
        "paga": ("sc.tl.paga({a}, 'group', {o})", lambda a, **o: sc.tl.paga(a, "group", **o), "uns", "paga"),
        "morans_i": ("sc.metrics.morans_i({a}, {o})", lambda a, **o: sc.metrics.morans_i(a, **o), None, None),
        "gearys_c": ("sc.metrics.gearys_c({a}, {o})", lambda a, **o: sc.metrics.gearys_c(a, **o), None, None),
        "modularity": ("sc.metrics.modularity({a}, 'group', {o})", lambda a, **o: sc.metrics.modularity(a, "group", **o), None, None),
    }[name]


TOOLS = ["leiden", "umap", "draw_graph", "diffmap", "paga", "morans_i", "gearys_c", "modularity"]


def value(a, place, key):
    found = getattr(a, place)[key]
    if place == "uns":
        return np.concatenate([found["connectivities"].toarray(), found["connectivities_tree"].toarray()])
    return found.astype(str).to_numpy() if place == "obs" else np.asarray(found)


def equal(x, y) -> bool:
    x, y = np.asarray(x), np.asarray(y)
    return x.shape == y.shape and bool((x == y).all() if x.dtype.kind in "UO" else np.allclose(x, y, atol=1e-5))


def graphs(p):
    """(data set with two graphs, data set with only the second)"""
    seed, cells, groups = p.int(0, 65535), p.int(24, 60), p.int(2, 4)
    first, second = p.pick([(5, 12), (12, 5), (8, 15)])
    harness.code("def data():", f"    rng = np.random.default_rng({seed})", f"    group = np.sort(np.arange({cells}) % {groups})", f"    x = rng.normal(size=({cells}, 6))", "    x[:, 0] += group * 3", "    a = ad.AnnData(x.astype(np.float32))", "    a.obs['group'] = np.array(list('abcd'))[group]", "    a.obs['group'] = a.obs['group'].astype('category')", "    a.uns['iroot'] = 0", "    return a", "", "both, only = data(), data()", f"sc.pp.neighbors(both, n_neighbors={first}, use='X', rng=0)", f"sc.pp.neighbors(both, n_neighbors={second}, use='X', rng=0, out='obsp.second')", f"sc.pp.neighbors(only, n_neighbors={second}, use='X', rng=0)", imports=["import numpy as np", "import anndata as ad", "import scanpy as sc"])
    both, only = data(seed, cells, groups), data(seed, cells, groups)
    sc.pp.neighbors(both, n_neighbors=first, use="X", rng=0)
    before = both.obsp["connectivities"].copy()
    sc.pp.neighbors(both, n_neighbors=second, use="X", rng=0, out="obsp.second")
    sc.pp.neighbors(only, n_neighbors=second, use="X", rng=0)
    harness.check(abs(both.obsp["connectivities"] - before).max() == 0 and abs(both.obsp["second"] - only.obsp["connectivities"]).max() < 1e-6, "A second neighbor graph changes the first, or differs from the same graph alone", check="neighbors: second graph", why=WHY)
    return both, only


def choose(p):
    both, only = graphs(p)
    name = p.pick(TOOLS)
    script, run, place, key = places(name)
    harness.feature(name)
    if place is None:
        harness.code("found = np.atleast_1d(" + script.format(a="both", o="use='obsp.second'") + ").tolist()", "expected = np.atleast_1d(" + script.format(a="only", o="") + ")", "print(found, expected)")
        found, want = np.atleast_1d(run(both, use="obsp.second")), np.atleast_1d(run(only))
        harness.check(equal(found, want), f"{name} with a chosen graph differs from {name} of that graph alone", check=f"use: {name}", expected=want.tolist(), got=found.tolist(), why=WHY)
        return
    apart = p.bool()
    out = {"obs": "obs.mine", "obsm": "obsm.mine", "uns": "uns.mine"}[place]
    options = {"use": "obsp.second", **({"out": out} if apart else {})}
    show = {"obs": "np.asarray({a}.obs[{k!r}].astype(str)).tolist()", "obsm": "np.asarray({a}.obsm[{k!r}]).tolist()", "uns": "np.concatenate([{a}.uns[{k!r}]['connectivities'].toarray(), {a}.uns[{k!r}]['connectivities_tree'].toarray()]).tolist()"}[place]
    where = "mine" if apart else key
    if apart:  # the usual place holds the result of the first graph and must keep it
        harness.code(script.format(a="both", o=""))
        run(both)
        kept = value(both, place, key)
    harness.code(script.format(a="both", o=", ".join(f"{k}={v!r}" for k, v in options.items())), script.format(a="only", o=""), f"found = {show.format(a='both', k=where)}", f"expected = {show.format(a='only', k=key)}", "print(found, expected)")
    run(both, **options)
    run(only)
    found, want = value(both, place, where), value(only, place, key)
    harness.check(equal(found, want), f"{name} with a chosen graph differs from {name} of that graph alone", check=f"use: {name}", expected=want.tolist(), got=found.tolist(), why=WHY)
    if apart:
        harness.check(equal(value(both, place, key), kept), f"{name} with out= changes the result at the usual place", check=f"out: {name}", expected=kept.tolist(), got=value(both, place, key).tolist(), why=WHY)


def chained(p):
    """Steps that read the result of an earlier step"""
    both, only = graphs(p)
    kind = p.pick(["pseudotime", "branches", "umap from paga", "draw_graph from paga"])
    harness.feature(kind)
    if kind in ("pseudotime", "branches"):
        trial = only.copy()
        sc.tl.diffmap(trial, n_comps=6, rng=0)
        if connected_components(only.obsp["connectivities"])[0] > 1 or trial.uns["diffmap_evals"][1] > 0.999:
            return  # some eigenvalues are 1 up to rounding, and pseudotime divides by their distance from 1
        extra = {"n_branchings": 1, "min_group_size": 0.1} if kind == "branches" else {}
        shown = "".join(f", {k}={v}" for k, v in extra.items())
        harness.code("sc.tl.diffmap(both, n_comps=6, rng=0)", "sc.tl.diffmap(both, n_comps=6, rng=0, use='obsp.second', out='obsm.mine')", f"sc.tl.dpt(both, n_dcs=5, use='obsm.mine'{shown})", "sc.tl.diffmap(only, n_comps=6, rng=0)", f"sc.tl.dpt(only, n_dcs=5{shown})", "found = both.obs['dpt_pseudotime'].tolist()", "expected = only.obs['dpt_pseudotime'].tolist()", "print(found, expected)")
        sc.tl.diffmap(both, n_comps=6, rng=0)
        sc.tl.diffmap(both, n_comps=6, rng=0, use="obsp.second", out="obsm.mine")
        sc.tl.dpt(both, n_dcs=5, use="obsm.mine", **extra)
        sc.tl.diffmap(only, n_comps=6, rng=0)
        sc.tl.dpt(only, n_dcs=5, **extra)
        found, want = both.obs["dpt_pseudotime"].to_numpy(), only.obs["dpt_pseudotime"].to_numpy()
        harness.check(equal(found, want), "Pseudotime from a chosen diffusion map differs from the one of its graph alone", check="use: dpt", expected=want.tolist(), got=found.tolist(), why=WHY)
        if extra:
            found, want = both.obs["dpt_groups"].astype(str).to_numpy(), only.obs["dpt_groups"].astype(str).to_numpy()
            harness.check(equal(found, want), "Branches from a chosen diffusion map differ from the ones of its graph alone", check="use: dpt branches", expected=want.tolist(), got=found.tolist(), why=WHY)
        return
    place = np.random.default_rng(p.int(0, 99)).normal(size=(both.obs["group"].cat.categories.size, 2))
    tool, key = ("umap", "X_umap") if kind.startswith("umap") else ("draw_graph", "X_draw_graph_fr")
    call = {"umap": "sc.tl.umap({a}, maxiter=5, rng=0, init_pos={i}{o})", "draw_graph": "sc.tl.draw_graph({a}, layout='fr', rng=0, init_pos={i}{o})"}[tool]
    from anndata.acc import A

    harness.code("from anndata.acc import A", "sc.tl.paga(both, 'group')", "sc.tl.paga(both, 'group', use='obsp.second', out='uns.mine')", "sc.tl.paga(only, 'group')", f"both.uns['paga']['pos'] = np.zeros({place.shape})", f"both.uns['mine']['pos'] = only.uns['paga']['pos'] = np.array({place.tolist()})", call.format(a="both", i="A.uns['mine']", o=", use='obsp.second'"), call.format(a="only", i="'paga'", o=""), f"found = both.obsm[{key!r}].tolist()", f"expected = only.obsm[{key!r}].tolist()", "print(found, expected)")
    sc.tl.paga(both, "group")
    sc.tl.paga(both, "group", use="obsp.second", out="uns.mine")
    sc.tl.paga(only, "group")
    both.uns["paga"]["pos"] = np.zeros(place.shape)
    both.uns["mine"]["pos"] = only.uns["paga"]["pos"] = place
    if tool == "umap":
        sc.tl.umap(both, maxiter=5, rng=0, init_pos=A.uns["mine"], use="obsp.second")
        sc.tl.umap(only, maxiter=5, rng=0, init_pos="paga")
    else:
        sc.tl.draw_graph(both, layout="fr", rng=0, init_pos=A.uns["mine"], use="obsp.second")
        sc.tl.draw_graph(only, layout="fr", rng=0, init_pos="paga")
    found, want = both.obsm[key], only.obsm[key]
    harness.check(equal(found, want), f"{tool} from a chosen PAGA result differs from {tool} of that graph alone", check=f"init_pos: {tool}", expected=np.asarray(want).tolist(), got=np.asarray(found).tolist(), why=WHY)


MODES = [choose, choose, choose, chained]


def test_one_input(data: bytes) -> None:
    if "use" not in inspect.signature(sc.tl.leiden).parameters:
        raise harness.Skipped("this version chooses graphs by neighbors_key")
    p = harness.Params(data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p.pick(MODES)(p)


if __name__ == "__main__":
    scgen.warm_up(layout=True)
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
