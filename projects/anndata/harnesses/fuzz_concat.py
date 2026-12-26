#!/usr/bin/env python3
"""Fuzz ``anndata.concat`` and ``anndata.experimental.concat_on_disk``.

Each input builds two or three random AnnData objects whose cell and gene names overlap in
random ways, and concatenates them along either axis with fuzzed ``join``, ``merge``,
``uns_merge``, ``label``, ``keys``, ``index_unique``, ``fill_value`` and ``pairwise``. Checks:

1. Shape and names: the result has every cell of every input in order (with the key suffix when
   ``index_unique`` is set); inner join keeps the shared genes, outer join all of them.
2. Values: every entry of X and of each shared layer equals the entry of the input it came
   from, found by name; an entry the input did not have is ``fill_value``.
3. ``label`` holds each block's key; annotation values of each block are kept;
   ``merge="same"`` keeps only columns that agree in every input; ``merge="only"`` keeps only
   columns found in a single input; shared ``obsm`` rows follow their cells.
4. ``pairwise=True`` puts each input's ``obsp`` on the block diagonal.
5. Concatenating along ``var`` equals transposing, concatenating along ``obs`` and transposing.
6. ``concat_on_disk`` of the same inputs written to h5ad or zarr equals the in-memory result.
"""

import inspect
import os
import shutil
import tempfile
import warnings

import numpy as np
import pandas as pd

from biofuzz import harness

harness.no_jit_when_fuzzing()
with harness.instrumented_imports("anndata"):
    import anndata as ad
    from anndata.experimental import concat_on_disk

import adgen  # noqa: E402

warnings.filterwarnings("ignore")
TMP = tempfile.mkdtemp(prefix="anndata-concat-")


def axis_value(function, axis: str):
    """The axis as this version's function takes it: anndata before 0.11, which bisecting runs, only knows 0 and 1."""
    return axis if "obs" in str(inspect.signature(function)) else ("obs", "var").index(axis)


def _fail(what, diffs, why="Combining data sets is the first step of most studies; wrong values propagate into every result."):
    harness.check(not diffs, f"concat: {what}", check=f"concat {what}", expected="values of the inputs", got="; ".join(diffs)[:1500], why=why)


def check_values(adatas, keys, out, kw):
    """Every entry of X and shared layers equals the input's entry; missing ones are fill_value."""
    unique = kw.get("index_unique")
    sep_names = []
    for a, k in zip(adatas, keys):
        sep_names += [f"{n}{unique}{k}" if unique is not None else n for n in a.obs_names]
    diffs = []
    if list(out.obs_names) != sep_names:
        diffs.append(f"obs_names {list(out.obs_names)!r}, expected {sep_names!r}")
    var_sets = [list(a.var_names) for a in adatas]
    if kw.get("join", "inner") == "inner":
        want_vars = set(var_sets[0]).intersection(*var_sets[1:])
    else:
        want_vars = set().union(*var_sets)
    if set(out.var_names) != want_vars:
        diffs.append(f"var_names {sorted(out.var_names)!r}, expected {sorted(want_vars)!r}")
    _fail("names", diffs)
    if any(len(set(v)) != len(v) for v in var_sets) or len(set(out.var_names)) != out.n_vars:
        return  # duplicated gene names: lookups by name are ambiguous
    layer_keys = [None] if all(a.X is not None for a in adatas) else []
    shared = set.intersection(*[{k for k in a.layers.keys() if k is not None} for a in adatas])
    layer_keys += sorted(shared)
    row = 0
    for a, k in zip(adatas, keys):
        pos = {n: j for j, n in enumerate(a.var_names)}
        for lk in layer_keys:
            src = adgen._dense(a.X if lk is None else a.layers[lk])
            got_m = out.X if lk is None else (out.layers[lk] if lk in out.layers else None)
            if got_m is None:
                diffs.append(f"layer {lk!r} shared by every input is missing")
                continue
            got = adgen._dense(got_m)[row: row + a.n_obs]
            for jj, name in enumerate(out.var_names):
                if name in pos:
                    if not adgen.same_array(src[:, pos[name]].astype(np.float64), got[:, jj].astype(np.float64)):
                        diffs.append(f"{'X' if lk is None else lk}: block {k!r} gene {name!r} is {got[:, jj].tolist()}, input has {src[:, pos[name]].tolist()}")
                elif "fill_value" in kw and a.n_obs:
                    fv = kw["fill_value"]
                    col = got[:, jj].astype(np.float64)
                    if not np.all((col == fv) | (np.isnan(col) & (fv != fv))):
                        diffs.append(f"{'X' if lk is None else lk}: block {k!r} gene {name!r} that the input lacks is {col.tolist()}, not fill_value={fv!r}")
        for ok in set(a.obsm.keys()) & set(out.obsm.keys()):
            src, got = a.obsm[ok], out.obsm[ok]
            if isinstance(src, pd.DataFrame) or isinstance(got, pd.DataFrame):
                continue
            g = adgen._dense(got)[row: row + a.n_obs]
            s = adgen._dense(src)
            if g.shape == s.shape and not adgen.same_array(s, g):
                diffs.append(f"obsm[{ok!r}] rows of block {k!r} are {g.tolist()}, input has {s.tolist()}")
        for c in a.obs.columns:
            if c in out.obs.columns and c != kw.get("label"):
                want = adgen._norm_col(a.obs[c])
                got = adgen._norm_col(out.obs[c].iloc[row: row + a.n_obs])
                if [str(x) for x in want] != [str(x) for x in got]:
                    diffs.append(f"obs[{c!r}] of block {k!r} is {got!r}, input has {want!r}")
        row += a.n_obs
    _fail("values", diffs[:6])


def check_merge(adatas, out, merge):
    if merge not in ("same", "only"):
        return
    diffs = []
    for c in out.var.columns:
        holders = [a for a in adatas if c in a.var.columns]
        if merge == "only" and len(holders) != 1:
            diffs.append(f"merge='only' kept var column {c!r} found in {len(holders)} inputs")
        if merge == "same":
            for name in out.var_names:
                vals = {str(adgen._norm_col(a.var.loc[[name], c])[0]) for a in holders if name in a.var_names and a.var_names.is_unique}
                if len(vals) > 1:
                    diffs.append(f"merge='same' kept var column {c!r} although gene {name!r} has values {sorted(vals)}")
                    break
    _fail(f"merge={merge!r}", diffs)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    count = p.int(2, 3)
    adatas, keys = [], []
    for i in range(count):
        a, lines = adgen.build(p, max_obs=6, max_vars=6, allow_raw=False)
        adatas.append(a)
        harness.code(*lines, f"a{i} = adata", imports=adgen.IMPORTS)
        keys.append(p.pick(["a", "b", "c", "0", "1", "x"]) + str(i))
    for i, a in enumerate(adatas):
        harness.note(f"input {i}", repr(a))
    axis = harness.setting("axis", p.pick(["obs", "var"]), "obs")
    kw = {}
    kw["join"] = harness.setting("join", p.pick(["inner", "outer"]), "inner")
    if p.bool():
        kw["merge"] = p.pick([None, "same", "unique", "first", "only"])
    if p.bool():
        kw["uns_merge"] = p.pick([None, "same", "unique", "first", "only"])
    if p.bool():
        kw["label"] = p.pick(["batch", "dataset", "x"])
    if p.bool():
        kw["keys"] = keys
    if p.bool():
        kw["index_unique"] = p.pick(["-", "_", ""])
    if p.bool():
        kw["fill_value"] = p.pick([0, -1, np.nan, 7])
    if p.bool():
        kw["pairwise"] = p.bool()
    used_keys = kw.get("keys") or [str(i) for i in range(count)]
    harness.note("concat", {"axis": axis, **kw})
    harness.code(f"out = ad.concat([{', '.join(f'a{i}' for i in range(count))}], axis={axis!r}, " +
                 ", ".join(f"{k}={v!r}".replace("nan", "np.nan") for k, v in kw.items()) + ")")
    with harness.rejects(strict=True) as r:
        out = ad.concat(adatas, axis=axis_value(ad.concat, axis), **kw)
    if not r.ok:
        return
    if axis == "obs":
        check_values(adatas, used_keys, out, kw)
        check_merge(adatas, out, kw.get("merge"))
        if kw.get("label"):
            want = [k for a, k in zip(adatas, used_keys) for _ in range(a.n_obs)]
            got = [str(x) for x in out.obs[kw["label"]]]
            _fail("label", [] if got == [str(x) for x in want] else [f"label column {got!r}, expected {want!r}"])
        if kw.get("pairwise"):
            for key in set.intersection(*[set(a.obsp.keys()) for a in adatas]):
                got = adgen._dense(out.obsp[key])
                row, diffs = 0, []
                for a in adatas:
                    blk = got[row: row + a.n_obs, row: row + a.n_obs]
                    if not adgen.same_array(adgen._dense(a.obsp[key]).astype(np.float64), blk.astype(np.float64)):
                        diffs.append(f"obsp[{key!r}] block {blk.tolist()} != input {adgen._dense(a.obsp[key]).tolist()}")
                    off = np.delete(got[row: row + a.n_obs], np.s_[row: row + a.n_obs], axis=1)
                    if off.size and np.any(off.astype(np.float64)[~np.isnan(off.astype(np.float64))] != 0):
                        diffs.append(f"obsp[{key!r}] has values outside the diagonal block of an input")
                    row += a.n_obs
                _fail("pairwise", diffs)
    mode = p.pick(["none", "transpose", "on_disk"])
    harness.feature("then", mode)
    if mode == "transpose" and not any(a.raw is not None for a in adatas):
        flipped = "var" if axis == "obs" else "obs"
        with harness.rejects(strict=True) as r2:
            other = ad.concat([a.T for a in adatas], axis=axis_value(ad.concat, flipped), **kw).T
        if r2.ok:
            harness.code(f"other = ad.concat([a.T for a in [...]], axis={flipped!r}, ...).T")
            diffs = adgen.differences(out, other, check_raw=False, strict_dtypes=False)
            _fail(f"along {axis} differs from transposing, concatenating along {flipped} and transposing back", diffs)
    elif mode == "on_disk":
        fmt = p.pick(["h5ad", "zarr"])
        paths = []
        shutil.rmtree(TMP, ignore_errors=True)
        os.makedirs(TMP)
        named = ", ".join(f"'in{i}.{fmt}'" for i in range(count))
        harness.code(*[f"a{i}.write_{fmt}('in{i}.{fmt}')" for i in range(count)],
                     f"concat_on_disk([{named}], 'out.{fmt}', axis={axis!r}, " + ", ".join(f"{k}={v!r}".replace("nan", "np.nan") for k, v in kw.items()) + ")",
                     imports=["from anndata.experimental import concat_on_disk"])
        with harness.rejects(strict=True) as r2:
            for i, a in enumerate(adatas):
                path = os.path.join(TMP, f"in{i}.{fmt}")
                a.write_h5ad(path) if fmt == "h5ad" else a.write_zarr(path)
                paths.append(path)
            out_path = os.path.join(TMP, f"out.{fmt}")
            disk_kw = dict(kw)
            concat_on_disk(paths, out_path, axis=axis_value(concat_on_disk, axis), **disk_kw)
        if not r2.ok:
            return
        harness.code(f"back = ad.read_{fmt}('out.{fmt}')")
        back = ad.read_h5ad(out_path) if fmt == "h5ad" else ad.read_zarr(out_path)
        diffs = adgen.differences(out, back, check_uns=False, check_raw=False, strict_dtypes=False)
        _fail("on disk differs from in memory", diffs)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
