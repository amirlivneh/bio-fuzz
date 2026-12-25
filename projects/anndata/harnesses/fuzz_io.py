#!/usr/bin/env python3
"""Fuzz anndata's file formats: what is written must come back unchanged.

Each input builds a random AnnData (dense, CSR, CSC or SciPy sparse-array data of many dtypes;
categorical, nullable, string, boolean and date columns; layers, obsm, varm, obsp, varp, nested
uns and raw) and picks one way to store it and read it back:

1. ``write_h5ad`` / ``read_h5ad`` over compression, ``as_dense``, ``compat`` profiles and
   string-to-categorical conversion; also reading back in backed mode and ``to_memory()``.
2. ``write_zarr`` / ``read_zarr`` in zarr format 2 and 3, with and without consolidated metadata
   and chunks.
3. ``write_elem`` / ``read_elem`` of each single element (matrix, DataFrame, dict) in HDF5 and zarr.
4. ``read_elem_lazy`` of matrices and ``read_lazy`` of whole objects, then ``to_memory()``.
5. A second write of the object read back gives the same object again (the format is stable).

The settings that change how files are written (``anndata.settings``) are fuzzed too. An object
anndata refuses to write with a message is skipped; anything else that differs after the round
trip is a finding: a researcher's saved data changed on disk.
"""

import contextlib
import os
import shutil
import tempfile
import warnings

from biofuzz import harness

harness.no_jit_when_fuzzing()
with harness.instrumented_imports("anndata"):
    import anndata as ad
    from anndata import io as adio
    from anndata import experimental as adx

import h5py  # noqa: E402
import zarr  # noqa: E402

import adgen  # noqa: E402

warnings.filterwarnings("ignore")
TMP = tempfile.mkdtemp(prefix="anndata-io-")


def _settings(p):
    s = {}
    if p.bool():
        s["remove_unused_categories"] = p.bool()
    if p.bool():
        s["allow_write_nullable_strings"] = p.pick([None, True, False])
    if p.bool():
        s["write_csr_csc_indices_with_min_possible_dtype"] = p.bool()
    if p.bool():
        s["use_sparse_array_on_read"] = p.bool()
    if p.bool():
        s["auto_shard_zarr_v3"] = p.pick([True, False, None])
    if p.bool():
        s["min_rows_for_chunked_h5_copy"] = p.pick([1, 2, 1000])
    return s


def _compat(p):
    # Built after the draw: versions without these classes can still run the inputs that do not use them.
    pick = p.pick([lambda: None, lambda: ad.WriteCompat.V0_13, lambda: ad.WriteCompat.V0_14, lambda: ad.WriteFeatures(0),
                   lambda: ad.WriteFeatures.ACCESSOR, lambda: ad.WriteFeatures.INDEXED_KEYS])
    return pick()


def _src(v):
    if type(v).__name__ in ("WriteCompat", "WriteFeatures"):
        return f"ad.{type(v).__name__}({v.value!r})"
    return repr(v)


def _check(before, after, how, strict_dtypes, check_uns=True):
    diffs = adgen.differences(before, after, check_uns=check_uns, strict_dtypes=strict_dtypes)
    harness.check(not diffs, f"{how} changes the data", check=f"{how} round trip",
                  expected="the object that was written", got="; ".join(diffs)[:1500],
                  why="A file that does not read back as it was written silently changes a researcher's data.")


def h5ad(p, adata, path):
    kw = {}
    comp = harness.setting("compression", p.pick([None, "gzip", "lzf"]), None)
    if comp:
        kw["compression"] = comp
        if comp == "gzip" and p.bool():
            kw["compression_opts"] = p.int(0, 9)
    convert = harness.setting("convert_strings_to_categoricals", p.bool(), True)
    kw["convert_strings_to_categoricals"] = convert
    if p.bool():
        kw["as_dense"] = [x for x in p.pick([("X",), ("raw/X",), ("X", "raw/X")]) if x != "raw/X" or adata.raw is not None]
    compat = harness.setting("compat", _compat(p), None)
    if compat is not None:
        kw["compat"] = compat
    shown = {k: (str(v) if k == "compat" else v) for k, v in kw.items()}
    harness.note("write_h5ad", shown)
    args = ", ".join(f"{k}={_src(v)}" for k, v in kw.items())
    harness.code(f"adata.write_h5ad({path!r}, {args})")
    with harness.rejects(strict=True) as r:
        adata.write_h5ad(path, **kw)
    if not r.ok:
        return
    mode = p.pick(["memory", "backed", "backed_r+"])
    harness.note("read", mode)
    if mode == "memory":
        harness.code(f"back = ad.read_h5ad({path!r})")
        back = ad.read_h5ad(path)
    else:
        harness.code(f"back = ad.read_h5ad({path!r}, backed={'r' if mode == 'backed' else 'r+'!r}).to_memory()")
        b = ad.read_h5ad(path, backed="r" if mode == "backed" else "r+")
        harness.check(b.isbacked, "read_h5ad(backed=...) returns an object that is not backed", check="backed flag")
        back = b.to_memory()
        b.file.close()
    _check(adata, back, "write_h5ad then read_h5ad", strict_dtypes=True)
    if p.bool():
        adata2 = back.copy()
        path2 = path + ".2.h5ad"
        adata2.write_h5ad(path2)
        _check(back, ad.read_h5ad(path2), "a second write_h5ad then read_h5ad", strict_dtypes=True)


def zarr_rt(p, adata, path):
    fmt = harness.setting("zarr format", p.pick([2, 3]), 3)
    kw = {"convert_strings_to_categoricals": harness.setting("convert_strings_to_categoricals", p.bool(), True)}
    if p.bool():
        kw["consolidate_metadata"] = p.bool()
    if p.bool() and adata.n_obs and adata.n_vars:
        kw["chunks"] = (p.int(1, max(adata.n_obs, 1)), p.int(1, max(adata.n_vars, 1)))
    compat = harness.setting("compat", _compat(p), None)
    if compat is not None:
        kw["compat"] = compat
    harness.note("write_zarr", {"zarr_write_format": fmt, **{k: str(v) for k, v in kw.items()}})
    harness.code(f"zarr.config.set({{'default_zarr_format': {fmt}}})", f"adata.write_zarr({path!r}, **{ {k: v for k, v in kw.items() if k != 'compat'}!r})",
                 f"back = ad.read_zarr({path!r})")
    with zarr.config.set({"default_zarr_format": fmt}), harness.rejects(strict=True) as r:
        adata.write_zarr(path, **kw)
    if not r.ok:
        return
    how = p.pick(["path", "group"])
    back = ad.read_zarr(path) if how == "path" else ad.read_zarr(zarr.open_group(path, mode="r"))
    _check(adata, back, f"write_zarr (format {fmt}) then read_zarr", strict_dtypes=True)


def elem(p, adata, path):
    store_kind = p.pick(["h5", "zarr"])
    choices = [("X", adata.X), ("obs", adata.obs), ("var", adata.var), ("uns", dict(adata.uns))]
    choices += [(f"layers/{k}", v) for k, v in adata.layers.items()] + [(f"obsm/{k}", v) for k, v in adata.obsm.items()]
    choices += [(f"obsp/{k}", v) for k, v in adata.obsp.items()]
    name, value = p.pick(choices)
    if value is None:
        return
    harness.note("element", f"{name} written alone with write_elem to {store_kind}")
    if store_kind == "h5":
        f = h5py.File(path, "w")
    else:
        f = zarr.open_group(path, mode="w")
    try:
        with harness.rejects(strict=True) as r:
            adio.write_elem(f, "elem", value)
        if not r.ok:
            return
        back = adio.read_elem(f["elem"])
        lazy = None
        if p.bool() and hasattr(value, "shape") and not hasattr(value, "columns"):
            with harness.rejects(ImportError, NotImplementedError):
                lazy = adx.read_elem_lazy(f["elem"])
        if hasattr(value, "columns"):
            diffs = adgen.frame_differences(value, back, name)
        elif isinstance(value, dict):
            diffs = adgen._uns_differences(value, back, name)
        else:
            diffs = [] if adgen.same_array(value, back) else [f"{adgen._dense(value).tolist()} became {adgen._dense(back).tolist()}"]
            if lazy is not None:
                got = lazy.compute() if hasattr(lazy, "compute") else lazy
                if not adgen.same_array(value, got):
                    diffs.append(f"read_elem_lazy: {adgen._dense(value).tolist()} became {adgen._dense(got).tolist()}")
        harness.check(not diffs, f"write_elem then read_elem changes {name.split('/')[0]}", check="write_elem round trip",
                      expected="the element that was written", got="; ".join(diffs)[:1500])
    finally:
        if store_kind == "h5":
            f.close()


def lazy(p, adata, path):
    fmt = p.pick(["h5ad", "zarr"])
    with harness.rejects(strict=True) as r:
        adata.write_h5ad(path + ".h5ad") if fmt == "h5ad" else adata.write_zarr(path + ".zarr")
    if not r.ok:
        return
    harness.note("read", f"experimental.read_lazy from {fmt}, then to_memory()")
    harness.code(f"back = ad.experimental.read_lazy({path + '.' + fmt!r}).to_memory()")
    with harness.rejects(ImportError):
        src = path + "." + fmt if fmt == "zarr" else h5py.File(path + ".h5ad", "r")
        lz = adx.read_lazy(src)
        if p.bool() and adata.n_obs:
            idx = sorted({p.int(0, adata.n_obs - 1) for _ in range(p.int(1, adata.n_obs))})
            harness.note("subset", idx)
            back, want = lz[idx].to_memory(), adata[idx].copy()
        else:
            back, want = lz.to_memory(), adata
        _check(want, back, "read_lazy then to_memory", strict_dtypes=False, check_uns=False)


MODES = [h5ad, zarr_rt, elem, lazy]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode.__name__)
    adata, lines = adgen.build(p)
    harness.code(*lines, imports=adgen.IMPORTS)
    harness.note("object", repr(adata))
    path = os.path.join(TMP, mode.__name__)
    for old in (path, path + ".2.h5ad", path + ".h5ad", path + ".zarr"):
        shutil.rmtree(old, ignore_errors=True) if os.path.isdir(old) else (os.path.exists(old) and os.remove(old))
    settings = _settings(p)
    if settings:
        harness.note("anndata.settings", settings)
        harness.code(f"ad.settings.override(**{settings!r}).__enter__()")
    with ad.settings.override(**settings) if settings else contextlib.nullcontext():
        mode(p, adata, path)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: adgen.seeds(len(MODES)))
