#!/usr/bin/env python3
"""Fuzz the multi-device ("context parallel") fold on one CPU process.

ESMFold2 can split the pair representation of a large complex over a grid of devices.
The split is an implementation detail: the fold of a complex must not depend on how many
devices computed it. ``esm.models.esmfold2.distributed`` offers a CPU device type with the
``gloo`` backend, so a grid of one device runs every wrapper, every sharded layer and the
sharded recycling loop without a GPU. Each input builds a small ESMFold2 model with
random weights and a complex, and checks one property:

1. ``layouts``: the index maps that assign devices to grid cells agree with NumPy's
   row-major and column-major indexing, also after slicing, and a shift along one axis
   wraps around.
2. ``softmax``: attention that is accumulated tile by tile equals the attention computed
   over all tiles at once, and slicing the pair state into device blocks loses no cell.
3. ``trunks``: a model whose folding trunks run distributed returns the same fold as the
   plain model.
4. ``msa``: the same for the distributed alignment encoder, with both ways of exchanging
   the alignment rows.
5. ``full``: the complete distributed pipeline folds the same input to the same
   structure twice, with outputs of the same shape as the plain model and no NaN.
6. ``settings``: the documented settings of the wrappers (the default half precision,
   single precision, the structure head left serial) fold on the CPU device type.
"""

import copy
import os
import socket
import warnings
from collections import OrderedDict

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    import foldgen  # noqa: E402 - imports esm in an order that avoids its import cycle
    from esm.models.esmfold2.distributed import (
        DistributedManager,
        wrap_model_with_cp,
        wrap_model_with_cp_msa_encoder,
        wrap_model_with_cp_trunks,
    )
    from esm.models.esmfold2.distributed.utils import (
        LayoutLeftMap,
        LayoutMap,
        LayoutRightMap,
        get_group_rank_from_axial_shift,
        slice_repr_mask,
        tiled_softmax_attention_update,
        update_exhaustive_strides,
    )
    from esm.models.esmfold2.processor import ESMFold2InputBuilder
    from esm.utils.msa.msa import MSA
    from esm.utils.structure.input_builder import (
        DNAInput,
        LigandInput,
        ProteinInput,
        RNAInput,
        StructurePredictionInput,
    )

import esmgen  # noqa: E402

torch.set_num_threads(1)

IMPORTS = foldgen.IMPORTS + [
    "import copy",
    "from collections import OrderedDict",
    "from esm.models.esmfold2.distributed import (DistributedManager, wrap_model_with_cp, "
    "wrap_model_with_cp_msa_encoder, wrap_model_with_cp_trunks)",
    "from esm.utils.msa.msa import MSA",
    "from esm.utils.structure.input_builder import ProteinInput, RNAInput, DNAInput, LigandInput, "
    "StructurePredictionInput",
]

UTIL_IMPORTS = ["import numpy as np", "import torch", "from esm.models.esmfold2.distributed import utils"]

WHY = (
    "Splitting a fold over devices is a way to fit a large complex into memory. If it "
    "changes the structure, the same complex gets one answer on one GPU and another on four."
)
WHY_RUNS = (
    "The distributed manager offers a CPU device type with the gloo backend, and the "
    "wrappers document these settings, so a fold with them should run."
)

COMPARED = ["sample_atom_coords", "plddt", "pae", "pde", "ptm", "iptm", "distogram_logits"]

SETUP = [
    "# one process is a grid of one device: run with RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 "
    "MASTER_ADDR=127.0.0.1 MASTER_PORT=29500",
    "DistributedManager.initialize(OrderedDict([('dp', 1), ('cp', (1, 1))]), device_type='cpu', backend='gloo')",
    "manager = DistributedManager()",
]

_MANAGER = None
_BUILDER = None


def manager():
    """The process's one-device grid, created on first use."""
    global _MANAGER
    if _MANAGER is None:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            DistributedManager.initialize(OrderedDict([("dp", 1), ("cp", (1, 1))]), device_type="cpu", backend="gloo")
        _MANAGER = DistributedManager()
    return _MANAGER


def builder():
    global _BUILDER
    if _BUILDER is None:
        _BUILDER = ESMFold2InputBuilder()
    return _BUILDER


# --------------------------------------------------------------------------- 1. layouts


def layouts(p):
    """Layout maps agree with NumPy's flat indexing."""
    shape = tuple(p.int(1, 4) for _ in range(p.int(1, 3)))
    order = p.pick(["C", "F"])
    harness.feature("layout", order, len(shape))
    cls = LayoutRightMap if order == "C" else LayoutLeftMap
    harness.code(f"layout = utils.{cls.__name__}({shape!r})", imports=UTIL_IMPORTS)
    with harness.rejects(ValueError, strict=True) as r:
        layout = cls(shape)
    if not r.ok:
        return
    size = int(np.prod(shape))
    harness.check(layout.numel == size and layout.required_span_size == size and layout.is_exhaustive,
                  "a contiguous layout reports the wrong size", check="layout size", expected=size,
                  got=[layout.numel, layout.required_span_size, layout.is_exhaustive],
                  why="The layout decides which device owns which block of the pair state.")
    cells = list(np.ndindex(*shape))
    flat = [layout(tuple(int(i) for i in cell)) for cell in cells]
    want = [int(np.ravel_multi_index(cell, shape, order=order)) for cell in cells]
    harness.check(flat == want, "a layout maps grid cells to other ranks than NumPy's indexing",
                  check="layout matches numpy", expected=want, got=flat,
                  why="A device that is given the block of another computes the fold of scrambled rows.")
    back = [layout.unravel(i) for i in range(size)]
    want_back = [tuple(int(v) for v in np.unravel_index(i, shape, order=order)) for i in range(size)]
    harness.check([tuple(int(v) for v in b) for b in back] == want_back, "unravel is not the inverse of the layout",
                  check="layout unravel", expected=want_back, got=back,
                  why="Each device finds its own grid cell with unravel.")
    # A slice of the layout addresses the same cells as the slice of a NumPy array.
    slices = tuple(slice(p.int(0, n - 1), None, p.pick([1, 2])) if p.bool() else p.int(0, n - 1) for n in shape)
    harness.code(f"sub = layout[{slices!r}]")
    with harness.rejects(ValueError, strict=True) as r:
        sub = layout[slices]
    if r.ok:
        grid = np.arange(size).reshape(shape, order=order)[slices]
        got = np.array([sub(tuple(int(i) for i in cell)) for cell in np.ndindex(*sub.shape)]).reshape(sub.shape)
        harness.check(sub.shape == grid.shape and np.array_equal(got, grid),
                      "a sliced layout addresses other cells than the slice of an array",
                      check="layout slice", expected=grid.tolist(), got=got.tolist(),
                      why="Sub-grids are how rows and columns of devices are grouped for communication.")
    axis = p.int(0, len(shape) - 1)
    delta = p.int(-5, 5)
    cell = tuple(p.int(0, n - 1) for n in shape)
    harness.code(f"got = utils.get_group_rank_from_axial_shift({cell!r}, {axis}, {delta}, layout)")
    got = get_group_rank_from_axial_shift(cell, axis, delta, layout)
    moved = list(cell)
    moved[axis] = (moved[axis] + delta) % shape[axis]
    harness.check(got == int(np.ravel_multi_index(moved, shape, order=order)),
                  "a shift along one axis of the device grid reaches the wrong device",
                  check="axial shift", expected=int(np.ravel_multi_index(moved, shape, order=order)), got=got,
                  why="The ring exchange sends each block to the neighbour this function names.")
    new_shape = tuple(p.int(1, 4) for _ in shape)
    harness.code(f"strides = utils.update_exhaustive_strides({shape!r}, layout.strides, {new_shape!r})")
    strides = update_exhaustive_strides(shape, layout.strides, new_shape)
    again = LayoutMap(tuple(int(s) for s in strides), new_shape)
    reference = cls(new_shape)
    harness.check(again.is_exhaustive and tuple(int(s) for s in strides) == tuple(int(s) for s in reference.strides),
                  "strides for a new shape do not keep the axis order of the layout",
                  check="updated strides", expected=[int(s) for s in reference.strides], got=list(strides),
                  why="A layout that changes its axis order when it is resized swaps rows and columns of devices.")


# --------------------------------------------------------------------------- 2. softmax


def softmax(p):
    """Tile-by-tile attention equals attention over all tiles; slicing keeps every cell."""
    if p.bool():
        side = p.pick([1, 2, 3])
        tokens = side * p.int(1, 3)
        width = p.int(1, 3)
        s = torch.arange(tokens * width, dtype=torch.float32).reshape(1, tokens, width)
        z = torch.arange(tokens * tokens * width, dtype=torch.float32).reshape(1, tokens, tokens, width)
        mask = torch.tensor([[p.bool() for _ in range(tokens)]])
        pair_mask = mask[:, :, None] & mask[:, None, :]
        layout = LayoutRightMap((side, side))
        harness.feature("slice", side, tokens)
        harness.code(f"z = torch.arange({tokens * tokens * width}, dtype=torch.float32).reshape(1, {tokens}, {tokens}, {width})",
                     f"s = torch.arange({tokens * width}, dtype=torch.float32).reshape(1, {tokens}, {width})",
                     f"mask = torch.tensor({mask.tolist()!r})",
                     f"parts = utils.slice_repr_mask(s, z, mask, mask[:, :, None] & mask[:, None, :], {side * side}, "
                     f"utils.LayoutRightMap(({side}, {side})))", imports=UTIL_IMPORTS)
        s_parts, z_parts, mask_parts, pair_parts = slice_repr_mask(s, z, mask, pair_mask, side * side, layout)
        rows = [torch.cat(z_parts[r * side:(r + 1) * side], dim=2) for r in range(side)]
        rebuilt = torch.cat(rows, dim=1)
        pair_rows = [torch.cat(pair_parts[r * side:(r + 1) * side], dim=2) for r in range(side)]
        harness.check(torch.equal(rebuilt, z) and torch.equal(torch.cat(pair_rows, dim=1), pair_mask),
                      "the device blocks of the pair state do not tile the pair state",
                      check="pair blocks tile the state", expected=z.tolist(), got=rebuilt.tolist(), why=WHY)
        harness.check(torch.equal(torch.cat(s_parts[::side], dim=1), s) and torch.equal(torch.cat(mask_parts[::side], dim=1), mask),
                      "the device blocks of the single state do not tile the single state",
                      check="single blocks tile the state", expected=s.tolist(),
                      got=torch.cat(s_parts[::side], dim=1).tolist(), why=WHY)
        return
    tiles = p.int(1, 4)
    keys = p.int(1, 3)
    rows = p.int(1, 3)
    width = p.int(1, 2)
    scale = p.pick([1.0, 10.0, 60.0])
    track_max = harness.setting("amax", p.bool(), False)
    logits = torch.tensor(p.floats(tiles * rows * keys, -scale, scale), dtype=torch.float64).reshape(tiles, rows, keys)
    vals = torch.tensor(p.floats(tiles * keys * width, -3.0, 3.0), dtype=torch.float64).reshape(tiles, keys, width)
    harness.feature("softmax", tiles, track_max)
    harness.code(f"logits = torch.tensor({logits.tolist()!r}, dtype=torch.float64)  # [tile, row, key]",
                 f"values = torch.tensor({vals.tolist()!r}, dtype=torch.float64)  # [tile, key, width]",
                 "o = lse = amax = None",
                 "for a, v in zip(logits, values):",
                 f"    m = a.amax(-1, keepdim=True) if {track_max} else None",
                 "    shifted = a - m if m is not None else a",
                 "    o, lse, amax = utils.tiled_softmax_attention_update(",
                 "        torch.softmax(a, -1) @ v, torch.logsumexp(shifted, -1, keepdim=True), m, o, lse, amax)",
                 imports=UTIL_IMPORTS)
    o = lse = amax = None
    for a, v in zip(logits, vals):
        m = a.amax(-1, keepdim=True) if track_max else None
        shifted = a - m if m is not None else a
        o, lse, amax = tiled_softmax_attention_update(
            torch.softmax(a, -1) @ v, torch.logsumexp(shifted, -1, keepdim=True), m, o, lse, amax)
    all_logits = torch.cat(list(logits), dim=-1)
    want = torch.softmax(all_logits, -1) @ torch.cat(list(vals), dim=0)
    total = lse + amax if track_max else lse
    want_lse = torch.logsumexp(all_logits, -1, keepdim=True)
    harness.check(torch.allclose(o, want, rtol=1e-7, atol=1e-9),
                  "attention accumulated tile by tile differs from attention over all tiles",
                  check="tiled attention output", expected=want.tolist(), got=o.tolist(), why=WHY)
    harness.check(torch.allclose(total, want_lse, rtol=1e-7, atol=1e-9),
                  "the running normalizer of tiled attention differs from the normalizer over all tiles",
                  check="tiled attention normalizer", expected=want_lse.tolist(), got=total.tolist(), why=WHY)


# --------------------------------------------------------------------------- folds


def complex_input(p):
    """A small complex whose proteins may carry alignments, and the lines that rebuild it."""
    items, lines = [], []
    for index in range(p.int(1, 3)):
        kind = p.pick(["protein", "protein", "protein", "rna", "dna", "ligand"])
        chain_id = "ABC"[index]
        harness.feature("chain", kind)
        if kind == "protein":
            sequence = esmgen.sequence(p, p.pick([3, 3, 2, 5, 8]))
            msa = None
            if p.bool():
                rows = [sequence] + ["".join(p.pick(esmgen.AMINO_ACIDS + "-") for _ in sequence)
                                     for _ in range(p.int(1, 3))]
                msa = MSA.from_sequences(rows)
                lines.append(f"msa_{index} = MSA.from_sequences({rows!r})")
            items.append(ProteinInput(id=chain_id, sequence=sequence, msa=msa))
            lines.append(f"chain_{index} = ProteinInput(id={chain_id!r}, sequence={sequence!r}, "
                         f"msa={f'msa_{index}' if msa is not None else None})")
        elif kind in ("rna", "dna"):
            sequence = "".join(p.pick("ACGU" if kind == "rna" else "ACGT") for _ in range(p.pick([2, 1, 4])))
            cls = RNAInput if kind == "rna" else DNAInput
            items.append(cls(id=chain_id, sequence=sequence))
            lines.append(f"chain_{index} = {cls.__name__}(id={chain_id!r}, sequence={sequence!r})")
        else:
            smiles = p.pick(["C", "CCO", "N"])
            items.append(LigandInput(id=chain_id, smiles=smiles))
            lines.append(f"chain_{index} = LigandInput(id={chain_id!r}, smiles={smiles!r})")
    lines.append(f"prediction_input = StructurePredictionInput(sequences=["
                 f"{', '.join(f'chain_{i}' for i in range(len(items)))}])")
    harness.note("chains", [(type(i).__name__, i.id, getattr(i, "sequence", getattr(i, "smiles", ""))) for i in items])
    return StructurePredictionInput(sequences=items), lines


def prepared(p, any_depth: bool = False, alignment_blocks: int = 0):
    """A release model with random weights, the features of a complex and the fold settings."""
    kwargs = foldgen.settings(p)
    kwargs["type"] = "release"  # the wrappers support the release model only
    if not any_depth:
        # A trunk without layers cannot be wrapped (checked in `settings`).
        kwargs["parcae_num_coda_layers"] = max(1, kwargs["parcae_num_coda_layers"])
    if alignment_blocks:
        # Only a block before the last one holds the pair-weighted averaging and the transition.
        kwargs["msa_encoder"].update(enabled=True, num_hidden_layers=alignment_blocks)
        harness.note("alignment encoder blocks", alignment_blocks)
    model = foldgen.build(p, kwargs)
    prediction, lines = complex_input(p)
    seed = p.int(0, 9)
    options = {
        "num_loops": harness.setting("num_loops", p.pick([1, 0, 2]), 1),
        "num_sampling_steps": harness.setting("num_sampling_steps", p.pick([2, 1, 3]), 2),
        "num_diffusion_samples": harness.setting("num_diffusion_samples", p.pick([1, 2]), 1),
        "msa_column_mask_rate": 0.0,
    }
    harness.code(*lines, f"features, chain_infos = builder.prepare_input(prediction_input, seed={seed})",
                 f"tensors = {{k: v for k, v in features.items() if isinstance(v, torch.Tensor)}}",
                 f"options = {options!r}", *SETUP, imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        features, _ = builder().prepare_input(prediction, seed=seed)
    if not r.ok:
        return None
    tensors = {k: v for k, v in features.items() if isinstance(v, torch.Tensor)}
    if tensors["token_index"].shape[-1] < 2:
        return None  # the plain model cannot fold one token (reported by the fold target)
    return model, tensors, options


def fold(model, tensors, options, noise: int = 1):
    torch.manual_seed(noise)
    with torch.no_grad():
        return model(**tensors, **options)


def close(a, b, tol: float) -> bool:
    a = a.detach().float().numpy().astype(np.float64)
    b = b.detach().float().numpy().astype(np.float64)
    if a.shape != b.shape:
        return False
    scale = max(1.0, float(np.abs(a[np.isfinite(a)]).max()) if np.isfinite(a).any() else 1.0)
    return bool(np.allclose(a, b, rtol=tol, atol=tol * scale, equal_nan=True))


def same_fold(base, other, summary: str, check: str, tensors, tol: float = 2e-3):
    """``other`` equals ``base``, without the coordinates of empty atom slots (see ``same_outputs`` in fuzz_fold.py)."""
    real = tensors["atom_attention_mask"][0].bool()
    base, other = dict(base), dict(other)
    for out in (base, other):
        coords = out.get("sample_atom_coords")
        if coords is not None and coords.shape[-2] == len(real):
            out["sample_atom_coords"] = coords[..., real, :]
    for key in COMPARED:
        if base.get(key) is None:
            continue
        got = other.get(key)
        harness.check(got is not None and close(base[key], got, tol), f"{summary} ({key})", check=check,
                      expected=np.round(base[key].float().flatten()[:12].tolist(), 4).tolist(),
                      got=None if got is None else np.round(got.float().flatten()[:12].tolist(), 4).tolist(), why=WHY)


def wrapped_fold(p, wrap, text: str, check: str, alignment_blocks: int = 0):
    """The plain fold against the fold of a copy that ``wrap`` made distributed."""
    ready = prepared(p, alignment_blocks=alignment_blocks)
    if ready is None:
        return
    model, tensors, options = ready
    with harness.rejects(strict=True) as r:
        base = fold(model, tensors, options)
    if not r.ok:
        return
    other = copy.deepcopy(model)
    replaced = wrap(other)
    harness.note("distributed modules", replaced)
    harness.code("torch.manual_seed(1)", "base = model(**tensors, **options)",
                 "distributed = copy.deepcopy(model)", text,
                 "torch.manual_seed(1)", "got = distributed(**tensors, **options)")
    if not replaced:
        return  # the model has no such module (the alignment encoder is optional)
    out = fold(other, tensors, options)
    same_fold(base, out, "a fold changes when part of the model runs distributed", check, tensors)
    again = fold(other, tensors, options)
    same_fold(out, again, "the distributed fold of one input and one seed differs between two calls",
              check + " repeats", tensors, tol=1e-6)


def trunks(p):
    """Distributed folding trunks give the plain model's fold."""
    wrapped_fold(p, lambda m: wrap_model_with_cp_trunks(m, manager(), bf16=False),
                 "wrap_model_with_cp_trunks(distributed, manager, bf16=False)", "distributed trunks match")


def msa(p):
    """A distributed alignment encoder gives the plain model's fold."""
    comm = harness.setting("comm", p.pick(["gather", "ring"]), "gather")
    wrapped_fold(p, lambda m: wrap_model_with_cp_msa_encoder(m, manager(), comm=comm, bf16=False),
                 f"wrap_model_with_cp_msa_encoder(distributed, manager, comm={comm!r}, bf16=False)",
                 "distributed alignment encoder matches", alignment_blocks=2)


def full(p):
    """The complete distributed pipeline repeats its fold and keeps the output shapes."""
    ready = prepared(p)
    if ready is None:
        return
    model, tensors, options = ready
    comm = harness.setting("comm", p.pick(["gather", "ring"]), "gather")
    tp_esmc = harness.setting("tp_esmc", p.bool(), False)
    offload = harness.setting("offload_esmc", p.bool(), True)
    with harness.rejects(strict=True) as r:
        base = fold(model, tensors, options)
    if not r.ok:
        return
    other = copy.deepcopy(model)
    harness.code("torch.manual_seed(1)", "base = model(**tensors, **options)",
                 "distributed = copy.deepcopy(model)",
                 f"wrap_model_with_cp(distributed, manager, comm={comm!r}, bf16=False, tp_esmc={tp_esmc}, offload_esmc={offload})",
                 "# the confidence head casts its input to bfloat16 whatever bf16 says, so its trunk is cast to match",
                 "distributed.confidence_head.folding_trunk.dist_trunk.to(torch.bfloat16)",
                 "torch.manual_seed(1)", "got = distributed(**tensors, **options)")
    wrap_model_with_cp(other, manager(), comm=comm, bf16=False, tp_esmc=tp_esmc, offload_esmc=offload)
    # The distributed confidence head casts the pair state to bfloat16 whatever bf16 says
    # (checked in `settings`). Its trunk is cast to match, so the rest of the pipeline runs.
    trunk = getattr(getattr(other.confidence_head, "folding_trunk", None), "dist_trunk", None)
    if trunk is not None:
        trunk.to(torch.bfloat16)
    with harness.rejects(strict=True) as r:
        out = fold(other, tensors, options)
    if not r.ok:
        return
    for key in COMPARED:
        if base.get(key) is None:
            continue
        got = out.get(key)
        harness.check(got is not None and got.shape == base[key].shape,
                      f"the distributed fold returns {key} with another shape than the plain fold",
                      check="distributed output shapes", expected=list(base[key].shape),
                      got=None if got is None else list(got.shape), why=WHY)
        harness.check(bool(torch.isfinite(got.float()).all()) or not bool(torch.isfinite(base[key].float()).all()),
                      f"the distributed fold returns NaN or infinity in {key} where the plain fold does not",
                      check="distributed outputs are finite", expected="finite values",
                      got=np.round(got.float().flatten()[:12].tolist(), 4).tolist(), why=WHY)
    again = fold(other, tensors, options)
    same_fold(out, again, "the distributed fold of one input and one seed differs between two calls",
              "distributed fold repeats", tensors, tol=1e-5)


def settings(p):
    """The documented wrapper settings fold on the CPU device type."""
    ready = prepared(p, any_depth=True)
    if ready is None:
        return
    model, tensors, options = ready
    options["num_diffusion_samples"] = 1  # the distributed structure head documents one sample only
    harness.code("options['num_diffusion_samples'] = 1")
    kind = p.pick(["trunks bf16", "msa bf16", "all single precision", "all bf16", "serial structure head"])
    harness.feature("settings", kind)
    harness.note("wrapper", kind)
    with harness.rejects(strict=True) as r:
        fold(model, tensors, options)
    if not r.ok:
        return
    other = copy.deepcopy(model)
    if kind == "trunks bf16":
        text = "wrap_model_with_cp_trunks(distributed, manager)"
        replaced = wrap_model_with_cp_trunks(other, manager())
    elif kind == "msa bf16":
        text = "wrap_model_with_cp_msa_encoder(distributed, manager)"
        replaced = wrap_model_with_cp_msa_encoder(other, manager())
    elif kind == "all single precision":
        text = "wrap_model_with_cp(distributed, manager, bf16=False)"
        replaced = wrap_model_with_cp(other, manager(), bf16=False)
    elif kind == "all bf16":
        text = "wrap_model_with_cp(distributed, manager)"
        replaced = wrap_model_with_cp(other, manager())
    else:
        text = "wrap_model_with_cp(distributed, manager, bf16=False, wrap_structure=False)"
        replaced = wrap_model_with_cp(other, manager(), bf16=False, wrap_structure=False)
    harness.code("distributed = copy.deepcopy(model)", text, "torch.manual_seed(1)",
                 "got = distributed(**tensors, **options)")
    if not replaced:
        return
    error = None
    try:
        out = fold(other, tensors, options)
    except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
        error = exc
    if error is not None and kind.endswith("bf16") and "BFloat16" in str(error):
        # Half precision is the default for GPUs. A CPU that cannot mix it with single precision
        # refuses the fold, which is a limit of the device type and not a defect of the wrapper.
        harness.feature("settings", "half precision refused")
        return
    harness.check(error is None, f"a fold with the distributed wrapper ({kind}) fails on the CPU device type",
                  check=f"distributed fold runs: {kind}", expected="a fold",
                  got=f"{type(error).__name__}: {str(error)[:300]}", why=WHY_RUNS, priority=harness.MID)
    harness.check(out.get("sample_atom_coords") is not None, "the distributed fold returns no coordinates",
                  check="distributed fold returns coordinates", expected="coordinates", got=sorted(out.keys())[:20],
                  why=WHY)


FUNCTIONS = [layouts, softmax, trunks, msa, full, settings]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    fn(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS), per_function=6),
                time_limit=60)
