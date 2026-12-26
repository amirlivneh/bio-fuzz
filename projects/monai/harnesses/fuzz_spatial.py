#!/usr/bin/env python3
"""Fuzz MONAI's exact spatial transforms for voxels that end up in the wrong place in world space.

Each input builds a small 2D or 3D image with a random affine (axis permutation, flips, voxel
spacing, origin), fills it with unique values so every voxel can be tracked, and applies a chain
of one to three exact (non-interpolating) transforms with fuzzed settings: Flip, Rotate90,
SpatialPad, BorderPad, SpatialCrop, CenterSpatialCrop, ResizeWithPadOrCrop and Orientation.

Checks:

1. World coordinates are preserved: a voxel's position in world (scanner) space, computed from the
   affine MONAI attaches to the output, is the same as before the transform. A wrong affine means a
   segmentation or prediction lands on the wrong anatomy when saved and overlaid.
2. Voxels are moved, never duplicated or invented, and Flip/Rotate90/Orientation keep all of them.
3. ``inverse()`` undoes the chain: same shape, same affine, same voxels (cropped-away voxels
   become zero).
4. Lazy resampling (``Compose(lazy=True)``) gives the same image and affine as eager execution.
5. The dictionary transforms (``Flipd``...) give the same result as the array transforms.
6. A NumPy array input and a torch tensor input give the same output.

After that, the input may add one of:

* a pad-then-crop round trip in array space (SpatialPad then CenterSpatialCrop or an end crop,
  ResizeWithPadOrCrop there and back, DivisiblePad then CenterSpatialCrop): the crop must give back
  exactly the original image, which is how padded inference outputs are cropped back;
* a 1-D image (a signal or a line profile) through the same chain checks as above.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    import monai
    from monai.data import MetaTensor
    from monai.transforms import Compose

torch.set_num_threads(1)
monai.utils.set_determinism(None)
import warnings  # noqa: E402

warnings.filterwarnings("ignore")

MAX_VOXELS = 4096
AXCODES = ("LR", "PA", "IS")


def _subset_axes(p, nd):
    axes = tuple(i for i in range(nd) if p.bool())
    return axes or None


KINDS = ["Flip", "Rotate90", "SpatialPad", "BorderPad", "SpatialCrop", "CenterSpatialCrop", "ResizeWithPadOrCrop",
         "Orientation"]
KINDS_1D = ["Flip", "SpatialPad", "BorderPad", "SpatialCrop", "CenterSpatialCrop", "ResizeWithPadOrCrop"]


def _choose_transform(p, nd, shape, kinds=KINDS):
    """(array transform name, kwargs) with fuzzed settings valid for an image of ``shape``."""
    kind = p.pick(kinds)
    if kind == "Flip":
        return kind, {"spatial_axis": _subset_axes(p, nd)}
    if kind == "Rotate90":
        a = p.int(0, nd - 1)
        b = (a + 1 + p.int(0, nd - 2)) % nd if nd > 1 else a
        return kind, {"k": p.int(-1, 4), "spatial_axes": (a, b)}
    if kind == "SpatialPad":
        size = [p.pick([-1, s, s + p.int(1, 4)]) for s in shape]
        return kind, {"spatial_size": size, "method": p.pick(["symmetric", "end"]), "mode": "constant"}
    if kind == "BorderPad":
        style = p.int(0, 2)
        if style == 0:
            border = p.int(0, 3)
        elif style == 1:
            border = [p.int(0, 3) for _ in range(nd)]
        else:
            border = [p.int(0, 3) for _ in range(2 * nd)]
        return kind, {"spatial_border": border, "mode": "constant"}
    if kind == "SpatialCrop":
        if p.bool():
            return kind, {"roi_center": [p.int(0, s) for s in shape], "roi_size": [p.int(1, s + 2) for s in shape]}
        start = [p.int(0, s - 1) for s in shape]
        return kind, {"roi_start": start, "roi_end": [st + p.int(1, s) for st, s in zip(start, shape)]}
    if kind == "CenterSpatialCrop":
        return kind, {"roi_size": [p.pick([-1, p.int(1, s + 2)]) for s in shape]}
    if kind == "ResizeWithPadOrCrop":
        return kind, {"spatial_size": [p.int(1, s + 3) for s in shape], "method": p.pick(["symmetric", "end"]),
                      "mode": "constant"}
    # a 2D image spans the first two world axes, so only R/L and A/P are valid there
    letters = [AXCODES[i][p.int(0, 1)] for i in range(nd)]
    order = list(range(nd))
    for i in range(nd - 1, 0, -1):  # Fisher-Yates driven by the input
        j = p.int(0, i)
        order[i], order[j] = order[j], order[i]
    return kind, {"axcodes": "".join(letters[o] for o in order[:nd])}


def _new_shape(shape, kind, kw):
    """Output spatial shape for transforms whose result size is simple to state, else None."""
    nd = len(shape)
    if kind == "Flip":
        return list(shape)
    if kind == "Rotate90":
        a, b = kw["spatial_axes"]
        s = list(shape)
        if kw["k"] % 2 and a != b:
            s[a], s[b] = s[b], s[a]
        return s
    if kind == "SpatialPad":
        return [max(s, t) if t > 0 else s for s, t in zip(shape, kw["spatial_size"])]
    if kind == "BorderPad":
        b = kw["spatial_border"]
        if isinstance(b, int):
            return [s + 2 * b for s in shape]
        if len(b) == nd:
            return [s + 2 * x for s, x in zip(shape, b)]
        return [s + b[2 * i] + b[2 * i + 1] for i, s in enumerate(shape)]
    if kind == "CenterSpatialCrop":
        return [min(s, r) if r > 0 else s for s, r in zip(shape, kw["roi_size"])]
    if kind == "ResizeWithPadOrCrop":
        return list(kw["spatial_size"])
    return None


def _affine(p, nd):
    perm = list(range(nd))
    for i in range(nd - 1, 0, -1):
        j = p.int(0, i)
        perm[i], perm[j] = perm[j], perm[i]
    a = np.eye(4)
    m = np.zeros((nd, nd))
    for col, row in enumerate(perm):
        m[row, col] = p.pick([-1.0, 1.0]) * p.pick([0.5, 1.0, 1.0, 2.0, 3.25])
    a[:nd, :nd] = m
    a[:nd, 3] = [p.int(-50, 50) + p.pick([0.0, 0.5]) for _ in range(nd)]
    return a


def _world(affine, idx, nd):
    a = np.asarray(affine, dtype=np.float64)
    return idx @ a[:nd, :nd].T + a[:nd, 3]


def _positions(arr):
    """value -> (channel, index...) for every non-zero voxel; also returns duplicated values."""
    nz = np.argwhere(arr != 0)
    vals = arr[tuple(nz.T)]
    order = np.argsort(vals, kind="stable")
    vals, nz = vals[order], nz[order]
    dup = vals[1:][vals[1:] == vals[:-1]]
    return vals, nz, dup


def _call_text(kind, kw):
    return f"{kind}(" + ", ".join(f"{k}={v!r}" for k, v in kw.items()) + ")"


def _draw_chain(p, nd, shape, kinds=KINDS):
    n_t = p.int(1, 3)
    chain = []
    cur = list(shape)
    for _ in range(n_t):
        kind, kw = _choose_transform(p, nd, cur, kinds)
        chain.append((kind, kw))
        nxt = _new_shape(cur, kind, kw)
        if nxt is None or kind == "Orientation":
            break  # later transforms would need the exact intermediate shape
        cur = nxt
    return chain


def pad_crop_round_trip(p, values, shape):
    """Pad in array space, crop back to the original size: the image must come back unchanged."""
    import monai.transforms as T

    style = p.pick(["SpatialPad+CenterSpatialCrop", "SpatialPad(end)+SpatialCrop", "ResizeWithPadOrCrop",
                    "DivisiblePad+CenterSpatialCrop"])
    if style == "DivisiblePad+CenterSpatialCrop":
        k = p.int(2, 16)
        pad, crop = f"DivisiblePad(k={k})", f"CenterSpatialCrop(roi_size={list(shape)})"
    else:
        size = [s + p.int(0, 5) for s in shape]
        if style == "SpatialPad+CenterSpatialCrop":
            pad, crop = f"SpatialPad(spatial_size={size})", f"CenterSpatialCrop(roi_size={list(shape)})"
        elif style == "SpatialPad(end)+SpatialCrop":
            pad = f"SpatialPad(spatial_size={size}, method='end')"
            crop = f"SpatialCrop(roi_start={[0] * len(shape)}, roi_end={list(shape)})"
        else:
            pad, crop = f"ResizeWithPadOrCrop(spatial_size={size})", f"ResizeWithPadOrCrop(spatial_size={list(shape)})"
    harness.note("round trip", f"{pad} -> {crop}")
    harness.code(f"back = {crop}({pad}(torch.from_numpy(values)))",
                 "print((back.as_tensor().numpy() == values).all())",
                 imports=["from monai.transforms import " + ", ".join(sorted({pad.split("(")[0], crop.split("(")[0]}))])
    back = eval(crop, vars(T))(eval(pad, vars(T))(torch.from_numpy(values.copy())))
    back = back.as_tensor().numpy() if hasattr(back, "as_tensor") else np.asarray(back)
    ok = back.shape == values.shape and np.array_equal(back, values)
    shift = ""
    if back.shape == values.shape and not ok:
        for ax in range(1, values.ndim):
            for d in (-1, 1):
                if np.array_equal(np.roll(values, d, axis=ax).take(range(1, values.shape[ax] - 1), axis=ax),
                                  back.take(range(1, values.shape[ax] - 1), axis=ax)):
                    shift = f" (shifted by {d} voxel along spatial axis {ax - 1})"
    harness.check(ok, f"{crop} does not undo {pad}: the image comes back shifted or changed{shift}",
                  check="pad then crop round trip", expected=values, got=back, priority=harness.LOW,
                  why="Padding an image to a network-friendly size and cropping the output back to the original "
                      "size is the standard inference pattern. If the pad puts the odd voxel on one side and the "
                      "crop takes it from the other, every prediction is off by one voxel.")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    nd = p.pick([2, 3])
    channels = p.int(1, 2)
    shape = [max(p.int(1, 10), 2) for _ in range(nd)]
    if channels * int(np.prod(shape)) > MAX_VOXELS:
        return
    affine = _affine(p, nd)
    chain = _draw_chain(p, nd, shape)
    seed = p.int(0, 2**31 - 1)
    lazy = p.bool()
    check_chain(nd, channels, shape, affine, chain, seed, lazy)

    # Drawn after everything above, so inputs saved before decode to the same chain.
    extra = p.pick(["none", "pad-crop round trip", "1-D image"])
    if extra == "pad-crop round trip":
        n = channels * int(np.prod(shape))
        values = (np.random.default_rng(seed).permutation(n) + 1).astype(np.float32).reshape([channels, *shape])
        pad_crop_round_trip(p, values, shape)
    elif extra == "1-D image":
        harness.note("then", "a 1-D image through its own chain:")
        shape1 = [p.int(1, 12)]
        affine1 = _affine(p, 1)
        chain1 = _draw_chain(p, 1, shape1, KINDS_1D)
        channels1, seed1 = p.int(1, 2), p.int(0, 2**31 - 1)
        p.bool()  # (lazy flag) MONAI's lazy resampling does not support 1-D images, so it stays off
        check_chain(1, channels1, shape1, affine1, chain1, seed1, False)


def check_chain(nd, channels, shape, affine, chain, seed, lazy):
    def check(cond, summary, **kw):  # 1-D failures get their own signatures (and issues)
        if nd == 1:
            kw["check"] = kw.get("check", summary) + " (1-D)"
        harness.check(cond, summary, **kw)

    n = channels * int(np.prod(shape))
    values = (np.random.default_rng(seed).permutation(n) + 1).astype(np.float32).reshape([channels, *shape])
    img = MetaTensor(torch.from_numpy(values.copy()), affine=torch.from_numpy(affine))

    calls = [_call_text(k, kw) for k, kw in chain]
    harness.note("image", f"{channels} channel(s), spatial shape {tuple(shape)}, values 1..{n} in random order")
    harness.note("affine", np.array2string(affine, separator=", ").replace("\n", ""))
    harness.note("transforms", " -> ".join(calls))
    harness.code(
        f"values = (np.random.default_rng({seed}).permutation({n}) + 1).astype(np.float32).reshape({[channels, *shape]})",
        f"affine = np.array({affine.tolist()})",
        "img = MetaTensor(torch.from_numpy(values), affine=torch.from_numpy(affine))",
        f"t = Compose([{', '.join(calls)}])",
        "out = t(img)",
        "print(out.shape)",
        "print(out.affine)",
        imports=["import numpy as np", "import torch", "from monai.data import MetaTensor",
                 "from monai.transforms import Compose, " + ", ".join(sorted({k for k, _ in chain}))],
    )

    transforms = [getattr(monai.transforms, k)(**kw) for k, kw in chain]
    t = Compose(transforms)
    out = t(img)
    out_arr = out.as_tensor().numpy()
    out_aff = out.affine.numpy()

    # expected shape where it is simple to state
    exp = list(shape)
    for k, kw in chain:
        exp = _new_shape(exp, k, kw) if exp is not None else None
        if k == "Orientation":
            exp = None
    if exp is not None:
        check(list(out.shape[1:]) == exp, f"{calls[-1]} returns the wrong spatial shape",
                      check="output shape", expected=tuple(exp), got=tuple(out.shape[1:]),
                      why="Downstream code sizes networks and buffers from the documented output shape.")

    # 1-2. every surviving voxel keeps its world position, none duplicated
    vin, pin, _ = _positions(values)
    vout, pout, dup = _positions(out_arr)
    check(len(dup) == 0, "A spatial transform duplicated voxels", check="no duplicated voxels",
                  got=f"{len(dup)} voxel values appear more than once, e.g. {dup[:5].tolist()}",
                  why="An exact spatial transform should only move voxels; copies corrupt the image content.")
    known = np.isin(vout, vin)
    check(known.all(), "A spatial transform invented voxel values that were not in the input",
                  check="no invented voxels", got=vout[~known][:10].tolist(),
                  why="Flips, rotations by 90 degrees, crops, pads and reorientation must not change voxel values.")
    if any(k in ("Flip", "Rotate90", "Orientation") for k, _ in chain) and all(
            k in ("Flip", "Rotate90", "Orientation") for k, _ in chain):
        check(len(vout) == len(vin), "Flip/Rotate90/Orientation lost voxels", check="voxels kept",
                      expected=len(vin), got=len(vout))
    src = pin[np.searchsorted(vin, vout)]
    check((src[:, 0] == pout[:, 0]).all(), "A spatial transform moved voxels between channels",
                  check="channels kept", why="Channels are separate modalities or labels and must not mix.")
    w_in = _world(affine, src[:, 1:].astype(np.float64), nd)
    w_out = _world(out_aff, pout[:, 1:].astype(np.float64), nd)
    err = np.abs(w_in - w_out).max(axis=1) if len(w_in) else np.zeros(0)
    if len(err) and err.max() > 1e-3:
        i = int(err.argmax())
        check(False, f"{' -> '.join(calls)} returns an affine that puts voxels at the wrong world position",
                      check="world position preserved",
                      expected=f"voxel value {vout[i]:.0f} at world {w_in[i].round(4).tolist()} (input index {src[i, 1:].tolist()})",
                      got=f"world {w_out[i].round(4).tolist()} (output index {pout[i, 1:].tolist()}, output affine "
                          f"{np.array2string(out_aff, separator=', ').replace(chr(10), '')})",
                      why="The affine is what places the image in scanner space. With a wrong affine, a saved "
                          "segmentation or prediction is overlaid on the wrong anatomy.")

    # 3. inverse
    inv = t.inverse(out)
    check(tuple(inv.shape) == tuple(img.shape), "inverse() does not restore the input shape",
                  check="inverse shape", expected=tuple(img.shape), got=tuple(inv.shape))
    check(np.allclose(inv.affine.numpy(), affine, atol=1e-4), "inverse() does not restore the input affine",
                  check="inverse affine", expected=affine, got=inv.affine.numpy())
    inv_arr = inv.as_tensor().numpy()
    kept = inv_arr != 0
    check((inv_arr[kept] == values[kept]).all() and np.isin(values[kept], vout).all()
                  and kept.sum() == len(vout),
                  "inverse() does not put the voxels back where they were", check="inverse voxels",
                  expected=values, got=inv_arr,
                  why="Test-time augmentation and post-processing rely on inverse() to map predictions back "
                      "onto the original image.")

    # 4. lazy resampling vs eager
    if lazy:
        tl = Compose([getattr(monai.transforms, k)(**kw) for k, kw in chain], lazy=True,
                     overrides={"mode": "nearest", "padding_mode": "zeros"})
        lo = tl(MetaTensor(torch.from_numpy(values.copy()), affine=torch.from_numpy(affine)))
        if seed % 4 == 0:  # the same run with its log: one line for each transform, and the same result
            import io
            import logging
            import re

            name = "fuzz_lazy_log"
            text = io.StringIO()
            handler = logging.StreamHandler(text)
            logger = logging.getLogger(name)
            level = logger.level
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            try:
                logged = Compose([getattr(monai.transforms, k)(**kw) for k, kw in chain], lazy=True, overrides={"mode": "nearest", "padding_mode": "zeros"},
                                 log_stats=name)(MetaTensor(torch.from_numpy(values.copy()), affine=torch.from_numpy(affine)))
            finally:
                logger.removeHandler(handler)
                logger.setLevel(level)
            upcoming = re.findall(r"pending: (\d+), upcoming '(\w+)'", text.getvalue())
            check([n for _, n in upcoming] == [k for k, _ in chain] and all(int(c) <= i for i, (c, _) in enumerate(upcoming)),
                  "The log of a lazy Compose does not name every transform once, in order, with the number of pending operations before it", check="lazy log",
                  expected=[k for k, _ in chain], got=upcoming, why="The log is the documented way to see which transforms ran lazily.")
            check(np.array_equal(logged.as_tensor().numpy(), lo.as_tensor().numpy()) and np.allclose(logged.affine.numpy(), lo.affine.numpy()),
                  "A lazy Compose gives another result when its log is turned on", check="lazy log: same result", expected=lo.as_tensor().numpy(), got=logged.as_tensor().numpy(),
                  why="Turning on a log must not change the data.")
        check(tuple(lo.shape) == tuple(out.shape), "Lazy resampling gives a different output shape than eager execution",
                      check="lazy shape", expected=tuple(out.shape), got=tuple(lo.shape),
                      why="Compose(lazy=True) is documented as an optimization that should not change results.")
        check(lo.affine.shape == out.affine.shape,
                      f"Lazy resampling returns a {tuple(lo.affine.shape)} affine where eager execution returns {tuple(out.affine.shape)}",
                      check="lazy affine shape", expected=out_aff, got=lo.affine.numpy(), priority=harness.MID,
                      why="Code that reads or saves the affine (e.g. SaveImage, Orientation) sees a different matrix "
                          "depending on whether lazy resampling was turned on.")
        check(np.allclose(lo.affine.numpy(), out_aff, atol=1e-4),
                      "Lazy resampling gives a different affine than eager execution", check="lazy affine",
                      expected=out_aff, got=lo.affine.numpy(),
                      why="Compose(lazy=True) is documented as an optimization that should not change results.")
        lazy_arr = lo.as_tensor().numpy()
        diff = lazy_arr != out_arr
        leak = diff.any() and (out_arr[diff] == 0).all() and np.isin(lazy_arr[diff], vin).all()
        check(not diff.any(),
                      "With lazy resampling, padding is filled with image voxels (ones a crop removed, or from outside "
                      "the image) instead of zeros" if leak else "Lazy resampling gives different voxels than eager execution",
                      check="lazy voxels",
                      expected=out_arr, got=lazy_arr,
                      why="Compose(lazy=True) is documented as an optimization that should not change results. "
                          "Here image content shows up where eager execution has zero padding, so a model sees "
                          "anatomy that was meant to be cropped away.")

    # 5. dictionary transforms
    td = Compose([getattr(monai.transforms, k + "d")(keys="img", **kw) for k, kw in chain])
    do = td({"img": MetaTensor(torch.from_numpy(values.copy()), affine=torch.from_numpy(affine))})["img"]
    check(np.array_equal(do.as_tensor().numpy(), out_arr) and np.allclose(do.affine.numpy(), out_aff),
                  "A dictionary transform (e.g. Flipd) gives a different result than its array version",
                  check="dict vs array", expected=out_arr, got=do.as_tensor().numpy())

    # 6. numpy vs torch input (no metadata)
    if not any(k == "Orientation" for k, _ in chain):  # Orientation needs an affine
        a_np = Compose([getattr(monai.transforms, k)(**kw) for k, kw in chain])(values.copy())
        a_pt = Compose([getattr(monai.transforms, k)(**kw) for k, kw in chain])(torch.from_numpy(values.copy()))
        a_np = a_np.as_tensor().numpy() if hasattr(a_np, "as_tensor") else np.asarray(a_np)
        a_pt = a_pt.as_tensor().numpy() if hasattr(a_pt, "as_tensor") else np.asarray(a_pt)
        check(a_np.shape == a_pt.shape and np.array_equal(a_np, a_pt),
                      "The same transform gives different results for a NumPy array and a torch tensor",
                      check="numpy vs torch", expected=a_np, got=a_pt,
                      why="MONAI transforms accept both array types and should treat them the same.")


if __name__ == "__main__":
    harness.run(test_one_input)
