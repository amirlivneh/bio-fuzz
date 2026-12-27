#!/usr/bin/env python3
"""Fuzz how MONAI undoes transforms, and the transforms that move points and dictionary items.

The last byte of the input picks the mode:

1. ``invertd``: a random chain of dictionary transforms runs on an image, then ``Invertd`` (or ``Invert`` for an
   array chain) maps a prediction back. Checks: the result has the shape and affine of the original
   image; when every step only moves voxels (flip, 90 degree rotation, padding, axis order), the values
   equal the original; the list of applied operations is empty again; ``post_func`` and ``to_tensor`` are
   applied.
2. ``single``: ``inverse`` of one spatial transform (``Resize``, ``Rotate``, ``Affine``, ``RandAffine``, ``Zoom``,
   ``SpatialResample``, ``ResampleToMatch``, ``Spacing``) restores the shape and affine of the input.
3. ``heatmap``: ``GenerateHeatmap`` and ``GenerateHeatmapd``. Checks: one channel per landmark with the asked shape
   and dtype; a landmark outside the image or with a missing coordinate gives an empty channel; the peak
   is at the rounded landmark and equals 1 when normalized; the dictionary form with a reference image
   equals the array form.
4. ``points``: ``ApplyTransformToPoints`` and ``ApplyTransformToPointsd`` vs a matrix product, and their inverse.
5. ``items``: ``SplitDimd`` vs indexing, ``ConcatItemsd`` vs ``torch.cat``, ``CopyItemsd``, ``DeleteItemsd`` (nested keys and
   patterns), ``FlattenSubKeysd``, ``RandLambdad`` and its inverse, ``Transposed`` and its inverse,
   ``AddExtremePointsChanneld``, ``SaveClassificationd`` read back from its CSV file, and ``MarchingCubes``.
6. ``normalize``: ``NormalizeIntensity`` (also as dictionary transform and inside ``Compose``) vs its definition, and its
   inverse: the image comes back, also with ``nonzero`` and ``channel_wise``; a foreign record is refused.
7. ``batch``: ``BatchInverseTransform`` gives back every original image of a batch (also after padded collation),
   ``Decollated`` and the ``DecollateBatch`` handler split a batch into one entry for each item with the chosen keys.
"""

import csv
import logging
import os
import shutil
import tempfile
import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("monai"):
    import torch

    from monai.data import MetaTensor
    from monai.transforms import (
        AddExtremePointsChanneld,
        Affine,
        ApplyTransformToPoints,
        ApplyTransformToPointsd,
        BorderPad,
        BorderPadd,
        CenterSpatialCropd,
        Compose,
        ConcatItemsd,
        CopyItemsd,
        DeleteItemsd,
        Flip,
        Flipd,
        FlattenSubKeysd,
        GenerateHeatmap,
        GenerateHeatmapd,
        Invert,
        Invertd,
        MarchingCubes,
        NormalizeIntensity,
        NormalizeIntensityd,
        Orientationd,
        RandAffine,
        RandAffined,
        RandFlipd,
        RandLambdad,
        RandRotate90d,
        ResampleToMatch,
        Resize,
        Resized,
        Rotate,
        Rotate90,
        Rotate90d,
        Rotated,
        SaveClassificationd,
        Spacing,
        Spacingd,
        SpatialPad,
        SpatialPadd,
        SpatialResample,
        SplitDimd,
        Transposed,
        Zoom,
        Zoomd,
    )

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

MODES = ["invertd", "single", "heatmap", "points", "items", "normalize", "batch"]
WORK = tempfile.mkdtemp(prefix="fuzz_inverse_")
WHY = ("Predictions are mapped back to the original image before they are saved or scored. "
       "A wrong inverse puts the segmentation at the wrong place with no error.")


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def close(a, b, tol=1e-4):
    a, b = torch.as_tensor(np.asarray(a)).double(), torch.as_tensor(np.asarray(b)).double()
    return a.shape == b.shape and bool(torch.allclose(a, b, atol=tol, rtol=tol, equal_nan=True))


def emptied(x):
    """Whether a step of the chain left no voxels, also when a later step padded the empty image again."""
    return 0 in x.shape or any(0 in tuple(op.get("orig_size", ())) for op in getattr(x, "applied_operations", []))


def image(p, seed, dims=None, channels=None):
    """An image with distinct values and an affine that scales, flips and shifts."""
    dims = dims or p.pick([2, 3])
    shape = [channels or p.int(1, 2)] + [max(p.int(2, 7), 4) for _ in range(dims)]  # room for two zooms in a row
    g = torch.Generator().manual_seed(seed)
    data = torch.randperm(int(np.prod(shape)), generator=g).float().reshape(shape) + 1
    affine = torch.eye(dims + 1, dtype=torch.float64)
    for i in range(dims):
        affine[i, i] = p.pick([1.0, 1.0, 2.0, 0.5, -1.0, 1.5])
        affine[i, -1] = p.pick([0.0, 0.0, 3.0, -2.5])
    return MetaTensor(data, affine=affine), dims


def lossless_step(p, dims, keys, dictionary=True):
    """One transform that only moves voxels, as (name, transform)."""
    kind = p.pick(["flip", "rot90", "pad", "border", "randflip", "randrot90"] + (["transpose"] if dictionary else []))
    if kind == "flip":
        axis = p.pick([None] + list(range(dims)))
        return f"Flip(spatial_axis={axis})", (Flipd(keys, spatial_axis=axis) if dictionary else Flip(spatial_axis=axis))
    if kind == "rot90":
        k = p.int(0, 3)
        axes = (0, 1) if dims == 2 else p.pick([(0, 1), (0, 2), (1, 2)])
        return f"Rotate90(k={k}, spatial_axes={axes})", (Rotate90d(keys, k=k, spatial_axes=axes) if dictionary else Rotate90(k=k, spatial_axes=axes))
    if kind == "pad":
        size = [p.int(1, 9) for _ in range(dims)]
        method = p.pick(["symmetric", "end"])
        return f"SpatialPad({size}, method={method!r})", (SpatialPadd(keys, size, method=method) if dictionary else SpatialPad(size, method=method))
    if kind == "border":
        border = p.int(0, 3)
        return f"BorderPad({border})", (BorderPadd(keys, border) if dictionary else BorderPad(border))
    if not dictionary:
        return "Flip(spatial_axis=0)", Flip(spatial_axis=0)
    if kind == "randflip":
        t = RandFlipd(keys, prob=p.pick([0.0, 1.0, 0.5]), spatial_axis=p.pick([None, 0]))
        return "RandFlip", t
    if kind == "randrot90":
        return "RandRotate90", RandRotate90d(keys, prob=p.pick([0.0, 1.0, 0.5]), max_k=3)
    order = [0] + list(np.random.default_rng(p.int(0, 9)).permutation(dims) + 1)
    return f"Transpose({order})", Transposed(keys, indices=[int(i) for i in order])


def lossy_step(p, dims, keys):
    kind = p.pick(["resize", "rotate", "zoom", "affine", "randaffine", "spacing", "crop", "orientation"])
    if kind == "resize":
        size = [p.int(2, 8) for _ in range(dims)]
        return f"Resize({size})", Resized(keys, spatial_size=size, mode=p.pick(["nearest", "bilinear" if dims == 2 else "trilinear", "area"]))
    if kind == "rotate":
        angle = p.pick([0.0, 0.3, 1.5708, -0.7])
        return f"Rotate({angle})", Rotated(keys, angle=angle if dims == 2 else [angle, 0.0, 0.2], keep_size=p.bool(), mode=p.pick(["bilinear", "nearest"]))
    if kind == "zoom":
        zoom = p.pick([1.0, 1.5, 0.6, 2.0])
        return f"Zoom({zoom})", Zoomd(keys, zoom=zoom, keep_size=p.bool(), mode=p.pick(["nearest", "area"]))
    if kind == "affine":
        return "Affine", Affined_(keys, dims, p)
    if kind == "randaffine":
        return "RandAffine", RandAffined(keys, prob=p.pick([1.0, 0.5, 0.0]), rotate_range=0.3, scale_range=0.2, translate_range=1.0,
                                         spatial_size=p.pick([None, [p.int(2, 6)] * dims]), mode=p.pick(["bilinear", "nearest"]),
                                         cache_grid=False)
    if kind == "spacing":
        pix = [p.pick([1.0, 2.0, 0.5, 1.3]) for _ in range(dims)]
        return f"Spacing({pix})", Spacingd(keys, pixdim=pix, mode=p.pick(["bilinear", "nearest"]))
    if kind == "crop":
        size = [max(p.int(1, 6), 2) for _ in range(dims)]
        return f"CenterSpatialCrop({size})", CenterSpatialCropd(keys, roi_size=size)
    if dims == 3:
        code = p.pick(["RAS", "LPS", "SAR", "PIL", "ALI"])
        return f"Orientation({code})", Orientationd(keys, axcodes=code)
    return "Flip(spatial_axis=1)", Flipd(keys, spatial_axis=1)


def Affined_(keys, dims, p):
    from monai.transforms import Affined

    return Affined(keys, rotate_params=p.pick([0.0, 0.4]) if dims == 2 else [0.0, 0.0, p.pick([0.0, 0.4])], scale_params=[p.pick([1.0, 1.2])] * dims,
                   translate_params=[p.pick([0.0, 1.0])] * dims, mode=p.pick(["bilinear", "nearest"]), padding_mode="zeros")


def mode_invertd(p, seed, work):
    torch.manual_seed(seed)
    np.random.seed(seed)
    img, dims = image(p, seed)
    array_form = p.int(0, 3) == 0
    keys = ["image"]
    steps, names, lossless = [], [], True
    for _ in range(p.int(1, 4)):
        if array_form or p.int(0, 2) > 0:
            name, t = lossless_step(p, dims, keys, dictionary=not array_form)
        else:
            name, t = lossy_step(p, dims, keys)
            lossless = False
        steps.append(t)
        names.append(name)
    chain = Compose(steps)
    if hasattr(chain, "set_random_state"):
        chain.set_random_state(seed)
    nearest = p.bool()
    to_tensor = p.bool()
    with_post = p.bool()
    post = (lambda x: x * 2) if with_post else None
    plain_pred = p.bool()
    harness.note("settings", dict(image_shape=list(img.shape), affine=img.affine.tolist(), chain=names, array_form=array_form, nearest_interp=nearest,
                                  to_tensor=to_tensor, post_func="x * 2" if with_post else None, prediction="plain tensor" if plain_pred else "MetaTensor"))
    original = img.clone()
    if array_form:
        with harness.rejects(strict=True) as r:
            moved = chain(img)
        if not r.ok or emptied(moved):
            return
        with harness.rejects(strict=True) as r:
            back = Invert(transform=chain, nearest_interp=nearest, post_func=post, to_tensor=to_tensor)(moved)
        if not r.ok:
            return
    else:
        with harness.rejects(strict=True) as r:
            data = chain({"image": img})
        if not r.ok:
            return
        moved = data["image"]
        if emptied(moved):  # several zooms in a row left no voxels, and an empty image has no way back
            return
        data["pred"] = torch.as_tensor(moved).clone() if plain_pred else moved.clone()
        inv = Invertd(keys="pred", transform=chain, orig_keys="image", nearest_interp=nearest, to_tensor=to_tensor, post_func=post)
        with harness.rejects(strict=True) as r:
            out = inv(data)
        if not r.ok:
            return
        back = out["pred"]
        check(isinstance(out["image"], MetaTensor) and tuple(out["image"].shape) == tuple(moved.shape), "Invertd changes the transformed image beside the prediction",
              "invertd: image key stays", list(moved.shape), list(out["image"].shape))
    check(tuple(back.shape) == tuple(original.shape), "The inverted prediction does not have the shape of the original image", "invert: shape",
          list(original.shape), list(back.shape))
    if isinstance(back, MetaTensor):
        check(close(back.affine, original.affine), "The inverted prediction does not have the affine of the original image", "invert: affine",
              original.affine.tolist(), back.affine.tolist())
        check(len(back.applied_operations) == 0, "Applied operations remain after the inverse", "invert: no applied operations left", [],
              [op.get("class") for op in back.applied_operations])
    if to_tensor:
        check(isinstance(back, torch.Tensor), "to_tensor=True does not return a tensor", "invert: to_tensor", "torch.Tensor", type(back).__name__)
    if lossless:
        want = original * 2 if with_post else original
        check(close(torch.as_tensor(np.asarray(back)), torch.as_tensor(want)), "A chain that only moves voxels does not return the original values after the inverse",
              "invert: values of a lossless chain", torch.as_tensor(want).tolist(), torch.as_tensor(np.asarray(back)).tolist())


def mode_single(p, seed, work):
    torch.manual_seed(seed)
    np.random.seed(seed)
    img, dims = image(p, seed)
    kind = p.pick(["resize", "rotate", "affine", "randaffine", "zoom", "resample", "match", "spacing"])
    harness.feature("single", kind)
    interp = p.pick(["bilinear", "nearest"])
    settings = dict(image_shape=list(img.shape), affine=img.affine.tolist(), transform=kind, mode=interp)
    if kind == "resize":
        longest = p.bool()
        size = p.int(2, 9) if longest else [p.int(2, 9) for _ in range(dims)]
        anti = p.bool()
        t = Resize(spatial_size=size, size_mode="longest" if longest else "all", mode="area" if anti else "nearest", anti_aliasing=False)
        settings.update(spatial_size=size, size_mode="longest" if longest else "all")
    elif kind == "rotate":
        angle = p.pick([0.0, 0.5, 1.5708, 3.1416, -1.0])
        keep = p.bool()
        t = Rotate(angle=angle if dims == 2 else [angle, 0.3, 0.0], keep_size=keep, mode=interp, align_corners=p.bool())
        settings.update(angle=angle, keep_size=keep)
    elif kind == "affine":
        size = p.pick([None, [p.int(2, 7) for _ in range(dims)]])
        t = Affine(rotate_params=0.4 if dims == 2 else [0.1, 0.0, 0.4], shear_params=None, translate_params=[p.pick([0.0, 1.5])] * dims,
                   scale_params=[p.pick([1.0, 0.8])] * dims, spatial_size=size, mode=interp, image_only=True)
        settings.update(spatial_size=size)
    elif kind == "randaffine":
        size = p.pick([None, [p.int(2, 7) for _ in range(dims)]])
        prob = p.pick([1.0, 0.0])
        t = RandAffine(prob=prob, rotate_range=0.5, shear_range=0.2, translate_range=2.0, scale_range=0.3, spatial_size=size, mode=interp, cache_grid=p.bool() and size is not None)
        t.set_random_state(seed)
        settings.update(spatial_size=size, prob=prob)
    elif kind == "zoom":
        zoom = p.pick([1.0, 0.5, 1.7, 2.0])
        keep = p.bool()
        t = Zoom(zoom=zoom, keep_size=keep, mode="nearest")
        settings.update(zoom=zoom, keep_size=keep)
    elif kind == "spacing":
        pix = [p.pick([1.0, 2.0, 0.5, 0.7]) for _ in range(dims)]
        t = Spacing(pixdim=pix, mode=interp, diagonal=p.bool())
        settings.update(pixdim=pix)
    else:
        t = None
    harness.note("settings", settings)
    original = img.clone()
    if kind in ("resample", "match"):
        dst, _ = image(p, seed + 1, dims=dims, channels=img.shape[0])
        settings.update(target_shape=list(dst.shape), target_affine=dst.affine.tolist())
        harness.note("settings", settings)
        with harness.rejects(strict=True) as r:
            if kind == "resample":
                t = SpatialResample(mode=interp, padding_mode=p.pick(["border", "zeros"]))
                moved = t(img, dst_affine=dst.affine, spatial_size=list(dst.shape[1:]))
            else:
                t = ResampleToMatch(mode=interp)
                moved = t(img, img_dst=dst)
        if not r.ok:
            return
        check(tuple(moved.shape[1:]) == tuple(dst.shape[1:]), "Resampling to a target grid returns another spatial shape than the target", "single: resample shape",
              list(dst.shape[1:]), list(moved.shape[1:]))
        check(close(moved.affine, dst.affine), "Resampling to a target grid returns another affine than the target", "single: resample affine",
              dst.affine.tolist(), moved.affine.tolist())
        if close(dst.affine, original.affine) and tuple(dst.shape) == tuple(original.shape):
            check(close(moved, original, 1e-3), "Resampling an image onto its own grid changes the values", "single: resample onto the same grid",
                  original.tolist(), moved.tolist())
    else:
        with harness.rejects(strict=True) as r:
            moved = t(img)
        if not r.ok:
            return
    with harness.rejects(strict=True) as r:
        back = t.inverse(moved)
    if not r.ok:
        return
    check(tuple(back.shape) == tuple(original.shape), f"The inverse of {type(t).__name__} does not restore the shape of the input", "single: inverse shape",
          list(original.shape), list(back.shape))
    check(close(back.affine, original.affine, 1e-3), f"The inverse of {type(t).__name__} does not restore the affine of the input", "single: inverse affine",
          original.affine.tolist(), back.affine.tolist())
    check(len(back.applied_operations) == 0, f"Applied operations remain after the inverse of {type(t).__name__}", "single: no applied operations left", [],
          [op.get("class") for op in back.applied_operations])


def mode_heatmap(p, seed, work):
    dims = p.pick([2, 3])
    shape = [max(p.int(1, 9), 2) for _ in range(dims)]
    count = p.int(0, 4)
    pts = []
    for _ in range(count):
        pts.append([p.pick([float(p.int(0, s - 1)), p.int(0, 4 * s) / 4.0 - 0.5 * s * (p.int(0, 3) == 0), -1.0, float(s), float("nan"), float("inf")][: 2 if p.int(0, 3) else 6])
                    for s in shape])
    sigma = p.pick([5.0, 1.0, 0.5, 2.5])
    per_axis = p.bool()
    sigma_arg = [sigma] * dims if per_axis else sigma
    truncated = p.pick([4.0, 1.0, 2.0])
    normalize = p.bool() or p.bool()
    dtype = p.pick([np.float32, np.float64, torch.float32])
    as_tensor = p.bool()
    at_call = p.bool()
    points = np.asarray(pts, dtype=np.float32).reshape(count, dims)
    arg = torch.as_tensor(points) if as_tensor else points
    harness.note("settings", dict(points=points.tolist(), spatial_shape=shape, sigma=sigma_arg, truncated=truncated, normalize=normalize, dtype=str(dtype),
                                  points_type="tensor" if as_tensor else "ndarray", shape_given="call" if at_call else "init"))
    why = "Landmark models are trained on these heatmaps. A peak at the wrong voxel trains the model on the wrong place."
    with harness.rejects(strict=True) as r:
        t = GenerateHeatmap(sigma=sigma_arg, spatial_shape=None if at_call else shape, truncated=truncated, normalize=normalize, dtype=dtype)
        out = t(arg, spatial_shape=shape) if at_call else t(arg)
    if not r.ok:
        return
    check(isinstance(out, torch.Tensor) == as_tensor, "GenerateHeatmap returns another container type than the points", "heatmap: container type",
          "tensor" if as_tensor else "ndarray", type(out).__name__, why)
    got = torch.as_tensor(np.asarray(out) if not as_tensor else out).double()
    check(tuple(got.shape) == (count, *shape), "GenerateHeatmap returns another shape than one channel per landmark", "heatmap: shape", [count, *shape],
          list(got.shape), why)
    for i, pt in enumerate(points):
        inside = bool(np.isfinite(pt).all()) and all(0 <= c < s for c, s in zip(pt, shape))
        if not inside:
            check(float(got[i].abs().max()) == 0, "A landmark outside the image, or with a missing coordinate, gives a heatmap that is not empty",
                  "heatmap: invalid landmark is empty", 0.0, float(got[i].abs().max()), why)
            continue
        centre = tuple(int(c) for c in torch.as_tensor(pt).round().long().clamp(max=torch.as_tensor(shape) - 1).tolist())
        peak = float(got[i].max())
        check(bool(torch.isfinite(got[i]).all()) and float(got[i].min()) >= 0, "The heatmap holds negative or missing values", "heatmap: values are valid",
              "finite values, 0 or more", float(got[i].min()), why)
        check(abs(float(got[i][centre]) - peak) <= 1e-6 * max(peak, 1), "The largest heatmap value is not at the landmark", "heatmap: peak at the landmark",
              list(centre), [int(v) for v in np.unravel_index(int(got[i].argmax()), shape)], why)
        if normalize:
            check(abs(peak - 1) < 1e-5, "A normalized heatmap does not have the peak value 1", "heatmap: normalized peak", 1.0, peak, why)
    if p.bool() and count:
        ref = MetaTensor(torch.zeros([1, *shape]), affine=torch.eye(dims + 1))
        world = p.bool()
        with_ref = p.bool() or world
        harness.note("dictionary", dict(reference_image=with_ref, coordinate_space="world" if world else "voxel"))
        with harness.rejects(strict=True) as r:
            td = GenerateHeatmapd(keys="points", sigma=sigma_arg, heatmap_keys="map", ref_image_keys="image" if with_ref else None,
                                  spatial_shape=None if with_ref else shape, truncated=truncated, normalize=normalize, dtype=dtype,
                                  coordinate_space="world" if world else "voxel")
            res = td({"points": arg, "image": ref})
        if not r.ok:
            return
        check(close(torch.as_tensor(np.asarray(res["map"])), got, 1e-5), "GenerateHeatmapd gives another heatmap than GenerateHeatmap for the same landmarks",
              "heatmap: dictionary form equals array form", got.tolist(), torch.as_tensor(np.asarray(res["map"])).tolist(), why)
    if count and p.bool():
        # Two keys at once: a place per key for the heatmap and for the visibility of each landmark, a shape per key, and world coordinates under a scaled, shifted reference image.
        finite = bool(np.isfinite(points).all())
        scale = [p.pick([1.0, 2.0, 0.5]) for _ in range(dims)]
        shift = [float(p.int(-3, 3)) for _ in range(dims)]
        affine = torch.eye(dims + 1, dtype=torch.float64)
        for d in range(dims):
            affine[d, d], affine[d, dims] = scale[d], shift[d]
        world = p.bool() and finite and dims == 3  # world coordinates fail in 2-D: a known finding of the block above
        other_shape = [max(p.int(1, 9), 2) for _ in range(dims)]
        shapes = p.pick(["one", "per key", "from the reference"])
        names = p.pick([None, ["first map", "second map"]])
        seen = p.pick([None, ["first seen", "second seen"]])
        kw = dict(sigma=sigma_arg, truncated=truncated, normalize=normalize, dtype=dtype, heatmap_keys=names, visibility_keys=seen,
                  spatial_shape={"one": shape, "per key": [shape, other_shape], "from the reference": None}[shapes],
                  ref_image_keys=["image", "image"] if shapes == "from the reference" or world else None, coordinate_space=["world", "voxel"] if world else "voxel")
        first = points.astype(np.float64) * np.asarray(scale) + np.asarray(shift) if world else points
        first = torch.as_tensor(first, dtype=torch.float32) if as_tensor else np.asarray(first, dtype=np.float32)
        ref = MetaTensor(torch.zeros([1, *shape]), affine=affine)
        harness.note("two keys", {k: (str(v) if k == "dtype" else v) for k, v in kw.items()} | dict(affine=affine.tolist()))
        with harness.rejects(strict=True) as r:
            res = GenerateHeatmapd(keys=["first", "second"], **kw)({"first": first, "second": arg, "image": ref})
        if not r.ok:
            return
        out_names = names or ["first_heatmap", "second_heatmap"]
        check(all(k in res for k in out_names), "GenerateHeatmapd does not store a heatmap for each key", "heatmap: a place per key", out_names, sorted(str(k) for k in res), why)
        second_shape = other_shape if shapes == "per key" else shape
        check(tuple(np.asarray(res[out_names[1]]).shape) == (count, *second_shape), "GenerateHeatmapd gives the second key another shape than the one asked for it", "heatmap: a shape per key",
              [count, *second_shape], list(np.asarray(res[out_names[1]]).shape), why)
        if not world or all(sc in (1.0, 2.0) for sc in scale):  # a scale of 0.5 can move a landmark onto a half voxel, where float32 rounding decides the peak
            check(close(torch.as_tensor(np.asarray(res[out_names[0]])), got, 1e-4), "GenerateHeatmapd gives another heatmap for world coordinates than for the same landmarks as voxels"
                  if world else "GenerateHeatmapd with two keys gives another heatmap than GenerateHeatmap", "heatmap: world coordinates" if world else "heatmap: two keys equal the array form",
                  got.tolist(), torch.as_tensor(np.asarray(res[out_names[0]])).tolist(), why)
        if seen:
            want_seen = [bool(np.isfinite(pt).all()) and all(0 <= c < sh for c, sh in zip(pt, second_shape)) for pt in points]
            got_seen = res["second seen"]
            check(isinstance(got_seen, torch.Tensor) == as_tensor and [bool(v) for v in got_seen] == want_seen, "The visibility of the landmarks differs from landmark inside the heatmap",
                  "heatmap: visibility", want_seen, [bool(v) for v in got_seen], why)
        try:
            GenerateHeatmapd(keys=["first", "second"], sigma=sigma_arg, heatmap_keys=["a", "b", "c"], spatial_shape=shape)
        except ValueError:
            pass
        else:
            check(False, "GenerateHeatmapd accepts three heatmap keys for two keys", "heatmap: key count is checked", "ValueError", "a transform", why)


def mode_points(p, seed, work):
    dims = p.pick([2, 3])
    g = torch.Generator().manual_seed(seed)
    n = p.int(0, 4)
    pts = (torch.rand((p.int(1, 2), n, dims), generator=g) * 10 - 3).double().round(decimals=2)
    img, _ = image(p, seed, dims=dims)
    affine = img.affine.clone()
    if p.bool():
        affine[0, 1] = 0.5
    invert = p.bool()
    lps = p.bool()
    dtype = p.pick([None, torch.float64, torch.float32, np.float64])
    harness.note("settings", dict(points=pts.tolist(), affine=affine.tolist(), invert_affine=invert, affine_lps_to_ras=lps, dtype=str(dtype)))
    why = "Landmarks and prompts are moved between world and image coordinates with this transform."
    with harness.rejects(strict=True) as r:
        t = ApplyTransformToPoints(dtype=dtype, affine=affine, invert_affine=invert, affine_lps_to_ras=lps)
        out = t(pts.clone())
    if not r.ok:
        return
    use = affine.clone()
    if lps:
        flip = torch.eye(dims + 1, dtype=torch.float64)
        flip[0, 0] = flip[1, 1] = -1
        use = flip @ use
    if invert:
        use = torch.linalg.inv(use)
    homog = torch.cat([pts, torch.ones(*pts.shape[:-1], 1, dtype=torch.float64)], dim=-1)
    want = (homog @ use.T)[..., :dims]
    check(close(out, want, 1e-3), "ApplyTransformToPoints differs from the matrix product with the affine", "points: matrix product", want.tolist(),
          torch.as_tensor(out).tolist(), why)
    if p.bool():
        dict_form(p, pts, img, invert, lps, why)
    with harness.rejects(strict=True) as r:
        back = t.inverse(out)
    if r.ok:
        check(close(back, pts, 1e-3), "The inverse of ApplyTransformToPoints does not return the original points", "points: inverse", pts.tolist(),
              torch.as_tensor(back).tolist(), why)


def dict_form(p, pts, img, invert, lps, why):
    if True:
        with harness.rejects(strict=True) as r:
            td = ApplyTransformToPointsd(keys="points", refer_keys="image", dtype=torch.float64, invert_affine=invert, affine_lps_to_ras=lps)
            res = td({"points": pts.clone(), "image": img})
        if not r.ok:
            return
        with harness.rejects(strict=True) as r:
            ta = ApplyTransformToPoints(dtype=torch.float64, affine=img.affine, invert_affine=invert, affine_lps_to_ras=lps)
            same = ta(pts.clone())
        if not r.ok:
            return
        check(close(res["points"], same, 1e-4), "ApplyTransformToPointsd with a reference image differs from ApplyTransformToPoints with the affine of that image",
              "points: dictionary form equals array form", torch.as_tensor(same).tolist(), torch.as_tensor(res["points"]).tolist(), why)
        with harness.rejects(strict=True) as r:
            undone = td.inverse(res)
        if r.ok:
            check(close(undone["points"], pts, 1e-3), "The inverse of ApplyTransformToPointsd does not return the original points", "points: dictionary inverse",
                  pts.tolist(), torch.as_tensor(undone["points"]).tolist(), why)


def mode_items(p, seed, work):
    kind = p.pick(["split", "concat", "copy", "delete", "flatten", "randlambda", "transpose", "extreme", "classification", "cubes"])
    harness.feature("items", kind)
    torch.manual_seed(seed)
    np.random.seed(seed)
    why = "Pipelines pass their data between steps with these transforms. A wrong key or value reaches the model or the saved result unnoticed."
    img, dims = image(p, seed)
    if kind == "split":
        dim = p.int(0, dims)
        keep = p.bool()
        as_list = p.bool()
        update = p.bool()
        n = img.shape[dim]
        postfixes = [f"part{i}" for i in range(n)] if p.bool() and not as_list else None
        harness.note("settings", dict(shape=list(img.shape), dim=dim, keepdim=keep, list_output=as_list, update_meta=update, output_postfixes=postfixes))
        with harness.rejects(strict=True) as r:
            out = SplitDimd("image", output_postfixes=postfixes, dim=dim, keepdim=keep, update_meta=update, list_output=as_list)({"image": img.clone()})
        if not r.ok:
            return
        parts = [o["image"] for o in out] if as_list else [out[f"image_{postfixes[i] if postfixes else i}"] for i in range(n)]
        check(len(parts) == n, "SplitDimd returns another number of items than the size of the axis", "items: split count", n, len(parts), why)
        for i, part in enumerate(parts):
            want = img.as_tensor().select(dim, i)
            want = want.unsqueeze(dim) if keep else want
            check(close(torch.as_tensor(part), want), "An item of SplitDimd is not the slice of the input", "items: split values", want.tolist(),
                  torch.as_tensor(part).tolist(), why)
    elif kind == "concat":
        n = p.int(1, 3)
        dim = p.int(0, dims)
        use_np = p.bool()
        items = {f"k{i}": (img.as_tensor() + i).numpy() if use_np else img.as_tensor() + i for i in range(n)}
        harness.note("settings", dict(shape=list(img.shape), items=n, dim=dim, type="ndarray" if use_np else "tensor"))
        with harness.rejects(strict=True) as r:
            out = ConcatItemsd(list(items), name="all", dim=dim)(dict(items))
        if not r.ok:
            return
        want = torch.cat([torch.as_tensor(v) for v in items.values()], dim=dim)
        check(close(torch.as_tensor(out["all"]), want), "ConcatItemsd differs from joining the items along the axis", "items: concat", want.tolist(),
              torch.as_tensor(out["all"]).tolist(), why)
        check(all(close(torch.as_tensor(out[k]), torch.as_tensor(v)) for k, v in items.items()), "ConcatItemsd changes the items that it joins", "items: concat keeps the items",
              None, None, why)
    elif kind == "copy":
        times = p.int(1, 3)
        two = p.bool()
        keys = ["image", "other"] if two else ["image"]
        names = [f"{k}_{t}" for t in range(times) for k in keys]
        data = {"image": img.clone(), "other": img.as_tensor().numpy() + 1}
        harness.note("settings", dict(keys=keys, times=times, names=names))
        with harness.rejects(strict=True) as r:
            out = CopyItemsd(keys, times=times, names=names)(data)
        if not r.ok:
            return
        for t in range(times):
            for k in keys:
                copy = out[f"{k}_{t}"]
                check(close(torch.as_tensor(copy), torch.as_tensor(data[k])), "A copy made by CopyItemsd differs from its source", "items: copy values",
                      torch.as_tensor(data[k]).tolist(), torch.as_tensor(copy).tolist(), why)
                before = torch.as_tensor(data[k]).clone()
                copy[...] = -5
                check(close(torch.as_tensor(out[k]), before), "Writing to a copy made by CopyItemsd changes the source", "items: copy is independent", before.tolist(),
                      torch.as_tensor(out[k]).tolist(), why)
    elif kind == "delete":
        data = {"image": 1, "label": 2, "meta": {"a": {"b": 3, "c": 4}, "d": 5}, "image_meta": 6}
        choice = p.pick(["plain", "nested", "regex", "regex_nested", "missing"])
        keys, sep, use_re, want = {
            "plain": (["label"], ".", False, {"image": 1, "meta": {"a": {"b": 3, "c": 4}, "d": 5}, "image_meta": 6}),
            "nested": (["meta.a.b"], ".", False, {"image": 1, "label": 2, "meta": {"a": {"c": 4}, "d": 5}, "image_meta": 6}),
            "regex": (["^image"], ".", True, {"label": 2, "meta": {"a": {"b": 3, "c": 4}, "d": 5}}),
            "regex_nested": (["meta/a", "label"], "/", False, {"image": 1, "meta": {"d": 5}, "image_meta": 6}),
            "missing": (["label", "image"], ".", False, {"meta": {"a": {"b": 3, "c": 4}, "d": 5}, "image_meta": 6}),
        }[choice]
        harness.note("settings", dict(data=data, keys=keys, sep=sep, use_re=use_re))
        with harness.rejects(strict=True) as r:
            out = DeleteItemsd(keys, sep=sep, use_re=use_re)(data)
        if r.ok:
            check(out == want, "DeleteItemsd removes other items than the keys name", "items: delete", want, out, why)
    elif kind == "flatten":
        sub = {"x": 1, "y": 2, "z": 3}
        data = {"pred": dict(sub), "image": 0}
        choose = [k for k in sub if p.bool()] or None
        delete = p.bool()
        prefix = p.pick([None, "out"])
        harness.note("settings", dict(data=data, sub_keys=choose, delete_keys=delete, prefix=prefix))
        with harness.rejects(strict=True) as r:
            out = FlattenSubKeysd("pred", sub_keys=choose, delete_keys=delete, prefix=prefix)(data)
        if not r.ok:
            return
        want = {"image": 0}
        if not delete:
            want["pred"] = dict(sub)
        for k in choose or sub:
            want[f"{prefix}_{k}" if prefix else k] = sub[k]
        check(out == want, "FlattenSubKeysd does not move the chosen sub-items to the top level", "items: flatten", want, out, why)
    elif kind == "randlambda":
        prob = p.pick([0.0, 1.0, 0.5])
        overwrite = p.bool()
        track = p.bool()
        harness.note("settings", dict(shape=list(img.shape), prob=prob, overwrite=overwrite, track_meta=track, func="x + 3", inv_func="x - 3"))
        with harness.rejects(strict=True) as r:
            t = RandLambdad("image", func=lambda x: x + 3, inv_func=lambda x: x - 3, prob=prob, overwrite=overwrite, track_meta=track)
            t.set_random_state(seed)
            out = t({"image": img.clone()})
        if not r.ok:
            return
        got = torch.as_tensor(out["image"])
        same, added = close(got, img.as_tensor()), close(got, img.as_tensor() + 3)
        allowed = (same if prob == 0 or not overwrite else added) if prob in (0.0, 1.0) else (same or added)
        check(allowed, "RandLambdad does not apply the function with the given probability", "items: random lambda", "x or x + 3 by probability and overwrite", got.tolist(), why)
        if track and overwrite:
            with harness.rejects(strict=True) as r:
                back = t.inverse(out)
            if r.ok:
                check(close(torch.as_tensor(back["image"]), img.as_tensor()), "The inverse of RandLambdad does not return the input", "items: random lambda inverse",
                      img.tolist(), torch.as_tensor(back["image"]).tolist(), why)
    elif kind == "transpose":
        order = [int(i) for i in np.random.default_rng(p.int(0, 20)).permutation(dims + 1)]
        harness.note("settings", dict(shape=list(img.shape), indices=order))
        with harness.rejects(strict=True) as r:
            t = Transposed("image", indices=order if p.bool() or True else None)
            out = t({"image": img.clone()})
        if not r.ok:
            return
        want = img.as_tensor().permute(order)
        check(close(torch.as_tensor(out["image"]), want), "Transposed differs from a permutation of the axes", "items: transpose", want.tolist(),
              torch.as_tensor(out["image"]).tolist(), why)
        with harness.rejects(strict=True) as r:
            back = t.inverse(out)
        if r.ok:
            check(close(torch.as_tensor(back["image"]), img.as_tensor()), "The inverse of Transposed does not return the input", "items: transpose inverse",
                  img.tolist(), torch.as_tensor(back["image"]).tolist(), why)
    elif kind == "extreme":
        shape = [p.int(3, 7) for _ in range(dims)]
        label = torch.zeros([1, *shape])
        lo = [p.int(0, s - 2) for s in shape]
        label[(0, *[slice(a, a + p.int(1, 2)) for a in lo])] = 1
        im = torch.rand([p.int(1, 2), *shape])
        sigma = p.pick([3.0, 1.0, 0.5])
        rmin, rmax = p.pick([(-1.0, 1.0), (0.0, 1.0), (0.0, 255.0)])
        harness.note("settings", dict(label=label.tolist(), image_channels=im.shape[0], sigma=sigma, rescale_min=rmin, rescale_max=rmax))
        with harness.rejects(strict=True) as r:
            t = AddExtremePointsChanneld("image", label_key="label", sigma=sigma, rescale_min=rmin, rescale_max=rmax)
            t.set_random_state(seed)
            out = t({"image": im.clone(), "label": label})
        if not r.ok:
            return
        got = torch.as_tensor(out["image"])
        check(tuple(got.shape) == (im.shape[0] + 1, *shape) and close(got[:-1], im), "AddExtremePointsChanneld does not append one channel to the unchanged image",
              "items: extreme points channel shape", [im.shape[0] + 1, *shape], list(got.shape), why)
        check(float(got[-1].min()) >= rmin - 1e-4 and float(got[-1].max()) <= rmax + 1e-4, "The extreme points channel leaves the rescale range",
              "items: extreme points channel range", [rmin, rmax], [float(got[-1].min()), float(got[-1].max())], why)
    elif kind == "classification":
        rows = p.int(1, 3)
        classes = p.int(1, 3)
        delimiter = p.pick([",", "\t", ";"])
        overwrite = p.bool()
        folder = os.path.join(work, "out")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "predictions.csv")
        if p.bool():
            with open(path, "w") as f:
                f.write(f"old{delimiter}0.5\n")
        existed = os.path.exists(path)
        harness.note("settings", dict(rows=rows, classes=classes, delimiter=delimiter, overwrite=overwrite, file_exists=existed))
        with harness.rejects(strict=True) as r:
            saver = SaveClassificationd("pred", meta_keys="meta", output_dir=folder, filename="predictions.csv", delimiter=delimiter, overwrite=overwrite)
            preds = []
            for i in range(rows):
                pred = MetaTensor(torch.arange(classes).float() + i)
                preds.append(pred)
                saver({"pred": pred, "meta": {"filename_or_obj": f"case{i}"}})
        if not r.ok:
            return
        with open(path, newline="") as f:
            got = list(csv.reader(f, delimiter=delimiter))
        want = ([["old", "0.5"]] if existed and not overwrite else []) + [[f"case{i}"] + [str(float(v)) for v in pred.tolist()] for i, pred in enumerate(preds)]
        check(got == want, "SaveClassificationd writes other rows than the predictions", "items: classification file", want, got, why)
    else:
        shape = [p.int(4, 8) for _ in range(3)]
        vol = torch.zeros(shape)
        lo = [p.int(1, s - 3) for s in shape]
        hi = [min(s - 1, a + p.int(1, 3)) for s, a in zip(shape, lo)]
        vol[tuple(slice(a, b) for a, b in zip(lo, hi))] = 1
        spacing = p.pick([None, 1.0, 2.0, (1.0, 0.5, 2.0)])
        level = p.pick([0.5, None, 0.9])
        normals = p.bool()
        batch = p.bool()
        harness.note("settings", dict(shape=shape, box=[lo, hi], spacing=spacing, level=level, return_normals_values=normals, channel_axis=batch))
        with harness.rejects(strict=True) as r:
            res = MarchingCubes(level=level, spacing=spacing, return_normals_values=normals)(vol[None] if batch else vol)
        if not r.ok:
            return
        verts, faces = (res[0], res[1]) if isinstance(res, (tuple, list)) else (res.vertices, res.faces)
        verts, faces = np.asarray(verts), np.asarray(faces)
        scale = np.ones(3) if spacing is None else np.broadcast_to(np.asarray(spacing, dtype=float), (3,))
        check(verts.ndim == 2 and verts.shape[1] == 3 and len(verts) > 0 and faces.max() < len(verts) and faces.min() >= 0,
              "MarchingCubes returns faces that name a vertex that does not exist", "items: marching cubes faces", f"indices below {len(verts)}",
              [int(faces.min()), int(faces.max())] if faces.size else [], why)
        low, high = (np.asarray(lo) - 1) * scale, np.asarray(hi) * scale
        check(bool((verts >= low - 1e-4).all() and (verts <= high + 1e-4).all()), "The surface of a box leaves the neighborhood of the box",
              "items: marching cubes surface stays at the object", [low.tolist(), high.tolist()], [verts.min(0).tolist(), verts.max(0).tolist()], why)


def mode_normalize(p, seed, work):
    """NormalizeIntensity and its inverse: the inverse gives the image back, also where only non-zero voxels were changed."""
    channels, shape = p.int(1, 3), [max(p.int(1, 4), 2) for _ in range(p.pick([2, 3]))]
    count = channels * int(np.prod(shape))
    values = [float(p.pick([0, 0, 1, 2, 3, 5, -2, 7])) + (p.int(0, 9) / 10 if p.int(0, 3) == 0 else 0.0) for _ in range(count)]
    dtype = p.pick([torch.float32, torch.float64, torch.int16])
    base = torch.tensor(values, dtype=torch.float64).reshape(channels, *shape)
    if dtype == torch.int16:
        base = base.round()
    img = MetaTensor(base.to(dtype))
    kw = {"nonzero": p.bool(), "channel_wise": p.bool()}
    given = p.pick(["none", "none", "both", "subtrahend", "divisor"])
    if given in ("both", "subtrahend"):
        kw["subtrahend"] = [float(p.pick([0, 1, 2, 5])) for _ in range(channels)] if kw["channel_wise"] else float(p.pick([0, 1, 2, 5]))
    if given in ("both", "divisor"):
        kw["divisor"] = [float(p.pick([1, 2, 0.5, 4])) for _ in range(channels)] if kw["channel_wise"] else float(p.pick([1, 2, 0.5, 4]))
    how = p.pick(["array", "dictionary", "compose"])
    harness.note("settings", {**kw, "how": how, "dtype": str(dtype), "shape": [channels, *shape]})
    harness.feature("normalize", how, kw["nonzero"], kw["channel_wise"], given)
    harness.code("from monai.transforms import NormalizeIntensity, NormalizeIntensityd, Compose, Flipd", "from monai.data import MetaTensor",
                 f"img = MetaTensor(torch.tensor({base.tolist()!r}, dtype={dtype}))", f"t = NormalizeIntensity(**{kw!r})", "out = t(img.clone())", "print(t.inverse(out.clone()) - img)")
    with harness.rejects(strict=True) as r:  # the intensity target checks that the input stays as it was, so each call gets a copy
        if how == "array":
            t = NormalizeIntensity(**kw)
            out = t(img.clone())
            kept = out.clone()
            back = t.inverse(out)
        elif how == "dictionary":
            t = NormalizeIntensityd("image", **kw)
            out = t({"image": img.clone()})["image"]
            kept = out.clone()
            back = t.inverse({"image": out})["image"]
        else:
            t = Compose([NormalizeIntensityd("image", **kw), Flipd("image", spatial_axis=0)])
            done = t({"image": img.clone()})
            out = torch.flip(done["image"], dims=[1])
            kept = out.clone()
            back = t.inverse(done)["image"]
    if not r.ok:
        return
    # the forward pass against the definition
    want = base.clone()
    for c in ([slice(i, i + 1) for i in range(channels)] if kw["channel_wise"] else [slice(None)]):
        part = want[c]
        mask = part != 0 if kw["nonzero"] else torch.ones_like(part, dtype=torch.bool)
        if not mask.any():
            continue
        index = c.start if kw["channel_wise"] else None
        sub = kw.get("subtrahend")
        div = kw.get("divisor")
        sub = float(part[mask].mean()) if sub is None else (sub[index] if index is not None else sub)
        if div is None:
            div = float(part[mask].std(unbiased=False))
            if div <= 1e-6 * float(part[mask].abs().max()):
                return  # one value in every voxel: its standard deviation is 0 or a rounding error, see the intensity target
        else:
            div = div[index] if index is not None else div
        part[mask] = (part[mask] - sub) / div
    spread = float(base.abs().max()) + 1.0
    if how != "compose":
        check(close(kept.as_tensor(), want, tol=2e-3 * spread), "NormalizeIntensity gives other values than (image - subtrahend) / divisor", "normalize: forward", want, kept.as_tensor())
    check(isinstance(back, MetaTensor) and tuple(back.shape) == tuple(img.shape), "The inverse of NormalizeIntensity returns another shape or type than the image", "normalize: inverse shape",
          tuple(img.shape), tuple(back.shape))
    check(close(back.as_tensor(), base, tol=2e-3 * spread), "The inverse of NormalizeIntensity does not give the image back", "normalize: inverse values", base, back.as_tensor())
    check(not back.applied_operations, "The inverse of NormalizeIntensity leaves its record on the image", "normalize: record removed", [], back.applied_operations)
    if how == "array":
        with harness.rejects(RuntimeError, ValueError, KeyError, IndexError) as refusal:
            NormalizeIntensity(**kw).inverse(Flip(0)(MetaTensor(base.float())))
        check(not refusal.ok, "NormalizeIntensity.inverse accepts an image whose last step was another transform", "normalize: foreign record", "RuntimeError", "accepted")


def mode_batch(p, seed, work):
    """``BatchInverseTransform`` undoes a chain on a whole batch; ``Decollated`` and the ``DecollateBatch`` handler split a batch."""
    from ignite.engine import Engine, Events

    from monai.data import DataLoader, Dataset, decollate_batch, pad_list_data_collate
    from monai.handlers import DecollateBatch
    from monai.transforms import BatchInverseTransform, Compose, Decollated
    from monai.engines.utils import IterationEvents

    part = p.pick(["inverse", "decollated", "handler"])
    harness.feature("batch part", part)
    if part == "inverse":
        dims = p.pick([2, 3])
        count, batch_size = p.int(1, 4), p.int(1, 3)
        ragged = p.bool()
        base_shape = [p.int(1, 2)] + [p.int(2, 6) for _ in range(dims)]
        items = []
        for i in range(count):
            shape = [base_shape[0]] + [p.int(2, 6) for _ in range(dims)] if ragged and i else base_shape
            g = torch.Generator().manual_seed(seed + i)
            items.append({"image": MetaTensor(torch.randperm(int(np.prod(shape)), generator=g).float().reshape(shape) + 1), "name": f"case{i}"})
        steps = [lossless_step(p, dims, ["image"]) for _ in range(p.int(1, 3))]
        invertible = p.int(0, 5) != 0
        chain = Compose([t for _, t in steps]) if invertible else (lambda d: d)
        collate = pad_list_data_collate if ragged or p.bool() else None
        loader = DataLoader(Dataset(items, transform=chain), batch_size=batch_size, collate_fn=collate) if collate else DataLoader(Dataset(items, transform=chain), batch_size=batch_size)
        harness.note("settings", dict(steps=[n for n, _ in steps] if invertible else "a plain function (not a chain)", images=[list(d["image"].shape) for d in items], batch_size=batch_size,
                                      collate="pad_list_data_collate" if collate else "default"))
        harness.code("inverter = BatchInverseTransform(chain, loader)\nrestored = inverter(next(iter(loader)))",
                     imports=["from monai.transforms import BatchInverseTransform", "from monai.data import DataLoader, Dataset, pad_list_data_collate"])
        try:
            batch = next(iter(loader))
        except RuntimeError:
            return  # a chain that gives images of other sizes cannot be stacked without padding
        inverter = BatchInverseTransform(chain, loader)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            restored = inverter(batch)
        n = min(batch_size, count)
        check(isinstance(restored, list) and len(restored) == n, "BatchInverseTransform does not return one item for each image of the batch", "batch: item count", n,
              len(restored) if isinstance(restored, list) else type(restored).__name__)
        if not invertible:
            check(any("not invertible" in str(w.message) for w in caught), "BatchInverseTransform is silent about a transform that it cannot undo", "batch: plain function warning",
                  "a warning", "no warning")
            return
        for i in range(n):
            got = restored[i]["image"]
            if collate and not close(got, items[i]["image"]):
                harness.check(False, "BatchInverseTransform after padded collation cuts real voxels off an image and keeps padding", check="batch: restored image after padded collation",
                              expected=dict(item=i, image=items[i]["image"].tolist()), got=got.tolist(), priority=harness.MID,
                              why=WHY + " `PadListDataCollate.inverse` removes the padding with a centre crop. The padding is not centred when it has an odd width, so "
                                        "the crop is off by one voxel.")
            check(close(got, items[i]["image"]), "BatchInverseTransform does not give back the original image of a batch item after steps that only move voxels",
                  "batch: restored image", dict(item=i, shape=list(items[i]["image"].shape)), dict(shape=list(got.shape)))
            check(restored[i]["name"] == f"case{i}", "BatchInverseTransform mixes up the other entries of the batch items", "batch: other entries", f"case{i}", restored[i]["name"])
            check(len(got.applied_operations) == 0, "an image restored by BatchInverseTransform still lists applied operations", "batch: operations left", 0, len(got.applied_operations))
        return
    size = p.int(1, 4)
    g = torch.Generator().manual_seed(seed)
    batch = {"image": torch.randn(size, 1, 3, 3, generator=g), "label": torch.arange(size), "name": [f"case{i}" for i in range(size)]}
    if part == "decollated":
        keys = p.pick([None, "image", ["image", "name"], ["label", "missing"], ["image", "label", "name"]])
        allow, as_list = p.bool(), p.int(0, 5) == 0
        detach = p.bool()
        batch["image"].requires_grad_(p.bool())
        harness.note("settings", dict(keys=keys, allow_missing_keys=allow, detach=detach, input="list" if as_list else "dict", batch=size))
        harness.code(f"Decollated(keys={keys!r}, detach={detach}, allow_missing_keys={allow})(batch)", imports=["from monai.transforms import Decollated"])
        splitter = Decollated(keys=keys, detach=detach, allow_missing_keys=allow)
        key_list = [keys] if isinstance(keys, str) else keys
        if as_list:
            rows = [{"image": batch["image"][i], "label": batch["label"][i]} for i in range(size)]
            if keys is not None:
                with harness.rejects(TypeError):
                    splitter(rows)
                return
            got = splitter([torch.stack([r["image"] for r in rows]), torch.stack([r["label"] for r in rows])])
            check(len(got) == size and all(close(got[i][0].detach(), batch["image"][i].detach()) and int(got[i][1]) == i for i in range(size)),
                  "Decollated without keys does not split a list of batched tensors into one list for each item", "batch: list input", size, len(got))
            return
        if keys is not None and "missing" in key_list and not allow:
            with harness.rejects(KeyError):
                splitter(batch)
            return
        got = splitter(batch)
        want_keys = sorted(batch) if keys is None else sorted(k for k in key_list if k in batch)
        check(len(got) == size and all(sorted(row) == want_keys for row in got), "Decollated does not give one dictionary with the chosen keys for each batch item",
              "batch: decollated keys", dict(items=size, keys=want_keys), dict(items=len(got), keys=sorted(got[0]) if got else None))
        for i, row in enumerate(got):
            same = all((row[k] == batch[k][i]) if k == "name" else close(torch.as_tensor(row[k]).detach(), batch[k][i].detach()) for k in want_keys)
            check(same, "Decollated gives a batch item the values of another item", "batch: decollated values", f"item {i}", "other values")
            if "image" in row:
                check(row["image"].requires_grad == (batch["image"].requires_grad and not detach), "Decollated does not follow `detach` for a tensor that tracks gradients",
                      "batch: detach", batch["image"].requires_grad and not detach, row["image"].requires_grad)
        return
    event = p.pick(["MODEL_COMPLETED", "ITERATION_COMPLETED", "model_completed", "EPOCH_COMPLETED"])
    do_batch, do_output = p.bool(), p.bool()
    batch_keys = p.pick([None, "image", ["image", "name"]])
    output_keys = p.pick([None, "pred"])
    output_form = p.pick(["dict", "list", "tensor"])
    harness.note("settings", dict(event=event, decollate_batch=do_batch, decollate_output=do_output, batch_keys=batch_keys, output_keys=output_keys, output=output_form, batch=size))
    harness.code(f"DecollateBatch(event={event!r}, decollate_batch={do_batch}, batch_keys={batch_keys!r}, decollate_output={do_output}, output_keys={output_keys!r}).attach(engine)",
                 imports=["from monai.handlers import DecollateBatch"])
    if event == "EPOCH_COMPLETED":
        with harness.rejects(ValueError):
            DecollateBatch(event=event)
        return
    pred = batch["image"] * 2

    def step(engine, data):
        engine.state.output = {"pred": pred, "loss": torch.tensor(0.5)} if output_form == "dict" else [pred, batch["label"]] if output_form == "list" else pred
        engine.fire_event(IterationEvents.MODEL_COMPLETED)
        seen["at_model"] = isinstance(engine.state.batch, list)
        return engine.state.output

    seen = {}
    engine = Engine(step)
    engine.register_events(*IterationEvents)
    if output_form == "list" and output_keys is not None and do_output:
        handler = DecollateBatch(event=event, detach=True, decollate_batch=do_batch, batch_keys=batch_keys, decollate_output=do_output, output_keys=output_keys)
        handler.attach(engine)
        with harness.rejects(TypeError):
            engine.run([batch], max_epochs=1)
        return
    handler = DecollateBatch(event=event, detach=True, decollate_batch=do_batch, batch_keys=batch_keys, decollate_output=do_output, output_keys=output_keys)
    handler.attach(engine)
    engine.add_event_handler(Events.ITERATION_COMPLETED, lambda e: seen.update(batch=e.state.batch, output=e.state.output))
    engine.run([batch], max_epochs=1)
    check(seen["at_model"] == (do_batch and event.upper() == "MODEL_COMPLETED"), "DecollateBatch does not split the batch at the event that it was given", "batch: handler event",
          do_batch and event.upper() == "MODEL_COMPLETED", seen["at_model"])
    if do_batch:
        key_list = sorted(batch) if batch_keys is None else sorted([batch_keys] if isinstance(batch_keys, str) else batch_keys)
        ok = isinstance(seen["batch"], list) and len(seen["batch"]) == size and all(sorted(row) == key_list and close(row["image"], batch["image"][i]) for i, row in enumerate(seen["batch"]))
        check(ok, "DecollateBatch does not turn engine.state.batch into one dictionary with the chosen keys for each item", "batch: handler batch", dict(items=size, keys=key_list),
              type(seen["batch"]).__name__)
    else:
        check(seen["batch"] is batch, "DecollateBatch changes the batch although decollate_batch is off", "batch: handler batch kept", "the same object", type(seen["batch"]).__name__)
    out = seen["output"]
    if not do_output or output_form == "tensor":
        check(not isinstance(out, list) or output_form == "list", "DecollateBatch changes an output that it must leave alone", "batch: handler output kept", output_form, type(out).__name__)
        return
    if output_form == "dict":
        want_keys = ["loss", "pred"] if output_keys is None else ["pred"]
        ok = len(out) == size and all(sorted(row) == want_keys and close(row["pred"], pred[i]) and (output_keys is not None or float(row["loss"]) == 0.5) for i, row in enumerate(out))
        check(ok, "DecollateBatch does not turn engine.state.output into one dictionary for each item (a single number is copied to every item)", "batch: handler output",
              dict(items=size, keys=want_keys), dict(items=len(out), keys=sorted(out[0]) if out and isinstance(out[0], dict) else None))
    else:
        ok = len(out) == size and all(close(row[0], pred[i]) and int(row[1]) == i for i, row in enumerate(out))
        check(ok, "DecollateBatch does not turn a list output into one list for each item", "batch: handler list output", size, len(out))


RUN = {"batch": mode_batch, "invertd": mode_invertd, "single": mode_single, "heatmap": mode_heatmap, "points": mode_points, "items": mode_items, "normalize": mode_normalize}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    seed = p.int(0, 20)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    work = tempfile.mkdtemp(dir=WORK)
    try:
        RUN[mode](p, seed, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def seeds():
    """Per mode, inputs of several lengths: the last byte picks the mode."""
    fills = [bytes(40)] + [bytes((7 * i + 19 * j + 41 * k + j * k) % 256 for j in range(60 + 20 * (k % 5))) for i in range(1) for k in range(16)]
    return [fill + bytes([m]) for m in range(len(MODES)) for fill in fills]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
