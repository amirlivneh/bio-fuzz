#!/usr/bin/env python3
"""Fuzz MONAI's smaller helpers against direct calculations.

1. ``points``: point-prompt helpers (``keep_components_with_positive_points``,
   ``keep_merge_components_with_points``, ``sample_points_from_label``, ``convert_points_to_disc``),
   extreme points, ``compute_voronoi_regions_fast`` and ``distance_transform_edt`` vs SciPy, and
   ``copypaste_arrays``.
2. ``meta``: ``sync_meta_info``, ``convert_applied_interp_mode``, ``get_number_image_type_conversions``,
   ``allow_missing_keys_mode``, ``print_transform_backends`` and the ``adaptor`` functions.
3. ``text``: ``list_to_dict``, ``str2list``, ``str2bool``, the version comparison helpers against a tuple
   comparison, and ``safe_dtype_range`` against NumPy.
4. ``profiling``: ``PerfContext``, the ``torch_profiler_*`` decorators and ``WorkflowProfiler`` return the
   result of the function they wrap and report each profiled name.
5. ``metrics``: ``CumulativeAverage`` vs a weighted mean, the FROC helpers vs a direct count, the embedding
   collapse scores stay between 0 and 1, multi-scale SSIM of an image with itself is 1, and Dice for each
   connected component of a perfect prediction is 1.
6. ``losses``: ``BoundaryLoss`` vs SciPy distance maps, ``SURELoss`` against its formula.
7. ``visualize``: ``VanillaGrad`` vs autograd, ``SmoothGrad``, guided back-propagation,
   ``OcclusionSensitivity``, ``matshow3d``, ``blend_images`` and the TensorBoard image writer.
"""

import contextlib
import io
import logging
import os
import random
import shutil
import tempfile
import warnings

from biofuzz import harness
import numpy as np
from scipy import ndimage

with harness.instrumented_imports("monai"):
    import torch
    from torch import nn

    from monai.data import MetaTensor
    from monai.losses import BoundaryLoss, SURELoss
    from monai.losses.sure_loss import sure_loss_function
    from monai.metrics import (
        CumulativeAverage,
        DiceMetric,
        MultiScaleSSIMMetric,
        compute_fp_tp_probs,
        compute_fp_tp_probs_nd,
        compute_froc_curve_data,
        compute_froc_score,
        compute_ms_ssim,
    )
    from monai.metrics.embedding_collapse import EmbeddingCollapseMetric, compute_embedding_collapse
    from monai.metrics.utils import compute_voronoi_regions_fast
    from monai.transforms import AddExtremePointsChannel, Compose, Flipd, Lambda, ScaleIntensityd, SpatialPadd
    from monai.transforms.adaptors import adaptor, apply_alias, to_kwargs
    from monai.transforms.utils import (
        allow_missing_keys_mode,
        convert_applied_interp_mode,
        convert_points_to_disc,
        copypaste_arrays,
        distance_transform_edt,
        extreme_points_to_image,
        get_extreme_points,
        get_number_image_type_conversions,
        keep_components_with_positive_points,
        keep_merge_components_with_points,
        print_transform_backends,
        sample_points_from_label,
        sync_meta_info,
    )
    from monai.utils.misc import list_to_dict, str2bool, str2list
    from monai.utils.module import compute_capabilities_after, parse_version_strs, pytorch_after, version_geq, version_leq
    from monai.utils.profiling import PerfContext, WorkflowProfiler, torch_profiler_full, torch_profiler_time_cpu_gpu, torch_profiler_time_end_to_end
    from monai.utils.type_conversion import safe_dtype_range
    from monai.visualize import GuidedBackpropGrad, OcclusionSensitivity, SmoothGrad, VanillaGrad, blend_images, matshow3d
    from monai.visualize.img2tensorboard import plot_2d_or_3d_image

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

MODES = ["points", "meta", "text", "profiling", "metrics", "losses", "visualize"]
WORK = tempfile.mkdtemp(prefix="fuzz_utilities_")
WHY = "Pipelines call these helpers without a second look. A wrong result here changes a mask, a metric or a setting with no error."
FULL = np.ones((3, 3, 3), dtype=bool)


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def close(a, b, tol=1e-4):
    a, b = torch.as_tensor(np.asarray(a)).double(), torch.as_tensor(np.asarray(b)).double()
    return a.shape == b.shape and bool(torch.allclose(a, b, atol=tol, rtol=tol, equal_nan=True))


def blobs(p, shape, count):
    """A volume of zeros with ``count`` boxes; box ``i`` holds the value ``i + 1``."""
    vol = np.zeros(shape, dtype=np.int64)
    for i in range(count):
        lo = [p.int(0, s - 1) for s in shape]
        hi = [min(s, a + p.int(1, 3)) for s, a in zip(shape, lo)]
        vol[tuple(slice(a, b) for a, b in zip(lo, hi))] = i + 1
    return vol


def mode_points(p, seed, work):
    kind = p.pick(["positive", "merge", "sample", "disc", "extreme", "voronoi", "edt", "copypaste"])
    harness.feature("points", kind)
    random.seed(seed)
    shape = [p.int(2, 7) for _ in range(3)]
    if kind == "positive":
        mask = blobs(p, shape, p.int(1, 4)) > 0
        img = torch.as_tensor(np.where(mask, 2.0, -3.0).astype(np.float32))[None, None]
        npts = p.int(1, 3)
        coords = torch.as_tensor([[[p.int(0, s - 1) for s in shape] for _ in range(npts)]]).float()
        labels = torch.as_tensor([[p.pick([1, 1, 0, 3, -1]) for _ in range(npts)]])
        harness.note("settings", dict(mask=mask.astype(int).tolist(), points=coords.tolist(), point_labels=labels.tolist()))
        with harness.rejects(strict=True) as r:
            out = keep_components_with_positive_points(img.clone(), point_coords=coords, point_labels=labels)
        if not r.ok:
            return
        comps, _ = ndimage.label(mask, structure=FULL)
        positive = [tuple(int(v) for v in c) for c, lab in zip(coords[0].tolist(), labels[0].tolist()) if lab in (1, 3)]
        if not positive:
            check(torch.equal(out, img), "Without a positive point the prediction changes", "points: no positive point", img, out)
            return
        hit = {int(comps[c]) for c in positive} - {0}
        want = np.isin(comps, sorted(hit))
        got = (out[0, 0] > 0).numpy()
        check(np.array_equal(got & want, want), "A region that holds a positive point is removed", "points: clicked region kept", want.astype(int).tolist(),
              got.astype(int).tolist(), why="The organ that the user clicked disappears from the segmentation.")
        check(np.array_equal(got, want), "A region without a positive point stays in the prediction", "points: other regions removed", want.astype(int).tolist(),
              got.astype(int).tolist(), why="Point-only inference keeps false positive regions that it promises to remove.")
    elif kind == "merge":
        pos = blobs(p, shape, p.int(1, 3)) > 0
        neg = blobs(p, shape, p.int(1, 3)) > 0
        npts = p.int(1, 3)
        coords = np.asarray([[[p.int(0, s - 1) for s in shape] for _ in range(npts)]], dtype=np.float32)
        labels = np.asarray([[p.pick([1, 0, 3, 2, -1]) for _ in range(npts)]])
        margins = p.int(1, 3)
        as_tensor = p.bool()
        harness.note("settings", dict(img_pos=pos.astype(int).tolist(), img_neg=neg.astype(int).tolist(), points=coords.tolist(), point_labels=labels.tolist(), margins=margins))
        conv = torch.as_tensor if as_tensor else (lambda v: v)
        with harness.rejects(strict=True) as r:
            out = keep_merge_components_with_points(conv(pos[None, None]), conv(neg[None, None]), conv(coords), conv(labels), margins=margins)
        if not r.ok:
            return
        out = np.asarray(out)[0, 0].astype(bool)
        cp, _ = ndimage.label(pos, structure=FULL)
        cn, _ = ndimage.label(neg, structure=FULL)
        direct = np.zeros(shape, dtype=bool)
        for c, lab in zip(coords[0].astype(int).tolist(), labels[0].tolist()):
            comp = cp if lab in (1, 3) else cn if lab in (0, 2) else None
            if comp is not None and comp[tuple(c)] > 0:
                direct |= comp == comp[tuple(c)]
        check(np.array_equal(out & direct, direct), "A region that holds a point of its own kind is missing from the merged mask", "points: merge keeps clicked regions",
              direct.astype(int).tolist(), out.astype(int).tolist())
        check(not (out & ~(pos | neg)).any(), "The merged mask holds voxels of neither input mask", "points: merge inside inputs", (pos | neg).astype(int).tolist(),
              out.astype(int).tolist())
        if margins == 1:
            check(np.array_equal(out, direct), "With margins=1 the merged mask holds a region that no point touches", "points: merge exact", direct.astype(int).tolist(),
                  out.astype(int).tolist())
    elif kind == "sample":
        vol = blobs(p, shape, p.int(1, 3))
        label_set = [p.int(0, 4) for _ in range(p.int(1, 3))]
        kw = dict(max_ppoint=p.int(1, 3), max_npoint=p.int(0, 2), use_center=p.bool())
        harness.note("settings", dict(labels=vol.tolist(), label_set=label_set, **kw))
        with harness.rejects(strict=True) as r:
            point, point_label = sample_points_from_label(torch.as_tensor(vol)[None, None], label_set, **kw)
        if not r.ok:
            return
        total = kw["max_ppoint"] + kw["max_npoint"]
        check(list(point.shape) == [len(label_set), total, 3] and list(point_label.shape) == [len(label_set), total], "The sampled points have another size than documented",
              "points: sample sizes", [len(label_set), total, 3], list(point.shape))
        present = set(np.unique(vol).tolist())
        for row, cls in enumerate(label_set):
            flags = point_label[row].long().tolist()
            if cls not in present:
                check(all(f == -1 for f in flags), "A class that is absent from the image gets a real point", "points: sample absent class", -1, flags)
                continue
            check(flags.count(1) == min(kw["max_ppoint"], int((vol == cls).sum())) or flags.count(1) >= 1, "A present class gets no positive point", "points: sample positives",
                  ">= 1", flags)
            for xyz, flag in zip(point[row].long().tolist(), flags):
                value = int(vol[tuple(xyz)])
                if flag == 1:
                    check(value == cls, "A positive point lies outside its class", "points: sample positive point", cls, dict(point=xyz, label_there=value))
                elif flag == 0:
                    check(value != cls, "A negative point lies on its own class", "points: sample negative point", f"not {cls}", dict(point=xyz, label_there=value))
    elif kind == "disc":
        npts = p.int(1, 3)
        point = torch.as_tensor([[[p.int(0, s - 1) for s in shape] for _ in range(npts)]]).float()
        label = torch.as_tensor([[p.pick([0, 1, 2, 3, -1]) for _ in range(npts)]])
        radius = p.int(1, 3)
        disc = p.bool()
        harness.note("settings", dict(image_size=shape, point=point.tolist(), point_label=label.tolist(), radius=radius, disc=disc))
        with harness.rejects(strict=True) as r:
            out = convert_points_to_disc(shape, point, label, radius=radius, disc=disc)
        if not r.ok:
            return
        grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).astype(np.float64)
        want = np.zeros((1, 2, *shape))
        for xyz, lab in zip(point[0].tolist(), label[0].tolist()):
            if lab < 0:
                continue
            d2 = ((grid - np.asarray(xyz)) ** 2).sum(-1)
            want[0, 0 if lab in (0, 2) else 1] += (d2 < radius**2) if disc else np.exp(-d2 / (2 * radius**2))
        check(close(out, want), "convert_points_to_disc draws another mask than the points define", "points: disc", want, out,
              why="The click map that the network sees marks other voxels than the user clicked.")
    elif kind == "extreme":
        nd = p.pick([2, 3])
        vol = blobs(p, shape, p.int(1, 2))[(0,) * (3 - nd)]
        background = 0
        as_tensor = p.bool()
        harness.note("settings", dict(image=vol.tolist()))
        rs = np.random.RandomState(seed)
        with harness.rejects(strict=True) as r:
            pts = get_extreme_points(torch.as_tensor(vol) if as_tensor else vol, rand_state=rs, background=background, pert=0.0)
        if not r.ok:
            check((vol == 0).all(), "get_extreme_points refuses a mask that has foreground", "points: extreme refused", "points", str(r.error))
            return
        fg = np.argwhere(vol != 0)
        check(len(pts) == 2 * nd, "get_extreme_points does not return two points for each axis", "points: extreme count", 2 * nd, len(pts))
        for i in range(nd):
            lo, hi = pts[2 * i], pts[2 * i + 1]
            check(vol[tuple(lo)] != 0 and vol[tuple(hi)] != 0 and lo[i] == fg[:, i].min() and hi[i] == fg[:, i].max(),
                  "An extreme point is not a foreground voxel at the lowest or highest position of its axis", "points: extreme position",
                  dict(axis=i, lowest=int(fg[:, i].min()), highest=int(fg[:, i].max())), dict(low_point=lo, high_point=hi),
                  why="Extreme-point annotation trains on points that are not on the object border.")
        sigma = p.pick([0.0, 1.0, 2.0])
        lo_v, hi_v = p.pick([(-1.0, 1.0), (0.0, 1.0), (0.0, 255.0)])
        if len(set(pts)) < vol.size:
            with harness.rejects(strict=True) as r:
                im = extreme_points_to_image(pts, label=vol[None], sigma=sigma, rescale_min=lo_v, rescale_max=hi_v)
                rs2 = np.random.RandomState(seed)
                tr = AddExtremePointsChannel(background=background, pert=0.0)
                tr.set_random_state(state=rs2)
                both = tr(vol[None].astype(np.float32), label=vol[None], sigma=sigma, rescale_min=lo_v, rescale_max=hi_v)
            if r.ok:
                check(list(im.shape) == [1, *vol.shape] and close(im.min(), lo_v) and close(im.max(), hi_v), "The extreme point image is not rescaled to the requested range",
                      "points: extreme image range", (lo_v, hi_v), (float(im.min()), float(im.max())))
                check(all(close(im[0][tuple(pt)], hi_v, 1e-3) for pt in pts) if sigma == 0.0 else True, "Without smoothing an extreme point does not hold the highest value",
                      "points: extreme image peaks", hi_v, [float(im[0][tuple(pt)]) for pt in pts])
                check(list(both.shape) == [2, *vol.shape], "AddExtremePointsChannel does not add one channel", "points: extreme channel", [2, *vol.shape], list(both.shape))
    elif kind == "voronoi":
        nd = p.pick([2, 3])
        vol = blobs(p, shape, p.int(0, 4))[(0,) * (3 - nd)]
        as_tensor = p.bool()
        harness.note("settings", dict(labels=vol.tolist()))
        with harness.rejects(strict=True) as r:
            out = np.asarray(compute_voronoi_regions_fast(torch.as_tensor(vol) if as_tensor else vol))
        if not r.ok:
            return
        check(out.shape == vol.shape, "The Voronoi map has another size than the labels", "points: voronoi size", vol.shape, out.shape)
        if not (vol > 0).any():
            check(not out.any(), "The Voronoi map of an empty image is not empty", "points: voronoi empty", 0, out.tolist())
            return
        comps, num = ndimage.label(vol > 0, structure=np.ones((3,) * nd))
        check(len(np.unique(out)) == num and out.min() >= 1, "The Voronoi map does not hold exactly one region for each connected component", "points: voronoi regions", num,
              np.unique(out).tolist())
        nearest = ndimage.distance_transform_edt(vol == 0)
        for region in np.unique(out):
            inside = (vol > 0) & (out == region)
            check(inside.any() and len(np.unique(comps[inside])) == 1, "A Voronoi region holds voxels of two components, or of none", "points: voronoi one component", 1,
                  np.unique(comps[inside]).tolist())
            if inside.any():
                own = ndimage.distance_transform_edt(~inside)
                check(np.allclose(own[out == region], nearest[out == region], atol=1e-4), "A voxel is assigned to a component that is not its nearest one",
                      "points: voronoi nearest", nearest.tolist(), own.tolist(), why="Dice for each component counts a prediction for the wrong lesion.")
    elif kind == "edt":
        nd = p.pick([2, 3])
        vol = (blobs(p, shape, p.int(0, 3))[(0,) * (3 - nd)] > 0)[None]
        sampling = [p.pick([1.0, 0.5, 2.0]) for _ in range(nd)] if p.bool() else None
        indices = p.bool()
        as_tensor = p.bool()
        harness.note("settings", dict(img=vol.astype(int).tolist(), sampling=sampling, return_indices=indices))
        with harness.rejects(strict=True) as r:
            out = distance_transform_edt(torch.as_tensor(vol) if as_tensor else vol, sampling=sampling, return_indices=indices)
        if not r.ok:
            return
        want = ndimage.distance_transform_edt(vol[0], sampling=sampling)
        dist = out[0] if indices else out
        check(close(np.asarray(dist)[0], want), "distance_transform_edt differs from SciPy", "points: distance transform", want, np.asarray(dist)[0],
              why="Boundary losses and surface metrics weigh voxels by a wrong distance.")
    else:
        nd = p.int(1, 3)
        src_shape = [max(p.int(1, 6), 2) for _ in range(nd)]
        dst_shape = [max(p.int(1, 6), 2) for _ in range(nd)]
        sc = [p.int(0, s - 1) for s in src_shape]
        dc = [p.int(0, s - 1) for s in dst_shape]
        dims = [p.pick([None, 1, 2, 3, 5]) for _ in range(nd)]
        harness.note("settings", dict(src_shape=src_shape, dest_shape=dst_shape, srccenter=sc, destcenter=dc, dims=dims))
        with harness.rejects(strict=True) as r:
            ss, ds = copypaste_arrays(src_shape, dst_shape, sc, dc, dims)
        if not r.ok:
            return
        src = np.arange(int(np.prod(src_shape))).reshape(src_shape) + 1
        dst = np.zeros(dst_shape, dtype=src.dtype)
        if all(d is not None for d in dims):
            check(src[ss].shape == dst[ds].shape, "copypaste_arrays returns source and destination slices of different sizes", "points: copypaste sizes", src[ss].shape,
                  dst[ds].shape)
            dst[ds] = src[ss]
            check(dst[tuple(dc)] == src[tuple(sc)], "copypaste_arrays does not put the source centre on the destination centre", "points: copypaste centre",
                  int(src[tuple(sc)]), int(dst[tuple(dc)]))


def mode_meta(p, seed, work):
    kind = p.pick(["sync", "interp", "conversions", "missing", "adaptor", "backends"])
    harness.feature("meta", kind)
    if kind == "sync":
        ops_a = [{"class": f"A{i}"} for i in range(p.int(0, 3))]
        ops_b = [{"class": f"B{i}"} for i in range(p.int(0, 3))]
        larger = p.bool()
        plain = p.bool()
        img = torch.zeros(1, 2, 2) if plain else MetaTensor(torch.zeros(1, 2, 2), meta={"marker": 7}, applied_operations=list(ops_a))
        data = {"image": img}
        if p.bool():
            data["image_meta_dict"] = {"other": 3}
        if p.bool():
            data["image_transforms"] = list(ops_b)
        harness.note("settings", dict(tensor_ops=None if plain else ops_a, dict_ops=data.get("image_transforms"), meta_dict=data.get("image_meta_dict"), larger=larger))
        with harness.rejects(strict=True) as r:
            out = sync_meta_info("image", data, t=larger)
        if not r.ok:
            return
        from_meta = [] if plain else ops_a
        from_dict = data.get("image_transforms", [])
        if not from_meta or not from_dict:
            want = from_meta or from_dict
        elif larger:
            want = from_meta if len(from_meta) > len(from_dict) else from_dict
        else:
            want = from_dict if len(from_meta) > len(from_dict) else from_meta
        check(isinstance(out["image"], MetaTensor) and list(out["image"].applied_operations) == list(want) and list(out["image_transforms"]) == list(want),
              "sync_meta_info does not leave the same list of applied operations on the tensor and in the dictionary", "meta: sync operations", want,
              (list(out["image"].applied_operations), list(out["image_transforms"])), why="An inverse transform undoes another list of operations than were applied.")
        check(all(out["image_meta_dict"].get(k) == v for k, v in out["image"].meta.items() if not isinstance(v, (torch.Tensor, np.ndarray))),
              "sync_meta_info leaves metadata on the tensor that the dictionary lacks", "meta: sync metadata", dict(out["image"].meta), dict(out["image_meta_dict"]))
        if not plain:
            check(out["image_meta_dict"].get("marker") == 7, "sync_meta_info loses the metadata of the tensor", "meta: sync keeps tensor metadata", 7, out["image_meta_dict"])
    elif kind == "interp":
        def entry(depth):
            e = {"class": "T"}
            form = p.int(0, 5)
            if form == 0:
                e["mode"] = p.pick(["bilinear", "nearest", "bicubic", 0, 1, 3])
            elif form == 1:
                e["mode"] = [p.pick(["bilinear", "nearest"]) for _ in range(p.int(1, 3))]
            elif form == 2:
                e["mode"] = p.pick(["constant", "reflect"])
            if p.bool():
                e["align_corners"] = p.pick([True, False, "none"])
            elif p.int(0, 3) == 0 and form == 1:
                e["align_corners"] = [True] * len(e["mode"])
            if depth < 2 and p.bool():
                e["extra_info"] = {"inner": entry(depth + 1)} if "mode" not in e and "align_corners" not in e else e.get("extra_info", {})
            return e
        info = [entry(0) for _ in range(p.int(1, 3))]
        mode = p.pick(["nearest", "bilinear"])
        align = p.pick([None, True, False])
        harness.note("settings", dict(trans_info=info, mode=mode, align_corners=align))
        with harness.rejects(strict=True) as r:
            out = convert_applied_interp_mode(info, mode=mode, align_corners=align)
        if not r.ok:
            return

        def walk(old, new, path):
            if "mode" in old:
                if isinstance(old["mode"], list):
                    check(isinstance(new["mode"], list) and all(m == mode for m in new["mode"]), "A list of interpolation modes is not replaced by the new mode",
                          "meta: interp mode list", [mode] * len(old["mode"]), new["mode"])
                    check(len(new["mode"]) == len(old["mode"]), "A list of interpolation modes changes its length", "meta: interp mode list length", [mode] * len(old["mode"]),
                          new["mode"], why="An inverse transform gets one mode for each letter of the mode name, not one for each key.")
                elif old["mode"] in ("constant", "reflect"):
                    check(new["mode"] == old["mode"], "A padding mode is replaced by an interpolation mode", "meta: interp keeps padding mode", old["mode"], new["mode"])
                else:
                    check(new["mode"] == mode, "An interpolation mode is not replaced", "meta: interp mode", mode, new["mode"])
            if "align_corners" in old:
                want = "none" if align is None else align
                if isinstance(old["align_corners"], list):
                    check(isinstance(new["align_corners"], list) and len(new["align_corners"]) == len(old["align_corners"]), "A list of align_corners values changes its "
                          "length", "meta: interp align_corners list length", [want] * len(old["align_corners"]), new["align_corners"])
                else:
                    check(new["align_corners"] == want, "align_corners is not replaced", "meta: interp align_corners", want, new["align_corners"])
            if "mode" not in old and "align_corners" not in old and isinstance(old.get("extra_info"), dict) and "inner" in old["extra_info"]:
                walk(old["extra_info"]["inner"], new["extra_info"]["inner"], path + ["inner"])

        for old, new in zip(info, out):
            walk(old, new, [])
    elif kind == "conversions":
        steps = [p.pick(["numpy", "torch", "same"]) for _ in range(p.int(1, 5))]
        start = p.pick(["numpy", "torch"])
        use_key = p.bool()
        fns = {"numpy": lambda v: np.asarray(v), "torch": lambda v: torch.as_tensor(v), "same": lambda v: v}

        def wrap(fn):
            return Lambda(lambda d: {**d, "image": fn(d["image"])}, track_meta=False) if use_key else Lambda(fn, track_meta=False)

        chain = Compose([wrap(fns[s]) for s in steps])
        first = np.zeros((1, 2, 2), dtype=np.float32) if start == "numpy" else torch.zeros(1, 2, 2)
        harness.note("settings", dict(start=start, steps=steps, key="image" if use_key else None))
        with harness.rejects(strict=True) as r:
            got = get_number_image_type_conversions(chain, {"image": first} if use_key else first, key="image" if use_key else None)
        if not r.ok:
            return
        want, cur = 0, start
        for s in steps:
            if s != "same" and s != cur:
                want, cur = want + 1, s
        check(got == want, "get_number_image_type_conversions counts another number of NumPy/PyTorch conversions than the chain makes", "meta: conversions", want, got)
    elif kind == "missing":
        trs = [ScaleIntensityd(keys=["image", "label"]), Flipd(keys=["image", "extra"], spatial_axis=0), SpatialPadd(keys="label", spatial_size=(3, 3))]
        chosen = [trs[i] for i in range(3) if p.bool()] or [trs[0]]
        target = Compose(chosen) if p.bool() else chosen[0] if p.bool() else tuple(chosen)
        data = {"image": torch.arange(4.0).reshape(1, 2, 2)}
        harness.note("settings", dict(transforms=[type(t).__name__ for t in chosen], container=type(target).__name__))
        before = [t.allow_missing_keys for t in chosen]
        with harness.rejects(strict=True) as r:
            with allow_missing_keys_mode(target):
                inside = [t.allow_missing_keys for t in chosen]
                out = data
                for t in chosen:
                    out = t(out)
        if not r.ok:
            return
        check(all(inside) and [t.allow_missing_keys for t in chosen] == before, "allow_missing_keys_mode does not switch the setting on inside the block and back after it",
              "meta: missing keys mode", dict(inside=True, after=before), dict(inside=inside, after=[t.allow_missing_keys for t in chosen]))
        with harness.rejects() as r2:
            for t in chosen:
                t({"other": 1})
        check(not r2.ok, "After allow_missing_keys_mode a transform still accepts data without its keys", "meta: missing keys restored", "an error", "accepted")
    elif kind == "adaptor":
        form = p.pick(["single", "pair", "kwargs", "dict", "alias"])
        a, b = p.int(-5, 5), p.int(-5, 5)
        data = {"image": a, "label": b, "extra": 9}
        harness.note("settings", dict(form=form, data=data))
        want = dict(data)
        with harness.rejects(strict=True) as r:
            if form == "single":
                outputs = p.pick(["image", ["image"], "new"])
                inputs = p.pick([None, "image", ["image"], {"image": "image"}])
                out = adaptor(lambda image: image + 1, outputs, inputs)(data)
                want["new" if outputs == "new" else "image"] = a + 1
            elif form == "pair":
                renamed = p.bool()
                if renamed:
                    out = adaptor(lambda img, seg: (img - 1, seg - 1), ["img", "seg"], {"image": "img", "label": "seg"})(data)
                    want.update(img=a - 1, seg=b - 1)
                else:
                    out = adaptor(lambda image, label: (label, image), ["image", "label"], p.pick([None, ["image", "label"]]))(data)
                    want.update(image=b, label=a)
            elif form == "kwargs":
                renamed = p.bool()
                if renamed:
                    out = adaptor(lambda **kw: kw["img"] * 2, "double", {"image": "img"})(data)
                else:
                    out = adaptor(lambda **kw: kw["image"] * 2, "double")(data)
                want["double"] = a * 2
            elif form == "dict":
                renamed = p.bool()
                out = adaptor(lambda image, label: {"s": image + label, "d": image - label}, {"s": "sum", "d": "diff"} if renamed else None)(data)
                want.update({"sum": a + b, "diff": a - b} if renamed else {"s": a + b, "d": a - b})
            else:
                out = apply_alias(to_kwargs(lambda img, label, extra: {"img": img + label, "label": label, "extra": extra}), {"image": "img"})(data)
                want["image"] = a + b
        if not r.ok:
            return
        check(out == want, "An adapted function does not read or write the dictionary keys that the adaptor names", "meta: adaptor", want, out)
        check(data == {"image": a, "label": b, "extra": 9}, "An adapted function changes the dictionary it was given", "meta: adaptor input kept", {"image": a, "label": b}, data)
    else:
        buf = io.StringIO()
        with harness.rejects(strict=True) as r:
            with contextlib.redirect_stdout(buf):
                print_transform_backends()
        if not r.ok:
            return
        text = buf.getvalue()
        check("Number of transforms" in text or "Total" in text or len(text.splitlines()) > 50, "print_transform_backends prints no summary", "meta: backends summary",
              "a summary", text[-300:])


VERSIONS = ["0", "1", "1.0", "1.2", "1.2.0", "1.2.3", "1.10", "1.10.1", "2.0", "2.13.0", "0.9.9", "10.0.1", "1.9", "3"]


def vtuple(v):
    parts = [int(x) for x in v.split(".")]
    return tuple(parts + [0] * (3 - len(parts)))


def mode_text(p, seed, work):
    kind = p.pick(["dict", "list", "bool", "version", "torch", "dtype"])
    harness.feature("text", kind)
    if kind == "dict":
        pool = [("1", 1), ("-2.5", -2.5), ("true", True), ("False", False), ("no", False), ("[1, 2]", [1, 2]), ("{'a': 1}", {"a": 1}), ("(1, 2)", (1, 2)), ("None", None),
                ("'quoted'", "quoted"), ("0", 0), ("1e3", 1000.0), ("y", True)]
        odd = [("abc", "abc"), ("a_b", "a_b"), ("/tmp/data", "/tmp/data"), ("two words", "two words"), ("3 4", "3 4"), ("a=b", "a=b"), ("1.2.3", "1.2.3"), ("", "")]
        if p.int(0, 4) == 0:
            pool = pool + odd
        n = p.int(0, 4)
        keys = random.Random(seed).sample(["a", "b", "lr", "name", "path"], n)
        picks = [p.pick(pool) for _ in range(n)]
        pad = p.pick(["", " ", "\t"])
        items = [f"{pad}{k}{pad}={pad}{v[0]}{pad}" for k, v in zip(keys, picks)]
        if p.int(0, 5) == 0:
            items.append("flag")
            keys.append("flag")
            picks.append(("", None))
        harness.note("settings", dict(items=items))
        with harness.rejects(strict=True) as r:
            out = list_to_dict(items)
        check(r.ok, "list_to_dict fails on a key=value item", "text: list_to_dict accepts", dict(zip(keys, [v[1] for v in picks])), str(r.error)[:300],
              why="Command line overrides of a bundle fail for plain strings such as a path.")
        want = dict(zip(keys, [v[1] for v in picks]))
        check(out == want and all(type(out[k]) is type(want[k]) for k in want), "list_to_dict gives another value than the text of the item", "text: list_to_dict", want, out)
        dup = [f"{keys[0]}=1", f"{keys[0]}=2"] if keys else None
        if dup:
            with harness.rejects(strict=True) as r:
                list_to_dict(dup)
            check(not r.ok, "list_to_dict accepts the same key twice", "text: list_to_dict duplicate", "an error", dup)
    elif kind == "list":
        pool = [("1", 1), (" 2 ", 2), ("a", "a"), ("1.5", 1.5), ("True", True), (" b c ", " b c "), ("'x'", "x"), ("", "")]
        picks = [p.pick(pool) for _ in range(p.int(1, 5))]
        text = ",".join(v[0] for v in picks)
        harness.note("settings", dict(value=text))
        with harness.rejects(strict=True) as r:
            out = str2list(text)
            same = str2list([1, "a"])
            none = str2list(None)
            other = str2list(5, raise_exc=False)
        if not r.ok:
            return
        check(out == [v[1] for v in picks], "str2list gives other items than the text holds", "text: str2list", [v[1] for v in picks], out)
        check(same == [1, "a"] and none is None and other is None, "str2list changes a list, or None", "text: str2list passthrough", ([1, "a"], None, None), (same, none, other))
        with harness.rejects(strict=True) as r:
            str2list(5)
        check(not r.ok, "str2list accepts a number", "text: str2list refuses", "an error", 5)
    elif kind == "bool":
        table = {"yes": True, "true": True, "t": True, "y": True, "1": True, "no": False, "false": False, "f": False, "n": False, "0": False}
        word = p.pick(list(table) + ["maybe", "", "2", "on"])
        text = word.upper() if p.bool() else word
        default = p.bool()
        harness.note("settings", dict(value=text, default=default))
        with harness.rejects(strict=True) as r:
            out = str2bool(text, default=default, raise_exc=False)
            same = str2bool(default)
        if not r.ok:
            return
        want = table.get(word, default)
        check(out is want and same is default, "str2bool gives another value than the word means", "text: str2bool", want, out)
        with harness.rejects(strict=True) as r:
            str2bool(text)
        check(r.ok == (word in table), "str2bool accepts a word outside its list, or refuses one in it", "text: str2bool refuses", word in table, r.ok)
    elif kind == "version":
        lhs, rhs = p.pick(VERSIONS), p.pick(VERSIONS)
        suffix = p.pick(["", "", "+cpu", "+cu121"])
        harness.note("settings", dict(lhs=lhs + suffix, rhs=rhs))
        with harness.rejects(strict=True) as r:
            leq = version_leq(lhs + suffix, rhs)
            geq = version_geq(lhs + suffix, rhs)
            parts = [list(x) for x in parse_version_strs(lhs + suffix, rhs)]
        if not r.ok:
            return
        a, b = vtuple(lhs), vtuple(rhs)
        if suffix:
            check(geq == (a >= b), "version_geq gives another answer than comparing the numbers", "text: version_geq local", a >= b, geq)
        else:
            check(leq == (a <= b) and geq == (a >= b), "version_leq or version_geq gives another answer than comparing the numbers", "text: version compare",
                  dict(leq=a <= b, geq=a >= b), dict(leq=leq, geq=geq), why="MONAI switches code paths by the version of a dependency.")
        check(parts == [[int(x) for x in lhs.split(".")], [int(x) for x in rhs.split(".")]], "parse_version_strs gives other numbers than the version text",
              "text: parse versions", [lhs, rhs], parts)
    elif kind == "torch":
        cur = p.pick(VERSIONS[2:])
        major, minor, patch = p.int(0, 3), p.int(0, 13), p.int(0, 3)
        suffix = p.pick(["", "", "+cpu", "rc1", "a0+git1"])
        full = cur + ".0" * (2 - cur.count("."))
        text = full + suffix
        harness.note("settings", dict(current=text, major=major, minor=minor, patch=patch))
        with harness.rejects(strict=True) as r:
            got = pytorch_after(major, minor, patch, current_ver_string=text)
            cap = compute_capabilities_after(major, minor, current_ver_string=cur)
            compute_capabilities_after(major, minor)
            pytorch_after(major, minor)
        if not r.ok:
            return
        a = vtuple(full)
        want = a > (major, minor, patch) if suffix in ("rc1", "a0+git1") else a >= (major, minor, patch)
        check(got == want, "pytorch_after gives another answer than comparing the version numbers", "text: pytorch_after", want, got,
              why="MONAI switches code paths by the PyTorch version.")
        check(cap == (vtuple(cur)[:2] >= (major, minor)), "compute_capabilities_after gives another answer than comparing the numbers", "text: compute capabilities",
              vtuple(cur)[:2] >= (major, minor), cap)
    else:
        dtype = p.pick([np.uint8, np.int8, np.int16, np.uint16, np.int32, np.float32])
        values = np.round(p.floats(p.int(1, 6), -70000.0, 70000.0)).astype(np.float64)
        form = p.pick(["numpy", "torch", "list", "scalar"])
        harness.note("settings", dict(values=values.tolist(), dtype=np.dtype(dtype).name, form=form))
        data = values if form == "numpy" else torch.as_tensor(values) if form == "torch" else values.tolist() if form == "list" else float(values[0])
        with harness.rejects(strict=True) as r:
            out = safe_dtype_range(data, dtype=torch.as_tensor(np.zeros(1, dtype=dtype)).dtype if form == "torch" and p.bool() else dtype)
        if not r.ok:
            return
        lo, hi = (np.iinfo(dtype).min, np.iinfo(dtype).max) if np.issubdtype(dtype, np.integer) else (np.finfo(dtype).min, np.finfo(dtype).max)
        want = np.clip(values if form != "scalar" else values[:1], lo, hi)
        got = np.asarray(out, dtype=np.float64).reshape(-1)
        check(np.array_equal(got, want.reshape(-1)), "safe_dtype_range does not clip the values to the range of the type", "text: safe_dtype_range", want.tolist(), got.tolist(),
              why="A cast after this call wraps around, so a bright voxel turns dark.")


PROFILED = [0]


def mode_profiling(p, seed, work):
    kind = p.pick(["context", "torch", "workflow"])
    if kind == "torch":
        # The PyTorch profiler writes two lines to the log for each call, so only the first calls of a process use it.
        PROFILED[0] += 1
        kind = "torch" if PROFILED[0] <= 20 else "context"
    harness.feature("profiling", kind)
    a, b = p.int(-9, 9), p.int(-9, 9)

    def work_fn(x, y=1):
        return torch.as_tensor(float(x)) * y + 1

    if kind == "context":
        ctx = PerfContext()
        n = p.int(1, 3)
        for _ in range(n):
            with ctx:
                work_fn(a, b)
        check(ctx.total_time >= 0 and ctx.start_time is None, "PerfContext reports a negative time, or stays open after the block", "profiling: context", ">= 0",
              (ctx.total_time, ctx.start_time))
    elif kind == "torch":
        want = float(work_fn(a, y=b))
        with harness.rejects(strict=True) as r, contextlib.redirect_stdout(io.StringIO()):
            res1 = torch_profiler_full(work_fn)(a, y=b)
        if r.ok:
            check(float(res1) == want, "torch_profiler_full changes the result of the function", "profiling: full result", want, float(res1))
        # The end-to-end timer waits for the GPU, so it refuses to run without one.
        with harness.rejects() as r, contextlib.redirect_stdout(io.StringIO()):
            res3 = torch_profiler_time_end_to_end(work_fn)(a, y=b)
        if r.ok:
            check(float(res3) == want, "torch_profiler_time_end_to_end changes the result of the function", "profiling: end to end result", want, float(res3))
        with harness.rejects(strict=True) as r, contextlib.redirect_stdout(io.StringIO()):
            res2 = torch_profiler_time_cpu_gpu(work_fn)(a, y=b)
        if r.ok:
            check(float(res2) == want, "torch_profiler_time_cpu_gpu changes the result of the function", "profiling: cpu gpu result", want, float(res2))
    else:
        loops = p.int(1, 3)
        with harness.rejects(strict=True) as r:
            with WorkflowProfiler(call_selector=None) as wp:
                seen = []
                for i in wp.profile_iter("items", range(loops)):
                    with wp.profile_ctx("block"):
                        seen.append(i)

                @wp.profile_callable()
                def add(x, y):
                    return x + y

                res = add(a, b)
            results = wp.get_results()
            summary = wp.get_times_summary()
            buf = io.StringIO()
            wp.dump_csv(buf)
            table = wp.get_times_summary_pd()
        if not r.ok:
            return
        check(res == a + b and seen == list(range(loops)), "The workflow profiler changes the result of a function or the items of a loop", "profiling: workflow result",
              (a + b, list(range(loops))), (res, seen))
        check(len(results.get("block", [])) == loops and len(results.get("items", [])) == loops and len(results.get("add", [])) == 1,
              "The workflow profiler does not record one result for each profiled call", "profiling: workflow counts", dict(block=loops, items=loops, add=1),
              {k: len(v) for k, v in results.items()})
        check(set(summary) == set(results) and all(v[0] == len(results[k]) for k, v in summary.items()) and len(table) == len(summary) and "block" in buf.getvalue(),
              "The summary of the workflow profiler does not list each profiled name with its count", "profiling: workflow summary", {k: len(v) for k, v in results.items()},
              {k: v[0] for k, v in summary.items()})


def mode_metrics(p, seed, work):
    kind = p.pick(["average", "froc", "collapse", "msssim", "component"])
    harness.feature("metrics", kind)
    if kind == "average":
        width = p.int(1, 3)
        steps = p.int(1, 5)
        vals = p.floats(steps * width, -5.0, 5.0).reshape(steps, width)
        counts = np.asarray([[p.int(0, 4) for _ in range(width)] for _ in range(steps)], dtype=np.float64)
        scalar_count = p.bool()
        bad = p.int(0, 5) == 0
        if bad:
            vals[p.int(0, steps - 1), p.int(0, width - 1)] = p.pick([np.nan, np.inf])
        harness.note("settings", dict(values=vals.tolist(), counts=counts[:, 0].tolist() if scalar_count else counts.tolist()))
        avg = CumulativeAverage()
        with harness.rejects(strict=True) as r:
            empty = (avg.aggregate(), avg.get_current())
            for v, c in zip(vals, counts):
                avg.append(v if p.bool() else torch.as_tensor(v), count=float(c[0]) if scalar_count else c)
            got = np.asarray(avg.aggregate())
            last = np.asarray(avg.get_current())
            as_tensor = avg.aggregate(to_numpy=False)
        if not r.ok:
            return
        w = np.repeat(counts[:, :1], width, 1) if scalar_count else counts
        ok = np.isfinite(vals * w)
        total, weight = np.where(ok, vals * w, 0).sum(0), np.where(ok, w, 0).sum(0)
        want = np.where(weight > 0, total / np.maximum(weight, 1e-12), total)
        check(empty == (0, 0), "An empty CumulativeAverage does not report 0", "metrics: average empty", (0, 0), empty)
        check(close(got, want, 1e-4) and close(as_tensor, want, 1e-4), "CumulativeAverage differs from the weighted mean of the finite values", "metrics: average", want, got,
              why="The validation score in the training log is not the mean of the batch scores.")
        check(close(last, np.where(np.isfinite(vals[-1]), vals[-1], 0), 1e-5), "get_current does not return the last value", "metrics: average current", vals[-1], last)
        avg.reset()
        check(avg.aggregate() == 0, "CumulativeAverage keeps values after reset", "metrics: average reset", 0, avg.aggregate())
    elif kind == "froc":
        nd = p.pick([2, 3])
        shape = [p.int(3, 6) for _ in range(nd)]
        mask = blobs(p, shape + [1] * (3 - nd), p.int(1, 3)).reshape(shape)
        mask = ndimage.label(mask > 0)[0].astype(np.int64)
        n = p.int(1, 6)
        coords = np.asarray([[p.int(0, s - 1) for s in shape] for _ in range(n)])
        probs = np.round(p.floats(n, 0.0, 1.0), 2).astype(np.float32)
        exclude = [1] if p.bool() and mask.max() >= 1 else None
        as_tensor = p.bool()
        conv = torch.as_tensor if as_tensor else (lambda v: v)
        harness.note("settings", dict(mask=mask.tolist(), coords=coords.tolist(), probs=probs.tolist(), labels_to_exclude=exclude))
        with harness.rejects(strict=True) as r:
            fp, tp, targets = compute_fp_tp_probs_nd(conv(probs), conv(coords), conv(mask), labels_to_exclude=exclude)
            if nd == 2:
                fp2, tp2, targets2 = compute_fp_tp_probs(conv(probs), conv(coords[:, 0]), conv(coords[:, 1]), conv(mask), labels_to_exclude=exclude, resolution_level=0)
        if not r.ok:
            return
        hit = mask[tuple(coords.T)]
        want_fp = sorted(probs[hit == 0].tolist())
        labels = [i for i in range(1, int(mask.max()) + 1) if i not in (exclude or [])]
        want_tp = [float(probs[hit == i].max()) if (hit == i).any() and i in labels else 0.0 for i in range(1, int(mask.max()) + 1)]
        check(sorted(np.asarray(fp).tolist()) == want_fp and np.allclose(np.asarray(tp), want_tp) and targets == len(labels),
              "The FROC helper counts other false positive or true positive detections than the mask defines", "metrics: froc detections",
              dict(fp=want_fp, tp=want_tp, targets=len(labels)), dict(fp=np.asarray(fp).tolist(), tp=np.asarray(tp).tolist(), targets=targets),
              why="The detection score of a challenge submission counts hits on the wrong lesions.")
        if nd == 2:
            check(sorted(np.asarray(fp2).tolist()) == want_fp and np.allclose(np.asarray(tp2), want_tp) and targets2 == targets,
                  "compute_fp_tp_probs differs from compute_fp_tp_probs_nd on the same detections", "metrics: froc 2d", dict(fp=want_fp, tp=want_tp),
                  dict(fp=np.asarray(fp2).tolist(), tp=np.asarray(tp2).tolist()))
        if targets > 0:
            images = p.int(1, 3)
            with harness.rejects(strict=True) as r:
                fps, sens = compute_froc_curve_data(fp, tp, num_targets=targets, num_images=images)
                score = compute_froc_score(fps, sens, eval_thresholds=(0.25, 0.5, 1, 2))
            if r.ok:
                check(np.all(np.diff(fps) <= 1e-9) and np.all(np.diff(sens) <= 1e-9) and fps[-1] == 0 and sens[-1] == 0, "The FROC curve does not fall to 0 as the threshold "
                      "rises", "metrics: froc curve", "falling to 0", dict(fps=fps.tolist(), sensitivity=sens.tolist()))
                check(0 <= score <= 1 + 1e-9 or exclude is not None, "The FROC score is outside 0 to 1", "metrics: froc score", "0..1", float(score))
    elif kind == "collapse":
        n, d = p.int(4, 12), p.int(2, 5)
        emb = torch.as_tensor(p.floats(n * d, -3.0, 3.0).astype(np.float32).reshape(n, d))
        style = p.pick(["random", "same", "line"])
        if style == "same":
            emb = emb[:1].repeat(n, 1) + 0.0
        elif style == "line":
            emb = torch.outer(torch.arange(1, n + 1).float(), emb[0])
        labels = torch.as_tensor([p.int(0, 2) for _ in range(n)]) if p.bool() else None
        target = torch.as_tensor(p.floats(n * d, -3.0, 3.0).astype(np.float32).reshape(n, d)) if p.bool() else None
        reduction = p.pick(["max", "mean", "none"])
        harness.note("settings", dict(embeddings=emb.tolist(), labels=None if labels is None else labels.tolist(), target=target is not None, reduction=reduction, style=style))
        with harness.rejects(strict=True) as r:
            out = compute_embedding_collapse(emb, labels=labels, target_embeddings=target, reduction=reduction)
            via = EmbeddingCollapseMetric(reduction=reduction)(emb, labels, target) if p.bool() else None
        if not r.ok:
            return
        for name, value in out.items():
            if value is not None:
                v = float(value)
                check(np.isnan(v) or -1e-5 <= v <= 1 + 1e-5, "An embedding collapse score is outside 0 to 1", "metrics: collapse range", "0..1", {name: v},
                      why="The documentation says that every score lies between 0 and 1.")
                check(not np.isnan(v), "An embedding collapse score is not a number", "metrics: collapse nan", "a number", {name: v})
        check(("aggregate" in out) == (reduction != "none"), "The aggregate score is present with reduction none, or missing otherwise", "metrics: collapse aggregate",
              reduction != "none", sorted(out))
        if style == "line" and float(emb[0].abs().max()) > 0.1:
            # One non-zero singular value gives an effective rank of 1 out of min(N - 1, D).
            want = 1.0 - 1.0 / min(n - 1, d)
            check(abs(float(out["effective_rank_score"]) - want) < 1e-3, "Embeddings on one line do not get the dimensional collapse score of rank 1",
                  "metrics: collapse rank one", want, float(out["effective_rank_score"]))
        if via is not None:
            pairs = {k: (None if out[k] is None else float(out[k]), None if via.get(k) is None else float(via[k])) for k in out}
            check(set(via) == set(out) and all(a == b or (a is not None and b is not None and abs(a - b) < 1e-4) for a, b in pairs.values()),
                  "EmbeddingCollapseMetric differs from compute_embedding_collapse", "metrics: collapse class", {k: v[0] for k, v in pairs.items()}, dict(via))
    elif kind == "msssim":
        nd = 2
        side = p.pick([16, 24])
        weights = p.pick([(0.5, 0.5), (0.3, 0.3, 0.4), (1.0,)])
        batch = p.int(1, 2)
        x = torch.as_tensor(p.floats(batch * side * side, 0.0, 1.0).astype(np.float32).reshape(batch, 1, side, side))
        y = torch.as_tensor(p.floats(batch * side * side, 0.0, 1.0).astype(np.float32).reshape(batch, 1, side, side))
        kw = dict(spatial_dims=nd, data_range=1.0, kernel_type=p.pick(["gaussian", "uniform"]), kernel_size=3, kernel_sigma=1.0, weights=weights)
        harness.note("settings", dict(image=list(x.shape), **kw))
        with harness.rejects(strict=True) as r:
            same = compute_ms_ssim(x, x, **kw)
            xy = compute_ms_ssim(x, y, **kw)
            yx = compute_ms_ssim(y, x, **kw)
            m = MultiScaleSSIMMetric(reduction="none", **kw)
            via = m(x, y)
        if not r.ok:
            return
        check(close(same, torch.ones_like(same), 1e-4), "Multi-scale SSIM of an image with itself is not 1", "metrics: ms-ssim identity", 1.0, same)
        ok = torch.isfinite(xy) & torch.isfinite(yx)
        check(close(xy[ok], yx[ok], 1e-3) and bool((xy[ok] <= 1 + 1e-3).all()), "Multi-scale SSIM is not symmetric, or is above 1", "metrics: ms-ssim symmetric", xy, yx)
        check(close(torch.nan_to_num(via), torch.nan_to_num(xy), 1e-5), "MultiScaleSSIMMetric differs from compute_ms_ssim", "metrics: ms-ssim class", xy, via)
    else:
        nd = p.pick([2, 3])
        shape = [p.int(3, 7) for _ in range(nd)]
        truth = (blobs(p, shape + [1] * (3 - nd), p.int(0, 3)).reshape(shape) > 0).astype(np.int64)
        pred = truth.copy() if p.bool() else (blobs(p, shape + [1] * (3 - nd), p.int(0, 3)).reshape(shape) > 0).astype(np.int64)
        ignore_empty = p.bool()
        harness.note("settings", dict(truth=truth.tolist(), pred=pred.tolist(), ignore_empty=ignore_empty))
        onehot = lambda v: torch.as_tensor(np.stack([1 - v, v])[None]).float()
        with harness.rejects(strict=True) as r:
            metric = DiceMetric(include_background=False, per_component=True, ignore_empty=ignore_empty, reduction="none")
            out = metric(onehot(pred), onehot(truth))
        if not r.ok:
            return
        value = float(out.reshape(-1)[0])
        if truth.sum() == 0:
            want = float("nan") if ignore_empty else 1.0 if pred.sum() == 0 else 0.0
            check((np.isnan(value) and np.isnan(want)) or value == want, "Dice for each component of an empty ground truth is not the documented value", "metrics: component empty",
                  want, value)
        else:
            check(0 <= value <= 1 + 1e-6, "Dice for each component is outside 0 to 1", "metrics: component range", "0..1", value)
            if np.array_equal(pred, truth):
                check(abs(value - 1) < 1e-5, "Dice for each component of a perfect prediction is not 1", "metrics: component perfect", 1.0, value)
            if pred.sum() == 0:
                check(value == 0, "Dice for each component of an empty prediction is not 0", "metrics: component no prediction", 0.0, value)


def mode_losses(p, seed, work):
    kind = p.pick(["boundary", "boundary", "sure"])
    harness.feature("losses", kind)
    if kind == "boundary":
        nd = p.pick([2, 3])
        shape = [p.int(2, 6) for _ in range(nd)]
        batch, ch = p.int(1, 2), p.int(1, 3)
        n = batch * ch * int(np.prod(shape))
        pred = torch.as_tensor(p.floats(n, -3.0, 3.0).astype(np.float32).reshape(batch, ch, *shape))
        onehot = p.bool() and ch > 1
        if onehot:
            target = torch.as_tensor(np.asarray([p.int(0, ch - 1) for _ in range(batch * int(np.prod(shape)))]).reshape(batch, 1, *shape))
        else:
            target = torch.as_tensor(np.asarray([p.int(0, 1) for _ in range(n)], dtype=np.float32).reshape(batch, ch, *shape))
        kw = dict(include_background=p.bool(), to_onehot_y=onehot, sigmoid=p.bool(), reduction=p.pick(["mean", "sum", "none"]), batch=p.bool())
        kw["softmax"] = not kw["sigmoid"] and p.bool()
        harness.note("settings", dict(pred=pred.tolist(), target=target.tolist(), **kw))
        with harness.rejects(strict=True) as r:
            got = BoundaryLoss(**kw)(pred, target)
        if not r.ok:
            return
        prob = pred.double()
        if kw["sigmoid"]:
            prob = torch.sigmoid(prob)
        if kw["softmax"] and ch > 1:
            prob = torch.softmax(prob, 1)
        tgt = np.asarray(target)
        if onehot:
            tgt = np.stack([(tgt[:, 0] == c) for c in range(ch)], 1).astype(np.float32)
        prob = prob.numpy()
        if not kw["include_background"] and ch > 1:
            prob, tgt = prob[:, 1:], tgt[:, 1:]
        dist = np.zeros_like(prob)
        for b_ in range(prob.shape[0]):
            for c in range(prob.shape[1]):
                m = tgt[b_, c] > 0.5
                if m.any() and not m.all():
                    dist[b_, c] = np.where(m, -(ndimage.distance_transform_edt(m) - 1), ndimage.distance_transform_edt(~m))
        want = (prob * dist).reshape(prob.shape[0], prob.shape[1], -1).mean(-1)
        if kw["batch"]:
            want = want.mean(0)
        want = want.mean() if kw["reduction"] == "mean" else want.sum() if kw["reduction"] == "sum" else want
        check(close(got, want, 1e-4), "BoundaryLoss differs from the mean of prediction times signed distance to the boundary", "losses: boundary", want, got,
              why="The network is trained with another penalty than the boundary loss defines.")
    else:
        b, c, h, w = p.int(1, 2), p.pick([1, 2]), p.int(2, 4), p.int(2, 4)
        n = b * c * h * w
        x = torch.as_tensor(p.floats(n, -2.0, 2.0).astype(np.float32).reshape(b, c, h, w))
        gt = torch.as_tensor(p.floats(n, -2.0, 2.0).astype(np.float32).reshape(b, c, h, w))
        noise = torch.as_tensor(p.floats(n, -1.0, 1.0).astype(np.float32).reshape(b, c, h, w))
        gain = p.pick([1.0, 0.5, 2.0])
        eps = p.pick([None, 0.01, 0.1])
        complex_input = c == 2 and p.bool()
        with_ref = p.bool()
        harness.note("settings", dict(x=x.tolist(), y_pseudo_gt=gt.tolist(), gain=gain, eps=eps, complex_input=complex_input, y_ref=with_ref))
        op = lambda v: gain * v
        if eps is None and (float(gt.max()) == 0 or float(op(x).max()) == 0):
            return  # the default step is |max| / 1000, which is 0 here
        with harness.rejects(strict=True) as r:
            got = SURELoss(perturb_noise=noise, eps=eps)(op, x, gt, y_ref=op(x) if with_ref else None, complex_input=complex_input)
            zero = SURELoss(perturb_noise=noise, eps=eps)(op, x, op(x), complex_input=complex_input)
            fn = sure_loss_function(op, x, gt, eps=-1.0 if eps is None else eps, perturb_noise=noise, complex_input=complex_input)
        if not r.ok:
            return
        e = float(gt.max().abs()) / 1000 if eps is None else eps
        if e > 1e-4:
            div = float(torch.matmul(noise.double().permute(0, 1, 3, 2), gain * noise.double()).sum())
            diff = gain * x.double() - gt.double()
            l2 = float((diff[:, 0] ** 2 + diff[:, 1] ** 2).mean()) if complex_input else float((diff**2).mean())
            want = l2 * div / (b * h * w)
            scale = abs(want) + 1.0
            check(abs(float(got) - want) / scale < 2e-2, "SURELoss differs from its formula for a linear operator", "losses: sure", want, float(got))
        check(float(zero) == 0.0 or abs(float(zero)) < 1e-6, "SURELoss is not 0 when the output equals the pseudo ground truth", "losses: sure zero", 0.0, float(zero))
        check(close(fn, got, 1e-5), "SURELoss differs from sure_loss_function", "losses: sure function", float(fn), float(got))
        with harness.rejects(strict=True) as r:
            SURELoss()(op, x[0], gt)
        check(not r.ok, "SURELoss accepts an input that is not 4-D", "losses: sure refuses", "an error", list(x[0].shape))


class TinyNet(nn.Module):
    def __init__(self, nd, cin, classes, relu):
        super().__init__()
        torch.manual_seed(5)
        conv = nn.Conv2d if nd == 2 else nn.Conv3d
        self.conv = conv(cin, 3, 3, padding=1)
        self.act = nn.ReLU() if relu else nn.Identity()
        self.pool = nn.AdaptiveAvgPool2d(1) if nd == 2 else nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(3, classes)

    def forward(self, x):
        return self.fc(self.pool(self.act(self.conv(x))).flatten(1))


def mode_visualize(p, seed, work):
    kind = p.pick(["grad", "occlusion", "matshow", "blend", "board"])
    harness.feature("visualize", kind)
    if kind == "grad":
        nd = p.pick([2, 3])
        cin, classes = p.int(1, 2), p.int(2, 3)
        relu = p.bool()
        side = p.int(3, 6)
        x = torch.as_tensor(p.floats(cin * side**nd, -2.0, 2.0).astype(np.float32).reshape(1, cin, *[side] * nd))
        index = p.pick([None] + list(range(classes)))
        net = TinyNet(nd, cin, classes, relu).eval()
        harness.note("settings", dict(image=list(x.shape), classes=classes, index=index, relu=relu))
        with harness.rejects(strict=True) as r:
            got = VanillaGrad(net)(x.clone(), index=index)
            guided = GuidedBackpropGrad(net)(x.clone(), index=index)
            torch.manual_seed(seed)
            smooth = SmoothGrad(net, n_samples=p.int(1, 3), magnitude=p.bool(), verbose=False)(x.clone(), index=index)
        if not r.ok:
            return
        xi = x.clone().requires_grad_(True)
        out = net(xi)
        cls = int(out.argmax(1)) if index is None else index
        want = torch.autograd.grad(out[0, cls], xi)[0]
        check(close(got, want, 1e-5), "VanillaGrad differs from the gradient of the class score", "visualize: vanilla gradient", want, got,
              why="A saliency map highlights other pixels than the ones the network reacts to.")
        check(list(smooth.shape) == list(x.shape) and bool(torch.isfinite(smooth).all()), "SmoothGrad returns a map of another size, or values that are not finite",
              "visualize: smooth gradient", list(x.shape), list(smooth.shape))
        if not relu:
            check(close(guided, want, 1e-5), "Guided back-propagation on a network without ReLU differs from the plain gradient", "visualize: guided gradient", want, guided)
        check(all(not m._backward_hooks for m in net.modules()), "Guided back-propagation leaves its hooks on the network", "visualize: guided hooks removed", "no hooks",
              [type(m).__name__ for m in net.modules() if m._backward_hooks])
    elif kind == "occlusion":
        nd = p.pick([2, 2, 3])
        cin, classes = p.int(1, 2), p.int(2, 3)
        side = p.pick([6, 8])
        x = torch.as_tensor(p.floats(cin * side**nd, -2.0, 2.0).astype(np.float32).reshape(1, cin, *[side] * nd))
        net = TinyNet(nd, cin, classes, True).eval()
        kw = dict(mask_size=p.pick([2, 3, 4]), n_batch=p.int(1, 8), mode=p.pick(["gaussian", "mean_img", "mean_patch", 0.0]), overlap=p.pick([0.0, 0.25, 0.5]), activate=p.bool(),
                  verbose=False)
        box = None
        if p.bool():
            box = []
            for _ in range(nd):
                lo = p.int(0, side - 3)
                box += [lo, p.int(lo + 2, side)]
        harness.note("settings", dict(image=list(x.shape), classes=classes, b_box=box, **kw))
        with harness.rejects(strict=True) as r:
            sens, most = OcclusionSensitivity(net, **kw)(x, b_box=box)
        if not r.ok:
            return
        spatial = [side] * nd if box is None else [box[2 * i + 1] - box[2 * i] for i in range(nd)]
        check(list(sens.shape) == [1, classes, *spatial] and list(most.shape) == [1, 1, *spatial], "The occlusion sensitivity map has another size than the image or the box",
              "visualize: occlusion size", [1, classes, *spatial], list(sens.shape))
        check(bool(torch.isfinite(sens).all()), "The occlusion sensitivity map holds values that are not finite", "visualize: occlusion finite", "finite", sens)
        check(torch.equal(most.long(), sens.argmax(1, keepdim=True).long()), "The most probable class map is not the class of the highest sensitivity value", "visualize: occlusion class",
              sens.argmax(1), most)
    elif kind == "matshow":
        frames, h, w = p.int(1, 6), p.int(1, 4), p.int(1, 4)
        vol = p.floats(frames * h * w, 0.0, 9.0).astype(np.float32).reshape(frames, h, w)
        kw = dict(frames_per_row=p.pick([None, 1, 2, 3]), every_n=p.int(1, 2), margin=p.int(0, 2), frame_dim=p.pick([-3, -1]))
        harness.note("settings", dict(volume=list(vol.shape), **kw))
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        with harness.rejects(strict=True) as r:
            fig, im = matshow3d(torch.as_tensor(vol) if p.bool() else vol, show=False, **kw)
        plt.close("all")
        if not r.ok:
            return
        shown = np.moveaxis(vol, kw["frame_dim"], 0)[:: kw["every_n"]]
        check(np.isclose(np.sort(im[np.isfinite(im)]), np.sort(shown.reshape(-1))).all() if np.isfinite(im).sum() == shown.size else False,
              "The frame mosaic of matshow3d does not hold exactly the voxels of the shown frames", "visualize: matshow3d", np.sort(shown.reshape(-1)).tolist(),
              np.sort(im[np.isfinite(im)]).tolist())
    elif kind == "blend":
        nd = p.pick([2, 3])
        shape = [p.int(2, 5) for _ in range(nd)]
        cin = p.pick([1, 3])
        image = p.floats(cin * int(np.prod(shape)), 0.0, 1.0).astype(np.float32).reshape(cin, *shape)
        label = np.asarray([p.int(0, 2) for _ in range(int(np.prod(shape)))], dtype=np.float32).reshape(1, *shape)
        kw = dict(alpha=p.pick([0.0, 0.5, 1.0]), cmap=p.pick(["hsv", "jet"]), rescale_arrays=p.bool(), transparent_background=p.bool())
        as_tensor = p.bool()
        harness.note("settings", dict(image=image.tolist(), label=label.tolist(), **kw))
        with harness.rejects(strict=True) as r:
            out = np.asarray(blend_images(torch.as_tensor(image) if as_tensor else image, torch.as_tensor(label) if as_tensor else label, **kw))
        if not r.ok:
            return
        check(list(out.shape) == [3, *shape], "The blended image does not have three colour channels of the image size", "visualize: blend size", [3, *shape], list(out.shape))
        base = image
        if kw["rescale_arrays"] and image.max() > image.min():
            base = (image - image.min()) / (image.max() - image.min())
        base = np.repeat(base, 3, 0) if cin == 1 else base
        if kw["transparent_background"] and (kw["rescale_arrays"] is False or image.max() > image.min()):
            bg = np.repeat(label == 0, 3, 0)
            check(np.allclose(out[bg], base[bg], atol=1e-5), "With a transparent background the blended image changes pixels that have no label", "visualize: blend background",
                  base[bg].tolist(), out[bg].tolist(), why="An overlay figure shows another image intensity than the scan has.")
        if kw["alpha"] == 0.0 and (kw["rescale_arrays"] is False or image.max() > image.min()):
            check(np.allclose(out, base, atol=1e-5), "With alpha 0 the blended image is not the image", "visualize: blend alpha 0", base.tolist(), out.tolist())
    else:
        from torch.utils.tensorboard import SummaryWriter

        nd = p.pick([2, 3])
        ch = p.pick([1, 3, 4])
        shape = [p.int(2, 5) for _ in range(nd)]
        batch = p.int(1, 2)
        data = p.floats(batch * ch * int(np.prod(shape)), 0.0, 1.0).astype(np.float32).reshape(batch, ch, *shape)
        kw = dict(index=p.int(0, batch - 1), max_channels=p.pick([1, 3]), frame_dim=p.pick([-3, -1]), max_frames=p.int(1, 4), tag="output")
        harness.note("settings", dict(data=list(data.shape), **kw))
        with harness.rejects(strict=True) as r:
            writer = SummaryWriter(log_dir=work)
            plot_2d_or_3d_image(torch.as_tensor(data) if p.bool() else data, step=1, writer=writer, **kw)
            writer.flush()
            writer.close()
        if not r.ok:
            return
        files = [f for f in os.listdir(work) if "tfevents" in f]
        check(files and os.path.getsize(os.path.join(work, files[0])) > 100, "plot_2d_or_3d_image writes no image to the TensorBoard log", "visualize: tensorboard image",
              "an event file with an image", files)


RUN = {name: globals()["mode_" + name] for name in MODES}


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
    out = []
    for i in range(len(MODES)):
        out.append(bytes(64) + bytes([i]))  # values are read from the end, so the last byte picks the mode
        for k in range(14):
            out.append(bytes([(5 * i + 19 * j + 41 * k + j * k) % 256 for j in range(200)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
