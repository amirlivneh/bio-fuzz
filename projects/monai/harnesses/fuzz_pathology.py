#!/usr/bin/env python3
"""Fuzz MONAI's digital pathology tools: HoVerNet post-processing, stain handling, loss and inference.

HoVerNet predicts, for every pixel, whether it is a nucleus, how far it is from the centre of its
nucleus, and the cell type. The post-processing turns that into one object per nucleus. A harness
draws a few nuclei, builds the prediction a perfect network would give, and checks the objects.

1. ``HoVerNetInstanceMapPostProcessing`` (and its dictionary twin): the instance map marks only
   predicted nucleus pixels; every reported nucleus exists in the map; its bounding box holds all
   its pixels; its centroid and contour lie inside the bounding box.
2. ``HoVerNetNuclearTypePostProcessing``: each nucleus gets the most frequent non-background type
   among its pixels, and the type map agrees.
3. The single steps (``GenerateWatershedMask``, ``GenerateInstanceBorder``, ``GenerateDistanceMap``,
   ``GenerateWatershedMarkers``, ``Watershed``, centroid, contour and type) over their settings,
   each equal to its dictionary twin.
4. Stains: ``HEDJitter`` with ``theta=0`` returns the image; ``NormalizeHEStains`` and
   ``ExtractHEStains`` return finite values of the documented shape and are deterministic.
5. ``HoVerNetLoss``: finite with a finite gradient, and independent of the order of the batch.
6. ``SlidingWindowHoVerNetInferer`` with a network that returns the centre of each window gives
   back the image; ``PathologyProbNMS`` returns well-separated peaks in falling order;
   ``compute_multi_instance_mask`` covers the tumor mask.
   ``ComputeHoVerMaps`` (array and dictionary form) gives the scaled distance of each pixel to
   the centre of its nucleus.
7. ``LesionFROC`` on a tumor mask file and a probability map file: the lesions, the true and
   the false detections are the ones that the layout defines, and the score follows from them.
"""

import contextlib
import io
import logging
import os
import shutil
import tempfile
import warnings

from biofuzz import harness
import numpy as np
from scipy import ndimage

with harness.instrumented_imports("monai"):
    import torch

    from monai.apps.pathology.engines import PrepareBatchHoVerNet
    from monai.apps.pathology.handlers.utils import from_engine_hovernet
    from monai.apps.pathology.inferers import SlidingWindowHoVerNetInferer
    from monai.apps.pathology.losses import HoVerNetLoss
    from monai.apps.pathology.transforms import post as P
    from monai.apps.pathology import transforms as S
    from monai.transforms import ComputeHoVerMaps, ComputeHoVerMapsd
    from monai.apps.pathology.utils import PathologyProbNMS, compute_isolated_tumor_cells, compute_multi_instance_mask
    from monai.apps.pathology.metrics import LesionFROC
    from monai.metrics import compute_froc_curve_data, compute_froc_score

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)

MODES = ["instances", "steps", "stain", "loss", "inferer", "nms"]
WHY = ("Nuclei are counted, measured and typed from these objects. A nucleus that is lost, merged or given the wrong type "
       "changes the pathology result with no error.")


def check(cond, summary, name, expected=None, got=None):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY)


def quiet(fn, *args, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kw)


def nuclei(p, size):
    """Instance labels (H, W) of a few discs or boxes, and a type (1..3) per instance."""
    inst = np.zeros((size, size), dtype=np.int64)
    yy, xx = np.mgrid[:size, :size]
    for i in range(p.int(0, 4)):
        cy, cx, r = p.int(0, size - 1), p.int(0, size - 1), p.int(1, max(2, size // 4))
        shape = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r if p.bool() else (abs(yy - cy) <= r) & (abs(xx - cx) <= r)
        inst[shape & (inst == 0)] = i + 1
    types = {int(i): p.int(1, 3) for i in np.unique(inst) if i}
    return inst, types


def perfect_prediction(inst, types, sharp):
    """What a perfect HoVerNet returns: nucleus logits, horizontal/vertical maps and type logits."""
    fg = inst > 0
    np_logits = np.stack([np.where(fg, -sharp, sharp), np.where(fg, sharp, -sharp)]).astype(np.float32)
    hv = np.zeros((2, *inst.shape), dtype=np.float32)
    type_map = np.zeros(inst.shape, dtype=np.int64)
    for i in types:
        ys, xs = np.nonzero(inst == i)
        for ch, c in ((0, xs), (1, ys)):
            off = c - c.mean()
            hv[ch, ys, xs] = off / max(abs(off).max(), 1e-6)
        type_map[inst == i] = types[i]
    nc_logits = np.stack([np.where(type_map == t, sharp, -sharp) for t in range(4)]).astype(np.float32)
    return np_logits, hv, nc_logits, type_map


def mode_instances(p, seed):
    size = p.pick([16, 12, 24, 32])
    inst, types = nuclei(p, size)
    sharp = p.pick([5.0, 1.0, 20.0])
    np_logits, hv, nc_logits, type_map = perfect_prediction(inst, types, sharp)
    kw = dict(activation=harness.setting("activation", p.pick(["softmax", "sigmoid"]), "softmax"),
              mask_threshold=harness.setting("mask_threshold", p.pick([None, 0.5, 0.3]), None),
              min_object_size=harness.setting("min_object_size", p.pick([10, 0, 3]), 10),
              sobel_kernel_size=harness.setting("sobel_kernel_size", p.pick([5, 3, 7]), 5),
              marker_threshold=harness.setting("marker_threshold", p.pick([0.4, 0.2, 0.8]), 0.4),
              marker_radius=harness.setting("marker_radius", p.pick([2, 1, 3]), 2),
              watershed_connectivity=harness.setting("watershed_connectivity", p.pick([1, 2, None]), 1),
              min_num_points=harness.setting("min_num_points", p.pick([3, 1, 6]), 3))
    as_dict, as_numpy, return_type_map = p.bool(), p.bool(), p.bool()
    if kw["activation"] == "sigmoid":  # one channel: the probability of nucleus
        np_logits = np_logits[1:]
    harness.note("nuclei (instance labels)", inst.tolist())
    harness.note("types", types)
    harness.note("HoVerNetInstanceMapPostProcessing", kw)
    harness.note("call", ("dictionary" if as_dict else "array") + (" on NumPy" if as_numpy else " on tensors"))
    conv = (lambda a: a.copy()) if as_numpy else torch.as_tensor
    with harness.rejects(strict=True) as r:
        if as_dict:
            d = {"nucleus_prediction": conv(np_logits), "horizontal_vertical": conv(hv), "type_prediction": conv(nc_logits)}
            d = quiet(P.HoVerNetInstanceMapPostProcessingd(**kw), d)
            info, imap = d["instance_info"], d["instance_map"]
            d = quiet(P.HoVerNetNuclearTypePostProcessingd(return_type_map=return_type_map), d)
            typed, tmap = d["instance_info"], d.get("type_map")
        else:
            info, imap = quiet(P.HoVerNetInstanceMapPostProcessing(**kw), conv(np_logits), conv(hv))
            typed, tmap = quiet(P.HoVerNetNuclearTypePostProcessing(return_type_map=return_type_map), conv(nc_logits), info, imap)
    if not r.ok:
        return
    m = np.asarray(imap)
    check(m.shape == (1, size, size), "HoVerNet post-processing returns an instance map of the wrong shape", "instance map shape", (1, size, size), m.shape)
    check(not m[0][inst == 0].any(), "HoVerNet post-processing marks a background pixel as a nucleus", "instances inside prediction", got=m[0])
    centroids = []
    for i, item in info.items():
        ys, xs = np.nonzero(m[0] == i)
        check(len(ys) > 0, "HoVerNet post-processing reports a nucleus that is not in the instance map", "reported nucleus exists", got=i)
        rmin, rmax, cmin, cmax = (int(v) for v in np.asarray(item["bounding_box"]).flatten())
        check(rmin == ys.min() and rmax == ys.max() + 1 and cmin == xs.min() and cmax == xs.max() + 1, "A nucleus's bounding box does not match its pixels", "bounding box",
              expected=[ys.min(), ys.max() + 1, xs.min(), xs.max() + 1], got=[rmin, rmax, cmin, cmax])
        cen = np.asarray(item["centroid"]).astype(float).flatten()
        centroids.append((cen, np.asarray([xs.mean(), ys.mean()])))  # (x, y), the order of the contour's points
        con = np.asarray(item["contour"])
        check(con.ndim == 2 and con.shape[1] == 2 and (con[:, 0] >= cmin).all() and (con[:, 0] <= cmax).all() and (con[:, 1] >= rmin).all() and (con[:, 1] <= rmax).all(),
              "A nucleus's contour leaves its bounding box", "contour in box", expected=f"x in [{cmin}, {cmax}], y in [{rmin}, {rmax}]", got=con)
        votes = np.bincount(type_map[m[0] == i], minlength=4)
        best = sorted(range(4), key=lambda t: -votes[t])
        if votes[best[0]] > votes[best[1]] and best[0] != 0:  # an unambiguous winner
            check(typed[i]["type"] == best[0], "A nucleus gets a type that is not the most frequent type among its pixels", "nucleus type", best[0], typed[i]["type"])
            check(abs(typed[i]["type_prob"] - votes[best[0]] / votes.sum()) < 1e-4, "A nucleus's type probability is not the share of its pixels with that type", "type probability",
                  votes[best[0]] / votes.sum(), typed[i]["type_prob"])
            if tmap is not None:
                check((np.asarray(tmap)[0][m[0] == i] == best[0]).all(), "The type map disagrees with the type of the nucleus", "type map", best[0], np.asarray(tmap)[0])
    check((tmap is not None) == return_type_map, "return_type_map is not honoured", "type map returned", return_type_map, tmap is not None)
    for cen, want in centroids:  # checked last: a known centroid bug must not hide the checks above
        check(np.abs(cen - want).max() <= 1.0, "A nucleus's centroid is not the mean position of its pixels", "nucleus centroid", expected=f"(x, y) = {want.round(2).tolist()}",
              got=cen)


def mode_steps(p, seed):
    size = p.pick([12, 16, 24])
    inst, types = nuclei(p, size)
    np_logits, hv, nc_logits, type_map = perfect_prediction(inst, types, p.pick([5.0, 1.0]))
    rng = np.random.default_rng(seed)
    if p.bool():
        hv = (hv + rng.normal(0, 0.2, hv.shape)).astype(np.float32)
    activation = p.pick(["softmax", "sigmoid"])
    threshold = p.pick([None, 0.5, 0.7])
    min_size = p.pick([10, 0, 4])
    kernel = p.pick([5, 3])
    marker = dict(threshold=p.pick([0.4, 0.1, 0.9]), radius=p.pick([2, 1]), min_object_size=p.pick([10, 0]))
    connectivity = p.pick([1, 2])
    as_numpy = p.bool()
    conv = (lambda a: a.copy()) if as_numpy else torch.as_tensor
    prob = np_logits if activation == "softmax" else np_logits[1:]
    harness.note("nuclei (instance labels)", inst.tolist())
    harness.note("settings", dict(activation=activation, threshold=threshold, min_object_size=min_size, kernel_size=kernel, markers=marker, connectivity=connectivity))
    with harness.rejects(strict=True) as r:
        mask = P.GenerateWatershedMask(activation=activation, threshold=threshold, min_object_size=min_size)(conv(prob))
        mask_d = P.GenerateWatershedMaskd(keys="p", activation=activation, threshold=threshold, min_object_size=min_size)({"p": conv(prob)})["mask"]
        border = P.GenerateInstanceBorder(kernel_size=kernel)(mask, conv(hv))
        d = {"mask": mask, "hover_map": conv(hv)}
        d = P.GenerateInstanceBorderd(kernel_size=kernel)(d)
        dist = P.GenerateDistanceMap()(mask, border)
        d = P.GenerateDistanceMapd()(d)
        dist_d = d["dist_map"]
        markers = P.GenerateWatershedMarkers(**marker)(mask, border)
        d = P.GenerateWatershedMarkersd(**marker)(d)
        seg = P.Watershed(connectivity=connectivity)(dist, mask, markers)
        d = P.Watershedd(keys="dist_map", mask_key="mask", markers_key="markers", connectivity=connectivity)(d)
    if not r.ok:
        return
    m = np.asarray(mask)
    check(m.shape == (1, size, size) and set(np.unique(m)) <= {0, 1}, "GenerateWatershedMask does not return a binary mask", "binary mask", got=m)
    check(not m[0][inst == 0].any(), "GenerateWatershedMask marks a background pixel", "mask inside prediction", got=m[0])
    sizes = ndimage.sum_labels(m[0], *ndimage.label(m[0])[:1], index=range(1, ndimage.label(m[0])[1] + 1)) if m.any() else []
    check(all(s >= min_size for s in sizes), "GenerateWatershedMask keeps an object smaller than min_object_size", "small objects removed", min_size, sizes)
    b = np.asarray(border)
    check(b.shape == (1, size, size) and np.isfinite(b).all() and b.min() >= 0 and b.max() <= 1 + 1e-5 and not b[0][m[0] == 0].any(),
          "GenerateInstanceBorder returns values outside [0, 1] or outside the mask", "border range", got=b)
    s = np.asarray(seg)
    check(s.shape == (1, size, size) and not s[0][m[0] == 0].any(), "Watershed labels a pixel outside its mask", "watershed inside mask", got=s)
    check(set(np.unique(s)) - {0} <= set(np.unique(np.asarray(markers))), "Watershed returns a label that is not one of its markers", "watershed labels", got=np.unique(s))
    for name, a, b2 in (("GenerateWatershedMaskd", mask, mask_d), ("GenerateInstanceBorderd", border, d["border"]), ("GenerateDistanceMapd", dist, dist_d),
                        ("GenerateWatershedMarkersd", markers, d["markers"]), ("Watershedd", seg, d["dist_map"])):
        check(np.array_equal(np.asarray(a), np.asarray(b2)), f"{name} differs from its array transform", "dictionary twin", got=name)

    # One object: centroid, contour and type.
    which = p.int(1, 4)
    if which not in types:
        return
    ys, xs = np.nonzero(inst == which)
    box = np.asarray([[ys.min(), ys.max() + 1, xs.min(), xs.max() + 1]])
    crop = (inst == which)[None, box[0, 0] : box[0, 1], box[0, 2] : box[0, 3]]
    offset = [p.int(0, 5), p.int(0, 5)]
    with harness.rejects(strict=True) as r:
        cen = np.asarray(P.GenerateInstanceCentroid(dtype=float)(conv(crop.astype(np.uint8)), offset))
        cen_d = np.asarray(P.GenerateInstanceCentroidd(keys="m", offset_key="o", dtype=float)({"m": conv(crop.astype(np.uint8)), "o": offset})["m_centroid"])
        con = quiet(P.GenerateInstanceContour(min_num_points=1), conv(ndimage.binary_fill_holes(crop[0]).astype(np.uint8)[None]), offset)
        kind, kind_prob = P.GenerateInstanceType()(conv(type_map[None]), conv(inst[None]), box, which)
        typed = P.GenerateInstanceTyped(keys="t")({"t": conv(type_map[None]), "seg": conv(inst[None]), "bbox": box, "id": which})
    if not r.ok:
        return
    want = np.argwhere(crop[0]).mean(0) + offset
    check(np.allclose(cen.flatten(), want, atol=1e-4) and np.array_equal(cen, cen_d), "GenerateInstanceCentroid is not the mean position of the object's pixels", "centroid", want, cen)
    if con is not None:
        h, w = crop.shape[1:]
        check((con[:, 0] >= offset[0]).all() and (con[:, 0] <= offset[0] + w).all() and (con[:, 1] >= offset[1]).all() and (con[:, 1] <= offset[1] + h).all(),
              "GenerateInstanceContour returns a point outside the object's box", "contour in box", expected=f"x in [{offset[0]}, {offset[0] + w}], y in [{offset[1]}, {offset[1] + h}]", got=con)
    check(kind == types[which] and abs(kind_prob - 1.0) < 1e-4, "GenerateInstanceType returns the wrong type for an object of one type", "instance type", (types[which], 1.0),
          (kind, kind_prob))
    check(typed["type_info"]["inst_type"] == kind, "GenerateInstanceTyped differs from GenerateInstanceType", "dictionary twin", kind, typed["type_info"])


def mode_stain(p, seed):
    shape = (p.int(2, 12), p.int(2, 12), 3)
    rng = np.random.default_rng(seed)
    style = p.pick(["random", "tissue", "constant", "white"])
    if style == "random":
        image = rng.integers(0, 256, shape)
    elif style == "tissue":  # two stain colours mixed in random amounts on a white slide
        he = np.array([[0.56, 0.72, 0.41], [0.22, 0.80, 0.56]])
        image = 240 * np.exp(-(rng.random((*shape[:2], 2)) * p.pick([1.0, 0.3, 2.0])) @ he)
    else:
        image = np.full(shape, p.pick([120, 0, 255]) if style == "constant" else 250)
    image = np.clip(image, 0, 255).astype(np.uint8)
    kw = dict(tli=harness.setting("tli", p.pick([240, 255, 200]), 240), alpha=harness.setting("alpha", p.pick([1, 0, 5, 50]), 1),
              beta=harness.setting("beta", p.pick([0.15, 0.0, 0.5]), 0.15))
    theta = p.pick([0.0, 0.05, 0.3])
    harness.note("image", image.tolist())
    harness.note("settings", {**kw, "theta": theta})
    harness.code(f"image = np.array({image.tolist()}, dtype=np.uint8)", f"print(HEDJitter(theta={theta})(image))", f"print(ExtractHEStains(**{kw})(image))",
                 f"print(NormalizeHEStains(**{kw})(image))", imports=["import numpy as np", "from monai.apps.pathology.transforms.stain import ExtractHEStains, HEDJitter, NormalizeHEStains"])
    before = image.copy()
    with harness.rejects(strict=True) as r:
        jit = S.HEDJitter(theta=theta)
        jit.set_random_state(seed)
        jittered = np.asarray(jit(image))
        again = np.asarray(jit(image, randomize=False))
        jd = S.HEDJitterd(keys="image", theta=theta)
        jd.set_random_state(seed)
        jittered_d = np.asarray(jd({"image": image})["image"])
    if r.ok:
        check(np.array_equal(image, before), "HEDJitter changes its input image", "input kept")
        check(jittered.shape == image.shape and jittered.dtype == np.uint8, "HEDJitter does not return a uint8 image of the same shape", "jitter shape", got=jittered)
        check(np.array_equal(jittered, again), "HEDJitter with randomize=False does not repeat the last result", "jitter repeat", jittered, again)
        check(np.array_equal(jittered, jittered_d), "HEDJitterd with the same seed differs from HEDJitter", "dictionary twin", jittered, jittered_d)
        if theta == 0:
            check(np.array_equal(jittered, image), "HEDJitter with theta=0 changes the image", "neutral jitter", image, jittered)
    with harness.rejects(strict=True) as r:
        stains = np.asarray(S.ExtractHEStains(**kw)(image))
        stains_d = np.asarray(S.ExtractHEStainsd(keys="image", **kw)({"image": image})["image"])
        normal = np.asarray(S.NormalizeHEStains(**kw)(image))
        normal_d = np.asarray(S.NormalizeHEStainsd(keys="image", **kw)({"image": image})["image"])
    if not r.ok:
        return
    check(np.array_equal(image, before), "A stain transform changes its input image", "input kept")
    check(stains.shape == (3, 2) and np.array_equal(stains, stains_d, equal_nan=True), "ExtractHEStains does not return a 3 x 2 stain matrix", "stain matrix shape", got=stains)
    check(np.isfinite(stains).all(), "ExtractHEStains returns NaN or infinite stains for an image it accepts", "finite stains", got=stains)
    check(np.allclose(np.linalg.norm(stains, axis=0), 1, atol=1e-4), "ExtractHEStains returns stain vectors that do not have unit length", "unit stains", got=stains)
    check(normal.shape == image.shape and normal.dtype == np.uint8 and np.array_equal(normal, normal_d), "NormalizeHEStains does not return a uint8 image of the same shape",
          "normalized shape", got=normal)


def mode_loss(p, seed):
    batch, size, classes = p.int(1, 3), p.pick([8, 6, 12]), p.int(2, 4)
    rng = np.random.default_rng(seed)
    scale = p.pick([1.0, 0.0, 10.0])
    with_nc = p.pick(["both", "neither", "both"])
    kw = {name: p.pick([default, 0.0, 3.0]) for name, default in (("lambda_hv_mse", 2.0), ("lambda_hv_mse_grad", 1.0), ("lambda_np_ce", 1.0), ("lambda_np_dice", 1.0),
                                                                    ("lambda_nc_ce", 1.0), ("lambda_nc_dice", 1.0))}
    fg = rng.random((batch, size, size)) > p.pick([0.5, 0.0, 1.0])
    kinds = rng.integers(0, classes, (batch, size, size)) * fg
    target = {"nucleus_prediction": torch.as_tensor(np.stack([~fg, fg], 1).astype(np.float32)),
              "horizontal_vertical": torch.as_tensor(rng.uniform(-1, 1, (batch, 2, size, size)).astype(np.float32))}
    pred = {"nucleus_prediction": torch.as_tensor((rng.normal(size=(batch, 2, size, size)) * scale).astype(np.float32)),
            "horizontal_vertical": torch.as_tensor((rng.normal(size=(batch, 2, size, size)) * scale).astype(np.float32))}
    if with_nc == "both":  # the loss needs the type branch in both the prediction and the target
        pred["type_prediction"] = torch.as_tensor((rng.normal(size=(batch, classes, size, size)) * scale).astype(np.float32))
    if with_nc == "both":
        target["type_prediction"] = torch.nn.functional.one_hot(torch.as_tensor(kinds), classes).permute(0, 3, 1, 2).float()
    harness.note("HoVerNetLoss", kw)
    harness.note("data", dict(batch=batch, size=size, classes=classes, prediction_scale=scale, type_branch=with_nc, seed=seed))
    for v in pred.values():
        v.requires_grad_(True)
    with harness.rejects(strict=True) as r:
        loss = HoVerNetLoss(**kw)(pred, target)
        loss.backward()
        order = torch.arange(batch).flip(0)
        flipped = HoVerNetLoss(**kw)({k: v.detach()[order] for k, v in pred.items()}, {k: v[order] for k, v in target.items()})
        prep = PrepareBatchHoVerNet(extra_keys=["label_type", "hover"])({"image": pred["nucleus_prediction"].detach(), "label": target["nucleus_prediction"],
                                                                        "label_type": kinds, "hover": target["horizontal_vertical"]})
        picked = from_engine_hovernet(keys=["pred", "label"], nested_key="nucleus_prediction")([{"pred": {"nucleus_prediction": 1}, "label": {"nucleus_prediction": 2}}])
    if not r.ok:
        return
    check(torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in pred.values() if v.grad is not None), "HoVerNetLoss or its gradient is not finite", "finite loss", got=loss)
    check(abs(float(loss) - float(flipped)) <= 1e-3 * max(1.0, abs(float(loss))), "HoVerNetLoss depends on the order of the batch", "batch order", float(loss), float(flipped))
    check(len(prep) == 2 and set(k.value if hasattr(k, "value") else k for k in prep[1]) == {"nucleus_prediction", "horizontal_vertical", "type_prediction"},
          "PrepareBatchHoVerNet does not return the three label branches", "prepare batch", got=prep[1].keys())
    check(tuple(picked) == ([1], [2]), "from_engine_hovernet does not pick the nested values", "nested values", ([1], [2]), picked)


def mode_inferer(p, seed):
    size = [p.int(6, 20), p.int(6, 20)]
    roi = p.pick([8, 6, 12])
    out = roi - 2 * p.int(0, roi // 2 - 1)  # the network returns the centre of each window
    margin = (roi - out) // 2
    kw = dict(roi_size=roi, sw_batch_size=p.int(1, 4), overlap=1.0 - out / roi, mode=harness.setting("mode", p.pick(["constant", "gaussian"]), "constant"),
              padding_mode=harness.setting("padding_mode", p.pick(["constant", "replicate"]), "constant"), extra_input_padding=(margin,) * 4)
    form = p.pick(["dict", "tensor", "tuple"])
    image = torch.as_tensor(np.random.default_rng(seed).random((1, 2, *size), dtype=np.float32))
    harness.note("SlidingWindowHoVerNetInferer", kw)
    harness.note("image size", size)
    harness.note("network", f"returns the central {out} x {out} of each {roi} x {roi} window as a {form}")

    def network(x):
        centre = x[..., margin : x.shape[-2] - margin, margin : x.shape[-1] - margin]
        return {"a": centre, "b": centre * 2} if form == "dict" else (centre, centre * 2) if form == "tuple" else centre

    with harness.rejects(strict=True) as r:
        got = SlidingWindowHoVerNetInferer(**kw)(image, network)
    if not r.ok:
        return
    first = got["a"] if form == "dict" else got[0] if form == "tuple" else got
    check(first.shape == image.shape and torch.allclose(first, image, atol=1e-4), "SlidingWindowHoVerNetInferer does not give back the image for a network that returns each window's centre",
          "identity network", image, first)
    if form != "tensor":
        second = got["b"] if form == "dict" else got[1]
        check(torch.allclose(second, image * 2, atol=1e-4), "SlidingWindowHoVerNetInferer mixes up the outputs of the network", "second output", got=second)


def mode_nms(p, seed):
    shape = [p.int(3, 16), p.int(3, 16)]
    probs = np.abs(p.floats(shape[0] * shape[1], 0.0, 1.0)).reshape(shape).clip(0, 1)
    kw = dict(spatial_dims=2, sigma=harness.setting("sigma", p.pick([0.0, 1.0]), 0.0), prob_threshold=harness.setting("prob_threshold", p.pick([0.5, 0.1, 0.9]), 0.5),
              box_size=harness.setting("box_size", p.pick([48, 2, 3, 5]), 48))
    level = p.int(0, 3)
    threshold = p.pick([1.0, 2.0, 5.0])
    harness.note("probability map", probs.tolist())
    harness.note("PathologyProbNMS", {**kw, "resolution_level": level})
    harness.code(f"probs = np.array({probs.tolist()})", f"print(PathologyProbNMS(**{kw})(probs, resolution_level={level}))",
                 imports=["import numpy as np", "from monai.apps.pathology.utils import PathologyProbNMS"])
    with harness.rejects(strict=True) as r:
        # ProbNMS clears the map it is given while it works, so it gets a copy.
        found = PathologyProbNMS(**kw)(probs.copy() if p.bool() else torch.as_tensor(probs.copy()), resolution_level=level)
        mask = (probs > 0.5).astype(np.uint8)
        multi = compute_multi_instance_mask(mask, threshold)
        itc = compute_isolated_tumor_cells(multi, p.pick([2.0, 5.0, 100.0]))
    if not r.ok:
        return
    values = [float(f[0]) for f in found]
    check(values == sorted(values, reverse=True) and all(v > kw["prob_threshold"] for v in values), "PathologyProbNMS returns peaks out of order or below its threshold",
          "peaks in falling order", got=values)
    scale = 2**level
    points = [np.asarray(f[1:]) // scale for f in found]
    if kw["sigma"] == 0:
        for value, q in zip(values, points):
            check(0 <= q[0] < shape[0] and 0 <= q[1] < shape[1] and abs(probs[tuple(q)] - value) < 1e-6, "PathologyProbNMS reports a peak with a value that is not in the map at that place",
                  "peak value", got=dict(value=value, at=q.tolist()))
        check(not found or abs(values[0] - probs.max()) < 1e-6, "PathologyProbNMS does not report the highest value of the map first", "highest peak first", probs.max(), values[:1])
        check(bool(found) == bool(probs.max() > kw["prob_threshold"]), "PathologyProbNMS misses the only peak or invents one", "any peak", got=values)
    half = kw["box_size"] // 2
    for i, a in enumerate(points):
        for b in points[:i]:
            check(np.abs(a - b).max() >= half, "PathologyProbNMS returns two peaks inside one suppression box", "peaks apart", expected=f"at least {half} pixels", got=(a.tolist(), b.tolist()))
    check(multi.shape == mask.shape and (multi[mask > 0] > 0).all(), "compute_multi_instance_mask loses tumor pixels", "tumor kept", got=multi)
    check(set(itc) <= set(range(1, int(multi.max()) + 1)), "compute_isolated_tumor_cells returns a label that is not in the mask", "tumor cell labels", got=itc)


WEIGHTS: dict = {}


def mode_weights(p, seed):
    """HoVerNet takes encoder weights from a checkpoint file in two published layouts."""
    import os
    import re
    import tempfile

    from monai.networks.nets import HoVerNet

    if "folder" not in WEIGHTS:
        WEIGHTS["folder"] = tempfile.mkdtemp(prefix="hovernet-weights-")
        os.makedirs(os.path.join(WEIGHTS["folder"], "hub"))
    folder = WEIGHTS["folder"]
    layout = p.pick(["preact", "standard", "standard in a key", "unrelated"])
    net_mode = p.pick(["fast", "original"])
    freeze = p.bool()
    classes = p.pick([0, 2, 5])
    harness.note("weights", dict(layout=layout, mode=net_mode, freeze_encoder=freeze, out_classes=classes))
    generator = torch.Generator().manual_seed(seed)
    plain = quiet(HoVerNet, mode=net_mode, in_channels=3, out_classes=classes)
    encoder = {k: v for k, v in plain.state_dict().items() if k.startswith(("conv0.", "res_blocks."))}

    def fresh(v):
        return torch.rand(v.shape, generator=generator).to(v.dtype) if v.dtype.is_floating_point else v.clone()

    source, mapped = {}, {}
    if layout == "preact":
        for k, v in encoder.items():
            if k.startswith("conv0.conv"):
                name = "conv0./" + k[len("conv0.conv"):]
            elif k.startswith("res_blocks."):
                name = re.sub(r"^(d\d+)\.layers\.denselayer_(\d+)\.layers(.+)$", r"\1.units.\2\3", k[len("res_blocks."):])
                name = re.sub(r"^(d\d+)\.bna_block\.(.+)$", r"\1.blk_bna.\2", name)
            else:
                continue
            source[name] = fresh(v)
            mapped[k] = name
        source["decoder.upsample2x.weight"] = torch.zeros(1)  # the loader drops such entries
        stored, key = {"desc": source}, None
    elif layout == "unrelated":
        source = {"something.weight": torch.zeros(2)}
        stored, key = {"desc": source}, None
    else:
        import torchvision

        if "resnet" not in WEIGHTS:
            WEIGHTS["resnet"] = {k: v.clone() for k, v in torchvision.models.resnet50(weights=None).state_dict().items()}
        source = {k: fresh(v) for k, v in WEIGHTS["resnet"].items()}
        mapped = {"conv0.conv.weight": "conv1.weight", "conv0.bn.weight": "bn1.weight", "res_blocks.d0.layers.denselayer_0.layers.conv1.weight": "layer1.0.conv1.weight",
                  "res_blocks.d3.layers.denselayer_2.layers.conv2.weight": "layer4.2.conv2.weight"}
        key = "model" if layout == "standard in a key" else None
        stored = {key: source} if key else source
    path = os.path.join(folder, "weights.pth")
    torch.save(stored, path)
    old_hub = torch.hub.get_dir()
    for name in ("resnet50.pth", "preact-resnet50.pth"):  # the loader keeps a copy there and would use it again
        copy = os.path.join(folder, "hub", name)
        if os.path.exists(copy):
            os.remove(copy)
    torch.hub.set_dir(os.path.join(folder, "hub"))
    out = io.StringIO()
    harness.code(f"net = HoVerNet(mode={net_mode!r}, in_channels=3, out_classes={classes}, pretrained_url='file://weights.pth', adapt_standard_resnet={layout.startswith('standard')}, "
                 f"pretrained_state_dict_key={key!r}, freeze_encoder={freeze})")
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            with harness.rejects(strict=True) as r:
                net = HoVerNet(mode=net_mode, in_channels=3, out_classes=classes, pretrained_url="file://" + path, adapt_standard_resnet=layout.startswith("standard"),
                               pretrained_state_dict_key=key, freeze_encoder=freeze)
    finally:
        torch.hub.set_dir(old_hub)
    if not r.ok:
        return
    loaded = net.state_dict()
    why = "Published HoVerNet results start from these encoder weights. A weight that lands in the wrong layer, or does not land at all, gives a model that trains worse without any error."
    if layout == "unrelated":
        said = out.getvalue().strip()
        check(not said or said.startswith("0 out of"), "HoVerNet reports loaded weights for a checkpoint with no matching entry",
              "weights: unrelated checkpoint", "0 keys", out.getvalue().strip()[-80:])
        return
    wrong = [k for k, name in mapped.items() if k not in loaded or loaded[k].shape != source[name].shape or not torch.equal(loaded[k], source[name])]
    check(not wrong, "HoVerNet does not load a checkpoint weight into the layer that the layout maps it to", f"weights: {layout} layout lands in the encoder", [], wrong[:6])
    if layout == "preact":
        check(f"{len(mapped)} out of" in out.getvalue(), "HoVerNet reports another number of loaded weights than the checkpoint holds", "weights: reported count", len(mapped),
              out.getvalue().strip()[-80:])
    frozen = [name for name, param in net.named_parameters() if name.startswith("res_blocks.") and not param.requires_grad]
    trainable = [name for name, param in net.named_parameters() if name.startswith("res_blocks.") and param.requires_grad]
    check(bool(frozen) == freeze and (not freeze or all(param.requires_grad for name, param in net.named_parameters() if not name.startswith(("res_blocks.", "conv0.")))),
          "freeze_encoder does not freeze the encoder, or freezes the decoders", "weights: frozen encoder", freeze, (len(frozen), len(trainable)))


MODES.append("weights")
def mode_hover(p, seed):
    """ComputeHoVerMaps: the training target of HoVerNet, the scaled distance of each pixel to the centre of its nucleus."""
    size = p.int(4, 12)
    inst, _ = nuclei(p, size)
    if p.bool():  # labels need not be 1, 2, 3
        inst = inst * p.pick([2, 3, 7])
    as_tensor, as_dict = p.bool(), p.bool()
    dtype = p.pick(["float32", "float64"])
    mask = torch.as_tensor(inst[None]) if as_tensor else inst[None].copy()
    before = inst.copy()
    harness.note("settings", {"size": size, "labels": sorted(int(i) for i in np.unique(inst) if i), "tensor": as_tensor, "dictionary": as_dict, "dtype": dtype})
    harness.code("from monai.transforms import ComputeHoVerMaps", f"mask = np.array({inst.tolist()!r})[None]", f"maps = ComputeHoVerMaps(dtype={dtype!r})(mask)  # 2 x H x W: horizontal, vertical")
    with harness.rejects(strict=True) as r:
        if as_dict:
            maps = ComputeHoVerMapsd("mask", dtype=dtype)({"mask": mask})["hover_mask"]
        else:
            maps = ComputeHoVerMaps(dtype=dtype)(mask)
    if not r.ok:
        return
    got = np.asarray(maps)
    check(got.shape == (2, size, size) and str(got.dtype) == dtype, "ComputeHoVerMaps does not return a horizontal and a vertical map of the asked type", "hover maps: shape",
          [(2, size, size), dtype], [got.shape, str(got.dtype)])
    check(np.array_equal(np.asarray(mask)[0], before), "ComputeHoVerMaps changes the instance mask it was given", "hover maps: input unchanged")
    want = np.zeros((2, size, size))
    for label in np.unique(inst):
        if not label:
            continue
        ys, xs = np.nonzero(inst == label)
        for channel, coords in ((0, xs), (1, ys)):
            dist = coords - coords.mean()
            scaled = dist.copy()
            if (dist < 0).any():
                scaled[dist < 0] = dist[dist < 0] / -dist.min()
            if (dist > 0).any():
                scaled[dist > 0] = dist[dist > 0] / dist.max()
            want[channel, ys, xs] = scaled
    check(np.allclose(got, want, atol=1e-5), "ComputeHoVerMaps gives other values than the distance to the centre of each nucleus, scaled to -1..1 per side", "hover maps: values",
          np.round(want, 3), np.round(got, 3))


MODES.append("hover")
def mode_froc(p, seed):
    """``LesionFROC`` from files: a tumor mask slide and a probability map give the true and false detections that their layout defines."""
    import tifffile

    why = "FROC is the score of the CAMELYON tumor detection challenge. A detection counted for the wrong lesion, or at swapped coordinates, changes the reported score."
    height, width = p.pick([(40, 64), (64, 40), (48, 48)])
    cell = 16  # one lesion or one detection per cell of this size keeps them apart
    cells = [(r, c) for r in range(height // cell) for c in range(width // cell)]
    mask = np.zeros((height, width), dtype=np.uint8)
    prob = np.zeros((height, width), dtype=np.float32)
    lesions, hits, misses, used = [], {}, [], set()
    for index, (r, c) in enumerate(cells):
        kind = p.pick(["empty", "lesion", "lesion hit", "lesion hit twice", "false", "weak"])
        top, left = r * cell + 5, c * cell + 5
        value = round(0.55 + 0.4 * p.int(0, 99) / 100.0, 3)
        while value in used:
            value = round(value - 0.001, 3)
        if kind.startswith("lesion"):
            mask[top:top + 5, left:left + 6] = 1
            lesions.append(index)
            if kind != "lesion":
                prob[top + 2, left + 2] = value
                hits[index] = value
                used.add(value)
        elif kind == "false":
            prob[top + 2, left + 2] = value
            misses.append(value)
            used.add(value)
        elif kind == "weak":
            prob[top + 2, left + 2] = 0.3  # under the detection threshold
    folder = tempfile.mkdtemp(prefix="fuzz_froc_")
    try:
        mask_path, prob_path = os.path.join(folder, "mask.tif"), os.path.join(folder, "prob.npy")
        tifffile.imwrite(mask_path, np.stack([mask] * 3, -1))
        np.save(prob_path, prob)
        thresholds = p.pick([(0.25, 0.5, 1, 2, 4, 8), (1, 2), (0.5,)])
        harness.note("layout", {"image": (height, width), "lesions (cell)": lesions, "detections on a lesion": hits, "detections outside": misses})
        harness.code("froc = LesionFROC([{'prob_map': 'prob.npy', 'tumor_mask': 'mask.tif', 'level': 0, 'pixel_spacing': 1.0}], grow_distance=1, itc_diameter=0, "
                     f"eval_thresholds={thresholds!r}, nms_box_size=8, image_reader_name='TiffFile')", "print(froc.compute_fp_tp(), froc.evaluate())",
                     imports=["from monai.apps.pathology.metrics import LesionFROC"])
        with harness.rejects(strict=True) as r, contextlib.redirect_stderr(io.StringIO()):
            froc = LesionFROC([{"prob_map": prob_path, "tumor_mask": mask_path, "level": 0, "pixel_spacing": 1.0}], grow_distance=1, itc_diameter=0,
                              eval_thresholds=thresholds, nms_box_size=8, image_reader_name="TiffFile")
            fp, tp, targets, images = froc.compute_fp_tp()
            score = froc.evaluate()
        if not r.ok:
            return
        harness.check(targets == len(lesions) and images == 1, "LesionFROC counts another number of lesions than the mask holds", check="froc: lesions",
                      expected=len(lesions), got=targets, why=why)
        per_lesion = sorted(hits.get(index, 0.0) for index in lesions)  # a lesion without a detection counts with probability 0
        harness.check(sorted(np.round(np.asarray(tp, dtype=np.float64), 3).tolist()) == per_lesion,
                      "LesionFROC does not report, for each lesion, the probability of the detection that it holds", check="froc: true detections",
                      expected=per_lesion, got=sorted(np.asarray(tp).tolist()), why=why)
        harness.check(sorted(np.round(np.asarray(fp, dtype=np.float64), 3).tolist()) == sorted(misses),
                      "LesionFROC does not report the detections outside every lesion as false detections", check="froc: false detections",
                      expected=sorted(misses), got=sorted(np.asarray(fp).tolist()), why=why)
        if lesions:
            # One image: at a rate of f false detections, the sensitivity is the share of lesions found above the probability of the f-th false detection.
            fps, sens = compute_froc_curve_data(fp_probs=np.asarray(misses), tp_probs=np.asarray(per_lesion), num_targets=len(lesions), num_images=1)
            want = compute_froc_score(fps_per_image=fps, total_sensitivity=sens, eval_thresholds=thresholds)
            harness.check(np.isclose(float(score), float(want), atol=1e-6, equal_nan=True) and (np.isnan(score) or 0.0 <= score <= 1.0 + 1e-9),
                          "LesionFROC.evaluate is not the FROC score of its own true and false detections", check="froc: score",
                          expected=float(want), got=float(score), why=why)
            if not misses and len(hits) == len(lesions):
                harness.check(abs(float(score) - 1.0) < 1e-6, "Every lesion is found and nothing else is detected, but the FROC score is not 1", check="froc: perfect",
                              expected=1.0, got=float(score), priority=harness.LOW,
                              why="The curve skips the lowest probability among all detections, as the CAMELYON16 reference script does. With few detections "
                                  "the detection with the lowest probability is then never counted.")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


MODES.append("froc")
RUN = {name: globals()["mode_" + name] for name in MODES}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    seed = p.int(0, 20)
    harness.note("mode", mode)
    harness.note("random seed", seed)
    harness.feature("mode", mode)
    RUN[mode](p, seed)


def seeds():
    out = []
    for i in range(len(MODES)):
        out.append(bytes(64) + bytes([i]))  # values are read from the end, so the last byte picks the mode
        for k in range(8):
            out.append(bytes([(7 * i + 13 * j + 31 * k + j * k) % 256 for j in range(120)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
