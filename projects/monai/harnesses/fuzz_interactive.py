#!/usr/bin/env python3
"""Fuzz MONAI's click-driven segmentation transforms: DeepGrow, DeepEdit and NuClick.

These transforms turn a user's clicks into extra image channels, crop the image around the clicks
and put the prediction back into the full image. A point that lands on the wrong voxel, or a
prediction pasted back at the wrong place, gives a wrong segmentation without any error.

1. DeepGrow training: ``FindAllValidSlicesd`` lists exactly the slices with foreground; the seed
   points of ``AddInitialSeedPointd`` lie on the label; ``AddGuidanceSignald`` adds one channel per
   click list with values in [0, 1] and keeps the image; ``FindDiscrepancyRegionsd`` equals its
   definition; a click added by ``AddRandomGuidanced`` lies in the wrong region.
2. DeepGrow inference: after ``AddGuidanceFromPointsd`` and ``SpatialCropGuidanced`` each click
   points at the same voxel value as before the crop; ``RestoreLabeld`` pastes a cropped image back
   where it came from; ``SpatialCropForegroundd`` keeps the whole foreground.
3. DeepEdit: ``RemapLabelsToSequentiald`` renumbers labels by name order; valid slices and seed
   points per label lie on that label; the guidance signal has one channel per label; discrepancy
   regions equal their definition; clicks scale with the image.
4. NuClick: ``FlattenLabeld`` vs SciPy; ``ExtractPatchd`` returns the image region around the
   centroid; ``SplitLabeld`` separates the chosen nucleus from the others; point and click signals
   have one point on the nucleus; ``PostFilterLabeld`` writes only inside the bounding boxes.
"""

import contextlib
import io
import json
import logging
import random
import warnings

from biofuzz import harness
import numpy as np
from scipy import ndimage

with harness.instrumented_imports("monai"):
    import torch

    from monai.apps.deepedit import transforms as E
    from monai.apps.deepgrow import transforms as G
    from monai.apps.nuclick import transforms as N

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)

MODES = ["grow_train", "grow_infer", "grow_crop", "edit_train", "edit_infer", "edit_labels", "nuclick_label", "nuclick_signal", "nuclick_clicks"]
WHY = ("Interactive segmentation feeds these channels and crops to the network. A click or a crop at the wrong place "
       "gives a wrong segmentation with no error.")


def blobs(p, shape, classes=1):
    """A label image made of a few boxes; values 1..classes on a background of 0."""
    out = np.zeros(shape, dtype=np.float32)
    for _ in range(p.int(0, 4)):
        lo = [p.int(0, s - 1) for s in shape]
        ext = [p.int(1, max(1, s // 2)) for s in shape]
        out[tuple(slice(a, a + e) for a, e in zip(lo, ext))] = p.int(1, classes)
    return out


def run(transform, data, seed=None):
    """Call one transform. These transforms print progress, which would flood the fuzzing log."""
    if seed is not None and hasattr(transform, "set_random_state"):
        transform.set_random_state(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        return transform(data)


def check(cond, summary, name, expected=None, got=None):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY)


# ----------------------------------------------------------------------------- DeepGrow


def mode_grow_train(p, seed):
    three_d = p.bool()
    shape = [p.int(1, 4), p.int(3, 8), p.int(3, 8)] if three_d else [p.int(3, 8), p.int(3, 8)]
    label = blobs(p, shape)[None]
    image = np.random.default_rng(seed).random((p.int(1, 3), *shape), dtype=np.float32)
    pred = blobs(p, shape)[None]
    regions = harness.setting("connected_regions", p.int(1, 6), 5)
    sigma = harness.setting("sigma", p.pick([2, 1, 3]), 2)
    channels = harness.setting("number_intensity_ch", p.int(1, image.shape[0]), 1)
    prob = p.pick([1.0, 0.0, 0.5])
    harness.note("label", label.tolist())
    harness.note("pred", pred.tolist())
    d = {"image": image, "label": label, "pred": pred, "probability": prob}
    with harness.rejects(strict=True) as r:
        if three_d:
            d = run(G.FindAllValidSlicesd(), d)
        d = run(G.AddInitialSeedPointd(connected_regions=regions), d, seed)
        first = json.loads(d["guidance"])
        d = run(G.AddGuidanceSignald(sigma=sigma, number_intensity_ch=channels), d)
        d = run(G.FindDiscrepancyRegionsd(), d)
        d = run(G.AddRandomGuidanced(), d, seed)
        last = json.loads(d["guidance"])
    if not r.ok:
        return
    if three_d:
        want = [i for i in range(shape[0]) if label[0, i].any()]
        check(list(d.get("sids", [])) == want, "FindAllValidSlicesd does not list exactly the slices that hold foreground", "valid slices", want, d.get("sids"))
    for point in first[0]:
        if min(point) < 0:
            continue
        where = tuple(point[1:])
        check(label[(0, *where)] > 0, "AddInitialSeedPointd returns a seed point outside the label", "seed on label", got=point)
    check(len(first[0]) == len(first[1]), "AddInitialSeedPointd returns different numbers of positive and negative points", "seed lists", got=first)
    out = d["image"]
    check(out.shape == (channels + 2, *shape), "AddGuidanceSignald returns the wrong number of channels", "signal shape", (channels + 2, *shape), out.shape)
    check(np.array_equal(out[:channels], image[:channels]), "AddGuidanceSignald changes the image channels", "signal keeps image")
    check(np.isfinite(out).all() and out[channels:].min() >= 0 and out[channels:].max() <= 1 + 1e-6, "AddGuidanceSignald returns a signal outside [0, 1]", "signal range",
          got=out[channels:])
    pos, neg = (label > 0.5) & ~(pred > 0.5), ~(label > 0.5) & (pred > 0.5)
    check(np.array_equal(d["discrepancy"][0] > 0, pos) and np.array_equal(d["discrepancy"][1] > 0, neg), "FindDiscrepancyRegionsd differs from its definition", "discrepancy",
          got=d["discrepancy"])
    check(len(last[0]) == len(last[1]) and len(last[0]) - len(first[0]) in (0, 1), "AddRandomGuidanced adds more than one click", "one click", got=last)
    if len(last[0]) > len(first[0]):
        new_pos, new_neg = last[0][-1], last[1][-1]
        region, point = (pos, new_pos) if min(new_pos) >= 0 else (neg, new_neg)
        check(region[(0, *point[1:])], "AddRandomGuidanced adds a click outside the region it corrects", "click in discrepancy", got=last)
        check((min(new_pos) >= 0) == (pos.sum() >= neg.sum()), "AddRandomGuidanced corrects the smaller error region", "click sign", got=last)
    elif prob == 1.0:
        check(not pos.any() and not neg.any(), "AddRandomGuidanced adds no click although prediction and label differ", "click added", got=last)


def mode_grow_infer(p, seed):
    three_d = p.bool()
    size = [p.int(2, 6), p.int(4, 10), p.int(4, 10)]  # depth, height, width
    image = np.arange(int(np.prod(size)), dtype=np.float32).reshape(size) + 1
    clicks = [[[p.int(0, size[1] - 1), p.int(0, size[2] - 1), p.int(0, size[0] - 1)] for _ in range(p.int(0 if kind else 1, 3))] for kind in (0, 1)]
    margin = harness.setting("margin", p.int(0, 4), 20)
    crop = [p.int(1, s + 2) for s in size]
    slice_only = p.bool()
    harness.note("image size (depth, height, width)", size)
    harness.note("clicks (foreground, background)", clicks)
    harness.note("crop", dict(spatial_size=crop, margin=margin, spatial_dims=3 if three_d else 2))
    meta = {"spatial_shape": [size[1], size[2], size[0]], "original_affine": np.eye(4)}
    d = {"image": image, "image_meta_dict": meta, "foreground": clicks[0], "background": clicks[1]}
    with harness.rejects(strict=True) as r:
        d = run(G.AddGuidanceFromPointsd(ref_image="image", spatial_dims=3 if three_d else 2), d)
        guided = d["guidance"]
        if three_d:
            d["image"] = d["image"][None]
            d = run(G.SpatialCropGuidanced(keys="image", guidance="guidance", spatial_size=crop, margin=margin), d)
            cropped, moved = d["image"], d["guidance"]
            d = run(G.ResizeGuidanced(guidance="guidance", ref_image="image"), d)
            d["pred"] = np.asarray(cropped)
            d = run(G.RestoreLabeld(keys="pred", ref_image="image", slice_only=slice_only), d)
        else:
            d = run(G.Fetch2DSliced(keys="image", guidance="guidance"), d)
    if not r.ok:
        return
    rolled = [[[c[2], c[0], c[1]] for c in group] for group in clicks]
    if not three_d:
        index = guided[2]
        want = [[c[1:] for c in group if c[0] == index] for group in rolled]
        check([list(map(list, g)) for g in guided[:2]] == want, "AddGuidanceFromPointsd does not keep the clicks of the chosen slice", "2-D guidance", want, guided)
        check(np.array_equal(np.asarray(d["image"]), image[index]), "Fetch2DSliced returns a different slice than the guidance names", "fetched slice", got=d["image"])
        return
    check([list(map(list, g)) for g in guided] == rolled, "AddGuidanceFromPointsd moves clicks although the image has its original size", "3-D guidance", rolled, guided)
    cropped = np.asarray(cropped)
    start = meta["foreground_start_coord"]
    for before, after in zip(rolled[0] + rolled[1], list(moved[0]) + list(moved[1])):
        inside = all(0 <= a < s for a, s in zip(after, cropped.shape[1:]))
        check(inside and cropped[(0, *after)] == image[tuple(before)], "After SpatialCropGuidanced a click no longer points at the voxel the user clicked", "click follows crop",
              expected=f"value {image[tuple(before)]} at {before}", got=f"{after} in a crop of shape {cropped.shape[1:]} starting at {list(start)}")
    check(d["guidance"] == moved or [list(g) for g in d["guidance"]] == [list(g) for g in moved], "ResizeGuidanced moves clicks although the image was not resized",
          "resize is identity", moved, d["guidance"])
    want = np.zeros(size, dtype=np.float32)
    box = tuple(slice(int(a), int(b)) for a, b in zip(start, meta["foreground_end_coord"]))
    want[box] = image[box]
    got = np.asarray(d["pred"])
    check(got.shape == want.shape and np.array_equal(got, want), "RestoreLabeld does not paste the cropped image back at the place it was cut from", "restore crop", want, got)


def mode_grow_crop(p, seed):
    shape = [p.int(1, 5), p.int(3, 9), p.int(3, 9)]
    label = blobs(p, shape)[None]
    image = np.arange(label.size, dtype=np.float32).reshape(label.shape) + 1
    size = [p.int(1, s + 2) for s in shape]
    margin = harness.setting("margin", p.int(0, 3), 0)
    harness.note("label", label.tolist())
    harness.note("crop", dict(spatial_size=size, margin=margin))
    meta = {"spatial_shape": [shape[1], shape[2], shape[0]], "original_affine": np.eye(4)}
    d = {"image": image, "label": label, "image_meta_dict": meta, "label_meta_dict": {}}
    with harness.rejects(strict=True) as r:
        d = run(G.SpatialCropForegroundd(keys=["image", "label"], source_key="label", spatial_size=size, margin=margin), d)
        kept = np.asarray(d["label"])
        d["pred"] = kept
        d = run(G.RestoreLabeld(keys="pred", ref_image="image", restore_slicing=False), d)
    if not r.ok or not label.any():
        return
    check(kept.sum() == label.sum(), "SpatialCropForegroundd cuts away part of the foreground", "crop keeps foreground", label.sum(), kept.sum())
    check(np.array_equal(np.asarray(d["pred"]), label), "RestoreLabeld after SpatialCropForegroundd does not give back the label", "crop and restore", label, d["pred"])


# ----------------------------------------------------------------------------- DeepEdit


def names_of(p):
    names = ["spleen", "liver", "kidney"][: p.int(1, 3)]
    out = {name: i + 1 for i, name in enumerate(names)}
    if p.bool():
        out["background"] = 0
    return out


def of_label(label, names, name):
    return label == names[name]


def mode_edit_train(p, seed):
    names = names_of(p)
    shape = [p.int(3, 8), p.int(3, 8), max(p.int(1, 4), 2)]  # height, width, depth
    label = blobs(p, shape, len([n for n in names if n != "background"]))[None]
    pred = blobs(p, shape, len(names))[None]
    image = np.random.default_rng(seed).random((p.int(1, 2), *shape), dtype=np.float32)
    missing = p.bool()
    sigma = harness.setting("sigma", p.pick([3, 1, 2]), 3)
    regions = harness.setting("connected_regions", p.int(1, 6), 5)
    harness.note("label names", names)
    harness.note("label (height, width, depth)", label.tolist())
    harness.note("pred", pred.tolist())
    as_returned = p.bool()
    harness.note("transforms", "for missing labels" if missing else "standard")
    harness.note("seed points passed on", "as returned" if missing or as_returned else "as a flat list of points")
    random.seed(seed)
    np.random.seed(seed)
    d = {"image": image, "label": label, "pred": pred, "label_names": dict(names), "probability": p.pick([1.0, 0.0])}
    find = E.FindAllValidSlicesMissingLabelsd if missing else E.FindAllValidSlicesDeepEditd
    seed_point = E.AddInitialSeedPointMissingLabelsd if missing else E.AddInitialSeedPointDeepEditd
    with harness.rejects(strict=True) as r:
        d = run(find(keys="label"), d)
        sids = d["sids"]
        d = run(seed_point(keys="label", connected_regions=regions), d, seed)
        first = {k: json.loads(v) for k, v in d["guidance"].items()}
        if not missing and not as_returned:  # a flat list of points, the form AddGuidanceSignalDeepEditd documents
            d["guidance"] = {k: v[0] for k, v in first.items()}
        d = run(E.AddGuidanceSignalDeepEditd(keys="image", sigma=sigma, number_intensity_ch=1), d)
        signal = np.asarray(d["image"])
        d = run(E.FindDiscrepancyRegionsDeepEditd(keys="label"), d)
        d = run(E.AddRandomGuidanceDeepEditd(keys="NA"), d, seed)
        d = run(E.AddGuidanceSignalDeepEditd(keys="image", sigma=sigma, number_intensity_ch=1), d)
        d = run(E.DiscardAddGuidanced(keys="image", label_names=list(names), probability=p.pick([1.0, 0.0])), d, seed)
    if not r.ok:
        return
    for name, value in names.items():
        want = [i for i in range(shape[2]) if (label[0][..., i] == value).any()]
        got = [i for i in sids[name] if i >= 0] if missing else list(sids[name])
        check(got == want, "The DeepEdit valid-slice transform does not list exactly the slices that hold the label", "valid slices per label", want, sids[name])
        points = first[name] if missing else first[name][0]
        for point in points:
            if min(point) < 0:
                continue
            check(of_label(label, names, name)[(0, *point[1:])], "The DeepEdit seed point transform returns a point outside its label", "seed on label",
                  expected=f"a voxel of {name!r}", got=point)
    check(signal.shape == (1 + len(names), *shape), "AddGuidanceSignalDeepEditd does not add one channel per label", "signal channels", (1 + len(names), *shape), signal.shape)
    check(np.array_equal(signal[:1], image[:1]) and np.isfinite(signal).all() and signal[1:].min() >= 0 and signal[1:].max() <= 1 + 1e-6,
          "AddGuidanceSignalDeepEditd changes the image or returns a signal outside [0, 1]", "signal range", got=signal[1:])
    for name, value in names.items():
        a, b = of_label(label, names, name), of_label(pred, names, name)
        got = d["discrepancy"][name]
        check(np.array_equal(got[0] > 0, a & ~b) and np.array_equal(got[1] > 0, ~a & b), "FindDiscrepancyRegionsDeepEditd differs from its definition", "discrepancy per label",
              got=got)
    check(np.asarray(d["image"]).shape == (1 + len(names), *shape), "DiscardAddGuidanced changes the number of channels", "discard shape", got=np.asarray(d["image"]).shape)


def mode_edit_infer(p, seed):
    names = names_of(p)
    original = [p.int(2, 12), p.int(2, 12), p.int(1, 6)]
    factor = p.pick([1, 2])
    current = [s * factor for s in original]
    image = torch.zeros((1, *current)) if p.bool() else np.zeros((1, *current), dtype=np.float32)
    clicks = {name: [[p.int(0, s - 1) for s in original] for _ in range(p.int(0, 3))] for name in names}
    harness.note("label names", names)
    harness.note("clicks", clicks)
    harness.note("image size", dict(original=original, current=current))
    d = {"image": image, "image_meta_dict": {"spatial_shape": original}, **clicks}
    with harness.rejects(strict=True) as r:
        d = run(E.AddGuidanceFromPointsDeepEditd(ref_image="image", guidance="guidance", label_names=names), d)
        guided = {k: [list(map(int, q)) for q in v] for k, v in d["guidance"].items()}
        d = run(E.AddGuidanceSignalDeepEditd(keys="image", guidance="guidance", sigma=p.pick([3, 1])), d)
        d = run(E.ResizeGuidanceMultipleLabelDeepEditd(guidance="guidance", ref_image="image"), d)
    if not r.ok:
        return
    want = {name: [[c * factor for c in q] for q in clicks[name]] for name in names}
    check(guided == want, "AddGuidanceFromPointsDeepEditd does not scale the clicks with the image", "clicks scale", want, guided)
    signal = np.asarray(d["image"])
    check(signal.shape == (1 + len(names), *current), "AddGuidanceSignalDeepEditd does not add one channel per label", "signal channels", (1 + len(names), *current), signal.shape)
    for i, name in enumerate(names):
        if want[name]:
            check(signal[i + 1].max() > 0, "AddGuidanceSignalDeepEditd adds no signal for a label with clicks", "signal for clicks", got=f"{name} {want[name]}")
        else:
            check(not signal[i + 1].any(), "AddGuidanceSignalDeepEditd adds a signal for a label without clicks", "no click, no signal", got=name)


def mode_edit_labels(p, seed):
    values = [1, 2, 3, 5, 9]
    names = {}
    for name in ["spleen", "liver", "kidney", "aorta"][: p.int(1, 4)]:
        names[name] = p.pick([v for v in values if v not in names.values()])
    if p.bool():
        names["background"] = 0
    shape = (1, p.int(2, 6), p.int(2, 6), p.int(1, 3))
    label = np.asarray([p.pick([0, *names.values()]) for _ in range(int(np.prod(shape)))], dtype=np.float32).reshape(shape)
    as_tensor = p.bool()
    harness.note("label names", names)
    harness.note("label", label.tolist())
    random.seed(seed)
    np.random.seed(seed)
    with harness.rejects(strict=True) as r:
        d = run(E.RemapLabelsToSequentiald(keys="label", label_names=dict(names)), {"label": torch.as_tensor(label) if as_tensor else label.copy()})
        got, new_names = np.asarray(d["label"]), d["label_names"]
        logits = np.stack([(got[0] == i) for i in range(len(names) + 1)]).astype(np.float32)
        split = run(E.SplitPredsLabeld(keys="pred"), {"pred": logits, "label": logits, "label_names": new_names})
    if not r.ok:
        return
    order = sorted(n for n in names if n != "background")
    want = np.zeros_like(label)
    for i, name in enumerate(order, start=1):
        want[label == names[name]] = i
    check(np.array_equal(got, want), "RemapLabelsToSequentiald does not renumber the labels in name order", "remap labels", want, got)
    check({n: new_names[n] for n in order} == {n: i for i, n in enumerate(order, start=1)}, "RemapLabelsToSequentiald returns the wrong label names", "remap names", got=new_names)
    for idx, name in enumerate(new_names):
        if name != "background":
            check(np.array_equal(np.asarray(split[f"pred_{name}"])[0], logits[idx + 1]), "SplitPredsLabeld returns the wrong channel for a label", "split channel", got=name)


# ----------------------------------------------------------------------------- NuClick


def mode_nuclick_label(p, seed):
    shape = [p.int(4, 12), p.int(4, 12)]
    label = blobs(p, shape, 3).astype(np.uint8)
    connectivity = harness.setting("connectivity", p.pick([1, 2]), 1)
    patch = p.int(2, min(shape))
    centroid = (p.int(0, shape[0] - 1), p.int(0, shape[1] - 1))
    image = np.arange(3 * label.size, dtype=np.float32).reshape(3, *shape)
    mask_value = p.int(1, 3)
    use_mask_value = p.bool()
    binary = harness.setting("to_binary_mask", p.bool(), True)
    as_tensor = p.bool()
    harness.note("label", label.tolist())
    harness.note("settings", dict(connectivity=connectivity, patch_size=patch, centroid=centroid, mask_value=mask_value if use_mask_value else None))
    conv = (lambda a: torch.as_tensor(a)) if as_tensor else (lambda a: a.copy())
    with harness.rejects(strict=True) as r:
        flat = np.asarray(run(N.FlattenLabeld(keys="label", connectivity=connectivity), {"label": conv(label)})["label"])
        cut = np.asarray(run(N.ExtractPatchd(keys="image", centroid_key="centroid", patch_size=patch), {"image": conv(image), "centroid": centroid})["image"])
        d = {"label": conv(label[None]), "mask_value": mask_value}
        d = run(N.SplitLabeld(keys="label", mask_value="mask_value" if use_mask_value else None, others_value=255, to_binary_mask=binary), d)
        d = run(N.SetLabelClassd(keys="class", offset=p.pick([-1, 0])), {**d, "class": conv(np.asarray([mask_value]))})
        with_label = run(N.AddLabelAsGuidanced(keys="image", source="label"), {"image": conv(image), "label": conv(label[None].astype(np.float32))})
    if not r.ok:
        return
    structure = ndimage.generate_binary_structure(2, connectivity)
    binary_parts = ndimage.label(label > 0, structure=structure)[1]
    check(len(np.unique(flat)) - 1 >= binary_parts and (flat > 0).sum() == (label > 0).sum(), "FlattenLabeld loses nuclei or foreground pixels", "flatten label", got=flat)
    x0 = min(int(max(centroid[0] - patch / 2, 0)), shape[0] - patch)
    y0 = min(int(max(centroid[1] - patch / 2, 0)), shape[1] - patch)
    want = image[:, x0 : x0 + patch, y0 : y0 + patch]
    check(cut.shape == want.shape and np.array_equal(cut, want), "ExtractPatchd does not return the image region around the centroid", "patch at centroid", want, cut)
    mask, others = np.asarray(d["label"])[0], np.asarray(d["others"])[0]
    if use_mask_value:  # without a mask value, every label below others_value counts as the nucleus
        check(np.array_equal(mask > 0, label == mask_value), "SplitLabeld does not keep exactly the chosen nucleus", "split mask", label == mask_value, mask)
        check(np.array_equal(others > 0, (label > 0) & (label != mask_value)), "SplitLabeld does not put exactly the other nuclei in 'others'", "split others", got=others)
    check(np.asarray(with_label["image"]).shape == (4, *shape), "AddLabelAsGuidanced does not add one channel", "label as guidance", got=np.asarray(with_label["image"]).shape)


def mode_nuclick_signal(p, seed):
    shape = [p.int(3, 12), p.int(3, 12)]
    mask = (blobs(p, shape) > 0).astype(np.uint8)
    others = ndimage.label((blobs(p, shape) > 0) & (mask == 0))[0].astype(np.uint8)
    image = np.random.default_rng(seed).random((3, *shape), dtype=np.float32)
    kw = dict(drop_rate=p.pick([0.5, 0.0, 1.0]), jitter_range=p.pick([0, 1, 3]), gaussian=p.bool(), sigma=p.pick([1.0, 0.5]), truncated=p.pick([2.0, 1.0]),
              add_exclusion_map=p.bool(), use_distance=p.bool())
    as_tensor = p.bool()
    harness.note("mask", mask.tolist())
    harness.note("others", others.tolist())
    harness.note("AddPointGuidanceSignald", kw)
    conv = (lambda a: torch.as_tensor(a)) if as_tensor else (lambda a: a.copy())
    with harness.rejects(strict=True) as r:
        d = run(N.AddPointGuidanceSignald(**kw), {"image": conv(image), "label": conv(mask[None]), "others": conv(others[None])}, seed)
        if p.bool():
            rgb = (np.random.default_rng(seed).random((*shape, 3)) * 255).astype(np.float32)
            filtered = np.asarray(run(N.FilterImaged(keys="image", min_size=p.pick([500, 0, 4])), {"image": conv(rgb)})["image"])
            check(filtered.shape == rgb.shape and np.all((filtered == 0) | (filtered == rgb)), "FilterImaged changes pixel values instead of masking them", "filter masks", got=filtered)
    if not r.ok:
        return
    out = np.asarray(d["image"])
    extra = 2 if kw["add_exclusion_map"] else 1
    check(out.shape == (3 + extra, *shape) and np.array_equal(out[:3], image), "AddPointGuidanceSignald changes the image or adds the wrong number of channels", "signal channels",
          (3 + extra, *shape), out.shape)
    if not kw["gaussian"]:
        inc = out[3]
        check(inc.sum() == (1 if mask.any() else 0) and not (inc > 0)[mask == 0].any(), "AddPointGuidanceSignald does not put exactly one point on the nucleus", "inclusion point",
              got=inc)
        if kw["add_exclusion_map"]:
            exc = out[4]
            limit = len(np.unique(others)) - 1
            check(exc.sum() <= limit and (limit == 0 or kw["drop_rate"] > 0 or exc.sum() >= 1), "AddPointGuidanceSignald marks the wrong number of other nuclei", "exclusion points",
                  expected=f"at most {limit}", got=exc)
            if not kw["jitter_range"]:
                hit = ndimage.label(others > 0)[0] if False else others
                boxes_ok = all(ndimage.find_objects((hit == hit[tuple(q)]).astype(int))[0] is not None if hit[tuple(q)] else
                               any(s.start <= c < s.stop for obj in ndimage.find_objects(hit) if obj for s, c in zip(obj, q)) for q in np.argwhere(exc > 0))
                check(boxes_ok, "AddPointGuidanceSignald marks a point far from every other nucleus", "exclusion near nuclei", got=np.argwhere(exc > 0))


def mode_nuclick_clicks(p, seed):
    shape = [p.int(4, 14), p.int(4, 14)]
    bb = harness.setting("bb_size", p.int(2, min(shape)), 128)
    image = np.arange(3 * shape[0] * shape[1], dtype=np.float32).reshape(3, *shape)
    clicks = [[p.int(-1, shape[0]), p.int(-1, shape[1])] for _ in range(p.int(1, 4))]
    kw = dict(bb_size=bb, gaussian=p.bool(), sigma=p.pick([1.0, 0.5]), add_exclusion_map=p.bool())
    post = dict(thresh=p.pick([0.33, 0.5, 0.0]), min_size=p.pick([10, 0, 2]), min_hole=p.pick([30, 0, 2]))
    classes = p.pick([None, [2, 3, 4, 5]])
    as_tensor = p.bool()
    harness.note("image size", shape)
    harness.note("clicks", clicks)
    harness.note("AddClickSignalsd", kw)
    harness.note("PostFilterLabeld", {**post, "pred_classes": classes})
    with harness.rejects(strict=True) as r:
        d = run(N.AddClickSignalsd(**kw), {"image": torch.as_tensor(image) if as_tensor else image.copy(), "foreground": clicks})
        patches, found = np.asarray(d["image"]), d["bounding_boxes"]
        d["pred"] = (np.random.default_rng(seed).random((len(found), bb, bb)) > 0.4).astype(np.float32)
        d["pred_classes"] = classes
        d = run(N.PostFilterLabeld(keys="pred", **post), d)
    if not r.ok:
        return
    valid = [c for c in clicks if 0 <= c[0] < shape[0] and 0 <= c[1] < shape[1]]
    extra = 2 if kw["add_exclusion_map"] else 1
    check(len(found) == len(valid) and patches.shape == (len(valid), 3 + extra, bb, bb), "AddClickSignalsd does not return one patch per click inside the image", "one patch per click",
          expected=(len(valid), 3 + extra, bb, bb), got=patches.shape)
    for i, (click, box) in enumerate(zip(valid, found)):
        x0, y0, x1, y1 = (int(v) for v in box)
        ok = 0 <= x0 and 0 <= y0 and x1 <= shape[0] and y1 <= shape[1] and x0 <= click[0] < x1 and y0 <= click[1] < y1
        check(ok, "AddClickSignalsd returns a bounding box that leaves the image or misses its click", "box holds click", got=dict(click=click, box=box))
        check(np.array_equal(patches[i, :3], image[:, x0:x1, y0:y1]), "AddClickSignalsd returns a patch that is not the image inside its bounding box", "patch is image region")
        if not kw["gaussian"]:
            point = patches[i, 3]
            check(point.sum() == 1 and point[click[0] - x0, click[1] - y0] == 1, "AddClickSignalsd does not mark the click in its patch", "click in patch", got=np.argwhere(point > 0))
    out = np.asarray(d["pred"])
    covered = np.zeros(shape, dtype=bool)
    for box in found:
        covered[int(box[0]) : int(box[2]), int(box[1]) : int(box[3])] = True
    check(out.shape == tuple(shape) and not out[~covered].any(), "PostFilterLabeld writes outside the bounding boxes", "labels inside boxes", got=out)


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
