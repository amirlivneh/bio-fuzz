#!/usr/bin/env python3
"""Fuzz MONAI's object detection tools: anchors, box coding, matching, box transforms and scoring.

``boxes`` covers the box utilities (IoU, mode conversion). This target reaches
``monai.apps.detection``. Boxes are drawn in 2-D or 3-D in standard mode (start corner, end
corner).

1. Box coding: ``BoxCoder.decode_single(encode_single(boxes, anchors), anchors)`` gives back the
   boxes.
2. Flips and rotations undo themselves: ``FlipBox`` twice, and ``RotateBox90`` with ``k`` then
   ``4 - k``, give back the boxes.
3. Zoom undoes itself: ``ZoomBox(z)`` then ``ZoomBox(1 / z)`` gives back the boxes.
4. Masks: ``MaskToBox(BoxToMask(boxes))`` gives back whole-voxel boxes that do not overlap.
5. Clipping keeps boxes inside the image and never grows one; cropping at the origin with the
   image's size is the same as clipping.
6. Anchors: ``AnchorGenerator`` and ``AnchorGeneratorWithAnchorShape`` return one box per feature
   cell and anchor shape, each with positive size.
7. Matching: ``ATSSMatcher`` matches an anchor only to a ground-truth box it overlaps; the hard
   negative sampler never selects ignored anchors.
8. Non-maximum suppression: no two kept boxes overlap more than the threshold and the best-scored
   box is kept. ``COCOMetric`` of a perfect prediction is 1.
"""

import logging
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    from monai.apps.detection.metrics.coco import COCOMetric
    from monai.apps.detection.metrics.matching import matching_batch
    from monai.apps.detection.transforms import array as A
    from monai.apps.detection.utils.anchor_utils import AnchorGenerator, AnchorGeneratorWithAnchorShape
    from monai.apps.detection.utils.ATSS_matcher import ATSSMatcher
    from monai.apps.detection.utils.box_coder import BoxCoder
    from monai.apps.detection.utils.hard_negative_sampler import HardNegativeSampler
    from monai.data import box_utils as B

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)

MODES = ["coder", "flip", "rotate", "zoom", "mask", "clip", "anchors", "matcher", "nms", "coco", "sampler", "convert"]


def boxes(p, nd, count, size, whole=False, as_numpy=False):
    lo = p.floats(count * nd, 0.0, size - 2.0).reshape(count, nd)
    ext = p.floats(count * nd, 1.0, size / 2).reshape(count, nd)
    lo, ext = np.abs(lo), np.clip(np.abs(ext), 1.0, None)
    if whole:
        lo, ext = np.floor(lo), np.ceil(ext)
    out = np.concatenate([lo, np.minimum(lo + ext, size)], 1).astype(np.float32)
    return out if as_numpy else torch.as_tensor(out)


def same(name, got, want, check, tol=1e-3):
    got, want = torch.as_tensor(got).float(), torch.as_tensor(want).float()
    harness.check(got.shape == want.shape and torch.allclose(got, want, atol=tol, rtol=tol), name, check=check, expected=want, got=got)


def mode_coder(p, nd, bx, size):
    anchors = boxes(p, nd, len(bx), size)
    weights = [p.pick([1.0, 10.0, 0.5]) for _ in range(2 * nd)]
    clip = p.pick([None, 4.0])
    harness.note("box coder", dict(weights=weights, boxes_xform_clip=clip))
    with harness.rejects(strict=True) as r:
        coder = BoxCoder(weights=weights, boxes_xform_clip=clip)
        code = coder.encode_single(bx, anchors)
        back = coder.decode_single(code, anchors)
    if r.ok and clip is None:
        same("BoxCoder.decode_single(encode_single(boxes)) does not give back the boxes", back, bx, "coding round trip", 2e-2)


def mode_flip(p, nd, bx, size):
    axis = p.pick([None, 0, nd - 1, list(range(nd))])
    harness.note("flip axis", axis)
    with harness.rejects(strict=True) as r:
        once = A.FlipBox(spatial_axis=axis)(bx, [size] * nd)
        twice = A.FlipBox(spatial_axis=axis)(once, [size] * nd)
    if r.ok:
        same("FlipBox applied twice does not give back the boxes", twice, bx, "flip twice")
        harness.check(bool((B.box_area(once) - B.box_area(bx)).abs().max() < 1e-2) if len(bx) else True, "FlipBox changes the size of a box", check="flip keeps size",
                      expected=B.box_area(bx), got=B.box_area(once))


def mode_rotate(p, nd, bx, size):
    k = p.int(0, 4)
    axes = (0, nd - 1)
    shape = [size] * nd
    harness.note("rotation", dict(k=k, spatial_axes=axes))
    with harness.rejects(strict=True) as r:
        once = A.RotateBox90(k=k, spatial_axes=axes)(bx, shape)
        back = A.RotateBox90(k=(4 - k) % 4, spatial_axes=axes)(once, shape)
    if r.ok:
        same("RotateBox90 by k then by 4 - k does not give back the boxes", back, bx, "rotate back")


def mode_zoom(p, nd, bx, size):
    z = p.pick([p.pick([2.0, 0.5, 1.5]), [p.pick([2.0, 0.5, 1.0]) for _ in range(nd)]])
    keep = p.bool()
    harness.note("zoom", dict(zoom=z, keep_size=keep))
    inv = [1.0 / v for v in z] if isinstance(z, list) else 1.0 / z
    with harness.rejects(strict=True) as r:
        once = A.ZoomBox(zoom=z, keep_size=keep)(bx, [size] * nd)
        back = A.ZoomBox(zoom=inv, keep_size=False)(once) if not keep else None
        resized = A.ResizeBox(spatial_size=[size * 2] * nd)(bx, [size] * nd)
    if r.ok:
        if back is not None:
            same("ZoomBox(z) then ZoomBox(1 / z) does not give back the boxes", back, bx, "zoom back")
        same("ResizeBox to twice the size does not double the boxes", resized, bx * 2, "resize doubles")


def mode_mask(p, nd, bx, size):
    bx = bx.floor()
    bx[:, nd:] = torch.maximum(bx[:, nd:], bx[:, :nd] + 1)
    labels = torch.as_tensor([p.int(0, 3) for _ in range(len(bx))])
    ellipse = p.bool()
    bg = p.pick([-1, -5])
    harness.note("mask", dict(bg_label=bg, ellipse_mask=ellipse))
    with harness.rejects(strict=True) as r:
        mask = A.BoxToMask(bg_label=bg, ellipse_mask=ellipse)(bx, labels, [size] * nd)
        back, back_labels = A.MaskToBox(bg_label=bg)(mask)
    if r.ok and not ellipse:
        harness.check(tuple(mask.shape) == (len(bx), *[size] * nd), "BoxToMask returns a mask of the wrong shape", check="mask shape", got=mask)
        same("MaskToBox(BoxToMask(boxes)) does not give back the boxes", back, bx, "mask round trip")
        same("MaskToBox(BoxToMask(boxes)) does not give back the labels", back_labels, labels, "mask labels")


def mode_clip(p, nd, bx, size):
    big = bx * p.pick([1.0, 1.5, 3.0]) - p.pick([0.0, 2.0])
    labels = torch.arange(len(bx))
    remove = p.bool()
    limit = p.int(2, size)
    harness.note("clip", dict(remove_empty=remove, spatial_size=limit))
    with harness.rejects(strict=True) as r:
        out, out_labels = A.ClipBoxToImage(remove_empty=remove)(big, labels, [limit] * nd)
        crop, crop_labels = A.SpatialCropBox(roi_start=[0] * nd, roi_end=[limit] * nd)(big, labels)
    if not r.ok:
        return
    out = torch.as_tensor(out)
    harness.check(bool(((out >= 0) & (out <= limit)).all()), "ClipBoxToImage leaves a box outside the image", check="clip inside", got=out)
    if not remove:
        harness.check(len(out) == len(big) and bool((B.box_area(out) <= B.box_area(big) + 1e-3).all()), "ClipBoxToImage makes a box larger", check="clip shrinks",
                      expected=B.box_area(big), got=B.box_area(out))
    else:
        same("SpatialCropBox at the origin differs from ClipBoxToImage with the same size", crop, out, "crop equals clip")


def mode_anchors(p, nd, bx, size):
    levels = p.int(1, 2)
    maps = [torch.zeros(1, 1, *[max(1, 4 >> i)] * nd) for i in range(levels)]
    image = torch.zeros(1, 1, *[16] * nd)
    with harness.rejects(strict=True) as r:
        if p.bool():
            shapes = [[2 * p.int(1, 4) for _ in range(nd)] for _ in range(p.int(1, 3))]
            kw = dict(feature_map_scales=[2**i for i in range(levels)], base_anchor_shapes=shapes, indexing=p.pick(["ij", "xy"]))
            gen = AnchorGeneratorWithAnchorShape(**kw)
            per_cell = len(shapes)
        else:
            sizes = tuple(tuple(4 * p.int(1, 4) for _ in range(p.int(1, 2))) for _ in range(levels))
            ratios = ((0.5, 1.0, 2.0),) if nd == 2 else (((1.0, 1.0), (0.5, 2.0)),)
            kw = dict(sizes=sizes, aspect_ratios=ratios * levels, indexing=p.pick(["ij", "xy"]))
            gen = AnchorGenerator(**kw)
            per_cell = None
        harness.note("anchor generator", kw)
        anchors = gen(image, maps)[0]
        counts = gen.num_anchors_per_location()
    if not r.ok:
        return
    cells = [int(np.prod(m.shape[2:])) for m in maps]
    harness.check(len(anchors) == sum(c * n for c, n in zip(cells, counts)), "The anchor generator returns another number of anchors than cells times shapes",
                  check="anchor count", expected=sum(c * n for c, n in zip(cells, counts)), got=len(anchors))
    harness.check(per_cell is None or all(n == per_cell for n in counts), "num_anchors_per_location differs from the number of anchor shapes", check="anchors per cell", got=counts)
    harness.check(bool((anchors[:, nd:] > anchors[:, :nd]).all()), "An anchor has no positive size", check="anchor size", got=anchors)


def mode_matcher(p, nd, bx, size):
    anchors = boxes(p, nd, p.int(4, 12), size)
    kw = dict(num_candidates=p.int(1, 4), center_in_gt=p.bool())
    harness.note("matcher", kw)
    with harness.rejects(strict=True) as r:
        quality, matches = ATSSMatcher(**kw, debug=False)(bx, anchors, num_anchors_per_level=[len(anchors)], num_anchors_per_loc=1)
    if not r.ok:
        return
    harness.check(len(matches) == len(anchors) and bool((matches < len(bx)).all()), "ATSSMatcher returns a match that is not a ground-truth box", check="match index", got=matches)
    if len(bx) and kw["center_in_gt"]:  # an anchor whose center is inside a box overlaps it
        iou = B.box_iou(bx, anchors)
        hit = matches >= 0
        picked = iou[matches[hit], torch.arange(len(anchors))[hit]]
        harness.check(bool((picked > 0).all()), "ATSSMatcher matches an anchor to a ground-truth box it does not overlap", check="match overlaps", got=picked)


def mode_nms(p, nd, bx, size):
    scores = torch.as_tensor(np.abs(p.floats(len(bx), 0.0, 1.0)).astype(np.float32))
    thresh = p.pick([0.5, 0.1, 0.9, 0.0])
    top = p.pick([-1, 1, 3])
    labels = torch.as_tensor([p.int(0, 1) for _ in range(len(bx))])
    harness.note("nms", dict(nms_thresh=thresh, max_proposals=top))
    with harness.rejects(strict=True) as r:
        keep = B.non_max_suppression(bx, scores, nms_thresh=thresh, max_proposals=top)
        keep_b = B.batched_nms(bx, scores, labels, nms_thresh=thresh, max_proposals=top)
    if not r.ok or not len(bx):
        return
    keep = torch.as_tensor(keep)
    kept = bx[keep]
    iou = B.box_iou(kept, kept) - torch.eye(len(kept))
    harness.check(bool((iou <= thresh + 1e-5).all()), "non_max_suppression keeps two boxes that overlap more than the threshold", check="nms overlap", got=iou)
    harness.check(int(scores.argmax()) in keep.tolist() or float(scores.max()) in scores[keep].tolist(), "non_max_suppression drops the best-scored box", check="nms best", got=keep)
    harness.check(top < 0 or len(keep) <= top, "non_max_suppression returns more boxes than max_proposals", check="nms count", got=keep)
    harness.check(top >= 0 or len(torch.as_tensor(keep_b)) >= len(keep), "batched_nms keeps fewer boxes than non_max_suppression over all classes", check="batched nms", got=keep_b)


def mode_coco(p, nd, bx, size):
    gt = bx.numpy()
    classes = np.array([p.int(0, 1) for _ in range(len(gt))])
    kw = dict(classes=["a", "b"], iou_list=p.pick([(0.1, 0.5, 0.75), (0.5,)]), iou_range=p.pick([(0.1, 0.5, 0.05), (0.5, 0.95, 0.05)]),
              max_detection=p.pick([(1, 5, 100), (100,)]), per_class=p.bool(), verbose=False)
    harness.note("coco", kw)
    with harness.rejects(strict=True) as r:
        metric = COCOMetric(**kw)
        results = matching_batch(iou_fn=B.box_iou, iou_thresholds=metric.iou_thresholds, pred_boxes=[gt], pred_classes=[classes],
                                 pred_scores=[np.linspace(0.9, 0.5, len(gt))], gt_boxes=[gt], gt_classes=[classes], max_detections=100)
        scores = metric(results)[0]
    if not r.ok or not len(gt):
        return
    present = set(classes.tolist())
    for key, value in scores.items():
        if key.startswith("mAP_IoU") and "MaxDet_100" in key and len(present) == 2 and len(gt) <= 100:
            harness.check(abs(value - 1.0) < 1e-6, "COCOMetric of a prediction equal to the ground truth is not 1", check="perfect prediction", expected=1.0, got=value)


def mode_sampler(p, nd, bx, size):
    n = p.int(2, 20)
    labels = torch.as_tensor([p.pick([0, 0, 1, -1]) for _ in range(n)])
    probs = torch.as_tensor(np.abs(p.floats(n, 0.0, 1.0)).astype(np.float32))
    kw = dict(batch_size_per_image=p.int(1, 8), positive_fraction=p.pick([0.5, 0.25, 1.0]), min_neg=p.int(0, 2), pool_size=p.pick([10, 1, 2.5]))
    harness.note("sampler", kw)
    torch.manual_seed(0)
    with harness.rejects(strict=True) as r:
        pos, neg = HardNegativeSampler(**kw)([labels], probs)
    if r.ok:
        harness.check(not bool((pos[0].bool() & (labels < 1)).any()), "HardNegativeSampler selects a background or ignored anchor as positive", check="positive sample", got=pos[0])
        harness.check(not bool((neg[0].bool() & (labels != 0)).any()), "HardNegativeSampler selects a foreground or ignored anchor as negative", check="negative sample", got=neg[0])


def mode_convert(p, nd, bx, size):
    names = ["xyxy", "xxyy", "xywh", "ccwh"] if nd == 2 else ["xyzxyz", "xxyyzz", "xyzwhd", "cccwhd"]
    src, dst = p.pick(names), p.pick(names)
    harness.note("modes", (src, dst))
    as_np = bx.numpy() if p.bool() else bx
    with harness.rejects(strict=True) as r:
        there = A.ConvertBoxMode(src_mode=names[0], dst_mode=dst)(as_np)
        back = A.ConvertBoxToStandardMode(mode=dst)(there)
        empty = A.StandardizeEmptyBox(spatial_dims=nd)(as_np[:0])
        affine = torch.eye(nd + 1) * p.pick([1.0, 2.0])
        affine[-1, -1] = 1.0
        moved = A.AffineBox()(bx, affine)
    if r.ok:
        same(f"Converting boxes to {dst} and back to standard mode does not give them back", back, bx, "mode round trip")
        harness.check(tuple(empty.shape) == (0, 2 * nd), "StandardizeEmptyBox returns the wrong shape", check="empty boxes", got=empty)
        same("AffineBox with a scaling matrix does not scale the boxes", moved, bx * float(affine[0, 0]), "affine scales")


RUN = {name: globals()["mode_" + name] for name in MODES}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    nd = p.pick([2, 3])
    size = p.pick([16, 8, 32])
    count = p.int(0, 5) if mode not in ("mask",) else p.int(1, 1)
    bx = boxes(p, nd, count, size)
    harness.note("mode", mode)
    harness.note("boxes", bx.tolist())
    harness.note("image size", [size] * nd)
    harness.feature("mode", mode, nd, min(count, 2))
    RUN[mode](p, nd, bx, size)


def seeds():
    out = []
    for i in range(len(MODES)):
        out.append(bytes(48) + bytes([i]))
        for k in range(6):
            out.append(bytes([(7 * i + 13 * j + 31 * k) % 256 for j in range(96)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
