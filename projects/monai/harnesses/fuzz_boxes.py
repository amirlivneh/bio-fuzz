#!/usr/bin/env python3
"""Fuzz MONAI's bounding-box utilities, the arithmetic under every detection model (lung nodules,
lesions): which boxes overlap, which duplicates are dropped, and how box formats convert.

* ``box_area`` and ``box_iou`` against a direct NumPy computation, in 2-D and 3-D;
* ``convert_box_mode`` between every pair of formats: converting there and back returns the box,
  and the result matches the format's definition;
* ``non_max_suppression`` against the textbook greedy algorithm;
* NumPy input and torch input give the same answer;
* ``box_giou`` and ``box_pair_giou`` against their definition, box centres and their distances,
  ``centers_in_boxes``, cropping boxes to a region, and ``get_spatial_dims`` with its refusals.

Coordinates are small integers (stored as floats), so every comparison is exact.
"""

import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("monai"):
    import torch
    from monai.data.box_utils import box_area, box_iou, convert_box_mode, non_max_suppression
    from monai.data.box_utils import (
        box_centers,
        box_giou,
        box_pair_giou,
        boxes_center_distance,
        centers_in_boxes,
        clip_boxes_to_image,
        get_spatial_dims,
        is_valid_box_values,
        spatial_crop_boxes,
        standardize_empty_box,
    )

warnings.filterwarnings("ignore")
IMPORTS = ["import numpy as np", "import torch", "from monai.data.box_utils import box_area, box_iou, convert_box_mode, non_max_suppression"]
MORE = ["import torch", "from monai.data.box_utils import *"]
MODES = {2: ["xyxy", "xxyy", "xywh", "ccwh"], 3: ["xyzxyz", "xxyyzz", "xyxyzz", "xyzwhd", "cccwhd"]}
WHY = "Detection models match, score and de-duplicate their predictions with these functions."


def _boxes(p, n, dims):
    """n boxes in the standard corner format [mins..., maxs...], each with positive size."""
    out = np.zeros((n, 2 * dims), dtype=np.float32)
    for i in range(n):
        for d in range(dims):
            lo = p.int(0, 12)
            out[i, d], out[i, d + dims] = lo, lo + p.int(1, 8)
    return out


def _iou(a, b, dims):
    inter = np.prod(np.clip(np.minimum(a[dims:], b[dims:]) - np.maximum(a[:dims], b[:dims]), 0, None))
    union = np.prod(a[dims:] - a[:dims]) + np.prod(b[dims:] - b[:dims]) - inter
    return inter / union


def _from_standard(box, mode, dims):
    lo, hi = box[:dims], box[dims:]
    if mode in ("xyxy", "xyzxyz"):
        return np.concatenate([lo, hi])
    if mode in ("xxyy", "xxyyzz"):
        return np.stack([lo, hi], axis=1).reshape(-1)
    if mode == "xyxyzz":
        return np.array([lo[0], lo[1], hi[0], hi[1], lo[2], hi[2]])
    if mode in ("xywh", "xyzwhd"):
        return np.concatenate([lo, hi - lo])
    return np.concatenate([(lo + hi) / 2, hi - lo])  # ccwh, cccwhd


def _giou(a, b, dims):
    inter = np.prod(np.clip(np.minimum(a[dims:], b[dims:]) - np.maximum(a[:dims], b[:dims]), 0, None))
    union = np.prod(a[dims:] - a[:dims]) + np.prod(b[dims:] - b[:dims]) - inter
    hull = np.prod(np.maximum(a[dims:], b[dims:]) - np.minimum(a[:dims], b[:dims]))
    return inter / union - (hull - union) / hull


def geometry(p, boxes, dims):
    """Generalized IoU, box centres and their distances, clipping to an image, and the helper that reads the number of dimensions."""
    part = p.pick(["giou", "centers", "clip", "dims"])
    harness.feature("geometry", part, dims)
    n = len(boxes)
    as_numpy = p.bool()
    wrap = (lambda x: x) if as_numpy else torch.from_numpy
    if part == "giou":
        other = _boxes(p, p.int(1, 5), dims)
        harness.note("second set of boxes", other.tolist())
        harness.code(f"a, b = torch.tensor({boxes.tolist()}), torch.tensor({other.tolist()})", "print(box_giou(a, b), box_pair_giou(a, a.flip(0)))", imports=MORE)
        got = np.asarray(box_giou(wrap(boxes), wrap(other)))
        want = np.array([[_giou(a, b, dims) for b in other] for a in boxes])
        harness.check(got.shape == want.shape and np.allclose(got, want, atol=1e-5), "box_giou disagrees with IoU minus the empty share of the enclosing box", check="box_giou",
                      expected=want, got=got, why=WHY)
        partner = boxes[::-1].copy()
        pair = np.asarray(box_pair_giou(wrap(boxes), wrap(partner)))
        want_pair = np.array([_giou(a, b, dims) for a, b in zip(boxes, partner)])
        harness.check(pair.shape == want_pair.shape and np.allclose(pair, want_pair, atol=1e-5), "box_pair_giou disagrees with box_giou of each pair", check="box_pair_giou",
                      expected=want_pair, got=pair, why=WHY)
        with harness.rejects(ValueError) as r:
            box_pair_giou(wrap(boxes), wrap(np.concatenate([boxes, boxes[:1]])))
        harness.check(not r.ok, "box_pair_giou accepts two sets with different numbers of boxes", check="box_pair_giou: equal counts", expected="ValueError", got="a result", why=WHY)
        return
    if part == "centers":
        other = _boxes(p, p.int(1, 4), dims)
        euclidean = p.int(0, 4) != 0
        harness.note("second set of boxes", other.tolist())
        harness.code(f"a, b = torch.tensor({boxes.tolist()}), torch.tensor({other.tolist()})", f"print(box_centers(a), boxes_center_distance(a, b, euclidean={euclidean})[0])",
                     "print(centers_in_boxes(box_centers(a), a))", imports=MORE)
        mid = (boxes[:, :dims] + boxes[:, dims:]) / 2
        mid_other = (other[:, :dims] + other[:, dims:]) / 2
        got = np.asarray(box_centers(wrap(boxes)))
        harness.check(np.allclose(got, mid), "box_centers is not the middle of each box", check="box_centers", expected=mid, got=got, why=WHY)
        points = mid.copy()
        shift = np.array([[p.pick([0.0, 0.0, 0.5, 9.0, -9.0]) for _ in range(dims)] for _ in range(n)], dtype=np.float32)
        points += shift
        eps = p.pick([0.01, 0.4])
        inside = np.asarray(centers_in_boxes(wrap(points), wrap(boxes), eps=eps))
        want_inside = np.minimum(points - boxes[:, :dims], boxes[:, dims:] - points).min(axis=1) > eps
        harness.check(np.array_equal(inside.astype(bool), want_inside), "centers_in_boxes does not say exactly which points lie more than eps inside their box", check="centers_in_boxes",
                      expected=want_inside, got=inside, why=WHY)
        dists, c1, c2 = boxes_center_distance(wrap(boxes), wrap(other), euclidean=euclidean)
        harness.check(np.allclose(np.asarray(c1), mid) and np.allclose(np.asarray(c2), mid_other), "boxes_center_distance returns other centres than the middles of the boxes",
                      check="center distance: centres", expected=mid, got=np.asarray(c1), why=WHY)
        diff = mid[:, None, :] - mid_other[None, :, :]
        if euclidean:
            harness.check(np.allclose(np.asarray(dists), np.sqrt((diff ** 2).sum(-1)), atol=1e-5), "boxes_center_distance is not the Euclidean distance between the centres",
                          check="center distance: euclidean", expected=np.sqrt((diff ** 2).sum(-1)), got=np.asarray(dists), why=WHY)
        else:  # a known finding, so only some inputs ask for it
            harness.check(np.allclose(np.asarray(dists), np.abs(diff).sum(-1), atol=1e-5), "boxes_center_distance(euclidean=False) is not the L1 distance that it documents",
                          check="center distance: l1", expected=np.abs(diff).sum(-1), got=np.asarray(dists), priority=harness.LOW,
                          why=WHY + " The function sums the signed differences, so centres on opposite sides cancel and a distance can be negative.")
        return
    if part == "clip":
        size = [p.int(1, 16) for _ in range(dims)]
        start = [p.int(0, s) for s in size] if p.bool() else [0] * dims
        remove = p.bool()
        harness.note("crop", dict(roi_start=start, roi_end=size, remove_empty=remove))
        harness.code(f"boxes = torch.tensor({boxes.tolist()})", f"print(spatial_crop_boxes(boxes, {start}, {size}, remove_empty={remove}))", imports=MORE)
        if any(start):
            got, keep = spatial_crop_boxes(wrap(boxes), start, size, remove_empty=remove)
        else:
            got, keep = clip_boxes_to_image(wrap(boxes), size, remove_empty=remove)
        lo, hi = np.array(start, dtype=np.float32), np.maximum(np.array(size, dtype=np.float32), np.array(start, dtype=np.float32))
        clipped = np.concatenate([np.clip(boxes[:, :dims], lo, hi) - lo, np.clip(boxes[:, dims:], lo, hi) - lo], axis=1)
        alive = (clipped[:, dims:] >= clipped[:, :dims] + 1).all(axis=1) if remove else np.ones(n, dtype=bool)
        harness.check(np.array_equal(np.asarray(keep).astype(bool), alive), "Cropping boxes keeps other boxes than those with at least one voxel left on every axis",
                      check="crop boxes: kept", expected=alive, got=np.asarray(keep), why=WHY)
        harness.check(np.asarray(got).shape == clipped[alive].shape and np.allclose(np.asarray(got), clipped[alive]), "Cropping boxes does not cut them to the region and shift them to its origin",
                      check="crop boxes: coordinates", expected=clipped[alive], got=np.asarray(got), why=WHY)
        harness.check(is_valid_box_values(wrap(boxes)) and not is_valid_box_values(wrap(np.concatenate([boxes[:, dims:], boxes[:, :dims]], axis=1))),
                      "is_valid_box_values does not tell boxes from boxes with swapped corners", check="is_valid_box_values", expected=[True, False], why=WHY)
        return
    points = boxes[:, :dims]
    corners = [0] * (2 * dims)
    size = [4] * dims
    given = {k: v for k, v in (("boxes", wrap(boxes)), ("points", wrap(points)), ("corners", corners), ("spatial_size", size)) if p.bool()}
    clash = p.pick([None, None, "points", "corners", "spatial_size", "boxes"])
    other = 5 - dims
    if clash == "points":
        given["points"], given["boxes"] = wrap(np.zeros((2, other), dtype=np.float32)), wrap(boxes)
    elif clash == "corners":
        given["corners"], given["boxes"] = [0] * (2 * other), wrap(boxes)
    elif clash == "spatial_size":
        given["spatial_size"], given["points"] = [4] * other, wrap(points)
    elif clash == "boxes":
        columns = p.pick([2, 8, 5])
        given["boxes"] = wrap(np.zeros((3, columns), dtype=np.float32))
        if columns == 5:  # a known finding, so it has its own check and ends the input
            with harness.rejects(ValueError, strict=True) as r:
                get_spatial_dims(**given)
            harness.check(not r.ok, "get_spatial_dims accepts boxes with five columns as 2-D boxes", check="get_spatial_dims: five columns", expected="ValueError", got="a result",
                          priority=harness.LOW, why=WHY + " The function documents shapes [N,4] and [N,6] only; it halves the column count and rounds down.")
            return
    harness.note("inputs", {k: (list(np.asarray(v).shape) if k in ("boxes", "points") else v) for k, v in given.items()})
    harness.code(f"get_spatial_dims({', '.join(k + '=...' for k in given)})  # shapes: see the inputs above", imports=MORE)
    with harness.rejects(ValueError, strict=True) as r:
        got = get_spatial_dims(**given)
    harness.check(r.ok == (bool(given) and clash is None), "get_spatial_dims does not refuse exactly inputs that are missing, of another size, or in conflict", check="get_spatial_dims: refusal",
                  expected=bool(given) and clash is None, got=r.ok, why=WHY)
    if r.ok:
        harness.check(got == dims, "get_spatial_dims returns another number of dimensions than its inputs have", check="get_spatial_dims", expected=dims, got=got, why=WHY)
    empty = standardize_empty_box(wrap(np.zeros((0,), dtype=np.float32)), dims)
    harness.check(tuple(np.asarray(empty).shape) == (0, 2 * dims), "standardize_empty_box does not give an empty set of boxes its two axes", check="standardize_empty_box",
                  expected=(0, 2 * dims), got=tuple(np.asarray(empty).shape), why=WHY)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    dims = p.pick([2, 3])
    kind = p.pick(["iou", "convert", "nms", "geometry"])
    n = p.int(1, 6)
    boxes = _boxes(p, n, dims)
    harness.note("boxes (mins then maxs)", boxes.tolist())
    harness.feature(kind, dims, min(n, 3))

    if kind == "iou":
        m = p.int(1, 5)
        other = _boxes(p, m, dims) if p.bool() else boxes[:m].copy()
        harness.note("second set of boxes", other.tolist())
        harness.code(f"a, b = torch.tensor({boxes.tolist()}), torch.tensor({other.tolist()})",
                     "print(box_area(a), box_iou(a, b))", imports=IMPORTS)
        area = np.asarray(box_area(torch.from_numpy(boxes)))
        want_area = np.prod(boxes[:, dims:] - boxes[:, :dims], axis=1)
        harness.check(np.allclose(area, want_area), "box_area disagrees with the product of the box's side lengths",
                      check="box_area", expected=want_area, got=area, why=WHY)
        got = np.asarray(box_iou(torch.from_numpy(boxes), torch.from_numpy(other)))
        want = np.array([[_iou(a, b, dims) for b in other] for a in boxes])
        harness.check(got.shape == want.shape and np.allclose(got, want, atol=1e-6),
                      "box_iou disagrees with intersection volume over union volume", check="box_iou",
                      expected=want, got=got, why=WHY)
        got_np = np.asarray(box_iou(boxes, other))
        harness.check(np.allclose(got_np, got, atol=1e-6), "box_iou gives different results for NumPy and torch input",
                      check="box_iou numpy vs torch", expected=got, got=got_np, why=WHY)
        return

    if kind == "geometry":
        geometry(p, boxes, dims)
        return

    if kind == "convert":
        src, dst = p.pick(MODES[dims]), p.pick(MODES[dims])
        harness.note("conversion", f"{src} -> {dst} -> {src}")
        start = np.stack([_from_standard(b.astype(np.float64), src, dims) for b in boxes]).astype(np.float32)
        harness.code(f"boxes = torch.tensor({start.tolist()})  # in {src} format",
                     f"there = convert_box_mode(boxes, src_mode={src!r}, dst_mode={dst!r})",
                     f"print(there, convert_box_mode(there, src_mode={dst!r}, dst_mode={src!r}))", imports=IMPORTS)
        there = np.asarray(convert_box_mode(torch.from_numpy(start.copy()), src_mode=src, dst_mode=dst))
        want = np.stack([_from_standard(b.astype(np.float64), dst, dims) for b in boxes])
        harness.check(np.allclose(there, want),
                      f"convert_box_mode({src} -> {dst}) does not give the box in {dst} format", check="convert_box_mode",
                      expected=want, got=there,
                      why="A box converted to the wrong corners or size is a detection in the wrong place.")
        back = np.asarray(convert_box_mode(torch.from_numpy(there.copy()), src_mode=dst, dst_mode=src))
        harness.check(np.allclose(back, start), f"convert_box_mode {src} -> {dst} -> {src} does not return the box",
                      check="convert_box_mode round trip", expected=start, got=back,
                      why="A box converted to the wrong corners or size is a detection in the wrong place.")
        return

    thresh = harness.setting("nms_thresh", p.pick([0.5, 0.1, 0.3, 0.7, 0.9, 0.0]), 0.5)
    order = np.argsort(np.array(p.floats(n, 0, 1)), kind="stable")
    scores = np.empty(n, dtype=np.float32)
    scores[order] = np.linspace(0.1, 0.9, n, dtype=np.float32) if n > 1 else 0.5  # distinct: no ties to break
    harness.note("scores", scores.tolist())
    harness.note("call", f"non_max_suppression(boxes, scores, nms_thresh={thresh})")
    harness.code(f"boxes, scores = torch.tensor({boxes.tolist()}), torch.tensor({scores.tolist()})",
                 f"print(non_max_suppression(boxes, scores, nms_thresh={thresh}))", imports=IMPORTS)
    got = [int(i) for i in np.asarray(non_max_suppression(torch.from_numpy(boxes), torch.from_numpy(scores), nms_thresh=thresh))]
    want = []
    for i in np.argsort(-scores):
        if all(_iou(boxes[i], boxes[j], dims) <= thresh for j in want):
            want.append(int(i))
    harness.check(got == want,
                  f"non_max_suppression(nms_thresh={thresh}) keeps different boxes than greedy suppression (take the "
                  "best-scored box, drop every box overlapping it by more than the threshold, repeat)",
                  check="non_max_suppression", expected=want, got=got,
                  why="Suppressing the wrong boxes drops true detections or reports the same finding twice.")


if __name__ == "__main__":
    harness.run(test_one_input, seeds=lambda: harness.mode_seeds(2, 4))
