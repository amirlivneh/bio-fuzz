#!/usr/bin/env python3
"""Fuzz MONAI's bounding-box utilities, the arithmetic under every detection model (lung nodules,
lesions): which boxes overlap, which duplicates are dropped, and how box formats convert.

* ``box_area`` and ``box_iou`` against a direct NumPy computation, in 2-D and 3-D;
* ``convert_box_mode`` between every pair of formats: converting there and back returns the box,
  and the result matches the format's definition;
* ``non_max_suppression`` against the textbook greedy algorithm;
* NumPy input and torch input give the same answer.

Coordinates are small integers (stored as floats), so every comparison is exact.
"""

import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("monai"):
    import torch
    from monai.data.box_utils import box_area, box_iou, convert_box_mode, non_max_suppression

warnings.filterwarnings("ignore")
IMPORTS = ["import numpy as np", "import torch", "from monai.data.box_utils import box_area, box_iou, convert_box_mode, non_max_suppression"]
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


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    dims = p.pick([2, 3])
    kind = p.pick(["iou", "convert", "nms"])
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
    harness.run(test_one_input)
