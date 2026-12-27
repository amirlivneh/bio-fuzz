#!/usr/bin/env python3
"""Fuzz the COCO scores of MONAI with detections that are close to the true boxes, but not equal.

``COCOMetric`` has two settings for the overlap (IoU). ``iou_range`` gives the thresholds of the mean scores (mAP and
mAR). ``iou_list`` gives single thresholds with their own scores (AP and AR). A mean score has its range in its name,
so other single thresholds must not change it.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np

    from monai.apps.detection.metrics.coco import COCOMetric
    from monai.apps.detection.metrics.matching import matching_batch
    from monai.data.box_utils import box_iou

warnings.filterwarnings("ignore")

IMPORTS = ["import numpy as np", "from monai.apps.detection.metrics.coco import COCOMetric",
           "from monai.apps.detection.metrics.matching import matching_batch", "from monai.data.box_utils import box_iou"]
LISTS = [(0.1, 0.5, 0.75), (0.5, 0.75), (0.3,), (0.75, 0.9)]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    images, classes, dims = p.int(2, 6), p.int(1, 3), p.pick([2, 3])
    iou_list = p.pick(LISTS)
    iou_range = p.pick([(0.1, 0.5, 0.05), (0.5, 0.95, 0.05)])
    lines = [
        f"rng = np.random.default_rng({p.int(0, 65535)})",
        f"images, names = {images}, {[f'class{i}' for i in range(classes)]}",
        f"corners = [rng.uniform(0, 50, (6, {dims})) for _ in range(images)]",
        "boxes = [np.concatenate([c, c + rng.uniform(20, 40, c.shape)], axis=1).astype('float32') for c in corners]",
        "labels = [np.arange(6) % len(names) for _ in range(images)]",
        f"found_boxes = [(b + rng.normal(0, {p.float(0.5, 2.0):.2f}, b.shape)).astype('float32') for b in boxes]",
        "found_scores = [rng.random(6) for _ in range(images)]",
        "",
        "def scores(iou_list):",
        f"    metric = COCOMetric(names, iou_list=iou_list, iou_range={iou_range}, verbose=False)",
        "    matches = matching_batch(box_iou, metric.iou_thresholds, found_boxes, labels, found_scores, boxes, labels)",
        "    return {name: round(float(value), 4) for name, value in metric(matches)[0].items() if 'mA' in name}",
        "",
        "# the mean scores for a range of thresholds, with and without other single thresholds",
        "expected = scores([])",
        f"found = scores({iou_list})",
    ]
    harness.code(*lines, "for name in expected:", "    print(name, 'expected', expected[name], 'got', found[name])", imports=IMPORTS)
    space = {"np": np, "COCOMetric": COCOMetric, "matching_batch": matching_batch, "box_iou": box_iou}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    expected, found = space["expected"], space["found"]
    for score, name in (("mAR", "recall"), ("mAP", "precision")):
        a = {k: v for k, v in expected.items() if score in k}
        b = {k: v for k, v in found.items() if score in k}
        harness.check(a == b, f"COCOMetric's mean {name} ({score}) includes IoU thresholds that are outside iou_range", check=f"mean {name}", expected=a, got=b,
                      why=f"The name of the score gives the range of the thresholds, for example {score}_IoU_0.10_0.50. With the default settings, iou_list adds the threshold 0.75, "
                          f"and the mean includes it. The mean precision uses only the range, and the COCO evaluation tool does the same for both scores.", priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(6, per=6))
