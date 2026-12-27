#!/usr/bin/env python3
"""Fuzz MONAI's ``PostFilterLabeld`` with probability maps of nuclei.

The transform turns the probability map of each clicked nucleus into a label. Its ``thresh`` argument is the probability from which
a pixel belongs to the nucleus. Each test map holds one filled rectangle with one probability, on a background with a lower
probability. The rectangle must be in the result if, and only if, its probability is above the threshold.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np

    from monai.apps.nuclick.transforms import PostFilterLabeld

warnings.filterwarnings("ignore")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    thresh = p.pick([0.33, 0.5, 0.7])
    nuclei = [(p.int(4, 10), p.int(4, 10), p.pick([0.95, 0.8, 0.6, 0.4, 1.0, 0.2])) for _ in range(p.int(1, 3))]
    classes = [p.int(1, 5) for _ in nuclei] if p.bool() else None
    lines = [
        f"maps = np.full(({len(nuclei)}, 16, 16), 0.1, dtype='float32')  # one probability map for each nucleus",
        *[f"maps[{i}, 2:{2 + h}, 2:{2 + w}] = {value}" for i, (h, w, value) in enumerate(nuclei)],
        f"boxes = {[[0, 16 * i, 16, 16 * i + 16] for i in range(len(nuclei))]}",
        f"data = {{'pred': maps, 'bounding_boxes': boxes, 'img_width': 16, 'img_height': {16 * len(nuclei)}, 'pred_classes': {classes}}}",
        f"found = PostFilterLabeld(keys='pred', thresh={thresh})(data)['pred']",
        f"expected = np.concatenate([(m > {thresh}) * c for m, c in zip(maps, {classes or [1] * len(nuclei)})], axis=1)",
    ]
    harness.code(*lines, 'print("nucleus pixels: expected", int((expected > 0).sum()), "got", int((found > 0).sum()))', imports=["import numpy as np", "from monai.apps.nuclick.transforms import PostFilterLabeld"])
    space = {"np": np, "PostFilterLabeld": PostFilterLabeld}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    want, got = space["expected"], space["found"]
    harness.check(np.array_equal(want, got), "PostFilterLabeld ignores its probability threshold", check="nuclei threshold", expected=want, got=got, priority=harness.HIGH,
                  why="The transform converts the probability map to uint8 before it compares it with the threshold. All probabilities below 1 become 0, so only pixels with a probability of exactly 1 "
                      "stay in the label.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(3, per=10))
