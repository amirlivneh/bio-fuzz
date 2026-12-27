#!/usr/bin/env python3
"""Fuzz MONAI's ``GridDistortion`` with images whose size is not a multiple of the number of cells.

The transform divides each axis into cells and stretches or compresses every cell. Each pixel of the test image holds
its own position. If all steps are positive, the positions in the output must therefore never go backwards.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import torch

    from monai.transforms import GridDistortion

warnings.filterwarnings("ignore")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    cells = p.pick([5, 10, 4, 8, 3])
    size = p.int(16, 96)
    axis = p.int(0, 2)
    shape = [16, 16, 16]
    shape[axis] = size
    counts = [2, 2, 2]
    counts[axis] = cells
    steps = [[1.0] * (n + 1) for n in counts]
    steps[axis] = [round(1 + 0.05 * p.int(-4, 4), 2) for _ in range(cells + 1)]
    view = [1, 1, 1]
    view[axis] = size
    lines = [
        f"image = torch.arange({size}.0).reshape(1, {', '.join(map(str, view))}).expand(1, {', '.join(map(str, shape))}).clone()  # each pixel holds its position",
        f"transform = GridDistortion(num_cells={tuple(counts)}, distort_steps={steps}, mode='bilinear', padding_mode='border')",
        f"positions = transform(image)[0].movedim({axis}, -1)[8, 8]",
        "smallest_step = float((positions[1:] - positions[:-1]).min())",
    ]
    harness.code(*lines, 'print("positions:", positions.tolist())', imports=["import torch", "from monai.transforms import GridDistortion"])
    space = {"torch": torch, "GridDistortion": GridDistortion}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    harness.check(space["smallest_step"] > -0.01, "GridDistortion fills the end of the image with copies of its first row", check="grid distortion rows", priority=harness.HIGH,
                  expected="positions that never go backwards", got=[round(v, 1) for v in space["positions"].tolist()],
                  why="The cells have size // num_cells pixels, and the loop fills num_cells + 1 cells. If the remainder is larger than one cell, the last pixels keep the coordinate 0. "
                      "The image and its label then show the first row at the far end, without a warning.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(5, per=8))
