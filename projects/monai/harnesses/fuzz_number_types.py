#!/usr/bin/env python3
"""Fuzz MONAI with whole-number images, labels and boxes: CT scans are int16, photos uint8, and annotated boxes int64.

The result of a transform for a whole-number image must be the result for the same image in float32. A transform
that returns the type of its input may round, and may limit values that do not fit in this type. It must not wrap
them around: a pixel that is a bit too bright must not turn black.

1. ``image``: intensity transforms and filters.
2. ``points``: ``AddExtremePointsChannel`` next to a whole-number image.
3. ``boxes``: ``convert_box_mode`` to centers and back, ``box_centers`` and ``boxes_center_distance``.
"""

import warnings

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.transforms as T
    from monai.data.box_utils import box_centers, boxes_center_distance, convert_box_mode

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
IMPORTS = ["import numpy as np", "import torch", "import monai.transforms as T"]
WHY = "The image holds the same values, only the number type differs. The result is wrong without an error."

# (name of the check, expression). {low} and {high} are values inside the range of the image.
IMAGE = [
    ("ScaleIntensityRange", "T.ScaleIntensityRange(a_min={low}, a_max={high}, b_min=0.0, b_max=1.0, clip=True)"),
    ("ScaleIntensityRange", "T.ScaleIntensityRange(a_min={low}, a_max={high}, b_min=0.0, b_max=1.0)"),
    # Without safe=True, the documentation says that values wrap around.
    ("ShiftIntensity(safe=True)", "T.ShiftIntensity(offset={low}, safe=True)"),
    ("ShiftIntensity(safe=True)", "T.ShiftIntensity(offset=-{low}, safe=True)"),
    ("RandHistogramShift", "T.RandHistogramShift(prob=1.0)"),
    ("random smooth fields", "T.RandSmoothFieldAdjustIntensity(spatial_size=({size}, {size}), rand_size=(4, 4), prob=1.0, gamma=(0.5, 2.0))"),
    ("random smooth fields", "T.RandSmoothFieldAdjustContrast(spatial_size=({size}, {size}), rand_size=(4, 4), prob=1.0, gamma=(0.5, 2.0))"),
    ("SobelGradients", "T.SobelGradients()"),
    ("ImageFilter", "T.ImageFilter('gauss', 3, sigma=1.0)"),
    ("ScaleIntensity", "T.ScaleIntensity()"),
    ("NormalizeIntensity", "T.NormalizeIntensity()"),
    ("AdjustContrast", "T.AdjustContrast(gamma=2.0)"),
    ("GaussianSmooth", "T.GaussianSmooth(sigma=1.0)"),
    ("GaussianSharpen", "T.GaussianSharpen()"),
    ("MedianSmooth", "T.MedianSmooth(radius=1)"),
    ("SavitzkyGolaySmooth", "T.SavitzkyGolaySmooth(window_length=5, order=2)"),
    ("GibbsNoise", "T.GibbsNoise(alpha=0.5)"),
    ("RandBiasField", "T.RandBiasField(prob=1.0)"),
    ("Resize", "T.Resize(spatial_size=(20, 20))"),
    ("Rotate", "T.Rotate(angle=0.4)"),
    ("Zoom", "T.Zoom(zoom=1.3)"),
]


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def scan(p, gen, kind):
    """A bright structure on a darker background, as whole numbers."""
    size = p.int(12, 16)
    rows, columns = np.mgrid[:size, :size]
    blob = np.exp(-((rows - size / 2) ** 2 + (columns - p.int(5, 7)) ** 2) / 20)
    image = np.round(blob * 200 + 25 + gen.normal(size=(size, size)) * 5)
    return (image if kind == "uint8" else image * 4 - 100)[None]


def mode_image(p, gen):
    kind = p.pick(["uint8", "int16", "int32"])
    image = scan(p, gen, kind)
    name, expression = p.pick(IMAGE)
    low, high = (int(np.percentile(image, q)) for q in (30, 90))
    expression = expression.format(low=max(low, 1), high=max(high, 2), size=image.shape[-1])
    seed = p.int(0, 1000)
    harness.code(f"image = np.array({image.astype(int).tolist()})", f"transform = {expression}", "def run(kind):",
                 *(["    transform.set_random_state(" + str(seed) + ")"] if "Rand" in expression else []), "    return np.asarray(transform(image.astype(kind)), dtype=float)",
                 f"found, want = run('{kind}'), run('float32')", "print(np.abs(found - want).max())", imports=IMPORTS)
    harness.feature("transform", expression.split("(")[0], kind)

    def run(form):
        transform = eval(expression)  # noqa: S307 -- one of the expressions above
        if hasattr(transform, "set_random_state"):
            transform.set_random_state(seed)
        return np.asarray(transform(image.astype(form)))

    want, found = run("float32").astype(float), run(kind)
    slack = 1e-3 * max(1.0, float(np.abs(want).max()))
    if found.dtype.kind in "iu":  # rounded, and limited to what the type can hold
        limits = np.iinfo(found.dtype)
        fits = (want >= limits.min) & (want <= limits.max)
        wrong = np.abs(found - np.clip(want, limits.min, limits.max)) > 1 + slack
        wrong &= fits | (np.abs(found - np.clip(want, limits.min, limits.max)) > 0.2 * (float(limits.max) - limits.min))
    else:
        wrong = np.abs(found - want) > slack
    harness.check(not wrong.any(), f"{expression.split('(')[0][2:]} gives another result for a {kind} image than for the same image in float32", check=f"whole numbers: {name}",
                  expected=want.round(3).tolist(), got=found.astype(float).round(3).tolist(), why=f"{WHY} {int(wrong.sum())} of {wrong.size} values are wrong.",
                  priority=harness.HIGH if name == "ScaleIntensityRange" else harness.MID)


def mode_points(p, gen):
    kind = p.pick(["uint8", "int16"])
    image = scan(p, gen, kind)
    label = (image > np.percentile(image, 70)).astype(np.uint8)
    sigma = p.pick([1.0, 2.0])
    call = f"T.AddExtremePointsChannel()(image.astype({{!r}}), label=label, sigma={sigma})"
    harness.code(f"image = np.array({image.astype(int).tolist()})", f"label = np.array({label.tolist()}, dtype=np.uint8)", f"found = np.asarray({call.format(kind)})[1].astype(float)",
                 f"want = np.asarray({call.format('float32')})[1].astype(float)", "print(np.abs(found - want).max())", imports=IMPORTS)
    found, want = (np.asarray(T.AddExtremePointsChannel()(image.astype(k), label=label, sigma=sigma))[1].astype(float) for k in (kind, "float32"))
    harness.check(np.abs(found - want).max() < 1e-2, "AddExtremePointsChannel cuts the values of the point channel to whole numbers", check="whole numbers: AddExtremePointsChannel",
                  expected=want.round(3).tolist(), got=found.tolist(), why="The channel should show the network a smooth spot at each extreme point. With a whole-number image, single pixels stay.", priority=harness.MID)


def mode_boxes(p, gen):
    dims, count = p.int(2, 3), p.int(1, 4)
    start = gen.integers(0, 30, (count, dims))
    boxes = np.concatenate([start, start + gen.integers(3, 20, (count, dims))], axis=1)
    form = p.pick(["boxes", "torch.tensor(boxes)"])
    given = boxes if form == "boxes" else torch.tensor(boxes)
    mode = "ccwh" if dims == 2 else "cccwhd"
    corners = "xyxy" if dims == 2 else "xyzxyz"
    what = p.pick(["round trip", "centers", "distance"])
    imports = [*IMPORTS[:2], "from monai.data.box_utils import box_centers, boxes_center_distance, convert_box_mode"]
    middle = (boxes[:, :dims] + boxes[:, dims:]) / 2
    if what == "round trip":
        call = f"convert_box_mode(convert_box_mode({form}, '{corners}', '{mode}'), '{mode}', '{corners}')"
        found, want = convert_box_mode(convert_box_mode(given, corners, mode), mode, corners), boxes
    elif what == "centers":
        call, found, want = f"box_centers({form})", box_centers(given), middle
    else:
        call, found, want = f"boxes_center_distance({form}, {form})[0]", boxes_center_distance(given, given)[0], np.sqrt(((middle[:, None] - middle[None]) ** 2).sum(-1))
    found = np.asarray(found)
    harness.code(f"boxes = np.array({boxes.tolist()})", f"found = np.asarray({call}).tolist()", "print(found)", imports=imports)
    room = 1 if what == "distance" else 1e-3  # a distance has the documented type of the boxes, so it is cut to a whole number
    harness.check(np.abs(found - want).max() < room, "The center of a whole-number box loses half a pixel", check="whole numbers: box centers", expected=np.asarray(want).tolist(), got=found.tolist(),
                  why="Annotated boxes are whole numbers. A box that is converted to its center and back has another size, which moves training targets and lowers the measured overlap.")


MODES = ["image", "image", "image", "points", "boxes"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=20), time_limit=30)
