#!/usr/bin/env python3
"""Fuzz public MONAI functions that no other target calls by name.

1. ``extent``: ``Spacing(scale_extent=True)`` keeps the region of space that the voxels fill.
2. ``weighted``: ``RandWeightedCrop`` can return every window of the image.
3. ``patches``: ``iter_patch`` gives the values at the positions that it reports and visits every voxel.
4. ``windows``: ``dense_patch_slices`` covers the image, and every window has the full size.
5. ``zoom``: ``zoom_affine`` keeps the rotation of an affine and sets the voxel size.
6. ``corners``: the corner points of a box in any box mode give the box back.
7. ``discs``: ``convert_points_to_disc`` marks the voxels near each point in the channel of its label.
8. ``limits``: soft clipping with a sharp edge is ordinary clipping, and integer rescaling keeps the order.
9. ``bounds``: ``generate_spatial_bounding_box`` with a margin per axis equals a NumPy bounding box.
10. ``labels``: ``get_unique_labels``, ``map_classes_to_indices`` and ``remove_small_objects`` vs NumPy and SciPy.
"""

import logging
import os
import warnings

import numpy as np
from scipy import ndimage

from biofuzz import harness

os.environ.setdefault("OMP_NUM_THREADS", "1")
with harness.instrumented_imports("monai"):
    import torch
    from monai.data import MetaTensor
    from monai.data.box_utils import convert_box_mode
    from monai.data.utils import dense_patch_slices, iter_patch, zoom_affine
    from monai.transforms import RandWeightedCrop, Spacing
    from monai.transforms.spatial.functional import convert_box_to_points, convert_points_to_box
    from monai.transforms.utils import (
        convert_points_to_disc,
        generate_spatial_bounding_box,
        get_unique_labels,
        map_classes_to_indices,
        remove_small_objects,
        rescale_array_int_max,
        soft_clip,
    )

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

WHY = "Transforms and inferers are built on this function."


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def close(a, b, tol=1e-4) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=tol, atol=tol))


def mode_extent(p, gen):
    nd = p.int(2, 3)
    # Every size is a multiple of the ratio, so the new voxels fill the old region exactly.
    old, new, shape = [], [], []
    for _ in range(nd):
        a, b = p.pick([(1.0, 2.0), (2.0, 1.0), (3.0, 1.0), (1.0, 4.0), (1.5, 1.5), (5.0, 1.0)])
        old.append(a)
        new.append(b)
        shape.append(4 * p.int(1, 3))
    offset = [float(p.pick([0.0, 100.0, -80.0, 0.5, -90.0])) for _ in range(nd)]
    signs = [p.pick([1.0, -1.0]) for _ in range(nd)]
    affine = np.diag([*(s * v for s, v in zip(signs, old)), 1.0])
    affine[:nd, nd] = offset
    harness.code(
        f"affine = np.array({affine.tolist()})",
        f"image = MetaTensor(torch.zeros({[1, *shape]}), affine=torch.tensor(affine))",
        f"out = Spacing(pixdim={new}, scale_extent=True)(image)",
        "def center(x):  # the middle of the image in millimeters",
        "    middle = [(n - 1) / 2 for n in x.shape[1:]] + [1]",
        "    return (x.affine.numpy() @ middle)[:-1].tolist()",
        "want = center(image)",
        "found = center(out)",
        "print(found)",
        imports=["import numpy as np", "import torch", "from monai.data import MetaTensor", "from monai.transforms import Spacing"],
    )
    image = MetaTensor(torch.zeros([1, *shape]), affine=torch.tensor(affine))
    out = Spacing(pixdim=new, scale_extent=True)(image)
    size = [round(n * a / b) for n, a, b in zip(shape, old, new)]
    harness.check(list(out.shape[1:]) == size, "Spacing with scale_extent gives another number of voxels than the region holds", check="extent: size", expected=size, got=list(out.shape[1:]), why=WHY)

    def center(x):
        return (x.affine.numpy() @ [*((n - 1) / 2 for n in x.shape[1:]), 1])[:-1].tolist()

    harness.check(close(center(out), center(image), 1e-3), "Spacing(scale_extent=True) moves the region that the image covers", check="extent: center", expected=center(image), got=center(out),
                  why="With scale_extent the voxels before and after must fill the same region. A moved region loses tissue at one side and invents some at the other.", priority=harness.MID)


def mode_weighted(p, gen):
    nd = p.int(1, 2)
    shape = [p.int(6, 9) for _ in range(nd)]
    size = [p.int(2, n - 2) for n in shape]
    at = [p.int(0, n - s) for n, s in zip(shape, size)]
    seed = p.int(0, 999)
    # Only the center of one window has weight, so each sample must be this window.
    center = tuple(a + s // 2 for a, s in zip(at, size))
    weight = torch.zeros([1, *shape])
    weight[(0, *center)] = 1
    harness.code(
        f"image = torch.arange({int(np.prod(shape))}.0).reshape({[1, *shape]})",
        f"weight = torch.zeros({[1, *shape]})",
        f"weight[{(0, *center)}] = 1  # the center of the window that starts at {at}",
        f"crop = RandWeightedCrop({size}, num_samples=3).set_random_state({seed})",
        "found = [float(x.flatten()[0]) for x in crop(image, weight)]",
        "print(found)  # the first value of each window",
        imports=["import torch", "from monai.transforms import RandWeightedCrop"],
    )
    image = torch.arange(float(np.prod(shape))).reshape([1, *shape])
    found = [float(x.flatten()[0]) for x in RandWeightedCrop(size, num_samples=3).set_random_state(seed)(image, weight)]
    want = [float(image[(0, *at)])] * 3
    harness.check(found == want, "RandWeightedCrop never returns the last window of the image", check="weighted crop: every window", expected=want, got=found,
                  why="The voxels at the far edge of an image are never in a training sample, whatever weight they have.", priority=harness.MID)


def mode_patches(p, gen):
    shape = [p.int(1, 2), p.int(3, 8), p.int(3, 8)]
    size = [0, p.int(2, 3), p.int(2, 3)]
    pad, overlap = p.pick([None, "wrap", "constant"]), p.pick([0.0, 0.5])
    image = np.arange(np.prod(shape), dtype=float).reshape(shape) + 1
    harness.code(f"image = np.arange({int(np.prod(shape))}.0).reshape({shape}) + 1", f"for patch, where in iter_patch(image, {size}, mode={pad!r}, overlap={overlap}):", "    print(where.tolist(), patch.tolist())",
                 imports=["import numpy as np", "from monai.data.utils import iter_patch"])
    margins = [(0, 0), (size[1], size[1]), (size[2], size[2])]
    padded = np.pad(image, margins, mode=pad or "constant")
    count = np.zeros(padded.shape, dtype=int)
    for patch, where in iter_patch(image.copy(), size, mode=pad, overlap=overlap):
        spot = tuple(slice(a + m[0], b + m[0]) for (a, b), m in zip(where.tolist(), margins))
        harness.check(np.array_equal(patch, padded[spot]), "iter_patch gives other values than the image has at that position", check="iter_patch: values", expected=padded[spot].tolist(), got=np.asarray(patch).tolist(), why=WHY)
        count[spot] += 1
    inside = count[:, size[1] : size[1] + shape[1], size[2] : size[2] + shape[2]]
    if pad:
        harness.check(inside.min() > 0 and (overlap > 0 or inside.max() == 1), "iter_patch leaves voxels out or gives them twice", check="iter_patch: every voxel", expected="each voxel is visited", got=inside.tolist(), why=WHY)


def mode_windows(p, gen):
    nd = p.int(1, 3)
    shape = [p.int(2, 11) for _ in range(nd)]
    size = [p.int(1, 7) for _ in range(nd)]
    step = [p.int(1, s) for s in size]
    harness.code(f"print(dense_patch_slices({shape}, {size}, {step}))", imports=["from monai.data.utils import dense_patch_slices"])
    count = np.zeros(shape, dtype=int)
    for window in dense_patch_slices(shape, size, step):
        full = tuple(min(s, n) for s, n in zip(size, shape))
        harness.check(count[window].shape == full, "A sliding window is smaller than the requested size", check="dense_patch_slices: size", expected=full, got=count[window].shape, why=WHY)
        count[window] += 1
    harness.check(count.min() > 0, "Sliding windows leave voxels out", check="dense_patch_slices: cover", expected="every voxel is in a window", got=count.tolist(), why=WHY)


def mode_zoom(p, gen):
    nd = p.int(2, 3)
    turn = np.linalg.qr(gen.normal(size=(nd, nd)))[0]
    old, new = np.round(gen.uniform(0.5, 3, nd), 2), np.round(gen.uniform(0.5, 3, nd), 2)
    affine = np.eye(nd + 1)
    affine[:nd, :nd] = turn * old
    affine[:nd, nd] = gen.integers(-50, 50, nd)
    given = p.int(1, nd)  # axes without a new voxel size keep the old one
    harness.code(f"print(zoom_affine(np.array({affine.tolist()}), {new[:given].tolist()}, diagonal=False))", imports=["import numpy as np", "from monai.data.utils import zoom_affine"])
    found = zoom_affine(affine, new[:given], diagonal=False)
    want = turn * np.concatenate([new[:given], old[given:]])
    harness.check(close(found[:nd, :nd], want), "zoom_affine changes the rotation or gives another voxel size", check="zoom_affine", expected=want.tolist(), got=found[:nd, :nd].tolist(), why=WHY)


def mode_corners(p, gen):
    nd = p.int(2, 3)
    names = {2: ["xyxy", "xxyy", "xywh", "ccwh"], 3: ["xyzxyz", "xxyyzz", "xyxyzz", "xyzwhd", "cccwhd"]}[nd]
    name = p.pick(names)
    low = gen.integers(0, 20, (p.int(1, 4), nd)).astype(np.float32)
    boxes = np.concatenate([low, low + gen.integers(1, 9, low.shape)], axis=1).astype(np.float32)
    given = convert_box_mode(torch.tensor(boxes), names[0], name)
    harness.code(f"points = convert_box_to_points(torch.tensor({given.tolist()}), {name!r})", "print(points, convert_points_to_box(points))",
                 imports=["import torch", "from monai.transforms.spatial.functional import convert_box_to_points, convert_points_to_box"])
    points = convert_box_to_points(given, name)
    different = [len({tuple(x) for x in box}) for box in points.tolist()]
    harness.check(different == [2**nd] * len(boxes), "A box has fewer different corners than it needs", check="box corners: count", expected=2**nd, got=different, why=WHY)
    found = convert_points_to_box(points)
    harness.check(close(found, boxes), "The corners of a box give another box", check="box corners: box", expected=boxes.tolist(), got=found.tolist(), why=WHY)


def mode_discs(p, gen):
    shape = [p.int(4, 8) for _ in range(3)]
    n, radius, disc = p.int(1, 3), p.int(1, 3), p.bool()
    points = np.stack([gen.integers(0, s, n) for s in shape], -1).astype(np.float32)
    labels = [p.pick([-1, 0, 1, 2, 3]) for _ in range(n)]
    harness.code(f"masks = convert_points_to_disc({shape}, torch.tensor({[points.tolist()]}), torch.tensor({[labels]}), radius={radius}, disc={disc})", "print(masks.sum((2, 3, 4)))",
                 imports=["import torch", "from monai.transforms.utils import convert_points_to_disc"])
    found = convert_points_to_disc(shape, torch.tensor(points[None]), torch.tensor([labels]), radius=radius, disc=disc)[0].numpy()
    want = np.zeros((2, *shape))
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1)
    for point, label in zip(points, labels):
        if label < 0:
            continue
        far = ((grid - point) ** 2).sum(-1)
        want[label % 2] += (far < radius**2) if disc else np.exp(-far / (2 * radius**2))
    harness.check(close(found, want), "convert_points_to_disc marks other voxels than those near the points", check="points to disc", expected=want.sum((1, 2, 3)).tolist(), got=found.sum((1, 2, 3)).tolist(), why=WHY)


def mode_limits(p, gen):
    values = np.round(gen.uniform(-5, 5, 12), 2).astype(np.float32)
    low, high = p.pick([None, -2.0, -1.0]), p.pick([None, 1.0, 3.0])
    tensor = p.bool()
    harness.code(f"values = np.array({values.tolist()}, dtype=np.float32)", f"print(soft_clip(values, 1000.0, {low}, {high}), rescale_array_int_max(values, np.uint16))",
                 imports=["import numpy as np", "from monai.transforms.utils import rescale_array_int_max, soft_clip"])
    found = np.asarray(soft_clip(torch.tensor(values) if tensor else values, 1000.0, low, high))
    want = np.clip(values, low, high) if low is not None or high is not None else values
    harness.check(close(found, want, 2e-3), "A sharp soft clip differs from ordinary clipping", check="soft_clip", expected=want.tolist(), got=found.tolist(), why=WHY)
    dtype = p.pick([np.uint8, np.uint16, np.int16])
    scaled = rescale_array_int_max(values, dtype)
    info = np.iinfo(dtype)
    part = (values - values.min()) / (values.max() - values.min())
    expected = part * (float(info.max) - info.min) + info.min
    harness.check(np.abs(scaled - expected).max() <= 1.5, "Rescaling to an integer type gives other values", check="rescale_array_int_max", expected=expected.tolist(), got=scaled.tolist(), why=WHY)


def mode_bounds(p, gen):
    nd = p.int(1, 3)
    mask = gen.random((p.int(1, 2), *(p.int(3, 7) for _ in range(nd)))) > p.pick([0.7, 0.9])
    margin, inside = [p.int(0, 2) for _ in range(nd)], p.bool()
    found = np.argwhere(mask.any(0))
    if not len(found):
        raise harness.Skipped("empty mask")
    low, high = found.min(0) - margin, found.max(0) + 1 + margin
    if inside:
        low, high = np.maximum(low, 0), np.minimum(high, mask.shape[1:])
    given = torch.tensor(mask) if p.bool() else mask
    harness.code(f"mask = np.array({mask.astype(int).tolist()})", f"print(generate_spatial_bounding_box(mask, margin={margin}, allow_smaller={inside}))", imports=["import numpy as np", "from monai.transforms.utils import generate_spatial_bounding_box"])
    start, end = generate_spatial_bounding_box(given, margin=margin, allow_smaller=inside)
    got = [[int(v) for v in start], [int(v) for v in end]]
    harness.check(got == [low.tolist(), high.tolist()], "The bounding box of a mask is wrong", check="bounding box: margin per axis", expected=[low.tolist(), high.tolist()], got=got, why=WHY)


def mode_labels(p, gen):
    count = p.int(2, 4)
    label = gen.choice(count, (1, p.int(4, 9), p.int(4, 9)), p=[0.6] + [0.4 / (count - 1)] * (count - 1))
    image = np.round(gen.random(label.shape), 2)
    bound = p.pick([None, 0.3])
    smallest = p.int(2, 5)
    harness.code(f"label = np.array({label.tolist()})", f"image = np.array({image.tolist()})", "print(get_unique_labels(label, False, discard=0))",
                 f"print(map_classes_to_indices(label, {count}{'' if bound is None else f', image, {bound}'}))", f"print(remove_small_objects(label, {smallest}))",
                 imports=["import numpy as np", "from monai.transforms.utils import get_unique_labels, map_classes_to_indices, remove_small_objects"])
    present = set(np.unique(label).tolist())
    hot = np.stack([label[0] == c for c in range(count)]).astype(int)
    found = [get_unique_labels(label, False, discard=0), get_unique_labels(hot, True, discard=0)]
    harness.check(found == [present - {0}] * 2, "The labels of a segmentation are wrong", check="unique labels", expected=sorted(present - {0}), got=[sorted(x) for x in found], why=WHY)
    allowed = np.ones(label.size, bool) if bound is None else image.ravel() > bound
    want = [np.flatnonzero((label.ravel() == c) & allowed).tolist() for c in range(count)]
    args = {} if bound is None else {"image": image, "image_threshold": bound}
    for given in (label, hot):
        got = [np.asarray(x).tolist() for x in map_classes_to_indices(given, count, **args)]
        harness.check(got == want, "The voxels of each class are wrong", check="class indices", expected=want, got=got, why=WHY)
    if len(present) < 3:
        return  # two labels are read as a mask
    kept = np.zeros_like(label[0])
    for c in present - {0}:
        parts, n = ndimage.label(label[0] == c)
        for i in range(1, n + 1):
            if (parts == i).sum() == smallest:
                return  # scikit-image 0.26 also removes an object of exactly this size
            if (parts == i).sum() > smallest:
                kept[parts == i] = c
    by_class = np.stack([np.asarray(remove_small_objects((label == c).astype(int), smallest))[0] * c for c in sorted(present - {0})]).sum(0)
    harness.check(np.array_equal(by_class, kept), "Removing small objects of each class keeps other voxels", check="small objects", expected=kept.tolist(), got=by_class.tolist(), why=WHY)


MODES = ["extent", "weighted", "patches", "windows", "zoom", "corners", "discs", "limits", "bounds", "labels"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
