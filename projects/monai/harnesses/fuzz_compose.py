#!/usr/bin/env python3
"""Fuzz inverting MONAI pipelines that mix composites (OneOf, RandomOrder, SomeOf) with multi-sample crops.

Each input builds a pipeline of one to three stages: Flip, Rotate90, a multi-sample random crop
(RandSpatialCropSamples, which turns one image into a list of patches), or a composite (OneOf,
RandomOrder, SomeOf) of flips and rotations; dictionary or array transforms; a random seed. The
image holds unique voxel values. After running the pipeline, each output sample is inverted with
``Compose.inverse`` (as Invertd and test-time augmentation do). Checks:

1. Inversion does not fail for any pipeline that runs.
2. Every voxel the inverted sample keeps is back at its original world position (the inverse of a
   pipeline without a multi-sample crop also has the input's shape; after a multi-sample crop the
   inverse is the patch, placed by its affine, by design).
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    import monai.transforms as T
    from monai.data import MetaTensor

import warnings  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

KEYS = ["img", "seg"]


def _leaf(p, nd, dict_):
    if p.bool():
        axis = p.pick([None, 0, 1] + ([2] if nd == 3 else []))
        return (f"Flipd(keys={KEYS}, spatial_axis={axis!r})" if dict_ else f"Flip(spatial_axis={axis!r})")
    k = p.int(1, 3)
    return (f"Rotate90d(keys={KEYS}, k={k})" if dict_ else f"Rotate90(k={k})")


def _stage(p, nd, shape, dict_, multi_ok):
    kind = p.pick(["leaf", "multi", "OneOf", "RandomOrder", "SomeOf"])
    if kind == "multi" and not multi_ok:
        kind = "leaf"  # a second multi-sample crop needs Compose(map_items=2) for the nested lists
    if kind == "leaf":
        return _leaf(p, nd, dict_)
    if kind == "multi":
        roi = [p.int(1, s) for s in shape]
        n = p.int(1, 3)
        return (f"RandSpatialCropSamplesd(keys={KEYS}, roi_size={roi}, num_samples={n}, random_size=False)" if dict_
                else f"RandSpatialCropSamples(roi_size={roi}, num_samples={n}, random_size=False)")
    children = [_leaf(p, nd, dict_) for _ in range(p.int(1, 3))]
    extra = f", num_transforms={p.int(0, len(children))}" if kind == "SomeOf" else ""
    return f"{kind}([{', '.join(children)}]{extra})"


def _samples(out):
    return out if isinstance(out, list) else [out]


def _tensors(sample, dict_):
    return [sample[k] for k in KEYS] if dict_ else [sample]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    nd = p.pick([2, 3])
    shape = [p.int(2, 8 if nd == 2 else 5) for _ in range(nd)]
    shape[1] = shape[0]  # Rotate90 turns the first two spatial axes; equal sizes keep crop sizes valid
    dict_ = p.bool()
    stages = []
    for _ in range(p.int(1, 3)):
        stages.append(_stage(p, nd, shape, dict_, not any("Samples" in s for s in stages)))
    seed = p.int(0, 2**31 - 1)

    n = int(np.prod(shape))
    values = (np.random.default_rng(seed).permutation(n) + 1).astype(np.float32).reshape([1, *shape])
    pipeline = f"Compose([{', '.join(stages)}])"
    harness.note("image", f"1 channel, spatial shape {tuple(shape)}, values 1..{n} in random order"
                 + (f"; dict with keys {KEYS}" if dict_ else ""))
    harness.note("pipeline", pipeline)
    names = sorted({s.split("(")[0] for s in stages} | {c.split("(")[0].strip("[ ") for s in stages
                                                       for c in s.split("[", 1)[-1].split("), ") if "(" in c})
    harness.code(
        f"values = (np.random.default_rng({seed}).permutation({n}) + 1).astype(np.float32).reshape({[1, *shape]})",
        "img = MetaTensor(torch.from_numpy(values))",
        f"t = {pipeline}",
        f"t.set_random_state({seed % 1000})",
        "out = t({'img': img, 'seg': img.clone()})" if dict_ else "out = t(img)",
        "inverted = t.inverse(out[0] if isinstance(out, list) else out)",
        imports=["import numpy as np", "import torch", "from monai.data import MetaTensor",
                 "from monai.transforms import Compose, " + ", ".join(sorted(set(names) - {"Compose"}))],
    )

    t = T.Compose([eval(s, vars(T)) for s in stages])
    t.set_random_state(seed % 1000)
    img = MetaTensor(torch.from_numpy(values.copy()))
    out = t({"img": img, "seg": img.clone()} if dict_ else img)

    multi = any("Samples" in s for s in stages)
    pos = {float(v): np.argwhere(values == v)[0][1:] for v in values.reshape(-1)}

    def check_restored(inv, what):
        for x in _tensors(inv, dict_):
            arr = x.as_tensor().numpy() if hasattr(x, "as_tensor") else np.asarray(x)
            if not multi:
                harness.check(arr.shape == values.shape, f"inverse() of {what} does not restore the input shape",
                              check="inverse shape", expected=values.shape, got=arr.shape)
            # Per-sample inverse after a multi-sample crop returns the patch (by design), with an affine that
            # places it in the original image; every voxel must be back at its original world position.
            aff = np.asarray(x.affine, dtype=np.float64) if hasattr(x, "affine") else np.eye(nd + 1)
            idx = np.argwhere(arr[0] != 0)
            world = idx @ aff[:nd, :nd].T + aff[:nd, -1]
            orig = np.array([pos[float(arr[0][tuple(i)])] for i in idx]).reshape(-1, nd)
            harness.check(np.allclose(world, orig, atol=1e-4), f"inverse() of {what} puts voxels in the wrong place",
                          check="inverse voxels", expected=values, got=arr,
                          why="Test-time augmentation and Invertd map predictions back onto the original image "
                              "with inverse(); misplaced voxels corrupt the final segmentation.")

    for i, sample in enumerate(_samples(out)):
        try:
            inv = t.inverse(sample)
        except Exception as e:  # noqa: BLE001
            root = e
            while root.__cause__ is not None:
                root = root.__cause__
            harness.check(False, "Compose.inverse() fails on one sample of a pipeline that mixes "
                                 f"{'/'.join(sorted({s.split('(')[0] for s in stages if s.split('(')[0] in ('OneOf', 'RandomOrder', 'SomeOf')}) or 'transforms')} "
                                 "with a multi-sample crop" if any("Samples" in s for s in stages)
                          else "Compose.inverse() fails on a pipeline that ran",
                          check="per-sample inverse" + (" (with multi-sample crop)" if any("Samples" in s for s in stages) else ""),
                          got=f"{type(root).__name__}: {str(root)[:300]}", priority=harness.MID,
                          why="Invertd and test-time augmentation invert each sample. A pipeline that runs but cannot "
                              "be inverted stops inference.")
        check_restored(inv, f"sample {i}")


if __name__ == "__main__":
    harness.run(test_one_input)
