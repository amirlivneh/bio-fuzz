#!/usr/bin/env python3
"""Fuzz MONAI's GridPatch: every patch must be the part of the image its recorded location says.

GridPatch splits an image into a grid of (possibly overlapping) patches, used for whole-slide
pathology images and patch-based training. Each input builds a 2D or 3D image with unique voxel
values and fuzzes ``patch_size``, ``offset``, ``overlap`` (any value in [0, 1), per axis or one for
all), ``num_patches``, ``sort_fn``, ``threshold`` and ``pad_mode``. Checks:

1. Every valid setting returns patches (no exception).
2. Each patch equals the image region at its recorded location (zero where it hangs over a padded
   edge), so a prediction stitched back by location lands where it came from.
3. Patch locations step by the documented stride, ``round(patch_size * (1 - overlap))`` (at least 1).
4. With padding, no offset, no ``num_patches`` and no threshold, the patches cover every voxel.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    from monai.transforms import GridPatch

import warnings  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    nd = p.pick([2, 3])
    shape = [p.int(1, 12 if nd == 2 else 7) for _ in range(nd)]
    patch = [p.int(1, s + 2) for s in shape]
    overlap = p.pick([0.0, 0.25, 0.5, 0.75, 0.875, 0.9, p.float(0.0, 0.99)])
    if p.bool():
        overlap = [p.pick([0.0, 0.5, 0.75, 0.875, p.float(0.0, 0.99)]) for _ in range(nd)]
    offset = [p.int(0, s - 1) for s in shape] if p.bool() else None
    num_patches = p.pick([None, p.int(1, 30)])
    sort_fn = p.pick([None, "min", "max"])
    threshold = p.pick([None, p.float(0, 200)])
    pad_mode = p.pick([None, "constant"])
    seed = p.int(0, 2**31 - 1)

    n = int(np.prod(shape))
    values = (np.random.default_rng(seed).permutation(n) + 1).astype(np.float32).reshape([1, *shape])
    kw = dict(patch_size=patch, offset=offset, num_patches=num_patches, overlap=overlap, sort_fn=sort_fn,
              threshold=threshold, pad_mode=pad_mode)
    call = "GridPatch(" + ", ".join(f"{k}={v!r}" for k, v in kw.items()) + ")"
    harness.note("image", f"1 channel, spatial shape {tuple(shape)}, values 1..{n} in random order")
    harness.note("transform", call)
    harness.code(
        f"img = torch.from_numpy((np.random.default_rng({seed}).permutation({n}) + 1).astype(np.float32).reshape({[1, *shape]}))",
        f"patches = {call}(img)",
        "print(patches.shape, patches.meta['location'])",
        imports=["import numpy as np", "import torch", "from monai.transforms import GridPatch"],
    )

    out = GridPatch(**kw)(torch.from_numpy(values.copy()))
    loc = np.asarray(out.meta["location"]).reshape(nd, -1) if hasattr(out, "meta") else None
    arr = out.as_tensor().numpy() if hasattr(out, "as_tensor") else np.asarray(out)
    fits = pad_mode is not None or all(pp <= s for pp, s in zip(patch, shape))  # else edge patches are cut short
    harness.check(arr.ndim == nd + 2 and (not fits or arr.shape[0] == 0 or list(arr.shape[2:]) == patch),
                  "GridPatch returns patches of the wrong size",
                  check="patch size", expected=f"(N, 1, {', '.join(map(str, patch))})", got=tuple(arr.shape))
    if loc is None or arr.shape[0] == 0:
        return
    harness.check(loc.shape[1] == arr.shape[0], "GridPatch records a different number of locations than patches",
                  check="one location per patch", expected=arr.shape[0], got=loc.shape[1])
    big = np.zeros([1] + [s + 2 * pp for s, pp in zip(shape, patch)], dtype=np.float32)  # zero margin
    big[(slice(None),) + tuple(slice(pp, pp + s) for s, pp in zip(shape, patch))] = values
    covered = np.zeros(shape, dtype=bool)
    for i in range(arr.shape[0]):
        start = loc[:, i]
        region = big[(slice(None),) + tuple(slice(pp + st, pp + st + n) for pp, st, n in zip(patch, start, arr.shape[2:]))]
        if num_patches is not None and not arr[i].any():
            continue  # num_patches beyond the available patches is filled with empty patches, as documented
        harness.check(region.shape == arr[i].shape and np.array_equal(region, arr[i]),
                      f"GridPatch patch {i} is not the image region at its recorded location {start.tolist()}",
                      check="patch matches its location", expected=region, got=arr[i],
                      why="Patch-based inference stitches predictions back by these locations; a mismatch puts "
                          "predictions on the wrong tissue.")
        covered[tuple(slice(max(st, 0), max(st + pp2, 0)) for st, pp2 in zip(start, patch))] = True
    ov = overlap if isinstance(overlap, list) else [overlap] * nd
    for ax in range(nd):
        steps = np.unique(np.diff(np.unique(loc[ax])))
        stride = max(1, int(round(patch[ax] * (1 - ov[ax]))))
        if num_patches is None and threshold is None and sort_fn is None and len(steps):
            harness.check(set(steps.tolist()) <= {stride}, f"GridPatch patches along axis {ax} are not {stride} apart",
                          check="patch stride", expected=stride, got=steps.tolist(), priority=harness.MID)
    if pad_mode is not None and offset is None and num_patches is None and threshold is None:
        harness.check(covered.all(), "GridPatch with padding leaves part of the image out of every patch",
                      check="patches cover the image", got=f"{int((~covered).sum())} of {covered.size} voxels uncovered",
                      why="Voxels in no patch get no prediction.")


if __name__ == "__main__":
    harness.run(test_one_input)
