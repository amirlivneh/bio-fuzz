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
5. ``RandGridPatch`` draws its offset between ``min_offset`` and ``max_offset``, gives the same patches
   for the same seed, and with ``sort_fn="random"`` returns ``num_patches`` different patches. The
   dictionary forms ``GridPatchd`` and ``RandGridPatchd`` return what the array forms return.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    from monai.transforms import GridPatch, GridPatchd, RandGridPatch, RandGridPatchd

import warnings  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    nd = p.pick([2, 3])
    shape = [max(p.int(1, 12 if nd == 2 else 7), 2) for _ in range(nd)]
    patch = [p.int(1, s + 2) for s in shape]
    overlap = p.pick([0.0, 0.25, 0.5, 0.75, 0.875, 0.9, p.float(0.0, 0.99)])
    if p.bool():
        overlap = [p.pick([0.0, 0.5, 0.75, 0.875, p.float(0.0, 0.99)]) for _ in range(nd)]
    if min(patch) == 1:
        overlap = 0.0  # patches of one voxel cannot overlap
    offset = [p.int(0, s - 1) for s in shape] if p.bool() else None
    if offset is not None:
        offset = [min(o, max(s - k, 0)) for o, s, k in zip(offset, shape, patch)]  # room for at least one patch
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

    variant = p.pick(["grid", "grid", "grid", "random", "random", "grid dictionary", "random dictionary"])
    harness.feature("variant", variant)
    if variant.startswith("random"):
        lo = [p.int(0, max(s - 1, 0)) for s in shape] if p.bool() else None
        hi = [p.int(l, s - 1) for l, s in zip(lo or [0] * nd, shape)] if lo is not None or p.bool() else None  # a minimum above the default maximum is a caller error
        if p.int(0, 3) == 0 and num_patches is not None:
            sort_fn = "random"
        offset = "drawn"  # the coverage check below needs a grid that starts at the corner
        rkw = dict(patch_size=patch, min_offset=lo, max_offset=hi, num_patches=num_patches, overlap=overlap, sort_fn=sort_fn, threshold=threshold, pad_mode=pad_mode)
        call = "RandGridPatch(" + ", ".join(f"{k}={v!r}" for k, v in rkw.items()) + f").set_random_state({seed % 1000})"
        harness.note("random transform", call)
        harness.code(f"patches = {call}(img)", "print(patches.shape, patches.meta['location'])", imports=["from monai.transforms import RandGridPatch"])
        if variant == "random":
            transform = RandGridPatch(**rkw).set_random_state(seed % 1000)
            out = transform(torch.from_numpy(values.copy()))
            again = RandGridPatch(**rkw).set_random_state(seed % 1000)(torch.from_numpy(values.copy()))
            used = transform.offset
        else:
            transform = RandGridPatchd(keys="image", **rkw).set_random_state(seed % 1000)
            out = transform({"image": torch.from_numpy(values.copy()), "other": 5})["image"]
            again = RandGridPatchd(keys="image", **rkw).set_random_state(seed % 1000)({"image": torch.from_numpy(values.copy())})["image"]
            used = transform.patcher.offset
        harness.check(out.shape == again.shape and torch.equal(torch.as_tensor(out), torch.as_tensor(again)), "RandGridPatch gives other patches for the same seed",
                      check="random grid: same seed", expected=tuple(out.shape), got=tuple(again.shape))
        low = lo or [0] * nd
        high = hi or [s % pp for s, pp in zip(shape, patch)]
        harness.check(all(a <= o <= b for a, o, b in zip(low, used, high)), "RandGridPatch draws an offset outside min_offset to max_offset",
                      check="random grid: offset range", expected=(low, high), got=list(used))
        if sort_fn == "random":
            arr0 = out.as_tensor().numpy()
            filled = [a.tobytes() for a in arr0 if a.any()]
            harness.check(arr0.shape[0] <= num_patches and len(set(filled)) == len(filled), "RandGridPatch with sort_fn='random' returns a patch twice or more patches than asked",
                          check="random grid: random choice", expected=f"at most {num_patches} different patches", got=arr0.shape[0])
    elif variant == "grid dictionary":
        both = GridPatchd(keys=["image", "twin"], **kw)({"image": torch.from_numpy(values.copy()), "twin": torch.from_numpy(values.copy()), "other": 5})
        out = both["image"]
        plain = GridPatch(**kw)(torch.from_numpy(values.copy()))
        harness.check(torch.equal(torch.as_tensor(out), torch.as_tensor(plain)) and torch.equal(torch.as_tensor(both["twin"]), torch.as_tensor(plain)) and both["other"] == 5,
                      "GridPatchd returns other patches than GridPatch, or changes another entry", check="dictionary form equals array form", expected=tuple(plain.shape), got=tuple(out.shape))
    else:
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
