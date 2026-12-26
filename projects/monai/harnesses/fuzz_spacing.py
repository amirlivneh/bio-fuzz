#!/usr/bin/env python3
"""Fuzz MONAI's Spacing (resampling to a new voxel size) for voxels placed off their world position.

Each input builds a 2D or 3D image with a random axis-aligned affine (axis order, flips, voxel
size, origin) whose values are a linear function of the world (scanner) coordinates. Spacing is
called with fuzzed ``pixdim`` (finer, coarser, unchanged, per axis), ``mode``, ``align_corners``,
``scale_extent`` and ``padding_mode``, on images with axes as small as one voxel. Checks:

1. Bilinear: every output voxel inside the input's extent has the value of the linear function at
   the world position the output affine gives it (linear interpolation of a linear function is
   exact), so the data is where the affine says.
2. Nearest: every output voxel inside the extent takes the value of an input voxel at most half a
   voxel away in world space.
3. The output voxel size is the requested ``pixdim``.
4. Spacingd gives the same result as Spacing.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    from monai.data import MetaTensor
    from monai.transforms import Spacing, Spacingd

import warnings  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)


def _affine(p, nd):
    perm = list(range(nd))
    for i in range(nd - 1, 0, -1):
        j = p.int(0, i)
        perm[i], perm[j] = perm[j], perm[i]
    a = np.zeros((nd + 1, nd + 1))
    a[nd, nd] = 1.0
    for col, row in enumerate(perm):
        a[row, col] = p.pick([-1.0, 1.0]) * p.pick([0.5, 1.0, 1.0, 2.0, 3.0])
    a[:nd, nd] = [p.int(-20, 20) + p.pick([0.0, 0.5]) for _ in range(nd)]
    return a


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    nd = p.pick([2, 3])
    shape = [max(p.pick([1, 2, p.int(1, 9)]), 3) for _ in range(nd)]  # a thinner axis has no inside to compare
    affine = _affine(p, nd)
    coef = np.array([p.pick([0.0, 1.0, -2.0, 10.0, p.float(-5, 5)]) for _ in range(nd)])
    bias = p.float(-10, 10)
    vox = np.abs(affine[:nd, :nd]).sum(0)  # voxel size along each array axis
    pixdim = [p.pick([float(v), float(v) * 2, float(v) / 2, 1.0, 3.0, 4.0, p.float(0.5, 5)]) for v in vox]
    mode = p.pick(["bilinear", "nearest"])
    align_corners = p.bool()
    scale_extent = p.bool()
    padding_mode = p.pick(["border", "zeros"])

    idx = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, nd).astype(np.float64)
    world_in = idx @ affine[:nd, :nd].T + affine[:nd, nd]
    values = (world_in @ coef + bias).reshape([1, *shape])
    kw = dict(pixdim=pixdim, mode=mode, align_corners=align_corners, scale_extent=scale_extent,
              padding_mode=padding_mode, dtype=torch.float64)
    call = "Spacing(" + ", ".join(f"{k}={v!r}" for k, v in kw.items() if k != "dtype") + ", dtype=torch.float64)"
    harness.note("image", f"spatial shape {tuple(shape)}, value = {coef.tolist()} . world + {bias!r}")
    harness.note("affine", np.array2string(affine, separator=", ").replace("\n", ""))
    harness.note("transform", call)
    harness.code(
        f"affine = np.array({affine.tolist()})",
        f"idx = np.stack(np.meshgrid(*[np.arange(s) for s in {shape}], indexing='ij'), -1).reshape(-1, {nd})",
        f"world = idx @ affine[:{nd}, :{nd}].T + affine[:{nd}, {nd}]",
        f"img = MetaTensor(torch.tensor(world @ np.array({coef.tolist()}) + {bias!r}).reshape({[1, *shape]}), affine=torch.tensor(affine))",
        f"out = {call}(img)",
        f"A = out.affine.numpy()  # output voxel i is at world A[:{nd}, :{nd}] @ i + A[:{nd}, {nd}]",
        "print(out.shape, A)",
        imports=["import numpy as np", "import torch", "from monai.data import MetaTensor", "from monai.transforms import Spacing"],
    )

    img = MetaTensor(torch.from_numpy(values.copy()), affine=torch.from_numpy(affine))
    out = Spacing(**kw)(img)
    got = out.as_tensor().numpy()
    A = out.affine.numpy().astype(np.float64)
    out_vox = np.sqrt((A[:nd, :nd] ** 2).sum(0))
    harness.check(np.allclose(out_vox, pixdim, rtol=2e-3), "Spacing output voxel size differs from the requested pixdim",
                  check="output pixdim", expected=pixdim, got=out_vox.tolist(), priority=harness.MID)

    oidx = np.stack(np.meshgrid(*[np.arange(s) for s in got.shape[1:]], indexing="ij"), -1).reshape(-1, nd).astype(np.float64)
    world_out = oidx @ A[:nd, :nd].T + A[:nd, nd]
    # position of each output voxel in input voxel coordinates
    in_coord = np.linalg.solve(affine[:nd, :nd], (world_out - affine[:nd, nd]).T).T
    eps = 1e-6
    inside = np.all((in_coord >= -eps) & (in_coord <= np.array(shape) - 1 + eps), axis=1)
    if not inside.any() or (kw.get("align_corners") and 1 in got.shape[1:]):
        return  # the corners of a single voxel cannot be aligned with two corners
    g = got.reshape(-1)[inside]
    if mode == "bilinear":
        want = world_out[inside] @ coef + bias
        err = np.abs(g - want)
        tol = 1e-4 * max(1.0, float(np.abs(want).max()))
        if err.max() > tol:
            i = int(err.argmax())
            harness.check(False, f"{call} puts image values at a different world position than its output affine says",
                          check="value at world position (bilinear)",
                          expected=f"{want[i]:.6g} (the input's value at world {world_out[inside][i].round(4).tolist()}, "
                                   f"output index {oidx[inside][i].astype(int).tolist()})",
                          got=f"{g[i]:.6g}; {int((err > tol).sum())} of {int(inside.sum())} voxels inside the input differ",
                          why="Resampling to a common voxel size is the first step of most pipelines. If the data and "
                              "the affine disagree, a segmentation saved with this affine is overlaid on the wrong "
                              "anatomy, by whole voxels.")
    else:
        near = np.clip(np.rint(in_coord[inside]), 0, np.array(shape) - 1)
        dist = np.abs(near - in_coord[inside]).max(1)
        flat = values.reshape(-1)
        cand = flat[np.ravel_multi_index(near.astype(int).T, shape)]
        ok = np.isclose(g, cand, rtol=1e-6, atol=1e-6) | (dist > 0.5 - 1e-6)  # ties may round either way
        if not ok.all():
            i = int(np.argmin(ok))
            harness.check(False, f"{call} takes values from input voxels more than half a voxel away",
                          check="value at world position (nearest)",
                          expected=f"{cand[i]:.6g} (input voxel {near[i].astype(int).tolist()})", got=f"{g[i]:.6g}",
                          why="Nearest-neighbour resampling of label maps must keep each label where it was.")

    outd = Spacingd(keys="img", **kw)({"img": MetaTensor(torch.from_numpy(values.copy()), affine=torch.from_numpy(affine))})["img"]
    harness.check(np.allclose(outd.as_tensor().numpy(), got, equal_nan=True) and np.allclose(outd.affine.numpy(), A),
                  "Spacingd gives a different result than Spacing", check="dict vs array")


if __name__ == "__main__":
    harness.run(test_one_input)
