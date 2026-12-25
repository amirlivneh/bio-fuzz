#!/usr/bin/env python3
"""Fuzz MONAI's resampling, distance map and image filters against SimpleITK.

Each input builds a small 2-D or 3-D image of random values and runs one comparison. SimpleITK gets
the image in MONAI's axis order with unit spacing, and the geometry as an explicit transform, so
the RAS/LPS and axis-order conventions of the two libraries play no part.

1. Resampling (``SpatialResample``, ``ResampleToMatch``, ``Spacing``, ``Rotate``, ``Zoom``,
   ``Resize``, ``Affine``) of an image with an oblique affine: the affine that MONAI attaches to the
   output says where each output voxel lies, so ``sitk.Resample`` onto that grid must give the same
   values. Only output voxels between input voxels are compared, because the libraries extrapolate
   differently at the border, and nearest-neighbor ties are left out.
2. ``DistanceTransformEDT`` (with ``sampling``) vs ``SignedMaurerDistanceMap``.
3. ``GaussianSmooth(approx="scalespace")`` vs ``DiscreteGaussian``, which uses the same discrete
   kernel; ``MedianSmooth`` vs ``Median``. Voxels whose window leaves the image are not compared.
4. ``erode`` and ``dilate`` vs ``BinaryErode`` and ``BinaryDilate`` with a box; ``LabelToContour`` vs
   ``BinaryContour``.
5. ``Warp`` (a displacement field in voxels) vs ``DisplacementFieldTransform``.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    import monai.transforms as T
    from monai.data import MetaTensor
    from monai.networks.blocks import Warp
    from monai.transforms.utils_morphological_ops import dilate, erode

import warnings  # noqa: E402

import SimpleITK as sitk  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

SETUP = '''def to_sitk(a, kind=float):  # MONAI's axis order, unit spacing
    return sitk.GetImageFromArray(np.asarray(a).astype(kind).T)'''


def to_sitk(a, kind=np.float64):
    return sitk.GetImageFromArray(np.ascontiguousarray(np.asarray(a).astype(kind).T))


def from_sitk(image):
    return sitk.GetArrayFromImage(image).T


def _image(p, nd, lo=3, hi=12):
    shape = [p.int(lo, hi) for _ in range(nd)]
    seed = p.int(0, 2**31 - 1)
    img = np.random.default_rng(seed).uniform(0, 100, shape)
    harness.note("image", f"spatial shape {tuple(shape)}, random values from 0 to 100")
    harness.code(f"img = np.random.default_rng({seed}).uniform(0, 100, {shape})",
                 imports=["import numpy as np", "import torch", "import SimpleITK as sitk", "import monai.transforms as T"])
    return img, shape


def _rotation(p, nd):
    a = [p.pick([0.0, 90.0, 180.0, 30.0, p.float(-180, 180)]) * np.pi / 180 for _ in range(3 if nd == 3 else 1)]
    r = np.eye(nd)
    for (i, j), t in zip([(0, 1), (0, 2), (1, 2)], a):
        step = np.eye(nd)
        step[i, i] = step[j, j] = np.cos(t)
        step[i, j], step[j, i] = -np.sin(t), np.sin(t)
        r = r @ step
    return r


def _affine(p, nd):
    """An oblique affine: rotation, flips, voxel sizes and origin."""
    a = np.eye(nd + 1)
    a[:nd, :nd] = _rotation(p, nd) @ np.diag([p.pick([1.0, -1.0]) * p.pick([1.0, 0.5, 2.0, 1.3]) for _ in range(nd)])
    a[:nd, nd] = [p.pick([0.0, 10.0, -7.5]) for _ in range(nd)]
    return a


def itk_resample(img, matrix, shape, nearest):
    """Sample ``img`` at index ``matrix @ (i, 1)`` for each output index ``i``."""
    nd = img.ndim
    tf = sitk.AffineTransform(nd)
    tf.SetMatrix(matrix[:nd, :nd].ravel().tolist())
    tf.SetTranslation(matrix[:nd, nd].tolist())
    out = sitk.Resample(to_sitk(img), [int(s) for s in shape], tf, sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear,
                        [0.0] * nd, [1.0] * nd, np.eye(nd).ravel().tolist(), 0.0, sitk.sitkFloat64)
    return from_sitk(out)


def resampling(p):
    nd = p.pick([3, 2])
    img, shape = _image(p, nd)
    affine = _affine(p, nd)
    mode = harness.setting("mode", p.pick(["bilinear", "nearest"]), "bilinear")
    align = harness.setting("align_corners", p.bool(), False)
    linear = "trilinear" if nd == 3 else "bilinear"
    interp = dict(mode="nearest-exact") if mode == "nearest" else dict(mode=linear, align_corners=align)
    grid = dict(mode=mode, align_corners=align, padding_mode=p.pick(["border", "zeros"]))
    kind = p.pick(["SpatialResample", "ResampleToMatch", "Spacing", "Rotate", "Zoom", "Resize", "Affine"])
    x = MetaTensor(torch.from_numpy(img[None].copy()), affine=torch.from_numpy(affine))
    harness.code(f"affine = np.array({affine.tolist()})", "x = MetaTensor(torch.from_numpy(img[None]), affine=torch.from_numpy(affine))",
                 imports=["from monai.data import MetaTensor"])
    if kind in ("SpatialResample", "ResampleToMatch"):
        dst = _affine(p, nd)
        size = [p.int(1, 12) for _ in range(nd)]
        # Put the middle of the new grid at the middle of the image, so that they overlap.
        mid = affine[:nd, :nd] @ ((np.array(shape) - 1) / 2) + affine[:nd, nd]
        dst[:nd, nd] = mid - dst[:nd, :nd] @ ((np.array(size) - 1) / 2) + p.pick([0.0, 0.3])
        harness.code(f"dst = np.array({dst.tolist()})")
        if kind == "SpatialResample":
            text = f"T.SpatialResample(dtype=np.float64, **{grid!r})(x, dst_affine=torch.from_numpy(dst), spatial_size={size})"
            run = lambda: T.SpatialResample(dtype=np.float64, **grid)(x, dst_affine=torch.from_numpy(dst), spatial_size=size)  # noqa: E731
        else:
            text = f"T.ResampleToMatch(dtype=np.float64, **{grid!r})(x, img_dst=MetaTensor(torch.zeros({[1, *size]}), affine=torch.from_numpy(dst)))"
            run = lambda: T.ResampleToMatch(dtype=np.float64, **grid)(x, img_dst=MetaTensor(torch.zeros([1, *size]), affine=torch.from_numpy(dst)))  # noqa: E731
    else:
        if kind == "Spacing":
            kw = dict(pixdim=[p.pick([1.0, 0.7, 2.0]) for _ in range(nd)], diagonal=p.bool(), scale_extent=p.bool(), **grid)
        elif kind == "Rotate":
            angle = [p.pick([0.0, 0.5, np.pi / 2, p.float(-3.2, 3.2)]) for _ in range(nd)] if nd == 3 else p.pick([0.5, np.pi / 2, p.float(-3.2, 3.2)])
            kw = dict(angle=angle, keep_size=p.bool(), **grid)
        elif kind == "Zoom":
            kw = dict(zoom=[p.pick([1.0, 0.7, 1.5, 2.0]) for _ in range(nd)], keep_size=p.bool(), **interp)
        elif kind == "Resize":
            kw = dict(spatial_size=[p.int(1, 14) for _ in range(nd)], **interp)
        else:
            few = lambda lo, hi, n: [p.pick([0.0, p.float(lo, hi)]) for _ in range(n)]  # noqa: E731
            kw = dict(rotate_params=few(-1.5, 1.5, nd if nd == 3 else 1), shear_params=few(-0.4, 0.4, nd * (nd - 1)), translate_params=few(-3, 3, nd),
                      scale_params=[p.pick([1.0, 0.8, 1.4]) for _ in range(nd)], **grid)
            if p.bool():
                kw["spatial_size"] = [p.int(2, 14) for _ in range(nd)]
            kw["image_only"] = True
        kw["dtype"] = np.float64
        text = f"T.{kind}(" + ", ".join(f"{k}={'np.float64' if k == 'dtype' else repr(v)}" for k, v in kw.items()) + ")(x)"
        run = lambda: getattr(T, kind)(**kw)(x)  # noqa: E731
    harness.note("transform", text)
    harness.note("affine", np.array2string(affine, separator=", ").replace("\n", ""))
    harness.feature("transform", kind)
    harness.code(f"out = {text}", SETUP, "M = np.linalg.inv(affine) @ out.affine.numpy()  # output index -> input index",
                 f"t = sitk.AffineTransform({nd}); t.SetMatrix(M[:{nd}, :{nd}].ravel().tolist()); t.SetTranslation(M[:{nd}, {nd}].tolist())",
                 f"ref = sitk.Resample(to_sitk(img), list(out.shape[1:]), t, sitk.{'sitkNearestNeighbor' if mode == 'nearest' else 'sitkLinear'}, [0.0] * {nd}, [1.0] * {nd}, np.eye({nd}).ravel().tolist())",
                 "print(out[0].numpy()); print(sitk.GetArrayFromImage(ref).T)  # equal wherever the grid lies inside the image")
    out = run()
    got = out.as_tensor().numpy()[0].astype(np.float64)
    M = np.linalg.solve(affine, out.affine.numpy().astype(np.float64))
    idx = np.stack(np.meshgrid(*[np.arange(s) for s in got.shape], indexing="ij"), -1).reshape(-1, nd)
    pos = idx @ M[:nd, :nd].T + M[:nd, nd]
    inside = ((pos >= 1e-4) & (pos <= np.array(shape) - 1 - 1e-4)).all(1)
    if mode == "nearest":
        inside &= (np.abs(pos - np.floor(pos) - 0.5) > 1e-3).all(1)
    inside = inside.reshape(got.shape)
    if not inside.any():
        return
    want = itk_resample(img, M, got.shape, mode == "nearest")
    shown = np.where(inside, want, np.nan), np.where(inside, got, np.nan)
    corner = " with align_corners=True" if align and not (kind in ("Zoom", "Resize") and mode == "nearest") else ""
    if corner and 1 in got.shape:
        corner += " and an output one voxel thick"
    harness.check(np.abs(want - got)[inside].max() <= 0.05, f"{kind}{corner} gives other voxel values than SimpleITK on the grid that the output affine describes",
                  check="one-voxel output with align_corners=True vs SimpleITK" if "thick" in corner else f"{kind} vs SimpleITK{corner}", expected=shown[0], got=shown[1], priority=harness.MID if corner else harness.HIGH,
                  why="The affine places the image in the scanner's space. If data and affine disagree, a segmentation saved with this affine lies on the wrong anatomy.")


def _mask(p, shape, seed):
    kind = p.pick(["random", "box", "sparse"])
    rng = np.random.default_rng(seed)
    if kind == "box":
        m = np.zeros(shape, bool)
        lo = [p.int(0, s - 1) for s in shape]
        m[tuple(slice(a, p.int(a + 1, s)) for a, s in zip(lo, shape))] = True
        return m
    return rng.random(shape) < (0.75 if kind == "random" else 0.1)


def masks(p):
    nd = p.pick([2, 3])
    shape = [p.int(3, 14 if nd == 2 else 9) for _ in range(nd)]
    m = _mask(p, shape, p.int(0, 2**31 - 1))
    harness.note("mask", f"shape {tuple(shape)}, {int(m.sum())} voxels on")
    harness.code(f"m = np.array({m.astype(int).tolist()}, dtype=np.float32)", SETUP,
                 imports=["import numpy as np", "import torch", "import SimpleITK as sitk", "import monai.transforms as T"])
    fn = p.pick(["distance", "erode", "dilate", "contour"])
    harness.feature("mask function", fn)
    x = torch.from_numpy(m[None].astype(np.float32))
    if fn == "distance":
        if m.all():
            return  # no background to measure the distance to
        sampling = harness.setting("sampling", p.pick([None, [p.pick([1.0, 0.5, 2.5]) for _ in range(nd)]]), None)
        harness.note("DistanceTransformEDT", f"sampling={sampling}")
        harness.code(f"print(T.DistanceTransformEDT(sampling={sampling})(torch.from_numpy(m[None]))[0])", f"bg = to_sitk(m == 0, np.uint8); bg.SetSpacing({sampling or [1.0] * nd})",
                     "print(sitk.GetArrayFromImage(sitk.SignedMaurerDistanceMap(bg, squaredDistance=False, useImageSpacing=True)).T.clip(0))")
        got = np.asarray(T.DistanceTransformEDT(sampling=sampling)(x))[0]
        bg = to_sitk(~m, np.uint8)
        bg.SetSpacing(sampling or [1.0] * nd)
        want = np.clip(from_sitk(sitk.SignedMaurerDistanceMap(bg, insideIsPositive=False, squaredDistance=False, useImageSpacing=True)), 0, None)
        harness.check(np.allclose(got, want, atol=1e-3), "DistanceTransformEDT differs from SimpleITK's distance map", check="distance transform vs SimpleITK",
                      expected=want, got=got, why="Distance maps weight boundary losses and guide interactive segmentation.")
        return
    if fn == "contour":
        harness.code("print(T.LabelToContour()(torch.from_numpy(m[None]))[0])", "print(sitk.GetArrayFromImage(sitk.BinaryContour(to_sitk(m, np.uint8), fullyConnected=True)).T)")
        got = np.asarray(T.LabelToContour()(x))[0]
        want = from_sitk(sitk.BinaryContour(to_sitk(m, np.uint8), True))
        inner = tuple(slice(1, -1) for _ in shape)  # at the border the libraries treat the outside differently
        harness.check(np.array_equal(got[inner], want[inner]), "LabelToContour marks other voxels than SimpleITK's BinaryContour", check="contour vs SimpleITK",
                      expected=want, got=got)
        return
    size = p.pick([3, 5, 1, [p.pick([1, 3, 5]) for _ in range(nd)]])
    radius = [s // 2 for s in (size if isinstance(size, list) else [size] * nd)]
    call = erode if fn == "erode" else dilate
    harness.note(fn, f"filter_size={size}")
    harness.code(f"print({fn}(torch.from_numpy(m[None, None]), filter_size={size})[0, 0])",
                 f"print(sitk.GetArrayFromImage(sitk.Binary{fn.capitalize()}(to_sitk(m, np.uint8), {radius}, sitk.sitkBox)).T)",
                 imports=[f"from monai.transforms.utils_morphological_ops import {fn}"])
    try:
        got = call(x[None], filter_size=size)[0, 0].numpy()
    except RuntimeError as e:
        got = np.array(f"RuntimeError: {str(e)[:120]}")
    # Both libraries treat the outside as foreground for an erosion and as background for a dilation.
    itk = to_sitk(m, np.uint8)
    want = from_sitk(sitk.BinaryErode(itk, radius, sitk.sitkBox, 0.0, 1.0, True) if fn == "erode" else sitk.BinaryDilate(itk, radius, sitk.sitkBox, 0.0, 1.0, False))
    harness.check(np.array_equal(got, want), f"{fn} differs from SimpleITK's Binary{fn.capitalize()} with a box of the same size", check="erode or dilate with a filter size per axis vs SimpleITK" if len(set(radius)) > 1 else f"{fn} vs SimpleITK",
                  expected=want, got=got)


def smoothing(p):
    nd = p.pick([2, 3])
    img, shape = _image(p, nd, 5, 24 if nd == 2 else 14)
    x = torch.from_numpy(img[None].astype(np.float32))
    harness.code("x = torch.from_numpy(img[None].astype(np.float32))", SETUP)
    if p.bool():
        radius = p.pick([1, 2, [p.int(0, 2) for _ in range(nd)]])
        radii = radius if isinstance(radius, list) else [radius] * nd
        text, name, tol = f"MedianSmooth(radius={radius})", "Median", 1e-3
        got = np.asarray(T.MedianSmooth(radius)(x))[0]
        want = from_sitk(sitk.Median(to_sitk(img, np.float32), radii))
        ref = f"sitk.Median(to_sitk(img, np.float32), {radii})"
    else:
        sigma = [p.pick([0.5, 1.0, 0.7, 1.5]) for _ in range(nd)]
        # MONAI cuts the kernel off at 4 standard deviations; ITK at a given error.
        radii = [int(max(s * 4.0, 0.5) + 0.5) for s in sigma]
        text, name, tol = f"GaussianSmooth(sigma={sigma}, approx='scalespace')", "DiscreteGaussian", 0.2
        got = np.asarray(T.GaussianSmooth(sigma=sigma, approx="scalespace")(x))[0]
        want = from_sitk(sitk.DiscreteGaussian(to_sitk(img), [s * s for s in sigma], 64, 1e-4, False))
        ref = f"sitk.DiscreteGaussian(to_sitk(img), {[s * s for s in sigma]}, 64, 1e-4, False)"
    harness.note("filter", text)
    harness.feature("filter", name)
    harness.code(f"print(T.{text}(x)[0])", f"print(sitk.GetArrayFromImage({ref}).T)")
    inner = tuple(slice(r, s - r) for r, s in zip(radii, shape))
    if got[inner].size == 0:
        return
    harness.check(np.abs(got - want)[inner].max() <= tol, f"{text.split('(')[0]} gives other values than SimpleITK's {name}, away from the border",
                  check=f"{name} vs SimpleITK", expected=want[inner], got=got[inner], why="Smoothing prepares images for every model that was trained on smoothed data.")


def warp(p):
    nd = p.pick([3, 2])
    img, shape = _image(p, nd, 2, 10)
    seed, scale, mode = p.int(0, 2**31 - 1), p.pick([0.5, 2.0, 0.0]), harness.setting("mode", p.pick(["bilinear", "nearest"]), "bilinear")
    ddf = np.random.default_rng(seed).normal(scale=scale, size=[nd, *shape])
    pad = p.pick(["border", "zeros"])
    interp = "sitkLinear" if mode == "bilinear" else "sitkNearestNeighbor"
    harness.note("Warp", f"mode={mode!r}, padding_mode={pad!r}, displacements with standard deviation {scale} voxels")
    harness.code(SETUP, f"ddf = np.random.default_rng({seed}).normal(scale={scale}, size={[nd, *shape]})",
                 f"print(Warp(mode={mode!r}, padding_mode={pad!r})(torch.from_numpy(img[None, None]), torch.from_numpy(ddf[None]))[0, 0])",
                 "field = sitk.GetImageFromArray(np.moveaxis(ddf, 0, -1).transpose(*range(ddf.ndim - 2, -1, -1), ddf.ndim - 1), isVector=True)",
                 f"image = to_sitk(img); print(sitk.GetArrayFromImage(sitk.Resample(image, image, sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64)), sitk.{interp})).T)",
                 imports=["from monai.networks.blocks import Warp"])
    got = Warp(mode=mode, padding_mode=pad)(torch.from_numpy(img[None, None]), torch.from_numpy(ddf[None]))[0, 0].numpy()
    axes = (*range(nd - 1, -1, -1), nd)
    field = sitk.GetImageFromArray(np.ascontiguousarray(np.moveaxis(ddf, 0, -1).transpose(axes)), isVector=True)
    image = to_sitk(img)
    want = from_sitk(sitk.Resample(image, image, sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64)), getattr(sitk, interp), 0.0))
    pos = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")) + ddf
    ends = np.array(shape).reshape(-1, *[1] * nd) - 1
    inside = ((pos >= 0) & (pos <= ends)).all(0)
    if mode == "nearest":
        inside &= (np.abs(pos - np.floor(pos) - 0.5) > 1e-3).all(0)
    if inside.any():
        harness.check(np.abs(got - want)[inside].max() <= 0.05, "Warp gives other values than SimpleITK for the same displacement field",
                      check="Warp vs SimpleITK", expected=np.where(inside, want, np.nan), got=np.where(inside, got, np.nan),
                      why="Registration networks learn their displacements through this layer.")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick([resampling, resampling, masks, smoothing, warp])
    harness.feature("function", fn.__name__)
    fn(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(5))
