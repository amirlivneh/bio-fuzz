#!/usr/bin/env python3
"""Fuzz MONAI's image transforms and sliding window inference against TorchIO.

Both libraries get the same small 3-D image and affine. The settings are translated where the
libraries describe the same operation in another way; the code below says how.

1. ``Orientation`` vs ``ToOrientation``, ``BorderPad`` vs ``Pad``, ``SpatialCrop`` vs ``Crop`` and
   ``Flip`` vs ``Flip``: voxel values, and where the operation moves the grid also the affine.
2. ``Affine`` (rotation about one axis, one scale factor, a translation) vs ``Affine``. TorchIO's
   parameters map the input to the output, MONAI's map the output to the input.
3. ``GaussianSmooth(approx="sampled")`` vs ``Blur``, away from the border, and ``AdjustContrast`` on
   an image from 0 to 1 vs ``Gamma``.
4. ``AsDiscrete(to_onehot)`` vs ``OneHot``, ``MapLabelValue`` vs ``RemapLabels`` and
   ``KeepLargestConnectedComponent`` vs ``KeepLargestComponent``.
5. ``sliding_window_inference`` vs ``GridSampler`` and ``GridAggregator``, with a predictor whose
   output depends on the position in the patch, so that a misplaced or repeated patch shows.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    import monai.transforms as T
    from monai.data import MetaTensor
    from monai.inferers import sliding_window_inference

import itertools  # noqa: E402
import warnings  # noqa: E402

import torchio as tio  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

IMPORTS = ["import numpy as np", "import torch", "import torchio as tio", "import monai.transforms as T", "from monai.data import MetaTensor"]
WHY = "Other tools read the same scan and the same settings, and get another image."


def _image(p, lo=2, hi=9, top=100.0, oblique=False):
    """A random image as a MONAI tensor and as a TorchIO image, with one voxel size per axis."""
    shape = [p.int(1, 2), *[p.int(lo, hi) for _ in range(3)]]
    seed = p.int(0, 2**31 - 1)
    affine = np.eye(4)
    if oblique:
        order = p.pick(list(itertools.permutations(range(3))))
        affine[:3, :3] = np.diag([p.pick([1.0, -1.0]) * p.pick([1.0, 0.5, 2.0]) for _ in range(3)])[:, order]
        if p.bool():  # a small tilt, so that no axis lies exactly on a scanner axis
            c, s = np.cos(0.2), np.sin(0.2)
            affine[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ affine[:3, :3]
        affine[:3, 3] = [p.pick([0.0, 10.0, -7.5]) for _ in range(3)]
    img = np.random.default_rng(seed).uniform(0, top, shape).astype(np.float32)
    harness.note("image", f"shape {tuple(shape)} with channels first, random values from 0 to {top:g}")
    harness.note("affine", affine.tolist())
    harness.code(f"img = np.random.default_rng({seed}).uniform(0, {top}, {shape}).astype(np.float32); affine = np.array({affine.tolist()})",
                 "x, t = MetaTensor(torch.from_numpy(img.copy()), affine=torch.from_numpy(affine)), tio.ScalarImage(tensor=torch.from_numpy(img.copy()), affine=affine)",
                 imports=IMPORTS)
    return MetaTensor(torch.from_numpy(img.copy()), affine=torch.from_numpy(affine)), tio.ScalarImage(tensor=torch.from_numpy(img.copy()), affine=affine)


def _compare(name, x, t, monai_text, tio_text, tol=1e-4, inner=(...,), affine=True, gain=1.0):
    """Run ``T.<monai_text>(x)`` and ``tio.<tio_text>(t)`` and compare the voxels and the affines.

    ``gain``: a known factor between the results of the two libraries."""
    harness.note("MONAI", monai_text)
    harness.note("TorchIO", tio_text)
    harness.feature("transform", name)
    harness.code(f"a, b = T.{monai_text}(x), tio.{tio_text}(t)", "print(a, a.affine); print(b.data, b.affine)")
    scope = {"T": T, "tio": tio, "np": np}
    a, b = eval(f"T.{monai_text}", scope)(x), eval(f"tio.{tio_text}", scope)(t)
    got, want = a.as_tensor().numpy()[inner].astype(float), b.data.numpy()[inner].astype(float) * gain
    if want.size == 0:
        return
    harness.check(got.shape == want.shape and np.abs(got - want).max() <= tol, f"{name} gives other voxel values than TorchIO",
                  check=f"{name} vs TorchIO", expected=want, got=got, why=WHY)
    if affine:
        harness.check(np.allclose(a.affine.numpy(), b.affine, atol=1e-4), f"{name} gives the same voxels as TorchIO but another affine",
                      check=f"{name} affine vs TorchIO", expected=b.affine, got=a.affine.numpy(), why="The affine places the image in the scanner's space.")


def grid(p):
    x, t = _image(p, oblique=True)
    side = list(x.shape[1:])
    kind = p.pick(["Orientation", "BorderPad", "SpatialCrop", "Flip"])
    if kind == "Orientation":
        code = "".join(p.pick(pair) for pair in p.pick(list(itertools.permutations(["LR", "PA", "IS"]))))
        _compare(kind, x, t, f"Orientation(axcodes={code!r}, labels=(('L', 'R'), ('P', 'A'), ('I', 'S')))", f"ToOrientation({code!r})")
    elif kind == "BorderPad":
        mode = harness.setting("mode", p.pick(["constant", "edge", "reflect", "symmetric", "wrap"]), "constant")
        # A reflection cannot be wider than the image without its edge.
        width = [p.int(0, 4 if mode in ("constant", "edge") else s - 1) for s in side for _ in range(2)]
        value = p.pick([0, 7.5]) if mode == "constant" else None
        extra = f", value={value}" if value else ""
        _compare(f"BorderPad ({mode})", x, t, f"BorderPad(spatial_border={width}, mode={mode!r}{extra})", f"Pad({tuple(width)}, padding_mode={value if mode == 'constant' else mode!r})")
    elif kind == "SpatialCrop":
        start = [p.int(0, s - 1) for s in side]
        end = [p.int(a + 1, s) for a, s in zip(start, side)]
        cut = tuple(v for a, e, s in zip(start, end, side) for v in (a, s - e))
        _compare(kind, x, t, f"SpatialCrop(roi_start={start}, roi_end={end})", f"Crop({cut})")
    else:
        axes = [a for a in range(3) if p.bool()] or [p.int(0, 2)]
        # TorchIO's Flip leaves the affine as it is on purpose: it mirrors the content.
        _compare(kind, x, t, f"Flip(spatial_axis={axes})", f"Flip(axes={tuple(axes)})", affine=False)


def affine(p):
    x, t = _image(p, 3, 10)
    axis, scale = p.int(0, 2), p.pick([1.0, 0.8, 1.25, 2.0])
    degrees = [0.0, 0.0, 0.0]
    degrees[axis] = p.pick([0.0, 90.0, 20.0, p.float(-180, 180)])
    shift = [p.pick([0.0, 1.0, p.float(-3, 3)]) for _ in range(3)]
    mode = harness.setting("mode", p.pick(["bilinear", "nearest"]), "bilinear")
    rotate = [float(-np.radians(d)) for d in degrees]
    # Output voxels whose source lies between input voxels; the libraries fill the rest differently.
    side = np.array(x.shape[1:])
    r, (i, j) = np.eye(3), [(1, 2), (2, 0), (0, 1)][axis]
    r[i, i] = r[j, j] = np.cos(rotate[axis])
    r[i, j], r[j, i] = -np.sin(rotate[axis]), np.sin(rotate[axis])
    idx = np.stack(np.meshgrid(*[np.arange(s) for s in side], indexing="ij"), -1) - (side - 1) / 2
    pos = (idx / scale - shift) @ r.T + (side - 1) / 2
    inside = ((pos >= 1e-3) & (pos <= side - 1 - 1e-3)).all(-1)
    if mode == "nearest":
        inside &= (np.abs(pos - np.floor(pos) - 0.5) > 1e-3).all(-1)
    _compare(f"Affine ({mode})", x, t, f"Affine(rotate_params={rotate}, scale_params={[1 / scale] * 3}, translate_params={[-s for s in shift]}, mode={mode!r}, dtype=np.float64, image_only=True)",
             f"Affine(scales={scale}, degrees={tuple(degrees)}, translation={tuple(shift)}, image_interpolation={'linear' if mode == 'bilinear' else 'nearest'!r})",
             tol=0.05, inner=(slice(None), inside), affine=False)


def intensity(p):
    if p.bool():
        x, t = _image(p, 3, 16, oblique=False)
        sigma = [p.pick([0.5, 1.0, 0.3, 0.8]) for _ in range(3)]
        reach = [int(4 * s + 0.5) for s in sigma]  # both cut the kernel off at 4 standard deviations
        inner = (slice(None), *[slice(r, n - r) if n > 2 * r else slice(0, 0) for r, n in zip(reach, x.shape[1:])])
        # MONAI samples the density and does not normalize it (documented), so narrow kernels add up to more than 1.
        gain = np.prod([np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2).sum() / (s * np.sqrt(2 * np.pi)) for s, r in zip(sigma, reach)])
        harness.code(f"gain = {gain}  # sum of MONAI's kernel, which is not normalized: compare a with gain * b.data")
        _compare("GaussianSmooth", x, t, f"GaussianSmooth(sigma={sigma}, approx='sampled')", f"Blur({tuple(sigma)})", tol=0.02, inner=inner, gain=gain)
        return
    x, t = _image(p, top=1.0)
    x[0, 0, 0, 0], x[0, 0, 0, 1] = 0.0, 1.0  # MONAI scales by the range of the image, TorchIO does not
    t.data[0, 0, 0, 0], t.data[0, 0, 0, 1] = 0.0, 1.0
    harness.code("x[0, 0, 0, 0] = 0; x[0, 0, 0, 1] = 1; t.data[0, 0, 0, 0] = 0; t.data[0, 0, 0, 1] = 1")
    gamma = p.pick([0.5, 2.0, 1.0, p.float(0.2, 4)])
    _compare("AdjustContrast", x, t, f"AdjustContrast(gamma={gamma})", f"Gamma({gamma})", tol=1e-3)


def labels(p):
    side, k, seed = [p.int(1, 8) for _ in range(3)], p.int(2, 6), p.int(0, 2**31 - 1)
    dense = p.pick([0.5, 0.3, 0.9])
    make = f"rng = np.random.default_rng({seed}); m = np.where(rng.random({side}) < {dense}, rng.integers(1, {k}, {side}), 0)[None]"
    scope = {"np": np}
    exec(make, scope)
    m = scope["m"]
    kind = p.pick(["AsDiscrete", "MapLabelValue", "KeepLargestConnectedComponent"])
    if kind == "KeepLargestConnectedComponent":
        from scipy import ndimage

        m = (m > 0).astype(int)
        make += "; m = (m > 0).astype(int)"
        sizes = np.sort(np.bincount(ndimage.label(m[0])[0].ravel())[1:])
        if len(sizes) == 0 or (len(sizes) > 1 and sizes[-1] == sizes[-2]):
            return  # nothing to keep, or two largest components
    harness.note("labels", f"{side} voxels, values {np.unique(m).tolist()}")
    harness.code(make, "x, t = MetaTensor(torch.from_numpy(m)), tio.LabelMap(tensor=torch.from_numpy(m))", imports=IMPORTS)
    x, t = MetaTensor(torch.from_numpy(m.copy())), tio.LabelMap(tensor=torch.from_numpy(m.copy()))
    if kind == "AsDiscrete":
        _compare(kind, x, t, f"AsDiscrete(to_onehot={k})", f"OneHot(num_classes={k})")
    elif kind == "MapLabelValue":
        old = [v for v in range(k) if p.bool()] or [1]
        new = [p.int(0, k + 1) for _ in old]  # may swap or merge labels
        _compare(kind, x, t, f"MapLabelValue(orig_labels={old}, target_labels={new})", f"RemapLabels({dict(zip(old, new))})")
    else:
        _compare(kind, x, t, "KeepLargestConnectedComponent(applied_labels=[1], connectivity=1)", "KeepLargestComponent()")


def windows(p):
    x, t = _image(p, 2, 10)
    side = list(x.shape[1:])
    roi = [p.int(1, s) for s in side]
    shared = [2 * p.int(0, (r - 1) // 2) for r in roi]  # TorchIO takes the overlap in voxels, and only even ones
    overlap = [max(0.0, (o - 0.01) / r) for o, r in zip(shared, roi)]  # just below, so that rounding cannot change the step
    batch = p.int(1, 5)
    buffer = harness.setting("buffer_steps", p.pick([None, 1, 2, 3]), None)
    dim = harness.setting("buffer_dim", p.pick([-1, 0, 1]), -1) if buffer else -1
    ramp = torch.arange(float(np.prod(roi))).reshape(roi) / np.prod(roi)
    predictor = lambda w: torch.cat([w * (1 + ramp), w + 100 * ramp], 1)  # noqa: E731
    harness.note("windows", f"roi_size={roi}, overlap of {shared} voxels, sw_batch_size={batch}, buffer_steps={buffer}, buffer_dim={dim}")
    harness.code(f"ramp = torch.arange(float(np.prod({roi}))).reshape({roi}) / np.prod({roi})", "predictor = lambda w: torch.cat([w * (1 + ramp), w + 100 * ramp], 1)",
                 f"print(sliding_window_inference(x[None], {roi}, {batch}, predictor, overlap={overlap}, buffer_steps={buffer}, buffer_dim={dim})[0])",
                 f"sampler = tio.GridSampler(tio.Subject(i=t), {roi}, {shared}); agg = tio.GridAggregator(sampler, 'average')",
                 "for patch in sampler: agg.add_batch(predictor(patch['i'].data[None]), patch[tio.LOCATION][None])",
                 "print(agg.get_output_tensor())", imports=["from monai.inferers import sliding_window_inference"])
    got = sliding_window_inference(x[None], roi, batch, predictor, overlap=overlap, buffer_steps=buffer, buffer_dim=dim)[0].as_tensor().numpy()
    sampler = tio.GridSampler(tio.Subject(i=t), roi, shared)
    agg = tio.GridAggregator(sampler, "average")
    for patch in sampler:
        agg.add_batch(predictor(patch["i"].data[None]), torch.as_tensor(patch[tio.LOCATION])[None])
    want = agg.get_output_tensor().numpy()
    harness.check(got.shape == want.shape and np.abs(got - want).max() <= 1e-2, "sliding_window_inference gives another result than TorchIO's grid sampler with the same patches",
                  check=f"sliding window vs TorchIO{' (buffered)' if buffer else ''}", expected=want, got=got,
                  why="Every prediction for a whole scan goes through this function.")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick([grid, grid, affine, intensity, labels, windows])
    harness.feature("function", fn.__name__)
    fn(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(6))
