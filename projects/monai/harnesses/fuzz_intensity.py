#!/usr/bin/env python3
"""Fuzz MONAI's intensity transforms against NumPy implementations of their documented formulas.

Each input builds a small image (shape, dtype and value distribution are fuzzed, including
constant images, plateaus, zeros and large magnitudes), picks one transform and its settings
(ranges, clipping, ``nonzero``, ``channel_wise``, percentiles, thresholds...), and checks:

1. The result matches an independent float64 NumPy implementation of the formula in MONAI's
   docstring.
2. NumPy and torch inputs give the same result.
3. The dictionary version gives the same result as the array version.
4. The input is not modified in place.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    import monai.transforms as T

import warnings  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

DTYPES = {"float32": np.float32, "float64": np.float64}


def ref_scale_intensity(x, minv, maxv, factor, channel_wise):
    def one(a):
        if minv is None or maxv is None:
            return a * (1 + factor)
        lo, hi = a.min(), a.max()
        if hi - lo == 0:
            return a * minv if minv is not None else a
        return (a - lo) / (hi - lo) * (maxv - minv) + minv

    if channel_wise:
        return np.stack([one(c) for c in x])
    return one(x)


def ref_scale_intensity_range(x, a_min, a_max, b_min, b_max, clip):
    if a_max - a_min == 0.0:
        out = x - a_min
        return out + b_min if b_min is not None else out
    out = (x - a_min) / (a_max - a_min)
    if b_min is not None and b_max is not None:
        out = out * (b_max - b_min) + b_min
    if clip:
        out = np.clip(out, b_min, b_max)
    return out


def ref_normalize(x, nonzero, channel_wise):
    def one(a):
        out = a.copy()
        mask = a != 0 if nonzero else np.ones_like(a, dtype=bool)
        if not mask.any():
            return out
        vals = a[mask]
        mean = vals.mean()
        std = vals.std()
        if std <= 1e-6 * max(1.0, abs(mean)):  # constant (up to float32 rounding): MONAI divides by 1
            std = 1.0
        out[mask] = (vals - mean) / std
        return out

    if channel_wise:
        return np.stack([one(c) for c in x])
    return one(x)


def ref_threshold(x, threshold, above, cval):
    keep = x > threshold if above else x < threshold  # x and threshold in the input dtype
    return np.where(keep, x, cval)


def ref_shift(x, offset):
    return x + offset


def ref_clip_percentiles(x, lower, upper):
    lo = np.percentile(x, lower) if lower is not None else None
    hi = np.percentile(x, upper) if upper is not None else None
    return np.clip(x, lo, hi)


def _image(p):
    c = p.int(1, 3)
    shape = [c] + [p.int(1, 8) for _ in range(p.pick([1, 2, 3]))]
    n = int(np.prod(shape))
    scale = p.pick([1.0, 1e-3, 1e3, 1e6])
    vals = p.floats(n, -1000.0, 1000.0) * scale / 1000.0
    if p.bool():
        vals[[p.int(0, n - 1) for _ in range(p.int(0, 3))]] = 0.0  # some exact zeros (masks, background)
    dtype = p.pick(list(DTYPES))
    return vals.reshape(shape).astype(DTYPES[dtype]), dtype


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    x, dtype = _image(p)
    kind = p.pick(["ScaleIntensity", "ScaleIntensityRange", "NormalizeIntensity", "ThresholdIntensity",
                   "ShiftIntensity", "ClipIntensityPercentiles"])
    # ScaleIntensity and NormalizeIntensity convert to float32 before computing (their dtype argument),
    # so their reference starts from the float32 values; the reference then computes in float64.
    cast = kind in ("ScaleIntensity", "NormalizeIntensity")
    xd = x.astype(np.float32).astype(np.float64) if cast else x.astype(np.float64)
    if kind == "ScaleIntensity":
        use_range = p.bool()
        minv = p.float(-10, 10) if use_range else None
        maxv = (minv + p.float(0, 10)) if use_range else None
        factor = p.float(-1, 2) if not use_range else None
        kw = dict(minv=minv, maxv=maxv, factor=factor, channel_wise=p.bool())
        want = ref_scale_intensity(xd, minv, maxv, factor or 0.0, kw["channel_wise"])
    elif kind == "ScaleIntensityRange":
        a_min = p.float(-1000, 1000)
        a_max = a_min + p.float(0, 2000)
        b_min = p.float(-1, 1)
        b_max = b_min + p.float(0, 2)
        kw = dict(a_min=a_min, a_max=a_max, b_min=b_min, b_max=b_max, clip=p.bool())
        want = ref_scale_intensity_range(xd, a_min, a_max, b_min, b_max, kw["clip"])
    elif kind == "NormalizeIntensity":
        kw = dict(nonzero=p.bool(), channel_wise=p.bool())
        spread = np.ptp(xd)
        if 0 < spread <= 1e-5 * max(1.0, float(np.abs(xd).max())):
            x = np.round(x, 3) if np.abs(x).max() > 1 else np.zeros_like(x)  # avoid ill-conditioned near-constant images
            xd = x.astype(np.float32).astype(np.float64)
        want = ref_normalize(xd, kw["nonzero"], kw["channel_wise"])
    elif kind == "ThresholdIntensity":
        kw = dict(threshold=p.float(-1000, 1000), above=p.bool(), cval=p.float(-5, 5))
        thr = x.dtype.type(kw["threshold"])  # MONAI compares in the image's dtype
        want = np.where((x > thr) if kw["above"] else (x < thr), xd, kw["cval"])
    elif kind == "ShiftIntensity":
        kw = dict(offset=p.float(-100, 100))
        want = ref_shift(xd, kw["offset"])
    else:
        lower = p.pick([None, p.float(0, 50)])
        upper = p.pick([None, p.float(50, 100)])
        if lower is None and upper is None:
            lower = 5.0
        kw = dict(lower=lower, upper=upper)
        want = ref_clip_percentiles(xd, lower, upper)

    call = f"{kind}(" + ", ".join(f"{k}={v!r}" for k, v in kw.items()) + ")"
    harness.note("image", f"shape {x.shape}, dtype {dtype}, min {x.min():.6g}, max {x.max():.6g}")
    harness.note("transform", call)
    harness.code(
        f"x = np.array({x.tolist()!r}, dtype=np.{dtype})",
        f"out = {call}(x)",
        "print(out)",
        imports=["import numpy as np", f"from monai.transforms import {kind}"],
    )

    before = x.copy()
    got = getattr(T, kind)(**kw)(x)
    got = got.as_tensor().numpy() if hasattr(got, "as_tensor") else np.asarray(got)
    harness.check(np.array_equal(x, before), f"{kind} modified its input array in place", check="input unchanged",
                  why="Callers keep using the original image (e.g. for another branch of the pipeline).")
    harness.check(got.shape == x.shape, f"{call} changes the image shape", check="shape",
                  expected=x.shape, got=got.shape)
    finite = np.isfinite(want)
    harness.check(np.array_equal(np.isfinite(got), finite),
                  f"{call} returns NaN or inf where the documented formula gives a finite value",
                  check="finite", expected=want, got=got,
                  why="NaNs propagate silently through training and inference and ruin every prediction they touch.")
    vals = xd[xd != 0] if kind == "NormalizeIntensity" and kw["nonzero"] else xd
    if kind == "NormalizeIntensity" and not kw["channel_wise"] and vals.size > 1 and np.ptp(vals) == 0:
        harness.check(np.abs(got).max() <= 1e-3,
                      "NormalizeIntensity turns a constant image into -1/+1 instead of 0",
                      check="constant image normalizes to 0", expected=np.zeros_like(xd), got=got, priority=harness.MID,
                      why="Blank slices and uniform padding regions are common in medical images. Rounding in the "
                          "mean gives a tiny non-zero std, so x - mean is divided by ~1e-10 and every voxel becomes "
                          "-1 or +1, a fake full-contrast image.")
    tol = 1e-4 if got.dtype == np.float32 or dtype == "float32" else 1e-9
    if kind == "NormalizeIntensity":  # float32 mean/std lose digits when the spread is small vs the mean
        v = xd[xd != 0] if kw["nonzero"] else xd
        if v.size > 1 and v.std() > 0:
            tol *= max(1.0, float(np.abs(v).max() / v.std()))
    scale = max(1.0, float(np.abs(want[finite]).max()) if finite.any() else 1.0)
    err = float(np.abs(got[finite].astype(np.float64) - want[finite]).max()) if finite.any() else 0.0
    harness.check(err <= tol * scale, f"{call} disagrees with its documented formula",
                  check=f"{kind} matches formula", expected=want, got=got,
                  why="Intensity normalization feeds every model; a wrong formula shifts all inputs away from what "
                      "the model was trained on.")

    got_t = getattr(T, kind)(**kw)(torch.from_numpy(x.copy()))
    got_t = got_t.as_tensor().numpy() if hasattr(got_t, "as_tensor") else np.asarray(got_t)
    harness.check(np.allclose(got_t, got, rtol=tol, atol=tol * scale, equal_nan=True),
                  f"{kind} gives different results for a NumPy array and a torch tensor", check="numpy vs torch",
                  expected=got, got=got_t, why="MONAI transforms accept both array types and should treat them the same.")

    got_d = getattr(T, kind + "d")(keys="img", **kw)({"img": x.copy()})["img"]
    got_d = got_d.as_tensor().numpy() if hasattr(got_d, "as_tensor") else np.asarray(got_d)
    harness.check(np.allclose(got_d, got, rtol=tol, atol=tol * scale, equal_nan=True),
                  f"{kind}d gives a different result than {kind}", check="dict vs array", expected=got, got=got_d)


if __name__ == "__main__":
    harness.run(test_one_input)
