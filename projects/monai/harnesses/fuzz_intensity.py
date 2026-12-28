#!/usr/bin/env python3
"""Fuzz MONAI's intensity transforms against NumPy implementations of their documented formulas.

Each input builds a small image (shape, dtype and value distribution are fuzzed, including
constant images, plateaus, zeros and large magnitudes), picks one transform and its settings
(ranges, clipping, ``nonzero``, ``channel_wise``, percentiles, thresholds...), and checks:

1. The result matches an independent float64 NumPy implementation of the formula in MONAI's
   docstring, with a tolerance set by the dtype MONAI documents computing in (so a silent
   float64 -> float32 downgrade is caught) and by the conditioning of the formula.
2. ``clip=True`` really clips to ``[b_min, b_max]`` (each bound that is not None), in every case,
   except for a range that is empty within float32 rounding (``a_min == a_max``).
3. A constant image (or channel) normalizes to 0.
4. Transforms without a ``dtype`` argument keep the input dtype.
5. NumPy and torch inputs give the same result.
6. The dictionary version gives the same result as the array version.
7. The input is not modified in place.

ScaleIntensityRangePercentiles (including ``relative=True`` and sparse images) is drawn as a variant
of ScaleIntensityRange.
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
    if clip and (b_min is not None or b_max is not None):
        out = np.clip(out, b_min, b_max)
    return out


def ref_normalize(x, nonzero, channel_wise):
    """(normalized image, mask of voxels that belong to a constant group).

    MONAI documents dividing by the standard deviation, or by 1 when it is 0. The values are exact
    float32 numbers, so the true standard deviation is 0 only when all of them are equal; any other
    image, however small its spread, is divided by its real standard deviation.
    """
    const = np.zeros(x.shape, dtype=bool)

    def one(a, idx):
        out = a.copy()
        mask = a != 0 if nonzero else np.ones_like(a, dtype=bool)
        if not mask.any():
            return out
        vals = a[mask]
        mean = vals.mean()
        if vals.max() == vals.min():
            std = 1.0
            const[idx][mask] = True
        else:
            std = vals.std()
        out[mask] = (vals - mean) / std
        return out

    if channel_wise:
        return np.stack([one(c, i) for i, c in enumerate(x)]), const
    return one(x, slice(None)), const


def ref_scale_intensity_range_percentiles(x, lower, upper, b_min, b_max, clip, relative):
    a_min, a_max = np.percentile(x, lower), np.percentile(x, upper)
    if relative:
        b_min, b_max = (b_max - b_min) * lower / 100.0 + b_min, (b_max - b_min) * upper / 100.0 + b_min
    return ref_scale_intensity_range(x, a_min, a_max, b_min, b_max, clip), (a_min, a_max, b_min, b_max)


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
    shape = [c] + [max(p.int(1, 8), 2) for _ in range(p.pick([1, 2, 3]))]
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
        want, const = ref_normalize(xd, kw["nonzero"], kw["channel_wise"])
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

    # Settings added later are drawn from the bytes after the ones above, so inputs saved before keep
    # decoding to the same call (a byte that is missing reads as 0, the first option).
    if kind == "ScaleIntensityRange":
        bounds = p.pick(["both", "no b_min", "no b_max", "neither"])
        if bounds in ("no b_min", "neither"):
            kw["b_min"] = None
        if bounds in ("no b_max", "neither"):
            kw["b_max"] = None
        if p.bool():  # ScaleIntensityRangePercentiles: a_min/a_max are percentiles of the image
            kind = "ScaleIntensityRangePercentiles"
            if p.bool():  # sparse image: most voxels 0 (PET, lesion maps), so low percentiles are 0
                keep = np.zeros(x.size, dtype=bool)
                keep[[p.int(0, x.size - 1) for _ in range(p.int(1, 3))]] = True
                x = np.where(keep.reshape(x.shape), x, 0).astype(x.dtype)
                xd = x.astype(np.float64)
            lower = p.float(0, 50)
            upper = p.float(lower, 100)
            relative = p.bool() and bounds == "both"
            if upper == lower:  # no range to scale
                return
            kw = dict(lower=lower, upper=upper, b_min=kw["b_min"], b_max=kw["b_max"], clip=kw["clip"],
                      relative=relative)
            want, (a_min, a_max, b_lo, b_hi) = ref_scale_intensity_range_percentiles(
                xd, lower, upper, kw["b_min"], kw["b_max"], kw["clip"], relative)
        else:
            a_min, a_max, b_lo, b_hi = kw["a_min"], kw["a_max"], kw["b_min"], kw["b_max"]
            want = ref_scale_intensity_range(xd, a_min, a_max, b_lo, b_hi, kw["clip"])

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
    if kind in ("ThresholdIntensity", "ShiftIntensity", "ClipIntensityPercentiles"):
        harness.check(got.dtype == x.dtype, f"{kind} changes the image dtype from {x.dtype} to {got.dtype}",
                      check="output dtype", expected=str(x.dtype), got=str(got.dtype), priority=harness.MID,
                      why="This transform has no dtype argument, so it should keep the input's precision; "
                          "float64 images silently lose about 9 significant digits.")
    # A percentile between two voxels is rounded at the size of those voxels, so two percentiles closer than that can become
    # equal, also when both are near 0. For an empty range, MONAI warns and returns the shifted image without clipping.
    largest = max(abs(a_min), abs(a_max), float(np.abs(xd).max())) if kind.startswith("ScaleIntensityRange") else 0.0
    if kind in ("ScaleIntensityRange", "ScaleIntensityRangePercentiles") and kw["clip"] and a_max - a_min > 1e-6 * largest:
        lo_ok = b_lo is None or (got >= b_lo - 1e-5 * max(1.0, abs(b_lo))).all()
        hi_ok = b_hi is None or (got <= b_hi + 1e-5 * max(1.0, abs(b_hi))).all()
        harness.check(lo_ok and hi_ok,
                      f"{call} returns values outside [b_min, b_max] although clip=True",
                      check=f"{kind} clips to [b_min, b_max]", expected=f"all values in [{b_lo}, {b_hi}]",
                      got=f"values from {float(got.min()):.6g} to {float(got.max()):.6g}",
                      why="clip=True promises the output range the model was trained on. Unclipped values (e.g. "
                          "0 to 900 instead of 0 to 1 on a sparse PET or lesion image) push inputs far outside it.")
    # Only whole numbers whose sum float32 holds exactly: the mean of any other constant has a rounding error.
    exact = kind == "NormalizeIntensity" and np.array_equal(xd[const], np.round(xd[const])) and np.abs(xd[const]).sum() < 2**24
    if exact and const.sum() > 1:
        harness.check(np.abs(got[const]).max() <= 1e-3,
                      "NormalizeIntensity turns a constant image into -1/+1 instead of 0",
                      check="constant image normalizes to 0", expected=np.zeros_like(xd), got=got, priority=harness.MID,
                      why="Blank slices and uniform padding regions are common in medical images. Rounding in the "
                          "mean gives a tiny non-zero std, so x - mean is divided by ~1e-10 and every voxel becomes "
                          "-1 or +1, a fake full-contrast image.")
    # Tolerance from the dtype MONAI documents computing in (dtype=float32 by default for the scaling
    # and normalizing transforms; the input dtype for the others), never from the output's dtype.
    float32_math = kind in ("ScaleIntensity", "ScaleIntensityRange", "ScaleIntensityRangePercentiles",
                            "NormalizeIntensity")
    tol = 1e-4 if float32_math or dtype == "float32" else 1e-9
    if kind == "NormalizeIntensity":  # float32 mean/std lose digits when the spread is small vs the mean
        v = xd[xd != 0] if kw["nonzero"] else xd
        if v.size > 1 and v.std() > 0:
            tol *= max(1.0, float(np.abs(v).max() / v.std()))
    if kind in ("ScaleIntensityRange", "ScaleIntensityRangePercentiles") and a_max > a_min:
        # x - a_min is rounded to float32 at the magnitude of x and a_min, then divided by a tiny range
        tol *= max(1.0, 10 * max(float(np.abs(xd).max()), abs(a_min), abs(a_max)) / (a_max - a_min))
    # With a_max == a_min the result is x - a_min + b_min, with no division to amplify the rounding. The
    # float32 a_min (a percentile can fall between two float32 values) still moves it by about one unit
    # in the last place of a_min, which is large next to a small result (issue 83: 0.03 at 900,000).
    rounding = 0.0
    if kind in ("ScaleIntensityRange", "ScaleIntensityRangePercentiles") and a_max == a_min:
        rounding = 2 * float(np.finfo(np.float32).eps) * max(float(np.abs(xd).max()), abs(a_min))
    check_mask = finite & ~const if kind == "NormalizeIntensity" else finite  # constant groups: check above
    scale = max(1.0, float(np.abs(want[check_mask]).max()) if check_mask.any() else 1.0)
    err = float(np.abs(got[check_mask].astype(np.float64) - want[check_mask]).max()) if check_mask.any() else 0.0
    harness.check(err <= tol * scale + rounding, f"{call} disagrees with its documented formula",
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

    # Drawn after everything above, so inputs saved before decode to the same values.
    xv = p.layout(x.copy())
    if not xv.flags["C_CONTIGUOUS"]:
        got_v = getattr(T, kind)(**kw)(xv)
        got_v = got_v.as_tensor().numpy() if hasattr(got_v, "as_tensor") else np.asarray(got_v)
        harness.check(got_v.shape == got.shape and np.allclose(got_v, got, rtol=tol, atol=tol * scale, equal_nan=True),
                      f"{kind} gives a different result for the same image stored non-contiguously",
                      check="memory layout", expected=got, got=got_v,
                      why="Slices, flips and transposes of an image are non-contiguous views of the same values; "
                          "a transform must not depend on how the values are laid out in memory.")


if __name__ == "__main__":
    harness.run(test_one_input)
