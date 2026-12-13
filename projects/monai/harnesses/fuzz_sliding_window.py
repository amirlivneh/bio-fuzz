#!/usr/bin/env python3
"""Fuzz MONAI's sliding-window inference: patch-wise inference must equal whole-image inference.

``sliding_window_inference`` splits an image into overlapping patches, runs a predictor on each
patch and blends the results. For a predictor that works voxel by voxel (here ``2x + 1``, or that
plus integer upsampling, or several outputs at once), the blended result must equal the predictor
applied to the whole image, whatever the patch size, overlap, blending mode, padding, batch size
and buffering. Image size, channels, patch size (including patches larger than the image),
``overlap``, ``mode``, ``sigma_scale``, ``padding_mode``, ``sw_batch_size``, ``buffer_steps``,
``buffer_dim`` and the predictor's output form (tensor, tuple, dict, upsampled) are all fuzzed.

The predictor may also resize each patch by a non-integer factor (e.g. 7 -> 61 voxels). Then
inference must not fail, and when one window covers the whole image the result must equal the
predictor's output on the whole image.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch
    import torch.nn.functional as F

    from monai.inferers import sliding_window_inference

import warnings  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)


def non_integer_zoom(p, nd, b, c, shape, seed):
    """The predictor resizes every patch from roi to out_patch voxels, a non-integer factor."""
    whole = p.bool()  # one window that covers the image exactly
    roi = list(shape) if whole else [p.int(1, s + 2) for s in shape]
    out_patch = [r * p.int(1, 3) + p.int(1, max(1, r - 1)) if r > 1 else p.int(2, 9) for r in roi]
    overlap = p.pick([0.0, 0.25, 0.5])
    mode = p.pick(["constant", "gaussian"])
    x = torch.from_numpy(np.random.default_rng(seed).normal(size=[b, c, *shape]).astype(np.float32))

    def predictor(t):
        return F.interpolate(2 * t + 1, size=out_patch if t.shape[2:] == tuple(roi) else
                             [int(round(s * o / r)) for s, o, r in zip(t.shape[2:], out_patch, roi)], mode="nearest")

    call = (f"sliding_window_inference(x, roi_size={roi}, sw_batch_size=1, predictor=predictor, overlap={overlap!r}, "
            f"mode={mode!r})")
    harness.note("image", f"shape {tuple(x.shape)}, standard normal values (seed {seed})")
    harness.note("predictor", f"2x + 1, resized from {roi} to {out_patch} voxels (nearest)")
    harness.note("call", call)
    harness.code(
        f"x = torch.from_numpy(np.random.default_rng({seed}).normal(size={[b, c, *shape]}).astype(np.float32))",
        "def predictor(t):",
        f"    return F.interpolate(2 * t + 1, size={out_patch}, mode='nearest')",
        f"out = {call}",
        "print(out.shape)",
        imports=["import numpy as np", "import torch", "import torch.nn.functional as F",
                 "from monai.inferers import sliding_window_inference"],
    )
    with torch.no_grad():
        out = sliding_window_inference(x, roi_size=roi, sw_batch_size=1, predictor=predictor, overlap=overlap,
                                       mode=mode)
        if whole:
            want = predictor(x)
            out = out.as_tensor() if hasattr(out, "as_tensor") else out
            harness.check(tuple(out.shape) == tuple(want.shape),
                          "sliding_window_inference returns the wrong shape for a predictor that resizes by a "
                          "non-integer factor", check="output shape (non-integer zoom)",
                          expected=tuple(want.shape), got=tuple(out.shape))
            harness.check(torch.allclose(out, want, rtol=1e-4, atol=1e-4),
                          "sliding_window_inference with one window over the whole image differs from running the "
                          "predictor on the image", check="patch-wise equals whole-image (non-integer zoom)",
                          expected=want, got=out,
                          why="Models that change resolution (super-resolution, some decoders) have output sizes that "
                              "are not integer multiples of the input.")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    nd = p.pick([1, 2, 3])
    b = p.int(1, 2)
    c = p.int(1, 2)
    shape = [p.int(1, 24 if nd < 3 else 10) for _ in range(nd)]
    roi = [p.pick([-1, p.int(1, s + 4)]) for s in shape] if p.bool() else p.int(1, max(shape) + 2)
    sw_batch = p.int(1, 5)
    overlap = p.pick([0.0, 0.25, 0.5, 0.75, p.float(0.0, 0.95)]) if p.bool() else [p.pick([0.0, 0.25, 0.5, 0.9]) for _ in range(nd)]
    mode = p.pick(["constant", "gaussian"])
    sigma = p.pick([0.125, 0.5, 1.0])
    padding_mode = p.pick(["constant", "reflect", "replicate", "circular"])
    out_form = p.pick(["tensor", "tuple", "dict", "zoom"])
    zoom = p.pick([2, 3]) if out_form == "zoom" else 1
    use_buffer = p.bool()
    buffer_steps = p.int(1, 4) if use_buffer else None
    buffer_dim = p.int(-1, nd - 1) if use_buffer else -1
    seed = p.int(0, 2**31 - 1)
    # Drawn after the settings above, so inputs saved before decode to the same call.
    if out_form == "zoom" and p.bool():
        return non_integer_zoom(p, nd, b, c, shape, seed)

    x = torch.from_numpy(np.random.default_rng(seed).normal(size=[b, c, *shape]).astype(np.float32))

    def f(t):
        return 2 * t + 1

    def predictor(t):
        y = f(t)
        if out_form == "tuple":
            return y, -y
        if out_form == "dict":
            return {"a": y, "b": y * 0.5}
        if out_form == "zoom":
            for d in range(2, t.ndim):
                y = y.repeat_interleave(zoom, dim=d)
        return y

    kw = dict(roi_size=roi, sw_batch_size=sw_batch, overlap=overlap, mode=mode, sigma_scale=sigma,
              padding_mode=padding_mode)
    if use_buffer:
        kw.update(buffer_steps=buffer_steps, buffer_dim=buffer_dim)
    call = "sliding_window_inference(x, predictor=predictor, " + ", ".join(f"{k}={v!r}" for k, v in kw.items()) + ")"
    harness.note("image", f"shape {tuple(x.shape)}, standard normal values (seed {seed})")
    harness.note("predictor", {"tensor": "2x + 1", "tuple": "(2x + 1, -(2x + 1))", "dict": "{'a': 2x + 1, 'b': x + 0.5}",
                               "zoom": f"2x + 1, upsampled x{zoom} by repetition"}[out_form])
    harness.note("call", call)
    pred_src = {
        "tensor": "def predictor(t):\n    return 2 * t + 1",
        "tuple": "def predictor(t):\n    return 2 * t + 1, -(2 * t + 1)",
        "dict": "def predictor(t):\n    return {'a': 2 * t + 1, 'b': (2 * t + 1) * 0.5}",
        "zoom": f"def predictor(t):\n    y = 2 * t + 1\n    for d in range(2, t.ndim):\n        y = y.repeat_interleave({zoom}, dim=d)\n    return y",
    }[out_form]
    harness.code(
        f"x = torch.from_numpy(np.random.default_rng({seed}).normal(size={[b, c, *shape]}).astype(np.float32))",
        pred_src,
        f"out = {call}",
        "print(out)",
        imports=["import numpy as np", "import torch", "from monai.inferers import sliding_window_inference"],
    )

    with torch.no_grad():
        try:
            out = sliding_window_inference(x, predictor=predictor, **kw)
        except RuntimeError as e:
            if padding_mode in ("reflect", "circular") and ("Padding size should be less" in str(e)
                                                                  or "wrapping around more than once" in str(e)):
                return  # PyTorch cannot reflect/wrap-pad by more than the image size
            raise
        want = predictor(x)

    def compare(name, got, exp):
        got = got.as_tensor() if hasattr(got, "as_tensor") else got
        harness.check(tuple(got.shape) == tuple(exp.shape),
                      f"sliding_window_inference returns the wrong shape{name}", check="output shape",
                      expected=tuple(exp.shape), got=tuple(got.shape),
                      why="Patch-wise inference should produce an output the size of the whole image.")
        err = (got - exp).abs()
        bad = ~torch.isclose(got, exp, rtol=1e-4, atol=1e-4)
        if bad.any():
            idx = tuple(int(i) for i in torch.nonzero(bad)[0])
            harness.check(False, f"sliding_window_inference gives a different result than running the predictor "
                                 f"on the whole image{name}",
                          check="patch-wise equals whole-image" + (" (zoom)" if out_form == "zoom" else ""),
                          expected=f"{float(exp[idx]):.6g} at index {idx} (and {int(bad.sum())} other voxels differ; "
                                   f"max abs error {float(err.max()):.4g})",
                          got=f"{float(got[idx]):.6g}",
                          why="Sliding-window inference is how MONAI segments whole volumes. For a voxel-wise model "
                              "the stitched result must match; a difference means patches are stitched, weighted or "
                              "padded wrongly, which corrupts every large-image prediction.")

    if out_form == "tuple":
        harness.check(isinstance(out, tuple) and len(out) == 2,
                      "sliding_window_inference returns only the first of the predictor's tuple outputs",
                      check="tuple output", expected="tuple of 2 tensors",
                      got=f"tuple of {len(out)}" if isinstance(out, tuple) else f"a single {type(out).__name__}",
                      why="Multi-output models (e.g. deep supervision or several heads) silently lose outputs.")
        compare(" (first output)", out[0], want[0])
        compare(" (second output)", out[1], want[1])
    elif out_form == "dict":
        harness.check(isinstance(out, dict) and set(out) == {"a", "b"},
                      "sliding_window_inference drops some of the predictor's dict outputs",
                      check="dict output", expected="dict with keys ['a', 'b']",
                      got=f"dict with keys {sorted(out)}" if isinstance(out, dict) else type(out).__name__,
                      why="Multi-head models (e.g. segmentation plus a regression head) silently lose outputs.")
        compare(" (output 'a')", out["a"], want["a"])
        compare(" (output 'b')", out["b"], want["b"])
    else:
        compare("", out, want)


if __name__ == "__main__":
    harness.run(test_one_input)
