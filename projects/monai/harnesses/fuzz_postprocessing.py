#!/usr/bin/env python3
"""Fuzz MONAI's post-processing transforms, which turn network output into the final segmentation.

* ``AsDiscrete`` (argmax, one-hot, threshold) against NumPy;
* ``KeepLargestConnectedComponent`` against ``scipy.ndimage.label``: what is kept is exactly one
  connected component of each label, it is a largest one, and nothing else changes;
* ``FillHoles`` on one label against ``scipy.ndimage.binary_fill_holes``.

Connectivity (which neighbours count as touching) is fuzzed in all of them.
"""

import warnings

from biofuzz import harness
import numpy as np
from scipy import ndimage

with harness.instrumented_imports("monai"):
    import torch
    from monai.transforms import AsDiscrete, FillHoles, KeepLargestConnectedComponent

warnings.filterwarnings("ignore")
IMPORTS = ["import numpy as np", "import torch", "from monai.transforms import AsDiscrete, FillHoles, KeepLargestConnectedComponent"]


def _np(x):
    return x.as_tensor().numpy() if hasattr(x, "as_tensor") else np.asarray(x)


def _labels(p, n_labels):
    """A small label map with blobs, so components and holes actually occur."""
    shape = [p.int(1, 7) for _ in range(p.pick([2, 3]))]
    img = np.zeros(shape, dtype=np.int64)
    for _ in range(p.int(0, 6)):
        lo = [p.int(0, s - 1) for s in shape]
        hi = [min(s, a + p.int(1, 4)) for s, a in zip(shape, lo)]
        img[tuple(slice(a, b) for a, b in zip(lo, hi))] = p.int(0, n_labels)
    for _ in range(p.int(0, 6)):
        img[tuple(p.int(0, s - 1) for s in shape)] = p.int(0, n_labels)
    return img


def as_discrete(p) -> None:
    c = p.int(1, 4)
    shape = [c] + [p.int(1, 5) for _ in range(p.pick([1, 2, 3]))]
    x = p.floats(int(np.prod(shape)), -3.0, 3.0).reshape(shape).astype(np.float32)
    mode = p.pick(["argmax", "argmax+onehot", "threshold", "onehot"])
    harness.note("input", f"shape {shape}: {x.tolist()}")
    if mode in ("argmax", "argmax+onehot"):
        flat = np.sort(x, axis=0)
        if c > 1 and (flat[-1] == flat[-2]).any():
            return  # a tie between channels has no single right answer
        k = c if mode == "argmax+onehot" else None
        kw = dict(argmax=True, to_onehot=k)
        want = x.argmax(0)[None].astype(np.float32)
        if k:
            want = np.stack([(want[0] == i) for i in range(k)]).astype(np.float32)
    elif mode == "threshold":
        th = p.pick([0.5, 0.0, -1.0, 1.0, 2.5])
        kw = dict(threshold=th)
        want = (x >= th).astype(np.float32)
    else:
        k = p.int(2, 5)
        lab = np.array([p.int(0, k - 1) for _ in range(int(np.prod(shape[1:])))], dtype=np.float32).reshape([1] + shape[1:])
        x, kw = lab, dict(to_onehot=k)
        want = np.stack([(lab[0] == i) for i in range(k)]).astype(np.float32)
        harness.note("labels", lab.tolist())
    harness.note("transform", f"AsDiscrete({', '.join(f'{a}={b!r}' for a, b in kw.items())})")
    harness.code(f"x = torch.tensor({x.tolist()})", f"print(AsDiscrete({', '.join(f'{a}={b!r}' for a, b in kw.items())})(x))",
                 imports=IMPORTS)
    got = _np(AsDiscrete(**kw)(torch.from_numpy(x.copy())))
    harness.check(got.shape == want.shape and np.array_equal(got, want),
                  f"AsDiscrete({mode}) disagrees with NumPy", check=f"AsDiscrete {mode}", expected=want, got=got,
                  why="AsDiscrete turns network output into the label map that is saved and scored; a wrong class "
                      "here is a wrong segmentation.")


def keep_largest(p) -> None:
    n_labels = p.int(1, 3)
    img = _labels(p, n_labels)
    ndim = img.ndim
    conn = harness.setting("connectivity", p.pick([None] + list(range(1, ndim + 1))), None)
    applied = sorted({p.int(1, n_labels) for _ in range(p.int(1, 2))})
    harness.note("label map", img.tolist())
    harness.note("transform", f"KeepLargestConnectedComponent(applied_labels={applied}, connectivity={conn})")
    harness.code(f"img = torch.tensor({img.tolist()})[None]",
                 f"print(KeepLargestConnectedComponent(applied_labels={applied}, connectivity={conn})(img)[0])",
                 imports=IMPORTS)
    got = _np(KeepLargestConnectedComponent(applied_labels=applied, connectivity=conn)(torch.from_numpy(img.copy())[None]))[0]
    structure = ndimage.generate_binary_structure(ndim, conn or ndim)
    why = ("This transform removes stray false-positive blobs from a segmentation. Keeping the wrong blob, part of "
           "a blob, or touching other labels changes the reported organ or lesion.")
    other = ~np.isin(img, applied)
    harness.check(np.array_equal(got[other], img[other]),
                  "KeepLargestConnectedComponent changed voxels of labels it was not asked to process",
                  check="keep largest leaves other labels", expected=img, got=got, why=why)
    for lab in applied:
        mask = img == lab
        comps, n = ndimage.label(mask, structure=structure)
        kept = got == lab
        harness.check(not (kept & ~mask).any(), f"KeepLargestConnectedComponent added voxels to label {lab}",
                      check="keep largest adds nothing", expected=mask.astype(int), got=kept.astype(int), why=why)
        harness.check(np.array_equal(got[mask & ~kept], np.zeros(int((mask & ~kept).sum()), dtype=got.dtype)),
                      f"KeepLargestConnectedComponent did not set the removed voxels of label {lab} to background",
                      check="keep largest clears removed voxels", expected=0, got=got[mask & ~kept], why=why)
        if n == 0:
            harness.check(not kept.any(), "KeepLargestConnectedComponent invented a component",
                          check="keep largest empty label", expected=mask.astype(int), got=kept.astype(int), why=why)
            continue
        sizes = ndimage.sum(mask, comps, index=range(1, n + 1))
        ids = np.unique(comps[kept])
        harness.check(len(ids) == 1 and np.array_equal(kept, comps == ids[0]) if kept.any() else False,
                      f"KeepLargestConnectedComponent(connectivity={conn}) did not keep exactly one whole connected "
                      f"component of label {lab} ({n} present)",
                      check="keep largest keeps one whole component", expected=(comps == (1 + int(np.argmax(sizes)))).astype(int),
                      got=kept.astype(int), why=why)
        harness.check(int(kept.sum()) == int(sizes.max()),
                      f"KeepLargestConnectedComponent kept a component of {int(kept.sum())} voxels although one of "
                      f"{int(sizes.max())} exists",
                      check="keep largest keeps a largest component", expected=int(sizes.max()), got=int(kept.sum()), why=why)


def fill_holes(p) -> None:
    img = (_labels(p, 1) > 0).astype(np.int64)
    ndim = img.ndim
    conn = harness.setting("connectivity", p.pick([None] + list(range(1, ndim + 1))), None)
    harness.note("mask", img.tolist())
    harness.note("transform", f"FillHoles(connectivity={conn})")
    harness.code(f"img = torch.tensor({img.tolist()})[None]", f"print(FillHoles(connectivity={conn})(img)[0])", imports=IMPORTS)
    got = _np(FillHoles(connectivity=conn)(torch.from_numpy(img.copy())[None]))[0]
    want = ndimage.binary_fill_holes(img, structure=ndimage.generate_binary_structure(ndim, conn or ndim)).astype(np.int64)
    harness.check(np.array_equal(got, want),
                  f"FillHoles(connectivity={conn}) disagrees with scipy.ndimage.binary_fill_holes on a binary mask",
                  check="fill holes vs scipy", expected=want, got=got,
                  why="FillHoles closes cavities inside a segmented organ; filling too much or too little changes "
                      "its measured volume.")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    kind = p.pick(["AsDiscrete", "KeepLargestConnectedComponent", "FillHoles"])
    {"AsDiscrete": as_discrete, "KeepLargestConnectedComponent": keep_largest, "FillHoles": fill_holes}[kind](p)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=lambda: harness.mode_seeds(3))
