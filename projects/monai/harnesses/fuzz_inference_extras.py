#!/usr/bin/env python3
"""Fuzz parts of MONAI that decide how a trained network is used: uncertainty, fast attention and patches.

1. ``repeats``: ``VarianceMetric`` measures how much repeated predictions differ. Repeats that agree have no variance.
2. ``channel_attention``: ``CABlock`` with ``flash_attention=True`` gives the output and the gradients of the ordinary computation, also for trained weights.
3. ``thin_volume``: every patch of ``SlidingWindowSplitter`` has the requested size, also if the volume is thinner than a patch.
4. ``many_overlaps``: ``AvgMerger`` averages all patches that cover a voxel, however many there are.
"""

import logging
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.inferers  # noqa: F401
    import monai.metrics  # noqa: F401
    import monai.networks.blocks  # noqa: F401
    import torch

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)

MODES = ["repeats", "channel_attention", "thin_volume", "many_overlaps"]
IMPORTS = ["import torch", "from monai.inferers import AvgMerger, PatchInferer, SlidingWindowSplitter", "from monai.metrics import VarianceMetric",
           "from monai.networks.blocks import CABlock"]


def run(lines):
    harness.code(*lines, 'print("expected", expected)', 'print("got     ", got)', imports=IMPORTS)
    space = {}
    exec("\n".join([*IMPORTS, *lines]), space)  # noqa: S102 -- source from the lines above
    return space["expected"], space["got"]


def mode_repeats(p):
    sure = p.pick([0.95, 0.9, 0.8])
    want, got = run([
        "# Several predictions of the same image, with two classes. The model gives the same answer every time.",
        f"answer = torch.tensor([{sure}, {round(1 - sure, 2)}]).view(1, 2, 1, 1)",
        f"repeats = answer.repeat({p.int(3, 6)}, 1, {p.int(2, 5)}, {p.int(2, 5)})",
        "expected = 0.0",
        f"got = round(float(VarianceMetric(scalar_reduction={p.pick(['sum', 'mean'])!r})(repeats)), 4)",
    ])
    harness.check(abs(got) < 1e-3, "VarianceMetric reports uncertainty although all repeated predictions are the same", check="variance over classes",
                  expected=want, got=got, priority=harness.HIGH,
                  why="The metric mixes repeats and classes and takes the variance over both, so it measures how different the classes are. "
                      "A model that is sure of its answer gets a high value, and one that says 50% for each class gets 0. Active learning then picks the wrong images.")


def mode_channel_attention(p):
    dims, heads = p.pick([2, 3]), p.pick([2, 4])
    temperatures = [p.pick([0.5, 1.0, 2.0, 4.0]) for _ in range(heads)]
    if len(set(temperatures)) == 1:
        temperatures[0] *= 2
    want, got = run([
        f"torch.manual_seed({p.int(0, 99)})",
        f"plain = CABlock({dims}, dim=8, num_heads={heads}, bias=True)",
        "# Training changes the temperature of each head.",
        f"plain.temperature.data = torch.tensor({temperatures}).view(-1, 1, 1)",
        f"fast = CABlock({dims}, dim=8, num_heads={heads}, bias=True, flash_attention=True)",
        "fast.load_state_dict(plain.state_dict())",
        f"image = torch.randn(1, 8, *[6] * {dims})",
        "a, b = plain(image), fast(image)",
        "(a ** 2).sum().backward()",
        "(b ** 2).sum().backward()",
        "expected = ['same output', 'temperature is trained']",
        "got = ['same output' if torch.allclose(a, b, atol=1e-4) else 'other output',",
        "       'temperature is trained' if fast.temperature.grad is not None else 'temperature has no gradient']",
        "assert plain.temperature.grad is not None",
    ])
    harness.check(got == want, "CABlock with flash_attention=True uses one average temperature for all heads and never trains it", check="flash attention temperature",
                  expected=want, got=got, priority=harness.HIGH,
                  why="The fast path turns the temperatures of all heads into one plain number. A trained Restormer then gives other images when flash attention is on, "
                      "and training with it never changes the temperatures.")


def mode_thin_volume(p):
    patch = p.pick([16, 32])
    overlap = p.pick([0.5, 0.25, 0.75])
    depth = p.int(4, patch - 1)
    want, got = run([
        f"volume = torch.rand(1, 1, {patch}, {patch}, {depth})",
        f"splitter = SlidingWindowSplitter(patch_size={patch}, overlap={overlap})",
        f"expected = [{patch}, {patch}, {patch}]",
        "sizes = {tuple(patch.shape[2:]) for patch, _ in splitter(volume)}",
        "got = list(min(sizes)) if sizes else 'no patches'",
    ])
    harness.check(got == want, "SlidingWindowSplitter gives patches smaller than patch_size if the volume is much thinner than a patch", check="thin volume patches",
                  expected=want, got=got, priority=harness.MID,
                  why="The padding at the end is reduced to less than one step between patches, so a thin volume is not padded to the size of a patch. "
                      "Networks with a fixed input size, such as UNETR, then fail on it, and others see less context than they were trained on.")


def mode_many_overlaps(p):
    want, got = run([
        "torch.manual_seed(0)",
        "image = torch.rand(1, 1, 24, 24)",
        f"overlap = {p.pick(['0.9375', '0.9375', '0.75', '0.875'])}",
        "inferer = PatchInferer(SlidingWindowSplitter(patch_size=16, overlap=overlap), AvgMerger, batch_size=32)",
        "# A network that returns its input: the merged result is the image.",
        "merged = inferer(image, lambda patch: patch)",
        "expected = 'the image'",
        "got = expected if torch.allclose(merged, image, atol=1e-4) else 'other values'",
    ]) if p.bool() else run([
        "torch.manual_seed(0)",
        "image = torch.rand(1, 1, 14, 14, 14)",
        "inferer = PatchInferer(SlidingWindowSplitter(patch_size=8, overlap=0.875), AvgMerger, batch_size=64)",
        "# A network that returns its input: the merged result is the image.",
        "merged = inferer(image, lambda patch: patch)",
        "expected = 'the image'",
        "got = expected if torch.allclose(merged, image, atol=1e-4) else 'other values'",
    ])
    harness.check(got == want, "AvgMerger gives infinite or too large values where more than 255 patches overlap", check="overlap count overflow",
                  expected=want, got=got, priority=harness.MID,
                  why="AvgMerger counts the patches per voxel in 8 bits by default, so the count starts again at 0 after 255. "
                      "In 3-D an overlap of 0.875 already gives 512 patches per voxel. There is no warning.")


def test_one_input(data):
    p = harness.Params(data)
    globals()[f"mode_{p.pick(MODES)}"](p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
