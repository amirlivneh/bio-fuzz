#!/usr/bin/env python3
"""Fuzz parts of MONAI that decide how a trained network is used or guided: uncertainty, fast attention, patches and two losses.

1. ``repeats``: ``VarianceMetric`` measures how much repeated predictions differ. Repeats that agree have no variance.
2. ``channel_attention``: ``CABlock`` with ``flash_attention=True`` gives the output and the gradients of the ordinary computation, also for trained weights.
3. ``thin_volume``: every patch of ``SlidingWindowSplitter`` has the requested size, also if the volume is thinner than a patch.
4. ``many_overlaps``: ``AvgMerger`` averages all patches that cover a voxel, however many there are.
5. ``risk_estimate``: ``SURELoss`` measures the divergence of an operator. For an operator that scales each pixel and noise of 1 and -1 the answer is exact.
6. ``hinge_reduction``: ``PatchAdversarialLoss(criterion="hinge")`` follows ``reduction``, as the other two criteria do.
"""

import logging
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.inferers  # noqa: F401
    import monai.losses  # noqa: F401
    import monai.metrics  # noqa: F401
    import monai.networks.blocks  # noqa: F401
    import torch

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)

MODES = ["repeats", "channel_attention", "thin_volume", "many_overlaps", "risk_estimate", "hinge_reduction"]
IMPORTS = ["import torch", "from monai.inferers import AvgMerger, PatchInferer, SlidingWindowSplitter",
           "from monai.losses import PatchAdversarialLoss, SURELoss", "from monai.metrics import VarianceMetric",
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


def mode_risk_estimate(p):
    want, got = run([
        f"torch.manual_seed({p.int(0, 99)})",
        f"shape = (1, 1, {p.pick([16, 32, 24])}, {p.pick([16, 32, 24])})",
        "image, target = torch.rand(shape).double(), torch.rand(shape).double()",
        "noise = torch.randint(0, 2, shape).double() * 2 - 1",
        f"expected = {p.pick([0.5, 0.25, 0.8])}  # The divergence per pixel of an operator that multiplies by this number.",
        "loss = SURELoss(perturb_noise=noise, eps=1e-3)(lambda x: expected * x, image, target)",
        "# MONAI returns the squared error times the divergence per pixel.",
        "got = round(float(loss / ((expected * image - target) ** 2).mean()), 3)",
    ])
    harness.check(abs(got - want) < 0.01, "SURELoss measures the wrong divergence: it multiplies the noise of each pixel by the changes of the whole row",
                  check="divergence of SURELoss", expected=want, got=got, priority=harness.MID,
                  why="The divergence is the sum of noise times change, pixel by pixel. The code multiplies the two images as matrices and adds up all entries, "
                      "so products of different pixels are added too. The loss, which guides a reconstruction, becomes much noisier.")


def mode_hinge_reduction(p):
    real, reduction = p.bool(), p.pick(["sum", "none"])
    want, got = run([
        "torch.manual_seed(0)",
        f"scores = torch.rand({p.int(2, 4)}, 1, {p.int(2, 6)}, {p.int(2, 6)})",
        f"loss = PatchAdversarialLoss(reduction={reduction!r}, criterion='hinge')(scores, target_is_real={real}, for_discriminator=True)",
        *(["mean = PatchAdversarialLoss(reduction='mean', criterion='hinge')"
           f"(scores, target_is_real={real}, for_discriminator=True)",
           "expected = round(float(mean) * scores.numel(), 2)", "got = round(float(loss), 2)"] if reduction == "sum" else
          ["expected = list(scores.shape)", "got = list(loss[0].shape)"]),
    ])
    same = abs(got - want) <= 0.02 + 1e-4 * abs(want) if reduction == "sum" else got == want
    harness.check(same, "PatchAdversarialLoss with criterion='hinge' ignores the reduction and always returns the mean", check="reduction of the hinge loss",
                  expected=want, got=got, priority=harness.MID,
                  why="The other two criteria return the sum or one value per patch when asked. The hinge criterion returns the mean without a warning, "
                      "so weights per patch or per image cannot be applied and a sum has the wrong size.")


def test_one_input(data):
    p = harness.Params(data)
    globals()[f"mode_{p.pick(MODES)}"](p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
