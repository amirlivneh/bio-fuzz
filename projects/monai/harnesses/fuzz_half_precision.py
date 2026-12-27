#!/usr/bin/env python3
"""Fuzz MONAI losses and metrics with half-precision predictions, which mixed-precision networks return.

The labels keep their usual type. A loss or a metric for a ``float16`` or ``bfloat16`` prediction must be the value
for the same prediction in ``float32``, apart from rounding. The images have ordinary sizes, because sums over many
pixels leave the range of ``float16`` (65,504).

1. ``loss``: the value of a segmentation loss, and the size of its gradient.
2. ``metric``: segmentation metrics for a mask that is almost right.
3. ``image``: image losses and metrics.
"""

import warnings

import torch

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.losses as L
    import monai.metrics as M

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
IMPORTS = ["import torch", "import monai.losses as L", "import monai.metrics as M"]
SHAPES = ["(1, 1, 512, 512)", "(1, 1, 320, 384)", "(2, 1, 256, 256)", "(1, 1, 64, 64, 64)", "(1, 1, 48, 64, 56)", "(1, 1, 96, 96)"]
# (name of the check, call). ``scores`` are the outputs of a network, ``labels`` the class of each pixel, ``hot`` its one-hot form.
LOSSES = [
    ("Dice losses", "L.DiceLoss(to_onehot_y=True, softmax=True)(scores, labels)"),
    ("Dice losses", "L.DiceLoss(to_onehot_y=True, softmax=True, include_background=False)(scores, labels)"),
    ("Dice losses", "L.DiceLoss(sigmoid=True, batch=True)(scores[:, 1:], labels)"),
    ("Dice losses", "L.DiceLoss(to_onehot_y=True, softmax=True, jaccard=True)(scores, labels)"),
    ("Dice losses", "L.GeneralizedDiceLoss(to_onehot_y=True, softmax=True)(scores, labels)"),
    ("Dice losses", "L.DiceLoss(to_onehot_y=True, softmax=True, squared_pred=True)(scores, labels)"),
    ("TverskyLoss", "L.TverskyLoss(to_onehot_y=True, softmax=True)(scores, labels)"),
    ("FocalLoss", "L.FocalLoss(to_onehot_y=True, use_softmax=True)(scores, labels)"),
    ("SoftclDiceLoss", "L.SoftclDiceLoss()(scores.softmax(1), hot)"),
    ("AsymmetricUnifiedFocalLoss", "L.AsymmetricUnifiedFocalLoss()(scores.softmax(1), hot)"),
]
METRICS = [
    ("MeanIoU", "M.compute_iou(mask, hot, include_background=False).mean()"),
    ("GeneralizedDiceScore", "M.compute_generalized_dice(mask, hot, include_background=False).mean()"),
    ("DiceMetric", "M.compute_dice(mask, hot, include_background=False).mean()"),
    ("ConfusionMatrixMetric", "M.compute_confusion_matrix_metric('f1 score', M.get_confusion_matrix(mask, hot, include_background=False)).mean()"),
]
IMAGES = [
    ("SSIMLoss", "L.SSIMLoss(spatial_dims=image.ndim - 2)(image, other)"),
    ("GlobalMutualInformationLoss", "L.GlobalMutualInformationLoss()(image, other)"),
    ("image errors", "M.MSEMetric()(image, other).mean()"),
    ("image errors", "M.PSNRMetric(max_val=1.0)(image, other).mean()"),
]
WHY = "Mixed-precision training and inference return half-precision predictions. The result is wrong without an error: a constant loss trains nothing."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(["loss", "loss", "metric", "image"])
    name, call = p.pick({"loss": LOSSES, "metric": METRICS, "image": IMAGES}[mode])
    shape, seed, kind = p.pick(SHAPES), p.int(0, 999), p.pick(["half", "half", "bfloat16"])
    if name == "SoftclDiceLoss" or mode == "image":
        shape = p.pick(SHAPES[3:])  # slow on large images
    space = {"torch": torch, "L": L, "M": M}
    lines = [f"torch.manual_seed({seed})"]
    if mode == "image":
        lines += [f"image = torch.rand{shape}", "other = 0.9 * image + 0.1 * torch.rand_like(image)"]
        names = ["image", "other"]
    else:
        inside = ", ".join(["...", *["8:-8"] * (len(eval(shape)) - 2)])  # noqa: S307 -- a literal from SHAPES
        lines += [f"labels = torch.zeros({shape}, dtype=torch.long)", f"labels[{inside}] = 1", "hot = torch.cat([1 - labels, labels], dim=1).float()"]
        if mode == "loss":
            lines += [f"scores = (torch.randn_like(hot) + {p.pick([2, 3])} * hot).requires_grad_()"]
            names = ["scores"]
        else:
            lines += ["mask = torch.roll(hot, 2, dims=2)  # two pixels off"]
            names = ["mask"]
    half = call
    for n in names:
        half = half.replace(n, f"{n}.{kind}()") if n != "scores" else half.replace("scores", f"scores.{kind}()")
    lines += [f"full = {call}", f"half = {half}"]
    harness.feature("half", name, kind, shape)
    harness.code(*lines, "print(full.item(), half.item())", imports=IMPORTS)
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    full, low = space["full"], space["half"]
    a, b = full.item(), low.item()
    room = 0.02 if kind == "half" else 0.1
    harness.check(abs(a - b) <= room * abs(a) + room, f"{name} is wrong for a half-precision prediction", check=f"half precision: {name}", expected=a, got=b, why=WHY, priority=harness.HIGH)
    if mode == "loss":
        grads = [torch.autograd.grad(x, space["scores"], retain_graph=True)[0].abs().sum().item() for x in (full, low)]
        harness.code("sizes = [torch.autograd.grad(x, scores, retain_graph=True)[0].abs().sum().item() for x in (full, half)]", "print(sizes)")
        harness.check(abs(grads[0] - grads[1]) <= 0.2 * grads[0], f"{name} has a wrong gradient for a half-precision prediction", check=f"half precision gradient: {name}", expected=grads[0], got=grads[1], why=WHY, priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=24))
