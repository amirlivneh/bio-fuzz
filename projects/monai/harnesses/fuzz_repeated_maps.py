#!/usr/bin/env python3
"""Fuzz MONAI's saliency maps for several classes of one image.

A usual way to explain a prediction is to ask for the map of each class in turn. The map of a class must not depend on the maps
that were made before it. Each map is therefore compared with the map of a new object for a new copy of the image. The maps
that were returned earlier must also stay the same.
"""

from collections import OrderedDict
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import torch

    from monai.visualize import CAM, GradCAM, GradCAMpp, GuidedBackpropGrad, VanillaGrad

    import saliency

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
METHODS = {
    "VanillaGrad": ("VanillaGrad(net)", "index"),
    "GuidedBackpropGrad": ("GuidedBackpropGrad(net)", "index"),
    "GradCAM": ("GradCAM(net, target_layers='2')", "class_idx"),
    "GradCAMpp": ("GradCAMpp(net, target_layers='2')", "class_idx"),
    "CAM": ("CAM(net, target_layers='2', fc_layers='5')", "class_idx"),
}
NET = [
    "net = torch.nn.Sequential(OrderedDict([",
    "    ('conv', torch.nn.Conv2d(1, 4, 3, padding=1)), ('relu', torch.nn.ReLU()), ('2', torch.nn.Conv2d(4, 6, 3, padding=1)),",
    "    ('pool', torch.nn.AdaptiveAvgPool2d(1)), ('flat', torch.nn.Flatten()), ('5', torch.nn.Linear(6, 3))])).eval()",
]


def test_one_input(data: bytes) -> None:
    saliency.release()
    p = harness.Params(data)
    method = p.pick(list(METHODS))
    call, argument = METHODS[method]
    classes = [p.int(0, 2) for _ in range(p.int(2, 3))]
    size = p.int(8, 20)
    if method == "CAM":  # an int class fails for CAM, which is a known issue
        asks = [f"[{c}]" for c in classes]
    else:
        asks = [str(c) for c in classes]
    lines = [
        f"torch.manual_seed({p.int(0, 999)})", *NET, f"image = torch.rand(1, 1, {size}, {size})", "", f"method = {call}",
        f"maps = [method(image, {argument}=label) for label in ({', '.join(asks)})]  # the same image, one class after the other",
        "found = maps[-1]",
        f"expected = {call}(image.detach().clone(), {argument}={asks[-1]})  # the last class alone",
    ]
    harness.code(*lines, 'print("largest value: expected", float(expected.abs().max()), "got", float(found.abs().max()))',
                 imports=["from collections import OrderedDict", "import torch", f"from monai.visualize import {method}"])
    harness.feature("method", method, len(classes))
    space = {"torch": torch, "OrderedDict": OrderedDict, "VanillaGrad": VanillaGrad, "GuidedBackpropGrad": GuidedBackpropGrad, "GradCAM": GradCAM, "GradCAMpp": GradCAMpp, "CAM": CAM}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    want, got = torch.as_tensor(space["expected"]).detach(), torch.as_tensor(space["found"]).detach()
    limit = 1e-4 * float(want.abs().max()) + 1e-6
    gradient = method in ("VanillaGrad", "GuidedBackpropGrad")
    harness.check(float((want - got).abs().max()) <= limit, "The gradient map of a class contains the maps of the classes before it" if gradient else f"{method} gives another map after a map for another class",
                  check="repeated gradient map" if gradient else f"repeated map: {method}", expected=want, got=got, priority=harness.HIGH,
                  why="VanillaGrad reads image.grad after the backward pass, but it never clears it. PyTorch adds each new gradient to image.grad, so the second map is the sum of both maps. "
                      "The first map that was returned changes too, because it shares the memory." if gradient else "")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(5, per=10))
