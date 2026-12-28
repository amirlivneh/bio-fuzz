#!/usr/bin/env python3
"""Fuzz MONAI's guided back-propagation with the networks of MONAI.

``GuidedBackpropGrad`` shows which pixels a network reacts to. In each ReLU layer, only positive gradients of positive
inputs go back. The check builds the same map in another way: it finds the ReLU layers by their type, and it
gives each one a backward hook that keeps only positive gradients. The networks have random weights and small images.
"""

import copy
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import torch

    from monai.networks.nets import Classifier, DenseNet, HighResNet, resnet10
    from monai.visualize import GuidedBackpropGrad

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

IMPORTS = ["import copy", "import torch", "from monai.networks.nets import Classifier, DenseNet, HighResNet, resnet10", "from monai.visualize import GuidedBackpropGrad"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    dims, classes = p.pick([2, 2, 3]), p.int(2, 4)
    size = p.pick([16, 24]) if dims == 2 else 16
    network = p.pick([
        f"DenseNet({dims}, 1, {classes}, init_features=8, growth_rate=4, block_config=(2, 2))",
        f"resnet10(spatial_dims={dims}, n_input_channels=1, num_classes={classes})",
        f"Classifier({(1, *[size] * dims)}, {classes}, (4, 8), (2, 2), act='relu')",
        f"HighResNet({dims}, 1, {classes})" if dims == 2 else f"DenseNet({dims}, 1, {classes}, init_features=8, growth_rate=4, block_config=(1, 1))",
    ])
    harness.feature("network", network.split("(")[0])
    lines = [
        f"torch.manual_seed({p.int(0, 65535)})",
        f"network = {network}.eval()",
        f"image = torch.randn({(1, 1, *[size] * dims)})",
        f"found = GuidedBackpropGrad(copy.deepcopy(network))(image.clone(), index={p.int(0, classes - 1)})",
        "",
        "# the same map: every ReLU layer passes back only positive gradients of positive inputs",
        "for layer in network.modules():",
        "    if isinstance(layer, torch.nn.ReLU):",
        "        layer.inplace = False",
        "        layer.register_full_backward_hook(lambda layer, grad_in, grad_out: (grad_in[0].clamp(min=0),))",
        "pixels = image.clone().requires_grad_()",
        "score = network(pixels)[0, INDEX].sum()",
        "expected = torch.autograd.grad(score, pixels)[0]",
        "difference = float((found - expected).abs().max() / expected.abs().max().clamp(min=1e-20))",
    ]
    index = lines[3].split("index=")[1].rstrip(")")
    lines = [line.replace("INDEX", index) for line in lines]
    harness.code(*lines, 'print(f"largest difference, relative to the largest value: {difference:.3f}")', imports=IMPORTS)
    space = {"copy": copy, "torch": torch, "Classifier": Classifier, "DenseNet": DenseNet, "HighResNet": HighResNet, "resnet10": resnet10, "GuidedBackpropGrad": GuidedBackpropGrad}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    largest, difference = float(space["expected"].abs().max()), space["difference"]
    # The hooks refer to this namespace, and its score refers to the hooks through PyTorch's C++ code, where Python's
    # garbage collector does not look. Without this line, every network stays in memory.
    space.clear()
    if largest < 1e-12:  # no positive path from the score to the image
        return
    harness.check(difference < 0.01, "GuidedBackpropGrad does not guide the gradient in networks that do not name their ReLU layers \"relu\"", check="guided gradient",
                  expected="the map with guided ReLU layers", got=f"a relative difference of {difference:.3f}", priority=harness.HIGH,
                  why="GuidedBackpropGrad replaces the layers that have \"relu\" in their name. MONAI's ResNet, Classifier and HighResNet use other names for ReLU layers. "
                      "Nothing is replaced then, and the result is the plain gradient of VanillaGrad, without a warning. DenseNet names its layers relu1 and relu2, and its map is right.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=6))
