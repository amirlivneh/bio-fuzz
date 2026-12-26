#!/usr/bin/env python3
"""Fuzz that MONAI networks can be copied and pickled at any time during training.

Training code keeps ``copy.deepcopy(network)`` as the best model so far, or as the slow average of the weights. Each
input builds a small network, may run a training or an evaluation step, copies the network with ``copy.deepcopy``
or ``pickle``, and compares the outputs of both.
"""

import copy
import pickle
import warnings

import torch

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.networks.nets as N

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
WHY = "Training that keeps the best model with copy.deepcopy stops at this line, or keeps a model that predicts something else."
NETWORKS = [
    "N.UNet(2, 1, 2, (4, 8), (2,), norm='instance')",
    "N.DynUNet(2, 1, 2, [3, 3, 3], [1, 2, 2], [2, 2])",
    "N.DynUNet(2, 1, 2, [3, 3, 3], [1, 2, 2], [2, 2], deep_supervision=True, deep_supr_num=1)",
    "N.DynUNet(2, 1, 2, [3, 3, 3, 3], [1, 2, 2, 2], [2, 2, 2], deep_supervision=True, deep_supr_num=2, res_block=True)",
    "N.SegResNetDS(2, 8, 1, 2, blocks_down=(1, 1), blocks_up=(1,), dsdepth=2)",
    "N.AttentionUnet(2, 1, 2, (4, 8), (2,))",
    "N.UNETR(1, 2, (16, 16), 8, 24, 48, 2, spatial_dims=2)",
    "N.ViT(1, (16, 16), (8, 8), 24, 48, 2, 2, spatial_dims=2, save_attn=True)",
    "N.VQVAE(2, 1, 1, channels=(8, 8), num_res_channels=8, num_res_layers=1, downsample_parameters=((2, 4, 1, 1),) * 2, upsample_parameters=((2, 4, 1, 1, 0),) * 2, num_embeddings=8, embedding_dim=4)",
    "N.HighResNet(2, 1, 2, norm_type='instance')",
    "N.Regressor((1, 16, 16), (2,), (4, 8), (2, 2))",
    "N.SegResNet(2, 8, 1, 2, blocks_down=(1, 1), blocks_up=(1,))",
]


def total(output):
    """The sum of all tensors of an output, for a backward pass."""
    if isinstance(output, torch.Tensor):
        return output.float().sum()
    return sum((total(x) for x in output if x is not None), torch.zeros(())) if isinstance(output, (list, tuple)) else torch.zeros(())


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    source = p.pick(NETWORKS)
    step = p.pick(["none", "train", "evaluate"])
    way = p.pick(["copy.deepcopy(net)", "pickle.loads(pickle.dumps(net))"])
    seed = p.int(0, 999)
    harness.feature("copy", source.split("(")[0], step, way.split("(")[0])
    lines = [f"torch.manual_seed({seed})", f"net = {source}", "x = torch.rand(2, 1, 16, 16)"]
    if step == "train":
        lines += ["out = net(x)", "(out if isinstance(out, torch.Tensor) else out[0]).sum().backward()  # one training step"]
    elif step == "evaluate":
        lines += ["net.eval()", "with torch.no_grad():", "    net(x)"]
    harness.code(*lines, f"other = {way}", "print(type(other))", imports=["import copy", "import pickle", "import torch", "import monai.networks.nets as N"])
    torch.manual_seed(seed)
    net = eval(source)  # noqa: S307 -- one of NETWORKS
    x = torch.rand(2, 1, 16, 16)
    if step == "train":
        total(net(x)).backward()
    elif step == "evaluate":
        net.eval()
        with torch.no_grad():
            net(x)
    try:
        other = copy.deepcopy(net) if way.startswith("copy") else pickle.loads(pickle.dumps(net))  # noqa: S301 -- made one step earlier
    except (RuntimeError, TypeError, AttributeError, pickle.PicklingError) as e:
        harness.check(False, f"{source.split('(')[0][2:]} cannot be copied after a forward pass", check=f"copies: {source.split('(')[0][2:]}", expected="a copy of the network", got=f"{type(e).__name__}: {str(e)[:120]}", why=WHY, priority=harness.MID)
    net.eval()
    other.eval()
    with torch.no_grad():
        want, found = float(total(net(x))), float(total(other(x)))
    harness.check(abs(want - found) <= 1e-4 * max(1.0, abs(want)), "The copy of a network predicts something else", check=f"copies: output of {source.split('(')[0][2:]}", expected=want, got=found, why=WHY, priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(NETWORKS), per=8), time_limit=30)
