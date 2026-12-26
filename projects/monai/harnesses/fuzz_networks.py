#!/usr/bin/env python3
"""Fuzz MONAI's segmentation and classification networks for predictions that depend on context.

Each input picks a network (UNet, BasicUNet, AttentionUnet, SegResNet, DynUNet, DenseNet121) and
its architecture settings (spatial dims, channels, depth, strides, residual units, normalization,
activation, dropout...), builds it with fixed random weights in eval mode, and feeds an image whose
size is fuzzed within what the architecture accepts. Checks:

1. The output has the documented shape (same spatial size as the input for segmentation networks).
2. The output is finite for a finite input.
3. Batch invariance: a sample's prediction is the same alone and inside a batch, in eval mode.
4. Determinism: two forward passes give identical outputs.
5. A state_dict round trip into a freshly built network gives identical outputs.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    from monai.networks import nets

import warnings  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)


def _build(p, nd):
    """(network name, constructor kwargs, required divisor of the spatial size)."""
    name = p.pick(["UNet", "BasicUNet", "AttentionUnet", "SegResNet", "DynUNet", "DenseNet121"])
    cin, cout = p.int(1, 3), p.int(1, 3)
    norm = p.pick(["batch", "instance", ("group", {"num_groups": 1})])
    act = p.pick(["relu", "prelu", ("leakyrelu", {"negative_slope": 0.1})])
    if name == "UNet":
        depth = p.int(2, 3)
        strides = [p.pick([1, 2]) for _ in range(depth - 1)]
        kw = dict(spatial_dims=nd, in_channels=cin, out_channels=cout, channels=[4 * 2**i for i in range(depth)],
                  strides=strides, num_res_units=p.int(0, 2), norm=norm, act=act, kernel_size=p.pick([3, 5]),
                  dropout=0.0, bias=p.bool(), adn_ordering=p.pick(["NDA", "ADN", "AN"]))
        return name, kw, int(np.prod(strides))
    if name == "BasicUNet":
        return name, dict(spatial_dims=nd, in_channels=cin, out_channels=cout, features=(4, 4, 8, 8, 16, 4),
                          act=act, norm=norm, bias=p.bool(), upsample=p.pick(["deconv", "pixelshuffle", "nontrainable"])), 16
    if name == "AttentionUnet":
        depth = p.int(2, 3)
        return name, dict(spatial_dims=nd, in_channels=cin, out_channels=cout, channels=[4 * 2**i for i in range(depth)],
                          strides=[2] * (depth - 1), kernel_size=3, up_kernel_size=3), 2 ** (depth - 1)
    if name == "SegResNet":
        blocks = p.int(1, 3)
        return name, dict(spatial_dims=nd, in_channels=cin, out_channels=cout, init_filters=4,
                          blocks_down=tuple([1] * blocks), blocks_up=tuple([1] * (blocks - 1)),
                          norm=("group", {"num_groups": 2}), use_conv_final=True,
                          upsample_mode=p.pick(["deconv", "nontrainable", "pixelshuffle"])), 2 ** (blocks - 1)
    if name == "DynUNet":
        depth = p.int(3, 4)  # DynUNet needs at least 3 levels
        strides = [1] + [p.pick([1, 2]) for _ in range(depth - 1)]
        return name, dict(spatial_dims=nd, in_channels=cin, out_channels=cout, kernel_size=[3] * depth, strides=strides,
                          upsample_kernel_size=strides[1:], filters=[4 * 2**i for i in range(depth)],
                          norm_name=p.pick(["instance", "batch"]), res_block=p.bool()), int(np.prod(strides))
    return name, dict(spatial_dims=nd, in_channels=cin, out_channels=cout, init_features=8, growth_rate=4,
                      dropout_prob=0.0), 32


_cache: dict = {}


def _net(name, kw, seed):
    key = (name, repr(sorted(kw.items())), seed)
    if key not in _cache:
        if len(_cache) > 32:
            _cache.clear()
        torch.manual_seed(seed)
        net = getattr(nets, name)(**kw)
        # give normalization layers non-trivial running statistics so eval mode uses them
        with torch.no_grad():
            for m in net.modules():
                if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
                    m.running_mean.uniform_(-0.5, 0.5)
                    m.running_var.uniform_(0.5, 2.0)
        _cache[key] = net.eval()
    return _cache[key]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    nd = p.pick([2, 3])
    name, kw, div = _build(p, nd)
    # at least 2 voxels per side at the bottleneck: instance norm needs more than one element
    mult = [p.int(2, 3) for _ in range(nd)]
    size = [div * m if div > 1 else p.int(4, 12) for m in mult]
    if name == "DenseNet121":
        size = [32 * m for m in mult] if nd == 2 else [32] * nd
    if int(np.prod(size)) * kw["in_channels"] > 40000:
        return
    batch = p.int(2, 3)
    pos = p.int(0, batch - 1)
    seed = p.int(0, 1000)
    data_seed = p.int(0, 2**31 - 1)

    call = f"nets.{name}(" + ", ".join(f"{k}={v!r}" for k, v in kw.items()) + ")"
    harness.note("network", call)
    harness.note("input", f"batch {batch} x {kw['in_channels']} channels x {tuple(size)}, standard normal (seed {data_seed}); "
                          f"sample {pos} also run alone")
    harness.code(
        f"torch.manual_seed({seed})",
        f"net = {call}.eval()",
        f"x = torch.from_numpy(np.random.default_rng({data_seed}).normal(size={[batch, kw['in_channels'], *size]}).astype(np.float32))",
        "with torch.no_grad():",
        f"    print((net(x)[{pos}:{pos + 1}] - net(x[{pos}:{pos + 1}])).abs().max())",
        imports=["import numpy as np", "import torch", "from monai.networks import nets"],
    )
    net = _net(name, kw, seed)
    x = torch.from_numpy(np.random.default_rng(data_seed).normal(size=[batch, kw["in_channels"], *size]).astype(np.float32))
    with torch.no_grad():
        out = net(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        if name == "DenseNet121":
            exp = (batch, kw["out_channels"])
        else:
            exp = (batch, kw["out_channels"], *size)
        harness.check(tuple(out.shape) == exp, f"{name} returns the wrong output shape", check="output shape",
                      expected=exp, got=tuple(out.shape),
                      why="Segmentation networks must return one prediction per input voxel.")
        harness.check(torch.isfinite(out).all(), f"{name} returns NaN or inf for a finite input", check="finite output",
                      got=out)
        solo = net(x[pos:pos + 1])
        solo = solo[0] if isinstance(solo, (list, tuple)) else solo
        err = float((out[pos:pos + 1] - solo).abs().max())
        scale = float(out.abs().max()) + 1e-6
        harness.check(err <= 1e-3 * max(1.0, scale), f"{name} in eval mode predicts differently for a sample inside a batch than alone",
                      check="batch invariance (eval)", expected=solo, got=out[pos:pos + 1],
                      why="In eval mode each sample's prediction must not depend on the other samples in the batch; "
                          "otherwise the same scan gets a different segmentation depending on what it was batched with.")
        again = net(x)
        again = again[0] if isinstance(again, (list, tuple)) else again
        harness.check(torch.equal(out, again), f"{name} gives different outputs for two identical forward passes",
                      check="determinism", expected=out, got=again,
                      why="Inference should be reproducible.")
        torch.manual_seed(seed + 1)
        fresh = getattr(nets, name)(**kw)
        fresh.load_state_dict(net.state_dict())
        fresh.eval()
        rel = fresh(x)
        rel = rel[0] if isinstance(rel, (list, tuple)) else rel
        harness.check(torch.allclose(rel, out, atol=1e-6, rtol=1e-5),
                      f"{name} predicts differently after a state_dict round trip", check="state_dict round trip",
                      expected=out, got=rel,
                      why="A saved checkpoint must reproduce the model that was validated.")


if __name__ == "__main__":
    harness.run(test_one_input)
