#!/usr/bin/env python3
"""Fuzz the codebook of MONAI's VQ-VAE (``EMAQuantizer``): each feature vector gets the nearest of K learned codes.

Each input has a codebook and feature vectors that lie around 50 to 200 centers, as an encoder with fixed weights gives them.
Checks:

1. ``nearest``: each vector gets its nearest code, the loss is the scaled squared distance, the gradient goes through
   unchanged, and evaluation mode does not change the codebook.
2. ``first_steps``: a training step moves the codes toward the vectors by moving averages. Codes that got vectors in the first
   step are still in use after it.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.networks.layers.vector_quantizer  # noqa: F401 - the calls are in the source text below

IMPORTS = ["import torch", "from monai.networks.layers.vector_quantizer import EMAQuantizer"]
MODES = ["nearest", "first_steps"]


def run(lines):
    harness.code(*lines, imports=IMPORTS)
    space = {}
    exec("\n".join([*IMPORTS, *lines]), space)  # noqa: S102 -- source from the lines above
    return space


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    codes, size, centers = p.pick([64, 128, 256]), p.pick([8, 16, 32]), p.int(50, 200)
    dims = p.pick([2, 3])
    shape = (24, 24) if dims == 2 else (8, 8, 9)
    harness.feature("codebook", mode, codes, size, dims)
    lines = [
        f"torch.manual_seed({p.int(0, 9999)})",
        f"quantizer = EMAQuantizer(spatial_dims={dims}, num_embeddings={codes}, embedding_dim={size})",
        f"centers = torch.randn({centers}, {size})",
        "def features():",
        f"    x = centers[torch.randint(0, {centers}, (4, *{shape}))]",
        "    return (x + 0.1 * torch.randn_like(x)).movedim(-1, 1)",
    ]
    if mode == "nearest":
        space = run([
            *lines, "quantizer.eval()", "x = features().requires_grad_()", "before = quantizer.embedding.weight.clone()", "out, loss, index = quantizer(x)", "out.sum().backward()",
            "vectors = x.detach().movedim(1, -1)", f"best = torch.cdist(vectors.reshape(-1, {size}), before).min(dim=1).values", "chosen = before[index]",
            "away = (vectors - chosen).norm(dim=-1).flatten()",
            "result = [float((away - best).abs().max()), float((out.detach().movedim(1, -1) - chosen).abs().max()), float((loss / 0.25 - (vectors - chosen).square().mean()).abs()),",
            "          float((x.grad - 1).abs().max()), float((quantizer.embedding.weight - before).abs().max())]", "print(result)",
        ])
        harness.check(max(space["result"]) < 1e-2, "The quantizer does not give the nearest code, its loss or its gradient", check="codebook: nearest code",
                      expected="differences of 0 for distance, output, loss, gradient and codebook", got=space["result"], why="The decoder gets other values than the codebook holds.")
        return
    space = run([
        *lines, "quantizer.train()", "x = features()", "first = quantizer(x)[2].unique().numel()", "second = quantizer(x)[2].unique().numel()",
        "largest = float(quantizer.embedding.weight.abs().max())", "print(first, 'codes in use before the first training step,', second, 'after it, largest code value', largest)",
    ])
    harness.check(
        space["second"] >= space["first"] / 2, "The first training step of EMAQuantizer pushes most codes out of use", check="codebook: first training step",
        expected=f"about {space['first']} codes in use", got=f"{space['second']} codes in use, largest code value {space['largest']:.0f}",
        why="The average cluster size starts at 0, but the average of the vectors starts at the random codes. The division then multiplies a code without vectors by about 100,000, and moves a code "
        "with few vectors far away. The Sonnet implementation that the docstring names corrects both averages for their start. With a fixed encoder the lost codes do not come back in 600 steps; "
        "an encoder that is trained at the same time can reach some of them again.",
        priority=harness.MID,
    )


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
