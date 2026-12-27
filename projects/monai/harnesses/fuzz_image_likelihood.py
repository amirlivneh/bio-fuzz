#!/usr/bin/env python3
"""Fuzz the likelihood of images in MONAI's diffusion inferer with images whose exact likelihood is known.

``DiffusionInferer.get_likelihood`` says how probable an image is for a diffusion model, for example to find unusual
scans. Here every pixel comes from a normal distribution, so the exact value is a formula, and the best possible model
is one too. The method of MONAI computes an upper bound of the negative log-likelihood. For a perfect model with 1,000
steps, the bound is about 1.3 nats per pixel above the exact value. The check allows 3 nats.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch
    from scipy.stats import norm

    from monai.inferers import DiffusionInferer
    from monai.networks.schedulers import DDPMScheduler

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

IMPORTS = ["import numpy as np", "import torch", "from scipy.stats import norm", "from monai.inferers import DiffusionInferer", "from monai.networks.schedulers import DDPMScheduler"]
MODEL = {"epsilon": "(x - a.sqrt() * image) / (1 - a).sqrt()", "sample": "image", "v_prediction": "(a.sqrt() * x - image) / (1 - a).sqrt()"}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    prediction = p.pick([*MODEL])
    variance = p.pick(["fixed_small", "fixed_small", "fixed_large"])
    lines = [
        f"mean, std = {p.float(-0.3, 0.3):.3f}, {p.float(0.1, 0.3):.3f}  # the images: independent pixels from this normal distribution, as whole numbers from 0 to 255 scaled to -1 to 1",
        f"torch.manual_seed({p.int(0, 999)})",
        "images = torch.round(((mean + std * torch.randn(2, 1, 16, 16)).clamp(-1, 1) + 1) * 127.5) / 127.5 - 1",
        f"scheduler = DDPMScheduler(num_train_timesteps=1000, schedule={p.pick(['linear_beta', 'scaled_linear_beta'])!r}, prediction_type={prediction!r}, variance_type={variance!r}, clip_sample=False)",
        "",
        "class Model(torch.nn.Module):",
        "    # the best possible model for these images: the expected image, given the noisy one",
        "    def forward(self, x, timesteps, context=None):",
        "        a = scheduler.alphas_cumprod[timesteps].view(-1, 1, 1, 1)",
        "        image = mean + a.sqrt() * std**2 / (a * std**2 + 1 - a) * (x - a.sqrt() * mean)",
        f"        return {MODEL[prediction]}",
        "",
        "found = float(DiffusionInferer(scheduler).get_likelihood(images, Model(), verbose=False).mean())",
        "pixels = images.numpy().astype(float)",
        "exact = float(-np.log(norm.cdf(pixels + 1 / 255, mean, std) - norm.cdf(pixels - 1 / 255, mean, std)).mean())",
    ]
    harness.feature("variance", variance)
    harness.code(*lines, 'print(f"negative log-likelihood for each pixel: exact {exact:.2f}, got {found:.2f}")', imports=IMPORTS)
    space = {"np": np, "torch": torch, "norm": norm, "DiffusionInferer": DiffusionInferer, "DDPMScheduler": DDPMScheduler}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    found, exact = space["found"], space["exact"]
    harness.check(found < exact + 3, "DiffusionInferer.get_likelihood rates ordinary images as nearly impossible with the default variance_type", check="image likelihood",
                  expected=f"at most {exact + 3:.2f}, the exact value is {exact:.2f}", got=round(found, 2), priority=harness.HIGH,
                  why="With variance_type=\"fixed_small\", the default, the variance of the last step (t = 0) is 1e-20. The last step then gives nearly every pixel the smallest probability, 1e-12, "
                      "because the model is not exact to one gray level. The code of OpenAI that MONAI adapted uses the variance of t = 1 at t = 0. With that value, the result is close to the exact one.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(3, per=6))
