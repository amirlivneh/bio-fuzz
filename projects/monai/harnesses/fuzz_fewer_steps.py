#!/usr/bin/env python3
"""Fuzz the diffusion schedulers of MONAI with fewer sampling steps than training steps.

Diffusion models learn with about 1,000 steps and sample with fewer, set by ``set_timesteps``. Here every pixel comes
from a normal distribution with a known mean and standard deviation. The best possible model is then a formula, so an
error in the result comes from the scheduler and not from training. The samples must have the mean and the standard
deviation of the data. The tolerance is wide, because fewer steps are less exact: the samples can be too uniform, but
they cannot keep noise.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import torch

    from monai.networks.schedulers import DDIMScheduler, DDPMScheduler, PNDMScheduler

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

MODES = ["DDPM", "DDIM", "PNDM"]
IMPORTS = ["import torch", "from monai.networks.schedulers import DDIMScheduler, DDPMScheduler, PNDMScheduler"]
EVEN = [10, 20, 25, 40, 50, 100, 200, 250]  # these divide 1,000
UNEVEN = [30, 60, 150, 300, 350, 400]
MODEL = {
    "epsilon": "(x - a.sqrt() * image) / (1 - a).sqrt()",
    "sample": "image",
    "v_prediction": "(a.sqrt() * x - image) / (1 - a).sqrt()",
}
WHY = {
    "DDPM": "set_timesteps(n) selects n steps that are far apart, but step() always computes the sample of the time step just before (timestep - 1). "
            "The loop then goes to a much earlier time step, while the sample still has nearly all of its noise. There is no warning.",
    "DDIM": "set_timesteps(n) spaces the steps evenly from the last training step to 0, but step() moves by num_train_timesteps // num_inference_steps. "
            "If that division is not exact, each step is too short and noise stays in the sample.",
    "PNDM": "With the default skip_prk_steps=False, set_timesteps(n) replaces num_inference_steps with the number of model calls (n + 9). step() divides by this number, "
            "so each step is too short and noise stays in the sample.",
}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    kind = p.pick(MODES)
    steps = p.pick(UNEVEN if kind == "DDIM" else EVEN + UNEVEN)
    mean, std = p.float(-0.8, 0.8), p.float(0.1, 0.4)
    schedule = p.pick(["linear_beta", "scaled_linear_beta"])
    prediction = p.pick(["epsilon", "v_prediction"] if kind == "PNDM" else ["epsilon", "sample", "v_prediction"])
    options = ""
    if kind == "PNDM":
        options = f", skip_prk_steps={p.bool()}"
    else:
        options = ", clip_sample=False"
    harness.feature("scheduler", kind)
    lines = [
        f"mean, std = {mean:.3f}, {std:.3f}  # the images: independent pixels from this normal distribution",
        f"scheduler = {kind}Scheduler(num_train_timesteps=1000, schedule={schedule!r}, prediction_type={prediction!r}{options})",
        "",
        "def model(x, t):",
        "    # the best possible model for these images: the expected image, given the noisy one",
        "    a = scheduler.alphas_cumprod[t]",
        "    image = mean + a.sqrt() * std**2 / (a * std**2 + 1 - a) * (x - a.sqrt() * mean)",
        f"    return {MODEL[prediction]}",
        "",
        f"torch.manual_seed({p.int(0, 999)})",
        f"scheduler.set_timesteps({steps})",
        "x = torch.randn(1, 1, 64, 64)",
        "for t in scheduler.timesteps:",
        "    x, _ = scheduler.step(model(x, t), int(t), x)",
        "found = round(float(x.mean()), 3), round(float(x.std()), 3)",
    ]
    harness.code(*lines, 'print(f"mean and standard deviation: expected {(mean, std)}, got {found}")', imports=IMPORTS)
    space = {"torch": torch, "DDPMScheduler": DDPMScheduler, "DDIMScheduler": DDIMScheduler, "PNDMScheduler": PNDMScheduler}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    found = space["found"]
    good = abs(found[0] - round(mean, 3)) < 0.05 + 0.1 * abs(mean) and found[1] < 1.3 * std + 0.01
    harness.check(good, f"{kind}Scheduler leaves noise in the samples with fewer steps than in training", check=f"fewer steps: {kind}",
                  expected=(round(mean, 3), round(std, 3)), got=found, why=WHY[kind], priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
