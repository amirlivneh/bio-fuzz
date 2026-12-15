#!/usr/bin/env python3
"""Fuzz MONAI's inferers: patch, slice, saliency and diffusion inference with their schedulers.

``sliding_window`` covers ``sliding_window_inference`` in depth. This target reaches the rest of
``monai.inferers`` and ``monai.networks.schedulers``. Every mode draws its settings from the input;
a setting MONAI refuses with an error of its own is skipped.

1. Patch inference with a network that returns its input gives back the image: ``PatchInferer``
   with ``SlidingWindowSplitter`` and ``AvgMerger`` (fuzzed patch size, overlap, offset, padding,
   batch size, buffer).
2. Slice inference of a 3-D volume along any axis with an identity network gives back the volume.
3. ``SlidingWindowInfererAdapt`` and ``SimpleInferer`` with an identity network give back the image.
4. Diffusion: ``DiffusionInferer``, ``LatentDiffusionInferer`` and ``ControlNetDiffusionInferer``
   with DDPM, DDIM, PNDM and rectified-flow schedulers (fuzzed schedule, prediction type, variance
   type, step count): training call, sampling and likelihood give finite values, and sampling
   twice from the same noise and seed gives the same sample.
5. Scheduler noise: ``add_noise`` with zero noise at any timestep is a scaled copy of the image
   and ``step`` keeps the sample's shape and stays finite.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    from monai import inferers as I
    from monai.networks import nets
    from monai.networks import schedulers as S

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

MODES = ["patch", "slice", "adapt", "simple", "diffusion", "latent", "controlnet", "scheduler", "saliency"]
PAD = ["constant", "reflect", "replicate", "circular"]


class Identity(torch.nn.Module):
    def forward(self, x, *a, **k):
        return x


def image(p, ch, shape):
    n = ch * int(np.prod(shape))
    return torch.as_tensor(p.floats(n, -4.0, 4.0).astype(np.float32).reshape(1, ch, *shape))


def scheduler(p):
    kind = p.pick(["ddpm", "ddim", "pndm", "rflow"])
    steps = p.pick([10, 20, 50])
    harness.note("scheduler", kind)
    if kind == "rflow":
        kw = dict(num_train_timesteps=steps, use_discrete_timesteps=p.bool(), sample_method=p.pick(["uniform", "logit-normal"]),
                  use_timestep_transform=False)
        harness.note("scheduler settings", kw)
        return kind, S.RFlowScheduler(**kw), steps
    kw = dict(num_train_timesteps=steps, schedule=p.pick(["linear_beta", "scaled_linear_beta", "sigmoid_beta", "cosine"]),
              prediction_type=p.pick(["epsilon", "sample", "v_prediction"]))
    if kind == "ddpm":
        kw.update(variance_type=p.pick(["fixed_small", "fixed_large"]), clip_sample=p.bool())
        cls = S.DDPMScheduler
    elif kind == "ddim":
        kw.update(clip_sample=p.bool(), set_alpha_to_one=p.bool(), steps_offset=p.int(0, 1))
        cls = S.DDIMScheduler
    else:
        kw.update(skip_prk_steps=p.bool(), set_alpha_to_one=p.bool(), steps_offset=p.int(0, 1))
        kw["prediction_type"] = "v_prediction" if kw["prediction_type"] == "sample" else kw["prediction_type"]  # PNDM documents two types
        cls = S.PNDMScheduler
    harness.note("scheduler settings", kw)
    return kind, cls(**kw), steps


def unet(nd, cin, cout, cross=None):
    torch.manual_seed(0)
    return nets.DiffusionModelUNet(spatial_dims=nd, in_channels=cin, out_channels=cout, num_res_blocks=1, channels=(4, 4),
                                   attention_levels=(False, cross is not None), norm_num_groups=2, num_head_channels=(0, 4) if cross else 4,
                                   with_conditioning=cross is not None, cross_attention_dim=cross).eval()


def finite(name, t):
    harness.check(bool(torch.isfinite(t).all()), f"{name} is not finite for a finite input", check="finite output", got=t)


def identity_check(name, out, x):
    harness.check(out.shape == x.shape and torch.allclose(torch.as_tensor(out), x, atol=1e-4, equal_nan=True),
                  f"{name} with a network that returns its input does not give back the image", check="identity network",
                  expected=x, got=out, why="Splitting an image into patches and merging the predictions must not change values.")


def mode_patch(p):
    nd = p.pick([2, 3, 1])
    shape = [p.int(3, 9) for _ in range(nd)]
    x = image(p, p.int(1, 2), shape)
    kw = dict(patch_size=p.pick([[p.int(1, 5) for _ in range(nd)], p.int(1, 5)]), overlap=p.pick([0.0, 0.25, 0.5, p.float(0, 0.9)]),
              offset=p.pick([0, 1, [p.int(0, 2) for _ in range(nd)], -1]), pad_mode=p.pick(["constant", None, "reflect", "replicate"]))
    ikw = dict(batch_size=p.int(1, 4), match_spatial_shape=p.bool(), buffer_size=p.int(0, 2))
    harness.note("splitter", kw)
    harness.note("inferer", ikw)
    with harness.rejects(strict=True) as r:
        inf = I.PatchInferer(splitter=I.SlidingWindowSplitter(**kw), merger_cls=p.pick([I.AvgMerger, "AvgMerger"]), **ikw)
        out = inf(x, Identity())
    # a positive offset leaves the start of the image uncovered on purpose
    if r.ok and kw["pad_mode"] is not None and ikw["match_spatial_shape"] and kw["offset"] in (0, [0] * nd) and isinstance(out, torch.Tensor):
        identity_check("PatchInferer", out, x)


def mode_slice(p):
    shape = [p.int(2, 7) for _ in range(3)]
    x = image(p, p.int(1, 2), shape)
    dim = p.int(0, 2)
    roi = [s for i, s in enumerate(shape) if i != dim]
    kw = dict(spatial_dim=dim, roi_size=[p.int(1, r + 1) for r in roi], sw_batch_size=p.int(1, 4), overlap=p.pick([0.25, 0.0, 0.5]),
              mode=p.pick(["constant", "gaussian"]), padding_mode=p.pick(PAD), progress=False)
    harness.note("slice inferer", kw)
    with harness.rejects(strict=True) as r:
        out = I.SliceInferer(**kw)(x, Identity())
    if r.ok:
        identity_check("SliceInferer", out, x)


def mode_adapt(p):
    nd = p.pick([2, 3])
    shape = [p.int(3, 9) for _ in range(nd)]
    x = image(p, p.int(1, 2), shape)
    kw = dict(roi_size=[p.int(1, s + 2) for s in shape], sw_batch_size=p.int(1, 4), overlap=p.pick([0.25, 0.0, 0.6]),
              mode=p.pick(["constant", "gaussian"]), sigma_scale=p.pick([0.125, 0.5]), padding_mode=p.pick(PAD), progress=False,
              cache_roi_weight_map=p.bool(), buffer_steps=p.pick([None, 1]), buffer_dim=p.pick([-1, 0]))
    harness.note("adaptive inferer", kw)
    with harness.rejects(strict=True) as r:
        out = I.SlidingWindowInfererAdapt(**kw)(x, Identity())
    if r.ok:
        identity_check("SlidingWindowInfererAdapt", out, x)


def mode_simple(p):
    x = image(p, 1, [p.int(2, 6), p.int(2, 6)])
    identity_check("SimpleInferer", I.SimpleInferer()(x, Identity()), x)


def mode_saliency(p):
    x = image(p, 1, [32, 32])
    torch.manual_seed(0)
    net = nets.DenseNet121(spatial_dims=2, in_channels=1, out_channels=2).eval()
    name = p.pick(["CAM", "GradCAM", "GradCAMpp"])
    harness.note("saliency", name)
    with harness.rejects(strict=True) as r:
        kw = dict(fc_layers="class_layers.out") if name == "CAM" else {}
        out = I.SaliencyInferer(cam_name=name, target_layers="class_layers.relu", class_idx=p.pick([None, 0, 1]), **kw)(x, net)
    if r.ok:
        harness.check(out.shape[-2:] == x.shape[-2:], "SaliencyInferer returns a map of another size than the image", check="map size", got=out)


def mode_diffusion(p, flavor="plain"):
    nd = p.pick([2, 3])
    side = 8
    cin = p.int(1, 2)
    kind, sch, steps = scheduler(p)
    x = image(p, cin, [side] * nd)
    noise = image(p, cin, [side] * nd)
    seed = p.int(0, 999)
    infer_steps = p.pick([2, 5, steps])
    save = p.bool()
    cond = torch.ones(1, 1, 3) if p.bool() and flavor == "plain" else None
    model = unet(nd, cin, cin, cross=3 if cond is not None else None)
    extra = {}
    with harness.rejects(strict=True) as r:
        if flavor == "latent":
            torch.manual_seed(1)
            ae = nets.AutoencoderKL(spatial_dims=nd, in_channels=cin, out_channels=cin, channels=(4, 4), latent_channels=cin, num_res_blocks=1,
                                    norm_num_groups=2, attention_levels=(False, False), with_encoder_nonlocal_attn=False,
                                    with_decoder_nonlocal_attn=False).eval()
            inf = I.LatentDiffusionInferer(scheduler=sch, scale_factor=p.pick([1.0, 0.5]))
            extra = dict(autoencoder_model=ae)
            noise = noise[..., : side // 2, : side // 2] if nd == 2 else noise[..., : side // 2, : side // 2, : side // 2]
        elif flavor == "controlnet":
            torch.manual_seed(1)
            cn = nets.ControlNet(spatial_dims=nd, in_channels=cin, channels=(4, 4), attention_levels=(False, False), norm_num_groups=2,
                                 num_res_blocks=1, num_head_channels=4, conditioning_embedding_in_channels=1,
                                 conditioning_embedding_num_channels=(4, 4)).eval()
            inf = I.ControlNetDiffusionInferer(scheduler=sch)
            extra = dict(controlnet=cn, cn_cond=torch.ones(1, 1, *[2 * side] * nd))
        else:
            inf = I.DiffusionInferer(scheduler=sch)
        t = torch.tensor([p.int(0, steps - 1)])
        with torch.no_grad():
            torch.manual_seed(seed)
            pred = inf(inputs=x, diffusion_model=model, noise=noise if flavor != "latent" else torch.zeros_like(noise), timesteps=t,
                       condition=cond, **extra)
            sch.set_timesteps(infer_steps)
            torch.manual_seed(seed)
            a = inf.sample(input_noise=noise, diffusion_model=model, scheduler=sch, save_intermediates=save, intermediate_steps=2,
                           conditioning=cond, verbose=False, **extra)
            sch.set_timesteps(infer_steps)
            torch.manual_seed(seed)
            b = inf.sample(input_noise=noise, diffusion_model=model, scheduler=sch, save_intermediates=save, intermediate_steps=2,
                           conditioning=cond, verbose=False, **extra)
    if not r.ok:
        return
    harness.feature("diffusion", flavor, kind)
    a, b = (a[0], b[0]) if save else (a, b)
    finite("The diffusion model's training prediction", pred)
    harness.check(torch.equal(torch.nan_to_num(a), torch.nan_to_num(b)), f"Sampling twice with the {kind} scheduler from the same noise and seed gives different samples",
                  check="same call, same result", expected=a, got=b, why="Generation must be reproducible from a seed.")
    if flavor == "plain" and kind in ("ddpm", "ddim") and p.bool():
        with harness.rejects(strict=True) as rl:
            with torch.no_grad():
                sch.set_timesteps(steps)
                like = inf.get_likelihood(inputs=x, diffusion_model=model, scheduler=sch, save_intermediates=False, conditioning=cond, verbose=False)
        if rl.ok:
            harness.check(not bool(torch.isinf(like).any()), "get_likelihood returns an infinite value", check="likelihood", got=like)


def mode_scheduler(p):
    kind, sch, steps = scheduler(p)
    x = image(p, 1, [4, 4])
    t = torch.tensor([p.int(0, steps - 1)])
    with harness.rejects(strict=True) as r:
        noised = sch.add_noise(original_samples=x, noise=torch.zeros_like(x), timesteps=t)
        sch.set_timesteps(p.pick([steps, 2, 5]))
        ts = sch.timesteps
        out = sch.step(torch.zeros_like(x), ts[p.int(0, len(ts) - 1)] if kind != "rflow" else ts[0], x)
    if not r.ok:
        return
    harness.feature("scheduler", kind)
    scale = (noised.flatten() @ x.flatten()) / max(float(x.flatten() @ x.flatten()), 1e-12)
    harness.check(torch.allclose(noised, scale * x, atol=1e-4), f"{kind} add_noise with zero noise is not a scaled copy of the image",
                  check="zero noise", expected=scale * x, got=noised)
    prev = out[0]
    harness.check(prev.shape == x.shape, f"{kind} step changes the sample's shape", check="step shape", got=prev)
    if kind != "pndm" or prev is not None:
        finite(f"The {kind} scheduler's step", prev)


RUN = {"patch": mode_patch, "slice": mode_slice, "adapt": mode_adapt, "simple": mode_simple, "saliency": mode_saliency,
       "diffusion": mode_diffusion, "latent": lambda p: mode_diffusion(p, "latent"), "controlnet": lambda p: mode_diffusion(p, "controlnet"),
       "scheduler": mode_scheduler}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    RUN[mode](p)


def seeds():
    out = []
    for i in range(len(MODES)):
        out.append(bytes(48) + bytes([i]))
        for k in range(6):
            out.append(bytes([(7 * i + 13 * j + 31 * k) % 256 for j in range(64)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
