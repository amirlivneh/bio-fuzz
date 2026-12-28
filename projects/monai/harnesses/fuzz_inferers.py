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
6. Scheduler formulas with a perfect model (the model output is computed from the known image and
   noise): DDPM, DDIM and rectified-flow steps land on the path of the diffusion process and predict
   the image; ``reversed_step``, ``get_velocity``, ``add_noise`` and ``sample_timesteps``.
7. The network gets what the caller passes for it (after another mode): a second image, cut into the same patches as
   the first one, and plain settings.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    from monai import inferers as I
    from monai.networks import nets
    from monai.networks import schedulers as S

    import saliency

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

MODES = ["patch", "slice", "adapt", "simple", "diffusion", "latent", "controlnet", "scheduler", "saliency", "exact"]
PAD = ["constant", "reflect", "replicate", "circular"]


class Identity(torch.nn.Module):
    """A network that returns its input, as a new tensor like every real network: some inferers write into the result."""

    def forward(self, x, *a, **k):
        return x.clone()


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
                  f"{name} with a network that returns its input does not give back the image", check="identity network" + ("" if name == "SliceInferer" else f": {name}"),
                  expected=x, got=out, why="Splitting an image into patches and merging the predictions must not change values.")


def mode_patch(p):
    nd = p.pick([2, 3, 1])
    shape = [p.int(3, 9) for _ in range(nd)]
    x = image(p, p.int(1, 2), shape)
    kw = dict(patch_size=p.pick([[p.int(1, 5) for _ in range(nd)], p.int(1, 5)]), overlap=p.pick([0.0, 0.25, 0.5, p.float(0, 0.9)]),
              offset=p.pick([0, 1, [p.int(0, 2) for _ in range(nd)], -1]), pad_mode=p.pick(["constant", None, "reflect", "replicate"]))
    if np.min(kw["patch_size"]) == 1:
        kw["overlap"] = 0.0  # patches of one voxel cannot overlap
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
    kw = dict(spatial_dim=dim, roi_size=[max(p.int(1, r + 1), 2) for r in roi], sw_batch_size=p.int(1, 4), overlap=p.pick([0.25, 0.0, 0.5]),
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
    if kind == "pndm":
        infer_steps = max(infer_steps, 5)  # this scheduler starts with four Runge-Kutta steps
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
        sch.set_timesteps(max(p.pick([steps, 2, 5]), 5 if kind == "pndm" else 2))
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


def mode_exact(p):
    """Scheduler formulas with a perfect model: the model output is computed from the known image and noise."""
    why = ("A sampler walks from noise to an image in many steps. A step that lands beside the path of the diffusion process adds an error at every step, "
           "and the sample is no longer what the model learned.")
    kind = p.pick(["ddim", "ddpm", "rflow", "velocity"])
    harness.feature("exact scheduler", kind)
    x0, eps = image(p, 2, [3, 3]), image(p, 2, [3, 3]) / 2
    if kind == "rflow":
        total = p.pick([1000, 100])
        discrete, transform = p.bool(), p.bool()
        steps = p.int(1, 30)
        sch = S.RFlowScheduler(num_train_timesteps=total, use_discrete_timesteps=discrete, use_timestep_transform=transform, base_img_size_numel=8, spatial_dim=2,
                               sample_method=p.pick(["uniform", "logit-normal"]))
        harness.note("settings", dict(num_train_timesteps=total, use_discrete_timesteps=discrete, use_timestep_transform=transform, num_inference_steps=steps))
        harness.code(f"scheduler = RFlowScheduler(num_train_timesteps={total}, use_discrete_timesteps={discrete}, use_timestep_transform={transform}, base_img_size_numel=8, spatial_dim=2)",
                     f"scheduler.set_timesteps({steps}, input_img_size_numel=9)", "# every step gets the exact velocity (image - noise) and the next timestep, as DiffusionInferer.sample does",
                     imports=["from monai.networks.schedulers import RFlowScheduler"])
        torch.manual_seed(p.int(0, 50))
        drawn = sch.sample_timesteps(torch.zeros(6, 2, 3, 3))
        check_ = harness.check
        check_(drawn.shape == (6,) and bool(((drawn >= 0) & (drawn <= total)).all()) and (drawn.dtype == torch.long) == (discrete and not transform),
               "RFlowScheduler.sample_timesteps draws timesteps outside the training range, or of another kind than asked", check="exact: rflow drawn timesteps",
               expected=f"6 values in [0, {total}]", got=drawn.tolist(), why=why)
        t = torch.tensor([p.int(0, total), p.int(0, total)])
        pair = torch.cat([x0, x0 * 2]), torch.cat([eps, -eps])
        noisy = sch.add_noise(pair[0], pair[1], t)
        want = torch.stack([(1 - t[i] / total) * pair[0][i] + (t[i] / total) * pair[1][i] for i in range(2)])
        check_(torch.allclose(noisy, want, atol=1e-4), "RFlowScheduler.add_noise is not the straight line between the image and the noise", check="exact: rflow add_noise",
               expected=want, got=noisy, why=why)
        sch.set_timesteps(steps, input_img_size_numel=9)
        ts = sch.timesteps
        after = torch.cat((ts[1:], torch.zeros(1, dtype=ts.dtype)))
        x = (1 - ts[0] / total) * x0 + (ts[0] / total) * eps
        for now, then in zip(ts, after):
            x, guess = sch.step(x0 - eps, now, x, then)
            if discrete:  # with continuous timesteps the sample drifts off the path (the finding below), and the prediction with it
                check_(torch.allclose(guess, x0, atol=1e-3), "RFlowScheduler.step with the exact velocity does not predict the image", check="exact: rflow prediction",
                       expected=x0, got=guess, why=why)
        scale = float((x0 - eps).abs().max()) + 1e-6
        off = float((x - x0).abs().max()) / scale
        harness.check(off < 2e-3, "RFlowScheduler steps with the exact velocity do not end on the image: with continuous timesteps every step is too long",
                      check="exact: rflow path end", expected="the image (relative error under 0.002)", got=f"relative error {off:.4f} after {steps} steps", priority=harness.LOW,
                      why=why + " `step` cuts `next_timestep` to a whole number, so a step from 966.5 to 933.5 has the length of a step to 933.")
        return
    total = p.pick([50, 20, 1000])
    schedule = p.pick(["linear_beta", "scaled_linear_beta", "sigmoid_beta"])
    prediction = p.pick(["epsilon", "sample", "v_prediction"])
    if kind == "velocity":
        sch = p.pick([S.DDPMScheduler, S.DDIMScheduler, S.PNDMScheduler])(num_train_timesteps=total, schedule=schedule)
        t = torch.tensor([p.int(0, total - 1), p.int(0, total - 1)])
        a = sch.alphas_cumprod[t].view(2, 1, 1, 1)
        pair = torch.cat([x0, eps]), torch.cat([eps, x0])
        harness.note("settings", dict(scheduler=type(sch).__name__, num_train_timesteps=total, schedule=schedule, timesteps=t.tolist()))
        harness.code(f"scheduler = {type(sch).__name__}(num_train_timesteps={total}, schedule={schedule!r})", f"scheduler.get_velocity(image, noise, torch.tensor({t.tolist()}))",
                     imports=[f"from monai.networks.schedulers import {type(sch).__name__}"])
        noisy, velocity = sch.add_noise(pair[0], pair[1], t), sch.get_velocity(pair[0], pair[1], t)
        harness.check(torch.allclose(noisy, a.sqrt() * pair[0] + (1 - a).sqrt() * pair[1], atol=1e-4), "add_noise differs from sqrt(a) image + sqrt(1 - a) noise for a batch of timesteps",
                      check="exact: add_noise", expected=a.sqrt() * pair[0] + (1 - a).sqrt() * pair[1], got=noisy, why=why)
        harness.check(torch.allclose(velocity, a.sqrt() * pair[1] - (1 - a).sqrt() * pair[0], atol=1e-4), "get_velocity differs from sqrt(a) noise - sqrt(1 - a) image",
                      check="exact: velocity", expected=a.sqrt() * pair[1] - (1 - a).sqrt() * pair[0], got=velocity, why=why)
        # the image and the noise come back from the noisy sample and the velocity
        back = a.sqrt() * noisy - (1 - a).sqrt() * velocity
        harness.check(torch.allclose(back, pair[0], atol=1e-3), "the noisy sample and the velocity of the same timestep do not give the image back", check="exact: velocity inverse",
                      expected=pair[0], got=back, why=why)
        return

    def output(a):
        return eps if prediction == "epsilon" else x0 if prediction == "sample" else a.sqrt() * eps - (1 - a).sqrt() * x0

    def at(a):
        return a.sqrt() * x0 + (1 - a).sqrt() * eps

    def near(got, want, a, name, text):
        tol = 2e-4 * (1 + float(1 / a.sqrt())) * (1 + float(want.abs().max()))
        harness.check(torch.allclose(got, want, atol=tol), text, check=name, expected=want, got=got, why=why)

    if kind == "ddim":
        steps = p.pick([total, total // 2, 5, 10])
        to_one = p.bool()
        sch = S.DDIMScheduler(num_train_timesteps=total, schedule=schedule, prediction_type=prediction, clip_sample=False, set_alpha_to_one=to_one)
        sch.set_timesteps(steps)
        jump = total // steps
        t = int(sch.timesteps[steps - 1 - p.int(0, steps - 1)])
        eta = p.pick([0.0, 0.0, 1.0, 0.5])
        seed = p.int(0, 50)
        harness.note("settings", dict(num_train_timesteps=total, schedule=schedule, prediction_type=prediction, set_alpha_to_one=to_one, num_inference_steps=steps, timestep=t, eta=eta))
        harness.code(f"scheduler = DDIMScheduler(num_train_timesteps={total}, schedule={schedule!r}, prediction_type={prediction!r}, clip_sample=False, set_alpha_to_one={to_one})",
                     f"scheduler.set_timesteps({steps})", f"scheduler.step(model_output, {t}, noisy, eta={eta})  # model_output is exact for the known image and noise",
                     imports=["from monai.networks.schedulers import DDIMScheduler"])
        a = sch.alphas_cumprod[t]
        a_prev = sch.alphas_cumprod[t - jump] if t - jump >= 0 else sch.final_alpha_cumprod
        check_one = bool(to_one) == bool(float(sch.final_alpha_cumprod) == 1.0)
        harness.check(check_one, "DDIMScheduler does not follow set_alpha_to_one for the last step", check="exact: ddim final alpha", expected=to_one, got=float(sch.final_alpha_cumprod), why=why)
        prev, guess = sch.step(output(a), t, at(a), eta=eta, generator=torch.Generator().manual_seed(seed))
        near(guess, x0, a, "exact: ddim prediction", "DDIMScheduler.step with an exact model output does not predict the image")
        sigma = eta * ((1 - a_prev) / (1 - a) * (1 - a / a_prev)).sqrt()
        want = a_prev.sqrt() * x0 + (1 - a_prev - sigma**2).clamp(min=0).sqrt() * eps
        if eta > 0:
            want = want + sigma * torch.randn(x0.shape, generator=torch.Generator().manual_seed(seed))
        near(prev, want, a, "exact: ddim step", "DDIMScheduler.step with an exact model output does not land on the diffusion path of the previous timestep")
        if t + jump < total:
            a_next = sch.alphas_cumprod[t + jump]
            later, guess = sch.reversed_step(output(a), t, at(a))
            near(guess, x0, a, "exact: ddim reversed prediction", "DDIMScheduler.reversed_step with an exact model output does not predict the image")
            near(later, at(a_next), a, "exact: ddim reversed step", "DDIMScheduler.reversed_step with an exact model output does not land on the diffusion path of the next timestep")
            back, _ = sch.step(output(a_next), t + jump, later)
            near(back, at(a), min(a, a_next), "exact: ddim there and back", "A DDIM step after a reversed step does not return to the sample")
        return
    variance = p.pick(["fixed_small", "fixed_large", "learned", "learned_range"])
    sch = S.DDPMScheduler(num_train_timesteps=total, schedule=schedule, prediction_type=prediction, variance_type=variance, clip_sample=False)
    t = p.pick([p.int(1, total - 1), 0, p.int(1, total - 1), total - 1])
    seed = p.int(0, 50)
    edge = p.pick([1.0, -1.0])
    a = sch.alphas_cumprod[t]
    a_prev = sch.alphas_cumprod[t - 1] if t > 0 else torch.tensor(1.0)
    beta = sch.betas[t]
    small = ((1 - a_prev) / (1 - a) * beta)
    model_output = output(a)
    if variance in ("learned", "learned_range"):
        second = torch.full_like(x0, 0.25) if variance == "learned" else torch.full_like(x0, edge)
        model_output = torch.cat([model_output, second], dim=1)
    harness.note("settings", dict(num_train_timesteps=total, schedule=schedule, prediction_type=prediction, variance_type=variance, timestep=t,
                                  predicted_variance=None if variance.startswith("fixed") else (0.25 if variance == "learned" else edge)))
    harness.code(f"scheduler = DDPMScheduler(num_train_timesteps={total}, schedule={schedule!r}, prediction_type={prediction!r}, variance_type={variance!r}, clip_sample=False)",
                 f"scheduler.step(model_output, {t}, noisy, generator=torch.Generator().manual_seed({seed}))  # model_output is exact for the known image and noise",
                 imports=["from monai.networks.schedulers import DDPMScheduler"])
    prev, guess = sch.step(model_output, t, at(a), generator=torch.Generator().manual_seed(seed))
    near(guess, x0, a, "exact: ddpm prediction", "DDPMScheduler.step with an exact model output does not predict the image")
    mean = (a_prev.sqrt() * beta / (1 - a)) * x0 + (sch.alphas[t].sqrt() * (1 - a_prev) / (1 - a)) * at(a)
    near(sch._get_mean(t, x0, at(a)), mean, a, "exact: ddpm mean", "DDPMScheduler._get_mean differs from the mean of the posterior q(x[t-1] | x[t], x[0])")
    if t == 0:
        near(prev, x0, a, "exact: ddpm last step", "The last DDPM step with an exact model output does not return the image without noise")
        return
    var = {"fixed_small": small.clamp(min=1e-20), "fixed_large": beta, "learned": torch.tensor(0.25), "learned_range": beta if edge > 0 else small}[variance]
    want = mean + var.sqrt() * torch.randn(model_output[:, :2].shape, generator=torch.Generator().manual_seed(seed))
    near(prev, want, a, "exact: ddpm step", "DDPMScheduler.step does not return the posterior mean plus noise of the chosen variance")


RUN = {"patch": mode_patch, "slice": mode_slice, "adapt": mode_adapt, "simple": mode_simple, "saliency": mode_saliency,
       "diffusion": mode_diffusion, "latent": lambda p: mode_diffusion(p, "latent"), "controlnet": lambda p: mode_diffusion(p, "controlnet"),
       "scheduler": mode_scheduler, "exact": mode_exact}


class Shifted(torch.nn.Module):
    """A network with more arguments than the image, like a model that takes a second image or a guidance scale."""

    def forward(self, x, condition=None, gain=1.0, bias=0.0):
        out = x * gain + bias
        return out if condition is None else out + 2 * condition


def arguments(p):
    """What the caller passes for the network must reach it: a second image cut like the first one, and plain settings."""
    kind = p.pick(["SlidingWindowInferer", "SlidingWindowInfererAdapt", "PatchInferer", "SliceInferer", "SimpleInferer"])
    nd = 3 if kind == "SliceInferer" else p.pick([2, 3])
    shape = [p.int(3, 8) for _ in range(nd)]
    x = image(p, 1, shape).repeat(p.int(1, 2), 1, *[1] * nd)
    kwargs = {}
    if p.bool() and kind != "SimpleInferer":
        kwargs["condition"] = image(p, 1, shape).expand_as(x).clone()
    if p.bool() or not kwargs:
        kwargs[p.pick(["gain", "bias"])] = float(p.pick([2, 3, -1]))
    size, batch, overlap = [p.int(2, n + 1) for n in shape], p.int(1, 4), p.pick([0.0, 0.25, 0.5])
    settings = {"SimpleInferer": "", "SliceInferer": f"roi_size={size[1:]}, sw_batch_size={batch}, spatial_dim=0, overlap={overlap}",
                "PatchInferer": f"SlidingWindowSplitter(patch_size={size}, overlap={overlap}), AvgMerger, batch_size={batch}"}.get(
                    kind, f"roi_size={size}, sw_batch_size={batch}, overlap={overlap}")
    if kind == "SlidingWindowInferer" and p.bool():
        settings += f", buffer_steps={p.int(1, 2)}, buffer_dim={p.int(0, nd - 1)}"
    harness.feature("arguments", kind, "condition" in kwargs, len(kwargs))
    harness.note("inferer", f"{kind}({settings})")
    harness.note("arguments for the network", sorted(kwargs))
    passed = ", ".join(f"{k}={'condition' if k == 'condition' else v}" for k, v in kwargs.items())
    harness.code("def network(x, condition=None, gain=1.0, bias=0.0):\n    out = x * gain + bias\n    return out if condition is None else out + 2 * condition\n",
                 "torch.manual_seed(0)", f"x, condition = torch.rand({list(x.shape)}), torch.rand({list(x.shape)})", f"out = {kind}({settings})(x, network, {passed})",
                 f"want = network(x, {passed})", "difference = float((out - want).abs().max())",
                 imports=["import torch", "from monai.inferers import AvgMerger, SlidingWindowSplitter, " + kind])
    inferer = eval(f"I.{kind}({settings.replace('SlidingWindowSplitter', 'I.SlidingWindowSplitter').replace('AvgMerger', 'I.AvgMerger')})", {"I": I})
    want = Shifted()(x, **kwargs)
    out = inferer(x, Shifted(), **kwargs)
    second = "condition" in kwargs and len(kwargs) == 1
    harness.check(out.shape == want.shape and torch.allclose(torch.as_tensor(out), want, atol=1e-3),
                  f"{kind} does not give the network the {'second image' if second else 'arguments'} that the caller passes",
                  check=f"arguments: {kind}" + (" (second image)" if second else ""), expected=want, got=out, priority=harness.HIGH if second else harness.MID,
                  why="The model then runs with its default settings, and the prediction looks normal.")


def test_one_input(data: bytes) -> None:
    saliency.release()
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    RUN[mode](p)
    if p.remaining() and p.int(0, 3) == 3:  # after all other draws, so that saved inputs decode as before
        arguments(p)


def seeds():
    out = []
    for i in range(len(MODES)):
        out.append(bytes(48) + bytes([i]))
        for k in range(6):
            out.append(bytes([(7 * i + 13 * j + 31 * k) % 256 for j in range(64)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
