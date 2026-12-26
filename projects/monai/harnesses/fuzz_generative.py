#!/usr/bin/env python3
"""Fuzz MONAI's generative inferers, token orderings and VISTA3D helpers against direct calculations.

1. ``latent``: ``LatentDiffusionInferer`` and ``ControlNetLatentDiffusionInferer`` with a KL autoencoder
   or a VQ-VAE, a padded latent shape, cross-attention or concatenated conditioning. The training
   prediction equals the calculation done by hand (encode, scale, pad, add noise, predict). A sample
   equals the plain diffusion sample of the latent noise after decoding. Guidance with scale 1 equals
   the conditioned sample. The likelihood is finite and has one value for each image.
2. ``controlnet``: ``ControlNetDiffusionInferer`` on images: the prediction equals the calculation by
   hand, sampling is reproducible, guidance with scale 1 changes nothing, the likelihood is finite.
3. ``transformer``: ``VQVAETransformerInferer``: the prediction and its target equal the calculation by
   hand for every token ordering, the likelihood equals the log probability of each token, a sample
   has the image size and holds only decoded code-book entries.
4. ``ordering``: ``Ordering`` returns each position exactly once, its reverse ordering undoes it, a
   raster scan without changes is the identity, and an S-curve moves one pixel at a time.
5. ``prompts``: ``sample_prompt_pairs`` returns positive points on the class and negative points off
   the class, within the requested limits; ``VistaPreTransformd``, ``VistaPostTransformd`` and
   ``Relabeld`` against the rule in their documentation; ``point_based_window_inferer`` with a network
   that returns its input gives the image back inside the windows.
6. ``slides``: ``WSISlidingWindowSplitter`` returns the pixels that the slide holds at each location,
   and each location once.

The ``vista`` mode calls helper methods of the ``VISTA3D`` network that need no weights (built with stand-in
parts): clicks follow a patch and a padding, special classes get their click labels, and the two ways to merge
the point result into the automatic result keep classes without clicks and fill every voxel.
"""

import itertools
import logging
import os
import random
import shutil
import tempfile
import warnings

from biofuzz import harness
import numpy as np
import tifffile

with harness.instrumented_imports("monai"):
    import torch
    import torch.nn.functional as F

    from monai.apps.vista3d.inferer import point_based_window_inferer
    from monai.networks.nets.vista3d import VISTA3D
    from monai.apps.vista3d.sampler import sample_prompt_pairs
    from monai.apps.vista3d.transforms import Relabeld, VistaPostTransformd, VistaPreTransformd
    from monai.inferers import (
        ControlNetDiffusionInferer,
        ControlNetLatentDiffusionInferer,
        DiffusionInferer,
        LatentDiffusionInferer,
        VQVAETransformerInferer,
    )
    from monai.inferers.splitter import WSISlidingWindowSplitter
    from monai.networks.nets import VQVAE, AutoencoderKL, ControlNet, DecoderOnlyTransformer, DiffusionModelUNet
    from monai.networks.schedulers import DDIMScheduler, DDPMScheduler, PNDMScheduler, RFlowScheduler
    from monai.utils.ordering import Ordering

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

MODES = ["latent", "controlnet", "transformer", "ordering", "prompts", "slides"]
WORK = tempfile.mkdtemp(prefix="fuzz_generative_")
WHY = "Image generation and interactive segmentation build on these helpers. A wrong result here changes the generated image or the mask with no error."
SPECIAL = (25, 26, 27, 28, 29, 117)


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def close(a, b, tol=1e-4):
    a, b = torch.as_tensor(a).float(), torch.as_tensor(b).float()
    return a.shape == b.shape and bool(torch.allclose(a, b, atol=tol, rtol=tol, equal_nan=True))


def image(p, ch, shape, batch=1):
    n = batch * ch * int(np.prod(shape))
    return torch.as_tensor(p.floats(n, -2.0, 2.0).astype(np.float32).reshape(batch, ch, *shape))


def scheduler(p, only_ddpm=False):
    kind = "ddpm" if only_ddpm else p.pick(["ddpm", "ddim", "pndm", "rflow"])
    steps = p.pick([10, 20])
    if kind == "rflow":
        kw = dict(num_train_timesteps=steps, use_discrete_timesteps=p.bool(), sample_method="uniform", use_timestep_transform=False)
        sch = RFlowScheduler(**kw)
    else:
        kw = dict(num_train_timesteps=steps, schedule=p.pick(["linear_beta", "scaled_linear_beta", "cosine"]), prediction_type=p.pick(["epsilon", "v_prediction"]))
        if kind == "ddpm":
            kw.update(variance_type=p.pick(["fixed_small", "fixed_large"]), clip_sample=p.bool())
        sch = {"ddpm": DDPMScheduler, "ddim": DDIMScheduler, "pndm": PNDMScheduler}[kind](**kw)
    harness.note("scheduler", dict(kind=kind, **kw))
    return kind, sch, steps


def unet(nd, cin, cout, cross=None):
    torch.manual_seed(0)
    return DiffusionModelUNet(spatial_dims=nd, in_channels=cin, out_channels=cout, num_res_blocks=1, channels=(4, 4), attention_levels=(False, cross is not None),
                              norm_num_groups=2, num_head_channels=(0, 4) if cross else 4, with_conditioning=cross is not None, cross_attention_dim=cross).eval()


def control(nd, cin, cross=None, same_size=False):
    """A small ControlNet. With ``same_size`` the control image has the size of the network input, as the latent inferer needs."""
    torch.manual_seed(1)
    return ControlNet(spatial_dims=nd, in_channels=cin, channels=(4, 4), attention_levels=(False, cross is not None), norm_num_groups=2, num_res_blocks=1,
                      num_head_channels=(0, 4) if cross else 4, with_conditioning=cross is not None, cross_attention_dim=cross,
                      conditioning_embedding_in_channels=1, conditioning_embedding_num_channels=(4,) if same_size else (4, 4)).eval()


def vqvae(nd, cin, levels, codes, dim):
    torch.manual_seed(2)
    return VQVAE(spatial_dims=nd, in_channels=cin, out_channels=cin, channels=(4,) * levels, num_res_layers=1, num_res_channels=(4,) * levels,
                 downsample_parameters=((2, 4, 1, 1),) * levels, upsample_parameters=((2, 4, 1, 1, 0),) * levels, num_embeddings=codes, embedding_dim=dim).eval()


def diffusion_setup(p, latent):
    """Draw one configuration shared by the latent and the image modes."""
    nd = p.pick([2, 2, 3])
    side = 8
    cin = p.int(1, 2)
    conditioning = p.pick(["none", "crossattn", "concat"])
    with_control = p.bool() if latent else True
    s = dict(nd=nd, side=side, cin=cin, conditioning=conditioning, control=with_control)
    s["kind"], s["sch"], s["steps"] = scheduler(p, only_ddpm=p.int(0, 3) == 0)
    s["x"] = image(p, cin, [side] * nd)
    s["seed"] = p.int(0, 999)
    s["t"] = torch.tensor([p.int(0, s["steps"] - 1)])
    # PNDM with fewer than four steps is a known crash of the inferers target.
    s["infer_steps"] = p.pick([5, 6, 8]) if s["kind"] == "pndm" else p.pick([2, 3, 5])
    s["save"] = p.bool()
    s["cfg"] = p.bool()
    return s


def mode_latent(p, seed, work, latent=True):
    s = diffusion_setup(p, latent)
    nd, side, cin, sch = s["nd"], s["side"], s["cin"], s["sch"]
    ae = None
    lat_ch, lat_side, pad_side = cin, side, None
    scale = 1.0
    if latent:
        lat_ch = p.int(1, 2)
        scale = p.pick([1.0, 0.5, 2.0])
        if p.bool():
            torch.manual_seed(3)
            ae = AutoencoderKL(spatial_dims=nd, in_channels=cin, out_channels=cin, channels=(4, 4), latent_channels=lat_ch, num_res_blocks=1, norm_num_groups=2,
                               attention_levels=(False, False), with_encoder_nonlocal_attn=False, with_decoder_nonlocal_attn=False).eval()
            lat_side = side // 2
            s["ae"] = "kl"
        else:
            ae = vqvae(nd, cin, 1, 8, lat_ch)
            lat_side = side // 2
            s["ae"] = "vqvae"
        if p.bool():
            pad_side = lat_side + p.pick([2, 4])
    net_side = pad_side or lat_side
    cross = 3 if s["conditioning"] == "crossattn" else None
    extra_in = 1 if s["conditioning"] == "concat" else 0
    model = unet(nd, lat_ch + extra_in, lat_ch, cross=cross)
    cond = None
    if s["conditioning"] == "crossattn":
        cond = image(p, 2, [3]).reshape(1, 2, 3)
    elif s["conditioning"] == "concat":
        cond = image(p, 1, [net_side] * nd)
    mode = "concat" if s["conditioning"] == "concat" else "crossattn"
    noise = image(p, lat_ch, [net_side] * nd)
    harness.note("settings", {k: v for k, v in s.items() if k not in ("sch", "x")} | dict(latent=latent, scale_factor=scale, latent_side=lat_side, padded_side=pad_side))
    harness.feature("generative", "latent" if latent else "image", s["kind"], s["conditioning"], s.get("ae"), s["control"])
    extra = {}
    with harness.rejects(strict=True) as r:
        shapes = dict(ldm_latent_shape=[pad_side] * nd, autoencoder_latent_shape=[lat_side] * nd) if pad_side else {}
        if latent and s["control"]:
            inf = ControlNetLatentDiffusionInferer(scheduler=sch, scale_factor=scale, **shapes)
        elif latent:
            inf = LatentDiffusionInferer(scheduler=sch, scale_factor=scale, **shapes)
        else:
            inf = ControlNetDiffusionInferer(scheduler=sch)
        if latent:
            extra["autoencoder_model"] = ae
        if s["control"]:
            cn = control(nd, lat_ch + extra_in, cross=cross, same_size=latent)
            cn_cond = image(p, 1, [side if latent else 2 * net_side] * nd)
            extra.update(controlnet=cn, cn_cond=cn_cond)
        with torch.no_grad():
            torch.manual_seed(s["seed"])
            pred = inf(inputs=s["x"], diffusion_model=model, noise=noise, timesteps=s["t"], condition=cond, mode=mode, **extra)
    if not r.ok:
        return
    # The same prediction by hand.
    with torch.no_grad():
        torch.manual_seed(s["seed"])
        z = ae.encode_stage_2_inputs(s["x"]) * scale if latent else s["x"]
        if pad_side:
            grow = (pad_side - lat_side) // 2
            z = F.pad(z, (grow, pad_side - lat_side - grow) * nd)
        noisy = sch.add_noise(original_samples=z, noise=noise, timesteps=s["t"])
        ctx = cond
        if mode == "concat":
            noisy, ctx = torch.cat([noisy, cond], dim=1), None
        if s["control"]:
            ctrl = F.interpolate(cn_cond, noisy.shape[2:]) if latent else cn_cond
            down, mid = cn(x=noisy, timesteps=s["t"], controlnet_cond=ctrl, context=ctx)
            want = model(x=noisy, timesteps=s["t"], context=ctx, down_block_additional_residuals=down, mid_block_additional_residual=mid)
        else:
            want = model(x=noisy, timesteps=s["t"], context=ctx)
    check(close(pred, want), "The inferer's training prediction differs from the same steps done by hand (encode, scale, pad, add noise, predict)",
          "generative: training prediction", want, pred, why="The network trains on another target than the one the scheduler defines.")

    def sample(cfg=None, inferer=None, **kw):
        sch.set_timesteps(s["infer_steps"])
        torch.manual_seed(s["seed"])
        return (inferer or inf).sample(input_noise=noise, diffusion_model=model, scheduler=sch, save_intermediates=s["save"], intermediate_steps=1, conditioning=cond,
                                       mode=mode, verbose=False, cfg=cfg, **(extra if inferer is None else kw))

    with harness.rejects(strict=True) as r:
        with torch.no_grad():
            a = sample()
            b = sample()
    if not r.ok:
        return
    if s["save"]:
        check(isinstance(a, tuple) and len(a[1]) >= 1, "Sampling with save_intermediates returns no intermediate images", "generative: intermediates", ">= 1", a)
        inter = a[1]
        a, b = a[0], b[0]
        check(all(i.shape == a.shape for i in inter), "An intermediate image has another size than the final sample", "generative: intermediate size", list(a.shape),
              [list(i.shape) for i in inter])
    want_shape = [1, cin] + [side] * nd
    check(list(a.shape) == want_shape, "The sample has another size than the images the model was built for", "generative: sample size", want_shape, list(a.shape))
    check(torch.equal(torch.nan_to_num(a), torch.nan_to_num(b)), "Sampling twice from the same noise and seed gives different samples", "generative: same seed", a, b,
          why="Generation must be reproducible from a seed.")
    if latent and not s["control"]:
        with harness.rejects(strict=True) as r:
            with torch.no_grad():
                plain = sample(inferer=DiffusionInferer(sch))
                plain = plain[0] if s["save"] else plain
                if pad_side:
                    grow = (pad_side - lat_side) // 2
                    plain = plain[(slice(None), slice(None)) + (slice(grow, grow + lat_side),) * nd]
                want = ae.decode_stage_2_outputs(plain / scale)
        if r.ok:
            check(close(a, want, 1e-3), "A latent diffusion sample differs from the decoded sample of the plain diffusion inferer on the same latent noise",
                  "generative: latent sample", want, a, why="The generated image is not the decoding of the generated latent.")
    if s["cfg"]:
        with harness.rejects(strict=True) as r:
            with torch.no_grad():
                g = sample(cfg=1.0)
        if r.ok:
            g = g[0] if s["save"] else g
            scale_ = float(a.abs().max()) + 1.0
            check(close(g / scale_, a / scale_, 2e-3), "Classifier-free guidance with scale 1 gives another sample than the conditioned model alone",
                  "generative: guidance scale 1", a, g, why="Scale 1 means uncond + 1 * (cond - uncond), which is the conditioned prediction.")
    if s["kind"] == "ddpm" and p.bool():
        resample = latent and p.bool()
        interp = p.pick(["nearest", "bilinear" if nd == 2 else "trilinear"])
        with harness.rejects(strict=True) as r:
            with torch.no_grad():
                sch.set_timesteps(p.pick([2, 4]))
                if mode == "concat" and s["control"] and not latent and sch.prediction_type == "v_prediction":
                    sch.prediction_type = "epsilon"  # both types repeat the statement that fails for concatenated conditioning: one bug, one issue
                torch.manual_seed(s["seed"])
                kw = dict(resample_latent_likelihoods=resample, resample_interpolation_mode=interp) if latent else {}
                like = inf.get_likelihood(inputs=s["x"], diffusion_model=model, scheduler=sch, save_intermediates=True, conditioning=cond, mode=mode, verbose=False,
                                          **kw, **extra)
        if r.ok:
            total, inter = like
            check(list(total.shape) == [1] and not bool(torch.isinf(total).any()), "get_likelihood does not return one finite value for each image",
                  "generative: likelihood", "one finite value", total)
            if resample:
                check(all(list(i.shape[2:]) == [side] * nd for i in inter), "With resample_latent_likelihoods the likelihood maps do not have the image size",
                      "generative: resampled likelihood maps", [side] * nd, [list(i.shape) for i in inter])


def mode_controlnet(p, seed, work):
    mode_latent(p, seed, work, latent=False)


def draw_ordering(p, nd, dims):
    kind = p.pick(["raster_scan", "s_curve", "random"])
    kw = dict(ordering_type=kind, spatial_dims=nd, dimensions=(1, *dims))
    if p.bool():
        kw["reflected_spatial_dims"] = tuple(p.bool() for _ in range(nd))
    if p.bool():
        perms = list(itertools.permutations(range(nd)))
        kw["transpositions_axes"] = tuple(p.pick(perms) for _ in range(p.int(1, 2)))
    if p.bool():
        pairs = [pair for pair in itertools.permutations(range(nd), 2)]
        kw["rot90_axes"] = tuple(p.pick(pairs) for _ in range(p.int(1, 2)))
    if p.bool():
        order = ["transpose", "rotate_90", "reflect"]
        kw["transformation_order"] = tuple(p.pick(list(itertools.permutations(order)))[: p.int(1, 3)])
    return kw


def mode_ordering(p, seed, work):
    nd = p.pick([2, 3])
    dims = [p.int(1, 5) for _ in range(nd)]
    kw = draw_ordering(p, nd, dims)
    bad = p.int(0, 11)
    if bad == 0:
        kw["dimensions"] = tuple(kw["dimensions"][:-1])
    elif bad == 1:
        kw["transformation_order"] = ("reflect", "reflect")
    elif bad == 2:
        kw["ordering_type"] = "spiral"
    harness.note("settings", kw)
    harness.feature("ordering", kw["ordering_type"], nd, sorted(k for k in kw if k.endswith("axes") or k.startswith("ref")))
    np.random.seed(seed)
    with harness.rejects(strict=True) as r:
        o = Ordering(**kw)
        seq = np.asarray(o.get_sequence_ordering())
        rev = np.asarray(o.get_revert_sequence_ordering())
    if bad <= 2:
        check(not r.ok, "Ordering accepts settings that its documentation rules out", "ordering: refused", "an error", kw)
        return
    if not r.ok:
        return
    n = int(np.prod(dims))
    check(sorted(seq.tolist()) == list(range(n)), "The ordering does not hold each position exactly once", "ordering: permutation", list(range(n)), seq.tolist(),
          why="The transformer never sees some image tokens and sees others twice.")
    check(np.array_equal(seq[rev], np.arange(n)), "The reverse ordering does not undo the ordering", "ordering: reverse", list(range(n)), seq[rev].tolist(),
          why="A sampled token sequence is put back at the wrong image positions.")
    values = p.floats(n, -5.0, 5.0)
    check(np.array_equal(o(values), values[seq]) and np.array_equal(o(values)[rev], values), "Applying the ordering and then its reverse changes the sequence",
          "ordering: round trip", values, o(values)[rev])
    changed = any(k in kw for k in ("reflected_spatial_dims", "transpositions_axes", "rot90_axes"))
    if kw["ordering_type"] == "raster_scan" and not changed:
        check(np.array_equal(seq, np.arange(n)), "A raster scan with no reflection, transposition or rotation is not the row-by-row order", "ordering: plain raster",
              list(range(n)), seq.tolist())
    if kw["ordering_type"] == "raster_scan" and set(kw) & {"reflected_spatial_dims"} and "transpositions_axes" not in kw and "rot90_axes" not in kw \
            and "reflect" in kw.get("transformation_order", ("reflect",)):
        want = np.arange(n).reshape(dims)
        for axis, flip in enumerate(kw["reflected_spatial_dims"]):
            want = np.flip(want, axis) if flip else want
        check(np.array_equal(seq, want.ravel()), "A reflected raster scan is not the row-by-row order of the mirrored image", "ordering: reflected raster",
              want.ravel().tolist(), seq.tolist())
    if kw["ordering_type"] == "s_curve" and nd == 2:
        pos = np.stack(np.unravel_index(seq, dims), 1)
        steps = np.abs(np.diff(pos, axis=0)).sum(1)
        check(n < 2 or int(steps.max()) == 1, "A 2-D S-curve jumps over pixels", "ordering: s-curve steps", "each step moves one pixel", steps.tolist())


def mode_transformer(p, seed, work):
    nd = p.pick([2, 2, 3])
    side = 8
    cin = p.int(1, 2)
    levels = 2 if nd == 3 else p.pick([1, 2])
    lat = side // (2**levels)
    codes = p.pick([4, 8])
    batch = p.int(1, 2)
    seq_len = lat**nd
    max_seq = p.pick([seq_len, seq_len + 1, seq_len + 4, max(2, seq_len // 2), max(2, seq_len - 1)])
    cross = p.bool()
    okw = draw_ordering(p, nd, [lat] * nd)
    top_k = p.pick([None, 2, 3, codes + 1]) if p.int(0, 9) < 9 else 1
    temperature = p.pick([1.0, 0.5, 2.0])
    x = image(p, cin, [side] * nd, batch)
    harness.note("settings", dict(spatial_dims=nd, image=list(x.shape), latent=[lat] * nd, num_embeddings=codes, max_seq_len=max_seq, cross_attention=cross, ordering=okw,
                                  top_k=top_k, temperature=temperature))
    harness.feature("transformer", nd, levels, "short" if max_seq < seq_len else "full", cross, okw["ordering_type"])
    np.random.seed(seed)
    with harness.rejects(strict=True) as r:
        vq = vqvae(nd, cin, levels, codes, 4)
        torch.manual_seed(4)
        tr = DecoderOnlyTransformer(num_tokens=codes + 1, max_seq_len=max_seq, attn_layers_dim=8, attn_layers_depth=1, attn_layers_heads=2, with_cross_attention=cross).eval()
        ordering = Ordering(**okw)
        cond = image(p, 2, [8], batch).reshape(batch, 2, 8) if cross else None
        inf = VQVAETransformerInferer()
        with torch.no_grad():
            torch.manual_seed(seed)
            pred, target, lat_dims = inf(inputs=x, vqvae_model=vq, transformer_model=tr, ordering=ordering, condition=cond, return_latent=True)
            torch.manual_seed(seed)
            only = inf(inputs=x, vqvae_model=vq, transformer_model=tr, ordering=ordering, condition=cond)
    if not r.ok:
        return
    seq = np.asarray(ordering.get_sequence_ordering())
    with torch.no_grad():
        tokens = vq.index_quantize(x).reshape(batch, -1)[:, seq].long()
        shifted = torch.cat([torch.full((batch, 1), codes, dtype=torch.long), tokens], 1)
    shown = min(seq_len, max_seq)
    check(tuple(lat_dims) == (lat,) * nd and list(pred.shape) == [batch, shown, codes + 1], "The transformer prediction or the reported latent size has another shape "
          "than the latent grid", "transformer: shapes", ([batch, shown, codes + 1], (lat,) * nd), (list(pred.shape), tuple(lat_dims)))
    check(torch.equal(pred, only), "The prediction changes with return_latent", "transformer: return_latent", pred, only)
    if max_seq >= seq_len:
        with torch.no_grad():
            want = tr(x=shifted[:, :seq_len], context=cond)
        check(torch.equal(target.long(), tokens), "The training target is not the ordered token sequence of the image", "transformer: target", tokens, target,
              why="The transformer learns another sequence than the one the ordering defines.")
        check(close(pred, want), "The prediction differs from the transformer applied to the shifted token sequence", "transformer: prediction", want, pred)
    else:
        found = any(torch.equal(target.long(), tokens[:, st : st + max_seq]) for st in range(seq_len - max_seq + 1))
        check(found, "The training target of a cropped sequence is not a window of the ordered token sequence", "transformer: cropped target", tokens, target)
    resample = p.bool()
    interp = p.pick(["nearest", "bilinear" if nd == 2 else "trilinear"])
    with harness.rejects(strict=True) as r:
        with torch.no_grad():
            like = inf.get_likelihood(inputs=x, vqvae_model=vq, transformer_model=tr, ordering=ordering, condition=cond, resample_latent_likelihoods=resample,
                                      resample_interpolation_mode=interp)
    if r.ok:
        want_shape = [batch, 1] + [side] * nd if resample else [batch] + [lat] * nd
        check(list(like.shape) == want_shape, "The likelihood map has another size than documented", "transformer: likelihood size", want_shape, list(like.shape))
        check(bool((like <= 1e-6).all()) and not bool(torch.isnan(like).any()), "A token log likelihood is above 0 or not a number", "transformer: likelihood sign", "<= 0",
              float(like.max()))
        if not resample:
            with torch.no_grad():
                logp = []
                for i in range(seq_len):
                    window = shifted[:, max(0, i + 1 - max_seq) : i + 1]
                    out = F.log_softmax(tr(x=window, context=cond)[:, -1, :], dim=-1)
                    logp.append(out.gather(1, tokens[:, i : i + 1]))
                want = torch.cat(logp, 1)[:, np.asarray(ordering.get_revert_sequence_ordering())].reshape(like.shape)
            check(close(like, want, 2e-3), "The likelihood map differs from the log probability that the transformer gives each token of the image",
                  "transformer: likelihood", want, like, why="Anomaly maps built from the likelihood point at the wrong image places.")
    start = torch.full((batch, 1), codes, dtype=torch.long)
    with harness.rejects(strict=True) as r:
        with torch.no_grad():
            torch.manual_seed(seed)
            a = inf.sample(latent_spatial_dim=(lat,) * nd, starting_tokens=start, vqvae_model=vq, transformer_model=tr, ordering=ordering, conditioning=cond,
                           temperature=temperature, top_k=top_k, verbose=False)
            torch.manual_seed(seed)
            b = inf.sample(latent_spatial_dim=(lat,) * nd, starting_tokens=start, vqvae_model=vq, transformer_model=tr, ordering=ordering, conditioning=cond,
                           temperature=temperature, top_k=top_k, verbose=False)
    if not r.ok:
        return
    check(list(a.shape) == list(x.shape) and bool(torch.isfinite(a).all()), "A sampled image has another size than the training images, or values that are not finite",
          "transformer: sample size", list(x.shape), list(a.shape))
    check(torch.equal(a, b), "Sampling twice with the same seed gives different images", "transformer: same seed", a, b, why="Generation must be reproducible from a seed.")


def mode_prompts(p, seed, work):
    kind = p.pick(["sampler", "sampler", "pre", "post", "relabel", "window"])
    harness.feature("prompts", kind)
    if kind == "sampler":
        shape = [p.int(2, 6) for _ in range(3)]
        pool = p.pick([[0, 1, 2, 3], [0, 1, 2, 25], [1, 2], [0], [0, 1, 2, 3, 4, 5]])
        vol = np.asarray([pool[p.int(0, len(pool) - 1)] for _ in range(int(np.prod(shape)))]).reshape(shape)
        labels = torch.as_tensor(vol)[None, None]
        label_set = sorted({p.pick([0, 1, 2, 3, 4, 5, 6, 25]) for _ in range(p.int(1, 6))})
        kw = dict(max_prompt=p.pick([None, 1, 2, 4]), max_foreprompt=p.pick([None, 1, 2]), max_backprompt=p.pick([None, 0, 1, 2]), max_point=p.int(1, 6),
                  include_background=p.bool(), drop_label_prob=p.pick([0.0, 0.5, 1.0]), drop_point_prob=p.pick([0.0, 0.5, 1.0]))
        harness.note("settings", dict(labels=vol.tolist(), label_set=label_set, **kw))
        random.seed(seed)
        with harness.rejects(strict=True) as r:
            label_prompt, point, point_label, prompt_class = sample_prompt_pairs(labels, label_set, **kw)
        if not r.ok:
            return
        present = set(np.unique(vol).tolist()) & set(label_set)
        if not kw["include_background"]:
            present -= {0}
        if prompt_class is None:
            check(label_prompt is None and point is None and point_label is None, "sample_prompt_pairs returns a part of a prompt without its classes", "prompts: empty", None,
                  (label_prompt, point, point_label))
            check(not present, "sample_prompt_pairs returns no prompt although the image holds a requested class", "prompts: missing prompt", sorted(present), None)
            return
        classes = prompt_class[:, 0].tolist()
        check(set(classes) <= set(label_set) and len(set(classes)) == len(classes), "sample_prompt_pairs returns a class outside the label set, or a class twice",
              "prompts: classes", label_set, classes)
        fore = [c for c in classes if c in present]
        back = [c for c in classes if c not in present]
        check(kw["max_foreprompt"] is None or len(fore) <= kw["max_foreprompt"], "sample_prompt_pairs returns more foreground prompts than max_foreprompt",
              "prompts: max_foreprompt", kw["max_foreprompt"], fore)
        check(kw["max_backprompt"] is None or kw["max_prompt"] is not None or len(back) <= kw["max_backprompt"] or label_prompt is None,
              "sample_prompt_pairs returns more background prompts than max_backprompt", "prompts: max_backprompt", kw["max_backprompt"], back)
        check(kw["max_prompt"] is None or len(classes) <= kw["max_prompt"], "sample_prompt_pairs returns more prompts than max_prompt", "prompts: max_prompt",
              kw["max_prompt"], classes)
        if label_prompt is not None:
            check(torch.equal(label_prompt, prompt_class), "The label prompt differs from the prompt classes", "prompts: label prompt", prompt_class, label_prompt)
        else:
            check(not back, "With a dropped label prompt the result still holds classes that are absent from the image", "prompts: dropped label prompt", fore, classes)
        if point is None:
            check(point_label is None and label_prompt is not None, "sample_prompt_pairs drops the points and the label prompt together, or keeps point labels "
                  "without points", "prompts: dropped points", "label prompt only", (label_prompt, point_label))
            return
        check(list(point.shape) == [len(classes), point.shape[1], 3] and list(point_label.shape) == list(point.shape[:2]) and point.shape[1] <= 2 * kw["max_point"],
              "The points and the point labels have other sizes than documented", "prompts: point sizes", [len(classes), f"<= {2 * kw['max_point']}", 3],
              (list(point.shape), list(point_label.shape)))
        for row, cls in enumerate(classes):
            pos_id, neg_id = (3, 2) if cls in SPECIAL else (1, 0)
            for xyz, flag in zip(point[row].long().tolist(), point_label[row].long().tolist()):
                if cls not in present:
                    check(flag == -1, "A class that is absent from the image gets a real point", "prompts: absent class points", -1, flag)
                    continue
                inside = all(0 <= v < s for v, s in zip(xyz, shape))
                value = int(vol[tuple(xyz)]) if inside else None
                if flag == -1:
                    check(xyz == [0, 0, 0], "A padding point is not at the origin", "prompts: padding point", [0, 0, 0], xyz)
                elif flag == pos_id:
                    check(value == cls, "A positive point lies outside its class", "prompts: positive point", cls, dict(point=xyz, label_there=value),
                          why="The model learns that a click on another organ means this organ.")
                elif flag == neg_id:
                    check(inside and value != cls, "A negative point lies on its own class", "prompts: negative point", f"not {cls}", dict(point=xyz, label_there=value),
                          why="The model learns to remove the organ that the click is on.")
                else:
                    check(False, "A point label has a value that the documentation does not define for the class", "prompts: point label value", (neg_id, pos_id, -1), flag)
    elif kind == "pre":
        prompt = [p.pick([1, 2, 3, 25, 117, 40]) for _ in range(p.int(1, 3))]
        subclass = {"2": [5, 6], "3": [7]} if p.bool() else None
        point_labels = [p.int(0, 1) for _ in range(p.int(1, 4))] if p.bool() else None
        names = {1: "liver", 2: "kidney", 3: "spleen"} if p.bool() else None
        use_names = names is not None and p.bool()
        given = [names.get(c, c) if use_names else c for c in prompt]
        data = {"image": torch.zeros(1, 2, 2, 2), "label_prompt": list(given)}
        if point_labels is not None:
            data["point_labels"] = list(point_labels)
        harness.note("settings", dict(label_prompt=given, subclass=subclass, point_labels=point_labels, labels_dict=names))
        with harness.rejects(strict=True) as r:
            out = VistaPreTransformd(keys="image", subclass=subclass, labels_dict=names)(dict(data))
        if not r.ok:
            return
        want = []
        for c in prompt:
            want.extend(subclass[str(c)] if subclass and str(c) in subclass else [c])
        if subclass is not None:
            check(list(out["label_prompt"]) == want, "VistaPreTransformd does not replace a class by its subclasses", "prompts: subclasses", want, out["label_prompt"],
                  why="The model segments another set of classes than the user asked for.")
        if point_labels is not None:
            want_points = [v + 2 for v in point_labels] if prompt[0] in SPECIAL else point_labels
            check(list(out["point_labels"]) == want_points, "VistaPreTransformd does not convert the point labels for a special class, or changes them for another class",
                  "prompts: special point labels", want_points, out["point_labels"])
    elif kind == "post":
        n = p.int(1, 3)
        shape = [max(p.int(1, 3), 2) for _ in range(3)]
        pred = torch.as_tensor(np.round(p.floats(n * int(np.prod(shape)), -2.0, 2.0)).astype(np.float32).reshape(n, *shape))
        with_prompt = p.bool()
        prompt = random.Random(seed).sample([1, 2, 3, 4, 7, 9], n)
        data = {"pred": pred.clone()}
        if with_prompt:
            data["label_prompt"] = torch.as_tensor(prompt)
        harness.note("settings", dict(pred=pred.tolist(), label_prompt=prompt if with_prompt else None))
        with harness.rejects(strict=True) as r:
            out = VistaPostTransformd(keys="pred")(data)["pred"]
        if not r.ok:
            return
        arr = pred.numpy()
        if n > 1:
            index = np.maximum(arr, 0).argmax(0)
            want = np.where((arr <= 0).all(0), 0, np.asarray(prompt)[index] if with_prompt else index + 1)[None]
        else:
            want = np.where(arr > 0, prompt[0] if with_prompt else 1, 0)
        check(close(out, want.astype(np.float32)), "VistaPostTransformd does not give each voxel the class of its highest positive channel", "prompts: post transform", want,
              out, why="The saved segmentation holds another organ label than the model predicted.")
    elif kind == "relabel":
        shape = [max(p.int(1, 4), 2) for _ in range(3)]
        vol = np.asarray([p.int(0, 5) for _ in range(int(np.prod(shape)))], dtype=np.int64).reshape(1, *shape)
        sources = random.Random(seed).sample(range(6), p.int(1, 4))
        pairs = [(s_, p.int(0, 9)) for s_ in sources]
        mappings = {"default": pairs} if p.bool() else {"other": pairs}
        if p.bool():
            mappings["second"] = [(0, 3)]
        name = p.pick([None, "default", "other", "second", "unknown"])
        data = {"label": torch.as_tensor(vol)}
        if name is not None:
            data["dataset_name"] = name
        harness.note("settings", dict(label=vol.tolist(), label_mappings=mappings, dataset_name=name))
        with harness.rejects(strict=True) as r:
            out = Relabeld(keys="label", label_mappings=mappings, dtype=torch.int64)(data)["label"]
        if not r.ok:
            return
        chosen = mappings.get(name or "default", mappings.get("default"))
        want = vol.copy()
        if chosen is not None:
            for src, dst in chosen:
                want[vol == src] = dst
        check(np.array_equal(np.asarray(out), want), "Relabeld does not map the labels by the list of its dataset, or by the default list", "prompts: relabel", want.tolist(),
              np.asarray(out).tolist(), why="Training labels of one dataset are mixed up with the labels of another.")
    else:
        shape = [p.int(3, 9) for _ in range(3)]
        roi = [p.pick([2, 4, 6]) for _ in range(3)]
        x = torch.as_tensor(p.floats(int(np.prod(shape)), 1.0, 5.0).astype(np.float32).reshape(1, 1, *shape))
        npts = p.int(1, 3)
        pts = torch.as_tensor([[[p.int(0, s_ - 1) for s_ in shape] for _ in range(npts)]]).float()
        labels = torch.ones(1, npts)
        center_only = p.bool()
        margin = p.int(1, 2)
        prev = torch.full((1, 1, *shape), -7.0) if p.bool() else None
        start = p.int(0, npts - 1) if p.bool() else 0
        harness.note("settings", dict(image=shape, roi_size=roi, points=pts.tolist(), center_only=center_only, margin=margin, prev_mask=prev is not None, point_start=start))
        calls = []

        def predictor(patch, point_coords=None, point_labels=None, class_vector=None, prompt_class=None, patch_coords=None, prev_mask=None):
            calls.append(list(patch.shape[2:]))
            return patch.clone()

        with harness.rejects(strict=True) as r:
            out = point_based_window_inferer(x, roi, predictor, pts, labels, prev_mask=prev, point_start=start, center_only=center_only, margin=margin)
        if not r.ok:
            return
        check(list(out.shape) == list(x.shape), "The stitched output has another size than the image", "prompts: window output size", list(x.shape), list(out.shape))
        out_t = torch.as_tensor(out)
        covered = torch.isfinite(out_t) if prev is None else out_t != -7.0
        single = center_only and npts - start == 1
        if prev is None:
            check(not bool(torch.isinf(out_t).any()), "The stitched output holds infinite values", "prompts: window finite", "finite or uncovered", out_t)
        for pt in pts[0, start:].long().tolist():
            check(bool(covered[0, 0, pt[0], pt[1], pt[2]]), "No window covers the clicked point", "prompts: point covered", pt, covered[0, 0].int().tolist(),
                  why="The click of the user has no effect on the segmentation.")
        # Last, because overlapping windows are a known finding that would hide the two checks above.
        check(bool(torch.allclose(out_t[covered], x[covered], atol=1e-4)), "With a network that returns its input, the stitched windows differ from the image",
              "prompts: window values" if single else "prompts: overlapping window values", x, out_t,
              why="Predictions of neighbouring windows are stitched at the wrong place, or summed where windows overlap.")


def mode_slides(p, seed, work):
    h, w = p.int(8, 40), p.int(8, 40)
    base = (np.arange(h * w * 3).reshape(h, w, 3) * 7 % 251).astype(np.uint8)
    base[p.int(0, h - 1), p.int(0, w - 1)] = 255
    path = os.path.join(work, "slide.tif")
    tifffile.imwrite(path, base, photometric="rgb", tile=(16, 16))
    size = (p.int(1, 8), p.int(1, 8))
    # An overlap of the whole patch is a known crash of the data_utils target.
    overlap = p.pick([0.0, 0.25, 0.5, (0.5, 0.0), 1, (2, 0)]) if min(size) > 2 else 0.0
    offset = (p.int(0, 3), p.int(0, 3)) if p.bool() else 0
    keep_odd = p.bool()
    as_list = p.bool()
    kw = dict(patch_size=size, overlap=overlap, offset=offset, pad_mode=None, reader="tifffile")
    harness.note("settings", dict(slide=[h, w], filter="odd rows only" if keep_odd else None, **kw))
    if keep_odd:
        kw["filter_fn"] = lambda patch, loc: loc[0] % 2 == 1
    with harness.rejects(strict=True) as r:
        splitter = WSISlidingWindowSplitter(**kw)
        out = list(itertools.islice(splitter([path] if as_list else path), 400))
    if not r.ok:
        return
    seen = set()
    for patch, loc in out:
        y, x = int(loc[0]), int(loc[1])
        seen.add((y, x))
        inside = 0 <= y <= h - size[0] and 0 <= x <= w - size[1]
        want = base[y : y + size[0], x : x + size[1]].transpose(2, 0, 1)[None]
        check(inside and np.array_equal(np.asarray(patch), want), "WSISlidingWindowSplitter returns other pixels than the slide holds at the patch location",
              "slides: splitter pixels", want, np.asarray(patch), why="A slide classifier scores patches against the wrong place of the slide.")
        check(not keep_odd or y % 2 == 1, "WSISlidingWindowSplitter returns a patch that the filter function refused", "slides: splitter filter", "odd rows", (y, x))
    check(len(seen) == len(out), "WSISlidingWindowSplitter returns the same location twice", "slides: splitter locations", len(out), len(seen))
    if overlap == 0.0 and not keep_odd and len(out) < 400:
        off = offset if isinstance(offset, tuple) else (offset, offset)
        want = len(range(off[0], h - size[0] + 1, size[0])) * len(range(off[1], w - size[1] + 1, size[1]))
        check(len(out) == want, "WSISlidingWindowSplitter does not return every whole patch of the slide", "slides: splitter count", want, len(out))
    with harness.rejects(strict=True) as r:
        WSISlidingWindowSplitter(patch_size=size, pad_mode=p.pick(["reflect", "edge"]), reader="tifffile")
    check(not r.ok, "WSISlidingWindowSplitter accepts a padding mode that slide readers do not support", "slides: padding refused", "an error", "accepted")


def mode_vista(p, seed, work):
    """Helper methods of the VISTA3D network that need no weights: prompts follow a patch, padding, and merging of point results."""
    net = VISTA3D(torch.nn.Identity(), torch.nn.Identity(), torch.nn.Identity())
    which = p.pick(["patch", "padding", "gaussian", "components", "labels"])
    harness.feature("vista", which)
    why = ("A click of the user tells VISTA3D where to add or remove a part of the segmentation. A click that moves, or that is lost, "
           "edits another place or nothing.")
    size = [p.int(4, 8) for _ in range(3)]
    batch, n_points = p.int(1, 2), p.int(1, 3)
    coords = torch.tensor([[[float(p.int(0, size[k] - 1)) for k in range(3)] for _ in range(n_points)] for _ in range(batch)])
    labels = torch.tensor([[p.pick([1, 0, 1, -1]) for _ in range(n_points)] for _ in range(batch)])
    harness.note("points", {"size": size, "coords": coords.tolist(), "labels": labels.tolist()})
    start = "import torch\nfrom monai.networks.nets.vista3d import VISTA3D\nnet = VISTA3D(torch.nn.Identity(), torch.nn.Identity(), torch.nn.Identity())"
    if which == "patch":
        lo = [p.int(0, size[k] - 2) for k in range(3)]
        hi = [p.int(lo[k] + 1, size[k]) for k in range(3)]
        patch = [slice(None), slice(None)] + [slice(lo[k], hi[k]) for k in range(3)]
        harness.note("patch", [lo, hi])
        harness.code(start, f"coords, labels = torch.tensor({coords.tolist()}), torch.tensor({labels.tolist()})",
                     f"print(net.update_point_to_patch([slice(None), slice(None)] + [slice(a, b) for a, b in zip({lo}, {hi})], coords, labels))")
        before = coords.clone(), labels.clone()
        with harness.rejects(strict=True) as r:
            got_coords, got_labels = net.update_point_to_patch(patch, coords, labels)
        if not r.ok:
            return
        check(torch.equal(coords, before[0]) and torch.equal(labels, before[1]), "update_point_to_patch changes the points it was given", "vista patch: input unchanged", why=why)
        inside = torch.tensor([[all(lo[k] <= coords[b, n, k] < hi[k] for k in range(3)) for n in range(n_points)] for b in range(batch)])
        strictly = torch.tensor([[all(lo[k] < coords[b, n, k] < hi[k] for k in range(3)) for n in range(n_points)] for b in range(batch)])
        if not strictly.any():
            check(got_coords is None and got_labels is None, "update_point_to_patch returns points although no click lies inside the patch", "vista patch: no points", None, got_coords, why=why)
            check(not (inside & (labels != -1)).any(), "A click on the first voxel layer of a patch is dropped, although the voxel belongs to the patch",
                  "vista patch: click on the patch border", "the click, moved into the patch", {"coords": coords[inside].tolist(), "patch start": lo}, why=why)
            return
        check(got_coords is not None, "update_point_to_patch returns no points although a click lies inside the patch", "vista patch: points kept", "points", None, why=why)
        want_labels = torch.where(strictly, labels, torch.full_like(labels, -1))
        keep = (want_labels != -1).any(0)
        want_coords = torch.where(strictly[..., None], coords - torch.tensor(lo, dtype=coords.dtype), torch.zeros_like(coords))
        check(torch.equal(got_labels, want_labels[:, keep]) and close(got_coords, want_coords[:, keep]),
              "update_point_to_patch does not move the clicks inside the patch to patch coordinates and mark the others with -1", "vista patch: coordinates",
              [want_coords[:, keep].tolist(), want_labels[:, keep].tolist()], [got_coords.tolist(), got_labels.tolist()], why=why)
        lost = inside & ~strictly & (labels != -1)
        check(not lost.any(), "A click on the first voxel layer of a patch is dropped, although the voxel belongs to the patch", "vista patch: click on the patch border",
              "label kept", {"coords": coords[lost].tolist(), "patch start": lo}, why=why)
    elif which == "padding":
        pad = [p.int(0, 2) for _ in range(6)]
        volume = torch.arange(float(np.prod(size))).reshape(1, 1, *size)
        use = p.pick(["all", "none", "points only"])
        harness.code(start, f"print(net.update_slidingwindow_padding({pad}, labels, prev_mask, coords))")
        with harness.rejects(strict=True) as r:
            if use == "none":
                out = net.update_slidingwindow_padding(None, volume, volume, coords)
            else:
                out = net.update_slidingwindow_padding(pad, None if use == "points only" else volume, None if use == "points only" else volume.clone(), coords)
        if not r.ok:
            return
        if use == "none":
            check(out[0] is volume and out[2] is coords, "update_slidingwindow_padding changes its input without a padding", "vista padding: no padding", why=why)
            return
        # F.pad lists the last axis first: the first image axis gets pad[4] voxels in front
        shift = torch.tensor([pad[4], pad[2], pad[0]], dtype=coords.dtype)
        check(close(out[2], coords + shift), "update_slidingwindow_padding does not move the clicks by the padding in front of each axis", "vista padding: clicks",
              (coords + shift).tolist(), out[2].tolist(), why=why)
        if use == "all":
            padded = out[1]
            check(tuple(padded.shape[2:]) == tuple(size[k] + pad[4 - 2 * k] + pad[5 - 2 * k] for k in range(3)), "update_slidingwindow_padding pads the previous mask to another shape",
                  "vista padding: shape", None, tuple(padded.shape), why=why)
            b, n = 0, 0
            old = [int(v) for v in coords[b, n]]
            new = [int(v) for v in out[2][b, n]]
            if tuple(padded.shape[2:]) == tuple(size[k] + pad[4 - 2 * k] + pad[5 - 2 * k] for k in range(3)):
                check(float(padded[0, 0, new[0], new[1], new[2]]) == float(volume[0, 0, old[0], old[1], old[2]]),
                      "After update_slidingwindow_padding a click points at another voxel of the padded mask than before", "vista padding: click and mask agree",
                      float(volume[0, 0, old[0], old[1], old[2]]), float(padded[0, 0, new[0], new[1], new[2]]), why=why)
    elif which == "gaussian":
        total = p.int(batch, batch + 2)
        mapping = torch.tensor(sorted(np.random.default_rng(seed).choice(total, size=batch, replace=False).tolist()))
        auto = torch.tensor(p.floats(total * int(np.prod(size)), -3.0, 3.0), dtype=torch.float32).reshape(total, 1, *size)
        point = torch.tensor(p.floats(batch * int(np.prod(size)), -3.0, 3.0), dtype=torch.float32).reshape(batch, 1, *size)
        radius = p.pick([None, 1, 2])
        if radius is None and min(size) < 5:
            radius = 1  # the default radius is a fifth of the smallest side, which is 0 for a volume this small
        before = auto.clone()
        harness.code(start, f"out = net.gaussian_combine(logits, point_logits, coords, labels, torch.tensor({mapping.tolist()}), radius={radius})")
        with harness.rejects(strict=True) as r:
            out = net.gaussian_combine(auto.clone(), point, coords, labels, mapping, radius=radius)
        if not r.ok:
            return
        others = [i for i in range(total) if i not in mapping.tolist()]
        check(torch.equal(out[others], before[others]), "gaussian_combine changes a class that has no clicks", "vista gaussian: other classes", why=why)
        for b in range(batch):
            for n in range(n_points):
                if labels[b, n] == -1:
                    continue
                x, y, z = (int(v) for v in coords[b, n])
                check(abs(float(out[mapping[b], 0, x, y, z]) - float(point[b, 0, x, y, z])) < 1e-4, "gaussian_combine does not take the point result at the voxel of a click",
                      "vista gaussian: at the click", float(point[b, 0, x, y, z]), float(out[mapping[b], 0, x, y, z]), why=why)
        low, high = torch.minimum(before[mapping], point), torch.maximum(before[mapping], point)
        check(bool(((out[mapping] >= low - 1e-4) & (out[mapping] <= high + 1e-4)).all()), "gaussian_combine gives a value outside the range between the two results it blends",
              "vista gaussian: between both results", why=why)
    elif which == "components":
        total = p.int(batch, batch + 1)
        mapping = torch.tensor(sorted(np.random.default_rng(seed).choice(total, size=batch, replace=False).tolist()))
        auto = torch.tensor(p.floats(total * int(np.prod(size)), -3.0, 3.0), dtype=torch.float32).reshape(total, 1, *size)
        holes = torch.tensor(p.floats(total * int(np.prod(size)), 0.0, 1.0)).reshape(auto.shape) < 0.2
        auto[holes] = float("nan")
        point = torch.tensor(p.floats(batch * int(np.prod(size)), -3.0, 3.0), dtype=torch.float32).reshape(batch, 1, *size)
        before, point_before = auto.clone(), point.clone()
        harness.code(start, f"out = net.connected_components_combine(logits, point_logits, coords, labels, torch.tensor({mapping.tolist()}))  # logits hold NaN where the automatic branch has no result")
        with harness.rejects(strict=True) as r:
            out = net.connected_components_combine(auto.clone(), point, coords, labels, mapping)
        if not r.ok:
            return
        others = [i for i in range(total) if i not in mapping.tolist()]
        check(torch.equal(torch.nan_to_num(out[others], nan=7.0), torch.nan_to_num(before[others], nan=7.0)), "connected_components_combine changes a class that has no clicks",
              "vista components: other classes", why=why)
        check(not torch.isnan(out[mapping]).any(), "connected_components_combine leaves NaN where the automatic branch has no result, although it documents that the point result replaces it",
              "vista components: no gaps", "no NaN", int(torch.isnan(out[mapping]).sum()), why=why)
        mapped_before = before[mapping]
        from_auto = torch.isclose(out[mapping], mapped_before, atol=1e-5)
        from_point = torch.isclose(out[mapping], point_before, atol=1e-5) | (out[mapping] == -1)
        known = ~torch.isnan(mapped_before)
        check(bool((from_auto | from_point)[known].all()) and bool(from_point[~known].all()),
              "connected_components_combine gives a voxel a value that is neither the automatic result nor the point result", "vista components: value source", why=why)
    else:
        special = [23, 24, 25, 26, 27, 57, 128]
        label_set = [p.pick([1, 5, 23, 57, 128, 200]) for _ in range(batch)]
        use_set = p.bool()
        before = labels.clone()
        harness.code(start, f"print(net.convert_point_label(torch.tensor({labels.tolist()}), {label_set if use_set else None}))")
        with harness.rejects(strict=True) as r:
            got = net.convert_point_label(labels.clone(), label_set if use_set else None)
            count = net.get_foreground_class_count(None if p.bool() else torch.zeros(p.int(1, 4)), coords)
        if not r.ok:
            return
        want = before.clone()
        if use_set:
            for b in range(batch):
                if label_set[b] in special:
                    want[b] = torch.where(before[b] > -1, before[b] + 2, before[b])
        check(torch.equal(got, want), "convert_point_label does not add 2 to the clicks of the special classes only", "vista labels: special classes", want.tolist(), got.tolist(), why=why)
        check(isinstance(count, int) and count >= 1, "get_foreground_class_count returns no count", "vista labels: class count", ">= 1", count, why=why)
        with harness.rejects(ValueError) as refusal:
            net.get_foreground_class_count(None, None)
        check(not refusal.ok, "get_foreground_class_count accepts a call without class and without clicks", "vista labels: refusal", "ValueError", "accepted", why=why)


MODES.append("vista")
RUN = {name: globals()["mode_" + name] for name in MODES}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    seed = p.int(0, 20)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    work = tempfile.mkdtemp(dir=WORK)
    try:
        RUN[mode](p, seed, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def seeds():
    out = []
    for i in range(len(MODES)):
        out.append(bytes(64) + bytes([i]))  # values are read from the end, so the last byte picks the mode
        for k in range(14):
            out.append(bytes([(5 * i + 19 * j + 41 * k + j * k) % 256 for j in range(200)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
