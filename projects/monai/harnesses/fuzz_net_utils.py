#!/usr/bin/env python3
"""Fuzz MONAI's network utilities, layers and smaller networks against direct calculations.

1. ``state``: ``copy_model_state`` copies exactly the matching weights that are not excluded and reports
   them; ``freeze_layers`` freezes exactly the named weights; ``save_state`` and ``get_state_dict`` round
   trip; ``convert_to_torchscript`` gives a module that computes what the network computes.
2. ``modules``: ``replace_modules`` and ``replace_modules_temp`` swap exactly the named layers and put them
   back; ``look_up_named_module`` and ``set_named_module``; ``eval_mode`` and ``train_mode`` restore the
   training state; ``pixelunshuffle`` undoes ``pixelshuffle``; ``one_hot`` and ``predict_segmentation``.
3. ``layers``: ``GaussianFilter`` keeps the mean of an image, ``MedianFilter`` vs SciPy, ``SavitzkyGolayFilter``
   keeps a polynomial, ``HilbertTransform`` vs SciPy, ``apply_filter`` and ``separable_filtering`` vs a
   convolution, ``AffineTransform`` with the identity and with a shift, ``ChannelPad``, ``SkipConnection``.
4. ``warp``: ``Warp`` with a zero field returns the image and with a whole-voxel shift returns the shifted
   image; ``DVF2DDF`` of a zero field is zero and of a small constant field is that field.
5. ``registration``: ``LocalNet``, ``GlobalNet`` and ``RegUNet`` give a displacement field of the image
   size, the same for the same input, and item by item in a batch.
6. ``recon``: MRI reconstruction helpers (complex reshapes, padding, normalisation, coil combination,
   complex arithmetic) round trip and match NumPy; k-space masks keep the centre lines and whole
   columns; ``ComplexUnet``, ``CoilSensitivityModel`` and ``VarNet`` keep the k-space shape.
7. ``maisi``: the MAISI autoencoder, diffusion network and ControlNet give outputs of the right size,
   the same for the same input; splitting the volume to save memory gives the result of no split.
8. ``search``: the DiNTS search space decodes an architecture that its own network class accepts, and
   reports probabilities between 0 and 1.
"""

import logging
import os
import re
import shutil
import tempfile
import warnings

from biofuzz import harness
import numpy as np
from scipy import ndimage, signal

with harness.instrumented_imports("monai"):
    import torch
    from torch import nn

    from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi
    from monai.apps.generation.maisi.networks.controlnet_maisi import ControlNetMaisi
    from monai.apps.generation.maisi.networks.diffusion_model_unet_maisi import DiffusionModelUNetMaisi
    from monai.apps.reconstruction.complex_utils import complex_abs, complex_conj, complex_mul, convert_to_tensor_complex
    from monai.apps.reconstruction.mri_utils import root_sum_of_squares
    from monai.apps.reconstruction.networks.nets.coil_sensitivity_model import CoilSensitivityModel
    from monai.apps.reconstruction.networks.nets.complex_unet import ComplexUnet
    from monai.apps.reconstruction.networks.nets.utils import (
        complex_normalize,
        divisible_pad_t,
        floor_ceil,
        inverse_divisible_pad_t,
        reshape_batch_channel_to_channel_dim,
        reshape_channel_complex_to_last_dim,
        reshape_channel_to_batch_dim,
        reshape_complex_to_channel_dim,
        sensitivity_map_expand,
        sensitivity_map_reduce,
    )
    from monai.apps.reconstruction.networks.nets.varnet import VariationalNetworkModel
    from monai.apps.reconstruction.transforms.array import EquispacedKspaceMask, RandomKspaceMask
    from monai.apps.reconstruction.transforms.dictionary import (
        EquispacedKspaceMaskd,
        ExtractDataKeyFromMetaKeyd,
        RandomKspaceMaskd,
        ReferenceBasedNormalizeIntensityd,
        ReferenceBasedSpatialCropd,
    )
    from monai.networks.blocks import DVF2DDF, Warp
    from monai.networks.layers import (
        AffineTransform,
        ChannelPad,
        GaussianFilter,
        HilbertTransform,
        MedianFilter,
        SavitzkyGolayFilter,
        SkipConnection,
        apply_filter,
        separable_filtering,
    )
    from monai.networks.nets import DiNTS, GlobalNet, LocalNet, RegUNet, TopologyInstance, TopologySearch
    from monai.networks.utils import (
        convert_to_torchscript,
        copy_model_state,
        eval_mode,
        freeze_layers,
        get_state_dict,
        look_up_named_module,
        one_hot,
        pixelshuffle,
        pixelunshuffle,
        predict_segmentation,
        replace_modules,
        replace_modules_temp,
        save_state,
        set_named_module,
        train_mode,
    )

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

MODES = ["state", "modules", "layers", "warp", "registration", "recon", "maisi", "search"]
WORK = tempfile.mkdtemp(prefix="fuzz_net_utils_")
WHY = "Training and inference pipelines build on these helpers. A wrong result here changes the weights or the output of a model with no error."


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def close(a, b, tol=1e-4):
    a, b = np.asarray(a.detach() if isinstance(a, torch.Tensor) else a, dtype=np.float64), np.asarray(b.detach() if isinstance(b, torch.Tensor) else b, dtype=np.float64)
    return a.shape == b.shape and np.allclose(a, b, rtol=tol, atol=tol)


class Tiny(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, width, 1), nn.ReLU(), nn.Conv2d(width, width, 1))
        self.norm = nn.BatchNorm2d(width)
        self.head = nn.Conv2d(width, 2, 1)

    def forward(self, x):
        return self.head(self.norm(self.encoder(x)))


def tiny(seed, width):
    torch.manual_seed(seed)
    net = Tiny(width)
    for w in net.parameters():
        nn.init.uniform_(w, -1, 1)
    return net


# --------------------------------------------------------------------------- state


def mode_state(p, seed, work):
    kind = p.pick(["copy", "freeze", "save", "torchscript"])
    harness.note("kind", kind)
    harness.feature("state", kind)
    width = p.int(1, 3)
    net = tiny(seed, width)
    if kind == "copy":
        other_width = width if p.int(0, 2) else width + 1
        src = tiny(seed + 1, other_width)
        prefix = p.pick(["", "", "module."])
        exclude = p.pick([None, None, "encoder", r"head\.bias", "weight$", "norm"])
        inplace = p.bool()
        dst = nn.ModuleDict({"module": net}) if prefix else net
        dst_obj = dst if prefix == "" else dst  # with a prefix the destination holds the network under "module."
        before = {k: v.clone() for k, v in get_state_dict(dst_obj).items()}
        src_state = get_state_dict(src)
        harness.note("settings", dict(dst_width=width, src_width=other_width, dst_prefix=prefix, exclude_vars=exclude, inplace=inplace))
        new_state, updated, unchanged = copy_model_state(dst_obj, src, dst_prefix=prefix, exclude_vars=exclude, inplace=inplace)
        want_updated = sorted(prefix + k for k, v in src_state.items() if prefix + k in before and before[prefix + k].shape == v.shape
                              and not (exclude and re.search(exclude, prefix + k)))
        check(sorted(updated) == want_updated, "copy_model_state does not update exactly the matching variables that are not excluded", "state: copied variables",
              want_updated, sorted(updated), why="Weights that the user excluded are overwritten, or weights that match are left at their old values, when a "
              "pretrained model is loaded.")
        check(sorted(unchanged) == sorted(set(before) - set(updated)), "copy_model_state reports other unchanged variables than the ones it did not update",
              "state: unchanged variables", sorted(set(before) - set(updated)), sorted(unchanged))
        for k in before:
            want = src_state[k[len(prefix):]] if k in updated else before[k]
            check(torch.equal(new_state[k], want), "copy_model_state returns a value that is neither the source's nor the old one for its report", "state: copied values",
                  want, new_state[k])
        now = get_state_dict(dst_obj)
        for k in before:
            want = new_state[k] if inplace else before[k]
            check(torch.equal(now[k], want), "copy_model_state " + ("does not load the new state into the model" if inplace else "changes the model although inplace is "
                  "False"), "state: inplace", want, now[k])
    elif kind == "freeze":
        how = p.pick(["freeze_vars", "exclude_vars", "both"])
        pattern = p.pick(["encoder", "head", r"\.bias$", "norm|head", "nothing_matches", ""])
        for w in net.parameters():
            w.requires_grad = True
        names = [n for n, _ in net.named_parameters()]
        harness.note("settings", dict(how=how, pattern=pattern))
        with harness.rejects(ValueError) as r:
            freeze_layers(net, freeze_vars=pattern if how != "exclude_vars" else None, exclude_vars=pattern if how != "freeze_vars" else None)
        check(r.ok == (how != "both"), "freeze_layers accepts freeze_vars together with exclude_vars", "state: freeze both", how != "both", r.ok)
        if not r.ok:
            return
        matched = {n for n in names if pattern and re.search(pattern, n)}
        want = matched if how == "freeze_vars" else set(names) - matched
        frozen = {n for n, w in net.named_parameters() if not w.requires_grad}
        check(frozen == want, "freeze_layers does not freeze exactly the variables that the pattern selects", "state: frozen variables", sorted(want), sorted(frozen),
              why="Layers that should stay fixed are trained, or layers that should train stay fixed, during fine-tuning.")
    elif kind == "save":
        path = os.path.join(work, "state.pt")
        source = p.pick(["module", "dict", "nested"])
        obj = net if source == "module" else net.state_dict() if source == "dict" else {"net": net, "step": 3}
        save_state(obj, path)
        loaded = torch.load(path, weights_only=True)
        state = net.state_dict()
        got = loaded["net"] if source == "nested" else loaded
        check(set(got) == set(state) and all(torch.equal(got[k], state[k]) for k in state), "save_state writes other weights than the model holds", "state: saved weights",
              sorted(state), sorted(got))
        check(set(get_state_dict(nn.DataParallel(net))) == set(state), "get_state_dict of a wrapped model has other names than the model", "state: wrapped names", None, None)
    else:
        x = torch.rand(p.int(1, 2), 1, p.int(1, 4), p.int(1, 4))
        net.eval()
        trace = p.bool()
        path = os.path.join(work, "net.ts") if p.bool() else None
        with harness.rejects(strict=True) as r:
            ts = convert_to_torchscript(net, filename_or_obj=path, verify=p.bool(), inputs=[x], use_trace=trace, extra_files={"note.txt": b"abc"} if path and p.bool() else None)
        if not r.ok:
            return
        with torch.no_grad():
            want, got = net(x), ts(x)
        check(close(got, want), "The TorchScript module computes another output than the network", "state: torchscript output", want, got)
        if path:
            with torch.no_grad():
                again = torch.jit.load(path)(x)
            check(close(again, want), "The saved TorchScript file computes another output than the network", "state: torchscript file", want, again)


# --------------------------------------------------------------------------- modules


def mode_modules(p, seed, work):
    kind = p.pick(["replace", "named", "modes", "pixelshuffle", "one_hot", "segmentation"])
    harness.note("kind", kind)
    harness.feature("modules", kind)
    net = tiny(seed, p.int(1, 3))
    if kind == "replace":
        strict = p.bool()
        name = p.pick(["encoder.1", "norm", "head", "encoder"] if strict else ["encoder.1", "norm", "head", "1", "ea", "or"])
        temp = p.bool()
        names = [n for n, _ in net.named_modules() if n]
        want = [n for n in names if (n == name if strict else name in n)]  # without strict_match, every module whose name contains the text
        marker = nn.Softsign()
        originals = dict(net.named_modules())
        harness.note("settings", dict(name=name, strict_match=strict, temporary=temp, modules=names))
        if temp:
            with harness.rejects(strict=True) as r:
                with replace_modules_temp(net, name, marker, strict_match=strict):
                    inside = sorted(n for n, m in net.named_modules() if isinstance(m, nn.Softsign))
            if not r.ok:
                check(not want, "replace_modules_temp refuses a name that the network has", "modules: refused name", want, str(r.error))
                return
            check(inside == sorted(want), "replace_modules_temp does not replace exactly the modules with the given name", "modules: temporary replacement", sorted(want), inside)
            check(all(dict(net.named_modules())[n] is originals[n] for n in names), "replace_modules_temp does not put the original modules back", "modules: restored",
                  None, None, why="A network that was patched for one step, such as an export, keeps the patch for the rest of the run.")
        else:
            with harness.rejects(strict=True) as r:
                replaced = replace_modules(net, name, marker, strict_match=strict)
            if not r.ok:
                check(not want, "replace_modules refuses a name that the network has", "modules: refused name", want, str(r.error))
                return
            now = sorted(n for n, m in net.named_modules() if isinstance(m, nn.Softsign))
            check(now == sorted(want) and sorted(n for n, _ in replaced) == sorted(want) and all(m is originals[n] for n, m in replaced),
                  "replace_modules does not replace exactly the modules with the given name, or returns other originals", "modules: replacement", sorted(want), now)
    elif kind == "named":
        name = p.pick(["encoder", "encoder.0", "encoder.2", "head", "absent", "encoder.9"])
        found = look_up_named_module(name, net)
        want = dict(net.named_modules()).get(name)
        check(found is want, "look_up_named_module returns another module than the one with that name", "modules: look up", type(want).__name__, type(found).__name__)
        if want is not None:
            marker = nn.Identity()
            set_named_module(net, name, marker)
            check(dict(net.named_modules())[name] is marker, "set_named_module does not set the module with that name", "modules: set", "the new module", None)
    elif kind == "modes":
        other = tiny(seed + 1, 1)
        net.train(p.bool())
        other.train(p.bool())
        before = (net.training, other.training, net.norm.training)
        ctx = p.pick([eval_mode, train_mode])
        with ctx(net, other):
            inside = (net.training, other.training)
            grad = torch.is_grad_enabled()
        want_inside = (ctx is train_mode,) * 2
        check(inside == want_inside and grad == (ctx is train_mode), "eval_mode or train_mode does not switch every network and the gradient mode", "modules: mode inside",
              want_inside, inside)
        check((net.training, other.training, net.norm.training) == before, "eval_mode or train_mode does not restore the training state of the networks",
              "modules: mode restored", before, (net.training, other.training, net.norm.training), why="A network left in training mode after validation keeps "
              "updating its normalisation statistics and applying dropout at inference.")
    elif kind == "pixelshuffle":
        dims, factor = p.int(1, 3), p.int(1, 3)
        channels = p.int(1, 2) * factor**dims
        x = torch.rand(p.int(1, 2), channels, *[p.int(1, 3) for _ in range(dims)])
        harness.note("settings", dict(shape=list(x.shape), spatial_dims=dims, scale_factor=factor))
        up = pixelshuffle(x, dims, factor)
        check(list(up.shape) == [x.shape[0], channels // factor**dims] + [s * factor for s in x.shape[2:]], "pixelshuffle gives another shape than the scale factor asks",
              "modules: pixelshuffle shape", None, list(up.shape))
        back = pixelunshuffle(up, dims, factor)
        check(torch.equal(back, x), "pixelunshuffle does not undo pixelshuffle", "modules: pixelshuffle round trip", x, back)
        if dims == 2:
            check(torch.equal(up, torch.nn.functional.pixel_shuffle(x, factor)), "pixelshuffle differs from PyTorch's pixel_shuffle in 2D", "modules: pixelshuffle vs torch",
                  torch.nn.functional.pixel_shuffle(x, factor), up)
        with harness.rejects(ValueError) as r:
            pixelshuffle(torch.rand(1, channels + 1, *x.shape[2:]), dims, max(factor, 2))
        check(not r.ok or (channels + 1) % max(factor, 2) ** dims == 0, "pixelshuffle accepts a channel count that the scale factor does not divide",
              "modules: pixelshuffle channels", "an error", "a tensor")
    elif kind == "one_hot":
        classes = p.int(1, 5)
        dim = p.int(0, 2)
        shape = [max(p.int(1, 3), 2) for _ in range(3)]
        shape[dim] = 1
        labels = torch.as_tensor(np.random.default_rng(seed).integers(0, classes, shape))
        got = one_hot(labels, classes, dim=dim)
        want = np.moveaxis(np.eye(classes)[labels.numpy().squeeze(dim)], -1, dim)
        check(close(got, want), "one_hot does not put a one at the class of each voxel", "modules: one_hot", want, got)
    else:
        logits = torch.as_tensor(np.random.default_rng(seed).normal(size=[p.int(1, 2), p.int(1, 4), p.int(1, 3), p.int(1, 3)]).astype(np.float32))
        exclusive = p.bool()
        threshold = p.pick([0.0, 0.5, -1.0])
        with harness.rejects(strict=True) as r:
            got = predict_segmentation(logits, mutually_exclusive=exclusive, threshold=threshold)
        if not r.ok:
            return
        want = logits.argmax(1, keepdim=True) if exclusive and logits.shape[1] > 1 else (logits >= threshold).int()
        check(close(got, want), "predict_segmentation differs from the arg max or the threshold of the logits", "modules: predict_segmentation", want, got)


# --------------------------------------------------------------------------- layers


def mode_layers(p, seed, work):
    rng = np.random.default_rng(seed)
    kind = p.pick(["gaussian", "median", "savgol", "hilbert", "filter", "separable", "affine", "channel pad", "skip"])
    harness.note("kind", kind)
    harness.feature("layers", kind)
    dims = p.int(1, 3)
    shape = [p.int(1, 2), p.int(1, 2)] + [p.int(3, 9) for _ in range(dims)]
    x = torch.as_tensor(rng.normal(size=shape).astype(np.float32))
    harness.note("shape", shape)
    if kind == "gaussian":
        sigma = [p.pick([0.5, 1.0, 2.0]) for _ in range(dims)] if p.bool() else p.pick([0.5, 1.0, 1.5])
        approx = p.pick(["erf", "scalespace"])  # the "sampled" kernel is not normalised by definition
        harness.note("settings", dict(sigma=sigma, approx=approx))
        const = torch.full(shape, 3.0)
        big = torch.full(shape[:2] + [41] * dims, 3.0)
        mid = GaussianFilter(dims, sigma, approx=approx)(big)[(slice(None), slice(None)) + (slice(20, 21),) * dims]
        check(close(mid, torch.full_like(mid, 3.0), 2e-2), "GaussianFilter changes the value of a constant image far from the border", "layers: gaussian keeps a constant",
              3.0, float(mid.mean()), why="A smoothing kernel that does not sum to one scales the intensities of every image it smooths.")
        del const
    elif kind == "median":
        if dims == 1:
            return
        radius = p.int(1, 2)
        got = MedianFilter(radius, spatial_dims=dims)(x)
        want = np.stack([np.stack([ndimage.median_filter(c, size=2 * radius + 1, mode="nearest") for c in b]) for b in x.numpy()])
        inner = (slice(None), slice(None)) + tuple(slice(radius, s - radius) for s in shape[2:])
        if all(s > 2 * radius for s in shape[2:]):
            check(close(got[inner], want[inner]), "MedianFilter differs from the median of each neighbourhood", "layers: median", want[inner], got[inner])
    elif kind == "savgol":
        window = p.pick([3, 5, 7])
        order = p.int(0, window - 1)
        n = p.int(window + 2, 20)
        t = np.arange(n, dtype=np.float64)
        coeffs = rng.integers(-3, 4, order + 1)
        poly = sum(c * t**k for k, c in enumerate(coeffs)) / max(1.0, float(n) ** order)
        sig = torch.as_tensor(poly, dtype=torch.float32)[None, None]
        got = SavitzkyGolayFilter(window, order, axis=2, mode=p.pick(["zeros", "replicate"]))(sig)
        half = window // 2
        harness.note("settings", dict(window=window, order=order, length=n))
        check(close(got[..., half : n - half], sig[..., half : n - half], 1e-2), "SavitzkyGolayFilter changes a polynomial of its own order away from the borders",
              "layers: savgol keeps a polynomial", sig[..., half : n - half], got[..., half : n - half])
    elif kind == "hilbert":
        n = p.pick([None, shape[2], shape[2] + 3])
        got = HilbertTransform(axis=2, n=n)(x)
        want = signal.hilbert(x.numpy().astype(np.float64), N=n, axis=2)
        harness.note("settings", dict(n=n))
        check(close(torch.view_as_real(got), np.stack([want.real, want.imag], -1), 1e-3), "HilbertTransform differs from scipy.signal.hilbert", "layers: hilbert",
              want, got)
    elif kind == "filter":
        k = [p.pick([1, 3]) for _ in range(dims)]
        kernel = torch.as_tensor(rng.normal(size=k).astype(np.float32))
        got = apply_filter(x, kernel)
        mode = {1: "conv1d", 2: "conv2d", 3: "conv3d"}[dims]
        want = torch.stack([getattr(torch.nn.functional, mode)(x[:, c : c + 1], kernel[None, None], padding=[q // 2 for q in k]) for c in range(shape[1])], 1)[:, :, 0]
        check(close(got, want), "apply_filter differs from a convolution of each channel with the kernel", "layers: apply_filter", want, got)
    elif kind == "separable":
        kernels = [torch.as_tensor(rng.normal(size=p.pick([1, 3])).astype(np.float32)) for _ in range(dims)]
        got = separable_filtering(x, kernels, mode="zeros")
        full = kernels[0]
        for k in kernels[1:]:
            full = full[..., None] * k
        want = apply_filter(x, full)
        check(close(got, want, 1e-3), "separable_filtering differs from filtering with the product of its kernels", "layers: separable", want, got)
    elif kind == "affine":
        if dims == 1:
            return
        theta = torch.eye(dims + 1)[None].repeat(shape[0], 1, 1)
        shift = p.int(-1, 1)
        normalized = p.bool()
        align = p.bool()
        if not normalized:
            theta[:, dims - 1, dims] = shift  # a shift of whole voxels along the last axis
        layer = AffineTransform(normalized=normalized, mode="bilinear", padding_mode="zeros", align_corners=align, reverse_indexing=True)
        harness.note("settings", dict(normalized=normalized, align_corners=align, shift=0 if normalized else shift))
        got = layer(x, theta)
        want = x.clone()
        if not normalized and shift:
            want = torch.zeros_like(x)
            if shift > 0:
                want[..., :-shift] = x[..., shift:]
            else:
                want[..., -shift:] = x[..., :shift]
        check(close(got, want, 1e-3), "AffineTransform with " + ("the identity" if normalized or not shift else "a shift of one voxel") + " does not return the "
              + ("image" if normalized or not shift else "shifted image"), "layers: affine identity" if normalized or not shift else "layers: affine shift", want, got)
    elif kind == "channel pad":
        out = p.int(1, 5)
        mode = p.pick(["pad", "project"])
        got = ChannelPad(dims, shape[1], out, mode=mode)(x) if out >= shape[1] or mode == "project" else None
        if got is not None:
            check(list(got.shape) == [shape[0], out] + shape[2:], "ChannelPad gives another number of channels than asked", "layers: channel pad shape", out, list(got.shape))
            if mode == "pad":
                left = (out - shape[1]) // 2
                check(torch.equal(got[:, left : left + shape[1]], x) and close(got.abs().sum(), x.abs().sum(), 1e-5), "ChannelPad changes the values of the input channels",
                      "layers: channel pad content", x, got)
    else:
        mode = p.pick(["cat", "add", "mul"])
        got = SkipConnection(nn.Identity(), dim=1, mode=mode)(x)
        want = torch.cat([x, x], 1) if mode == "cat" else x + x if mode == "add" else x * x
        check(torch.equal(got, want), "SkipConnection does not combine the input with the output of its module", "layers: skip connection", want, got)


# --------------------------------------------------------------------------- warp


def mode_warp(p, seed, work):
    rng = np.random.default_rng(seed)
    dims = p.int(2, 3)
    shape = [p.int(1, 2), p.int(1, 2)] + [p.int(3, 7) for _ in range(dims)]
    image = torch.as_tensor(rng.normal(size=shape).astype(np.float32))
    kind = p.pick(["zero field", "shift", "dvf zero", "dvf constant"])
    harness.note("settings", dict(kind=kind, shape=shape))
    harness.feature("warp", kind, dims)
    if kind in ("zero field", "shift"):
        mode = p.pick(["bilinear", "nearest"])
        padding = p.pick(["border", "zeros", "reflection"])
        ddf = torch.zeros([shape[0], dims] + shape[2:])
        axis, step = p.int(0, dims - 1), p.pick([1, -1])
        if kind == "shift":
            ddf[:, axis] = step
        harness.note("warp", dict(mode=mode, padding_mode=padding, axis=axis, step=step))
        with harness.rejects(strict=True) as r:
            got = Warp(mode=mode, padding_mode=padding)(image, ddf)
        if not r.ok:
            return
        if kind == "zero field":
            check(close(got, image, 1e-4), "Warp with a zero displacement field changes the image", "warp: zero field", image, got,
                  why="A registration that finds no displacement still changes the moving image.")
        else:
            # output[i] = image[i + step] along the axis; compare where i + step is inside the image
            size = shape[2 + axis]
            src = [slice(None)] * (2 + dims)
            dst = [slice(None)] * (2 + dims)
            src[2 + axis] = slice(max(step, 0), size + min(step, 0))
            dst[2 + axis] = slice(max(-step, 0), size + min(-step, 0))
            check(close(got[tuple(dst)], image[tuple(src)], 1e-4), "Warp with a displacement of one voxel along one axis does not return the image shifted along that axis",
                  "warp: one voxel shift", image[tuple(src)], got[tuple(dst)], why="A displacement field moves the image along another axis, or by another amount, than it says.")
    else:
        dvf = torch.zeros([shape[0], dims] + shape[2:])
        value = p.pick([0.25, -0.5, 1.0])
        if kind == "dvf constant":
            dvf[:, p.int(0, dims - 1)] = value
        steps = p.int(1, 7)
        with harness.rejects(strict=True) as r:
            got = DVF2DDF(num_steps=steps, mode="bilinear", padding_mode=p.pick(["zeros", "border"]))(dvf)
        if not r.ok:
            return
        inner = (slice(None), slice(None)) + (slice(2, -2),) * dims
        if kind == "dvf zero":
            check(float(got.abs().max()) == 0.0, "DVF2DDF of a zero velocity field is not zero", "warp: zero velocity", 0.0, float(got.abs().max()))
        elif all(s >= 6 for s in shape[2:]):
            check(close(got[inner], dvf[inner], 1e-3), "DVF2DDF of a constant velocity field is not that constant displacement away from the border",
                  "warp: constant velocity", dvf[inner], got[inner])


# --------------------------------------------------------------------------- registration


def mode_registration(p, seed, work):
    kind = p.pick(["localnet", "globalnet", "regunet"])
    dims = p.int(2, 3)
    size = p.pick([8, 16]) if dims == 2 else 8
    cin = p.int(1, 2)
    torch.manual_seed(seed)
    harness.feature("registration", kind, dims)
    with harness.rejects(strict=True) as r:
        if kind == "localnet":
            kw = dict(spatial_dims=dims, in_channels=cin, num_channel_initial=p.pick([2, 4]), extract_levels=p.pick([(0, 1), (1,), (0, 1, 2), (2,)]),
                      out_activation=p.pick([None, "tanh"]), out_channels=dims, pooling=p.bool(), use_additive_sampling=p.bool(), concat_skip=p.bool())
            net = LocalNet(**kw)
        elif kind == "globalnet":
            kw = dict(image_size=[size] * dims, spatial_dims=dims, in_channels=cin, num_channel_initial=p.pick([2, 4]), depth=p.int(1, 2), pooling=p.bool(),
                      concat_skip=p.bool(), encode_kernel_sizes=p.pick([3, 1]), save_theta=p.bool())
            net = GlobalNet(**kw)
        else:
            depth = p.int(1, 2)
            kw = dict(spatial_dims=dims, in_channels=cin, num_channel_initial=p.pick([2, 4]), depth=depth, out_activation=p.pick([None, "sigmoid"]),
                      out_channels=dims, extract_levels=p.pick([None, (depth,), (0, depth)]), pooling=p.bool(), concat_skip=p.bool(), encode_kernel_sizes=p.pick([3, 1]))
            net = RegUNet(**kw)
        net.eval()
        x = torch.rand(2, cin, *[size] * dims)
        with torch.no_grad():
            out = net(x)
            again = net(x)
            single = net(x[1:])
    harness.note("network", dict(kind=kind, size=size, **{k: v for k, v in kw.items()}))
    if not r.ok:
        return
    check(list(out.shape) == [2, dims] + [size] * dims, "The registration network gives a displacement field of another size than the image", "registration: output shape",
          [2, dims] + [size] * dims, list(out.shape))
    check(torch.isfinite(out).all(), "The registration network gives values that are not finite", "registration: finite", None, None)
    check(torch.equal(out, again), "The registration network gives another output for the same input", "registration: same input", None, None)
    check(close(out[1:], single, 1e-3), "The registration network gives another field for an image alone than in a batch", "registration: batch", single, out[1:],
          why="The displacement of one image pair depends on the other pairs in the batch.")


# --------------------------------------------------------------------------- recon


def mode_recon(p, seed, work):
    rng = np.random.default_rng(seed)
    kind = p.pick(["reshape", "pad", "normalize", "coils", "complex", "mask", "dictionary", "networks"])
    harness.note("kind", kind)
    harness.feature("recon", kind)
    b, c, h, w = p.int(1, 2), p.int(1, 3), p.int(2, 9), p.int(2, 9)
    x = torch.as_tensor(rng.normal(size=(b, c, h, w, 2)).astype(np.float32))
    harness.note("shape", list(x.shape))
    z = torch.view_as_complex(x.contiguous())
    if kind == "reshape":
        as_channel = reshape_complex_to_channel_dim(x)
        check(list(as_channel.shape) == [b, 2 * c, h, w] and torch.equal(reshape_channel_complex_to_last_dim(as_channel), x),
              "Moving the complex dimension to the channels and back changes the data", "recon: complex to channel round trip", None, list(as_channel.shape))
        flat, size = reshape_channel_to_batch_dim(x)
        check(size == b and list(flat.shape) == [b * c, 1, h, w, 2] and torch.equal(reshape_batch_channel_to_channel_dim(flat, size), x),
              "Moving the channels to the batch and back changes the data", "recon: channel to batch round trip", None, list(flat.shape))
    elif kind == "pad":
        k = p.pick([2, 4, 8, 16])
        real = x[..., 0]
        padded, sizes = divisible_pad_t(real, k=k)
        harness.note("k", k)
        check(padded.shape[-1] % k == 0 and padded.shape[-2] % k == 0 and padded.shape[-1] >= w and padded.shape[-2] >= h, "divisible_pad_t gives a size that "
              "is not a multiple of k", "recon: padded size", f"multiples of {k}", list(padded.shape))
        back = inverse_divisible_pad_t(padded, sizes)
        check(torch.equal(back, real), "inverse_divisible_pad_t does not undo divisible_pad_t", "recon: pad round trip", real, back)
        n = p.pick([0.0, 0.5, 2.0, 2.5, -1.5, 7.99])
        check(floor_ceil(n) == (int(np.floor(n)), int(np.ceil(n))), "floor_ceil differs from floor and ceil", "recon: floor_ceil", (np.floor(n), np.ceil(n)), floor_ceil(n))
    elif kind == "normalize":
        ch = reshape_complex_to_channel_dim(x)
        normed, mean, std = complex_normalize(ch)
        real, imag = ch[:, :c], ch[:, c:]
        want_mean = np.concatenate([np.repeat(real.numpy().reshape(b, -1).mean(1), c), np.repeat(imag.numpy().reshape(b, -1).mean(1), c)]).reshape(2, b, c)
        check(close(normed * std + mean, ch, 1e-3), "complex_normalize returns a mean and a deviation that do not restore the input", "recon: normalize round trip", ch,
              normed * std + mean)
        half = normed[:, :c].numpy().reshape(b, -1)
        if half.shape[1] > 1 and float(real.std()) > 1e-3:
            check(np.allclose(half.mean(1), 0, atol=1e-3), "complex_normalize does not give the real part a mean of zero", "recon: normalized mean", 0.0, half.mean(1))
        del want_mean
    elif kind == "coils":
        sens = torch.as_tensor(rng.normal(size=(b, c, h, w, 2)).astype(np.float32))
        img = torch.as_tensor(rng.normal(size=(b, 1, h, w, 2)).astype(np.float32))
        zs, zi = torch.view_as_complex(sens.contiguous()), torch.view_as_complex(img.contiguous())
        got = sensitivity_map_expand(img, sens, spatial_dims=2)
        want = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(zi * zs, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))
        check(close(torch.view_as_complex(got.contiguous()).abs(), want.abs(), 1e-3), "sensitivity_map_expand differs from the Fourier transform of image times coil map",
              "recon: expand", want.abs(), torch.view_as_complex(got.contiguous()).abs())
        red = sensitivity_map_reduce(x, sens, spatial_dims=2)
        coil_img = torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(z, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))
        want = (coil_img * zs.conj()).sum(1, keepdim=True)
        check(close(torch.view_as_complex(red.contiguous()).abs(), want.abs(), 1e-3), "sensitivity_map_reduce differs from the sum of coil images times conjugate maps",
              "recon: reduce", want.abs(), torch.view_as_complex(red.contiguous()).abs())
        rss = root_sum_of_squares(complex_abs(x), spatial_dim=1)
        check(close(rss, np.sqrt((z.abs().numpy() ** 2).sum(1)), 1e-4), "root_sum_of_squares differs from the root of the summed squares over the coils", "recon: rss",
              None, rss)
    elif kind == "complex":
        y = torch.as_tensor(rng.normal(size=(b, c, h, w, 2)).astype(np.float32))
        as_numpy = p.bool()
        a, bb = (x.numpy(), y.numpy()) if as_numpy else (x, y)
        zy = torch.view_as_complex(y.contiguous())
        prod = torch.as_tensor(np.asarray(complex_mul(a, bb)))
        check(close(torch.view_as_complex(prod.contiguous()).abs(), (z * zy).abs(), 1e-4) and close(prod[..., 0], (z * zy).real, 1e-4),
              "complex_mul differs from complex multiplication", "recon: complex_mul", (z * zy).real, prod[..., 0])
        check(close(torch.as_tensor(np.asarray(complex_abs(a))), z.abs(), 1e-5), "complex_abs differs from the absolute value", "recon: complex_abs", z.abs(), None)
        conj = torch.as_tensor(np.asarray(complex_conj(a)))
        check(close(conj[..., 1], -x[..., 1]) and close(conj[..., 0], x[..., 0]), "complex_conj does not negate the imaginary part", "recon: complex_conj", None, conj)
        t = convert_to_tensor_complex(z.numpy() if as_numpy else z)
        check(close(t, x), "convert_to_tensor_complex does not split a complex array into real and imaginary parts", "recon: to tensor", x, t)
        t = convert_to_tensor_complex([1.0, 2.0])
        check(isinstance(t, torch.Tensor) and t.tolist() == [1.0, 2.0], "convert_to_tensor_complex changes a real list", "recon: real list", [1.0, 2.0], t)
    elif kind in ("mask", "dictionary"):
        fraction = p.pick([0.08, 0.25, 0.5, 0.0])
        accel = p.pick([2, 4, 8])
        cls = p.pick(["random", "equispaced"])
        is_complex = p.bool()
        k = x if is_complex else x[..., 0]
        harness.note("mask", dict(kind=cls, center_fraction=fraction, acceleration=accel, is_complex=is_complex))
        with harness.rejects(strict=True) as r:
            if kind == "mask":
                t = (RandomKspaceMask if cls == "random" else EquispacedKspaceMask)([fraction], [accel], spatial_dims=2, is_complex=is_complex)
                t.set_random_state(seed)
                masked, image = t(k)
                mask = t.mask
            else:
                t = (RandomKspaceMaskd if cls == "random" else EquispacedKspaceMaskd)("kspace", [fraction], [accel], spatial_dims=2, is_complex=is_complex)
                t.set_random_state(seed)
                out = t({"kspace": k})
                masked, image, mask = out["kspace_masked"], out["kspace_masked_ifft"], out["mask"]
        if not r.ok:
            return
        cols = w
        col_mask = np.asarray(mask).reshape(-1)
        check(col_mask.size == cols and set(np.unique(col_mask)) <= {0.0, 1.0}, "The k-space mask is not one value of 0 or 1 for each column", "recon: mask shape", cols,
              col_mask.size)
        want = k * torch.as_tensor(col_mask).reshape([1, 1, 1, cols] + ([1] if is_complex else []))
        check(close(masked, want), "The masked k-space is not the k-space with the masked columns set to zero", "recon: masked kspace", want, masked,
              why="The network is trained on other measurements than the sampling pattern describes.")
        low = int(round(cols * fraction))
        pad = (cols - low + 1) // 2
        check(col_mask[pad : pad + low].all(), "The k-space mask drops columns of the fully sampled centre", "recon: mask centre", f"columns {pad}..{pad + low} kept",
              col_mask.tolist())
        check(list(image.shape) == [b, h, w] and torch.isfinite(torch.as_tensor(np.asarray(image))).all(), "The image of the masked k-space has another shape than one "
              "image for each slice", "recon: masked image shape", [b, h, w], list(image.shape))
        if kind == "dictionary":
            ref = torch.as_tensor(rng.normal(size=(1, h, w)).astype(np.float32)) + 2
            data = {"a": ref.clone() * 3, "target": ref.clone()}
            norm = ReferenceBasedNormalizeIntensityd(["a", "target"], ref_key="target", channel_wise=p.bool())(data)
            mean, std = float(ref.numpy().mean()), float(ref.numpy().std())
            check(close(norm["a"], (ref * 3 - mean) / std, 1e-3) and close(norm["target"], (ref - mean) / std, 1e-3),
                  "ReferenceBasedNormalizeIntensityd does not normalise with the mean and deviation of the reference", "recon: reference normalise",
                  (ref * 3 - mean) / std, norm["a"])
            ch, cw = p.int(1, h), p.int(1, w)
            crop = ReferenceBasedSpatialCropd("a", ref_key="target")({"a": torch.arange(float(h * w)).reshape(1, h, w), "target": torch.zeros(1, ch, cw)})
            y0, x0 = (h - ch) // 2 if (h - ch) % 2 == 0 else None, (w - cw) // 2 if (w - cw) % 2 == 0 else None
            check(list(crop["a"].shape) == [1, ch, cw], "ReferenceBasedSpatialCropd does not crop to the size of the reference", "recon: reference crop size", [1, ch, cw],
                  list(crop["a"].shape))
            if y0 is not None and x0 is not None:
                want = torch.arange(float(h * w)).reshape(1, h, w)[:, y0 : y0 + ch, x0 : x0 + cw]
                check(torch.equal(torch.as_tensor(crop["a"]), want), "ReferenceBasedSpatialCropd does not take the centre of the image", "recon: reference crop centre",
                      want, crop["a"])
            meta = ExtractDataKeyFromMetaKeyd("mask", meta_key="kspace_meta_dict")({"kspace_meta_dict": {"mask": 5, "other": 1}})
            check(meta["mask"] == 5, "ExtractDataKeyFromMetaKeyd does not copy the value from the metadata", "recon: extract key", 5, meta.get("mask"))
    else:
        size = 32  # the networks halve the size four times, and instance normalisation needs more than one pixel at the end
        torch.manual_seed(seed)
        ks = torch.rand(1, p.int(1, 2), size, size, 2)
        mask = torch.zeros(1, 1, 1, size, 1)
        mask[..., ::2, :] = 1
        mask[..., size // 2 - 2 : size // 2 + 2, :] = 1
        which = p.pick(["unet", "coil", "varnet"])
        harness.feature("recon net", which)
        with harness.rejects(strict=True) as r:
            unet_kw = dict(spatial_dims=2, features=[4, 4, 8, 8, 16, 4], norm=("instance", {"affine": True}))
            if which == "unet":
                ks = ks[:, :1]  # the network has one complex channel, and its callers put the coils on the batch axis
                net = ComplexUnet(**unet_kw).eval()
                with torch.no_grad():
                    out, again = net(ks), net(ks)
            elif which == "coil":
                net = CoilSensitivityModel(**unet_kw, coil_dim=1).eval()
                with torch.no_grad():
                    out, again = net(ks * mask, mask.bool()), net(ks * mask, mask.bool())
            else:
                net = VariationalNetworkModel(CoilSensitivityModel(**unet_kw), ComplexUnet(**unet_kw), num_cascades=p.int(1, 2)).eval()
                with torch.no_grad():
                    out, again = net(ks * mask, mask.bool()), net(ks * mask, mask.bool())
        if not r.ok:
            return
        want_shape = list(ks.shape) if which != "varnet" else [1, size, size]
        check(list(out.shape) == want_shape and torch.isfinite(out).all(), "A reconstruction network gives another output shape than its k-space, or values that are not "
              "finite", "recon: network shape", want_shape, list(out.shape))
        check(torch.equal(out, again), "A reconstruction network gives another output for the same input", "recon: network same input", None, None)
        if which == "coil":
            harness.code(
                f"torch.manual_seed({seed})",
                f"kspace = torch.rand(1, {ks.shape[1]}, 32, 32, 2)",
                "mask = torch.zeros(1, 1, 1, 32, 1, dtype=torch.bool)",
                "mask[..., ::2, :] = True",
                "mask[..., 14:18, :] = True  # the fully sampled centre",
                "net = CoilSensitivityModel(spatial_dims=2, features=[4, 4, 8, 8, 16, 4]).eval()",
                "with torch.no_grad():",
                "    maps = torch.view_as_complex(net(kspace * mask, mask).contiguous())",
                "rss = (maps.abs() ** 2).sum(1).sqrt()  # over the coils",
                "print(rss.min(), rss.max())",
                imports=["import torch", "from monai.apps.reconstruction.networks.nets.coil_sensitivity_model import CoilSensitivityModel"],
            )
            rss = (torch.view_as_complex(out.contiguous()).abs() ** 2).sum(1).sqrt()
            check(close(rss, torch.ones_like(rss), 1e-3), "The complex coil sensitivity maps do not have a root sum of squares of one", "recon: coil maps normalised", 1.0,
                  float(rss.mean()), why="The model divides the real parts and the imaginary parts by separate sums, so the maps have the wrong size and "
                  "the wrong phase. The reconstruction multiplies the measured data by these maps to combine the coils.")


# --------------------------------------------------------------------------- maisi


def mode_maisi(p, seed, work):
    kind = p.pick(["autoencoder", "split", "diffusion", "controlnet"])
    harness.note("kind", kind)
    harness.feature("maisi", kind)
    torch.manual_seed(seed)
    dims = 3 if kind in ("autoencoder", "split") else p.int(2, 3)
    if kind in ("autoencoder", "split"):
        kw = dict(spatial_dims=3, in_channels=1, out_channels=1, latent_channels=p.int(1, 3), num_channels=[4, 4], num_res_blocks=[1, 1], norm_num_groups=p.pick([2, 4]),
                  norm_eps=1e-6, attention_levels=[False, False], with_encoder_nonlocal_attn=p.bool(), with_decoder_nonlocal_attn=p.bool(),
                  use_convtranspose=p.bool(), norm_float16=False, print_info=False, save_mem=p.bool())
        x = torch.rand(1, 1, 16, 16, 16)
        splits = 2 if kind == "split" else 1
        dim_split = p.int(0, 2) if kind == "split" else 0
        harness.note("network", dict(**kw, num_splits=splits, dim_split=dim_split))
        with harness.rejects(strict=True) as r:
            net = AutoencoderKlMaisi(**kw, num_splits=splits, dim_split=dim_split).eval()
            with torch.no_grad():
                recon, mu, sigma = net(x)
                z = net.encode_stage_2_inputs(x) if p.bool() else mu
                again = net.decode(mu)
        if not r.ok:
            return
        check(list(recon.shape) == list(x.shape) and list(mu.shape) == [x.shape[0], kw["latent_channels"], 8, 8, 8], "The MAISI autoencoder gives another output or "
              "latent size than its settings ask", "maisi: autoencoder shapes", list(x.shape), list(recon.shape))
        check(torch.isfinite(recon).all() and (sigma >= 0).all() and list(z.shape) == list(mu.shape), "The MAISI autoencoder gives values that are not finite or a "
              "negative deviation", "maisi: autoencoder values", None, None)
        if kind == "split":
            whole = AutoencoderKlMaisi(**kw, num_splits=1, dim_split=dim_split).eval()
            whole.load_state_dict(net.state_dict())
            with torch.no_grad():
                want = whole.decode(mu)
            check(close(again, want, 2e-3), "The MAISI autoencoder decodes another volume when it splits the tensor to save memory", "maisi: split equals whole", want, again,
                  why="Generated CT volumes show seams or other values at the split positions when memory saving is on.")
    else:
        cond = p.bool()
        kw = dict(spatial_dims=dims, in_channels=p.int(1, 2), num_res_blocks=1, num_channels=[4, 8], attention_levels=[False, p.bool()], norm_num_groups=4,
                  num_head_channels=4, resblock_updown=p.bool(), with_conditioning=cond, cross_attention_dim=4 if cond else None,
                  include_top_region_index_input=p.bool(), include_bottom_region_index_input=p.bool(), include_spacing_input=p.bool())
        if kind == "diffusion":
            kw["out_channels"] = p.int(1, 2)
        else:
            kw["conditioning_embedding_in_channels"] = 1
            kw["conditioning_embedding_num_channels"] = (4, 8)
            for k in ("include_top_region_index_input", "include_bottom_region_index_input", "include_spacing_input"):
                kw.pop(k)
        harness.note("network", kw)
        n = 2
        x = torch.rand(n, kw["in_channels"], *[8] * dims)
        t = torch.randint(0, 1000, (n,))
        extra = {}
        if cond:
            extra["context"] = torch.rand(n, 1, 4)
        with harness.rejects(strict=True) as r:
            if kind == "diffusion":
                net = DiffusionModelUNetMaisi(**kw).eval()
                if kw["include_top_region_index_input"]:
                    extra["top_region_index_tensor"] = torch.rand(n, 4)
                if kw["include_bottom_region_index_input"]:
                    extra["bottom_region_index_tensor"] = torch.rand(n, 4)
                if kw["include_spacing_input"]:
                    extra["spacing_tensor"] = torch.rand(n, 3)
                with torch.no_grad():
                    out, again = net(x, t, **extra), net(x, t, **extra)
                    single = net(x[1:], t[1:], **{k: v[1:] for k, v in extra.items()})
            else:
                net = ControlNetMaisi(**kw).eval()
                control = torch.rand(n, 1, *[16] * dims)
                with torch.no_grad():
                    down, mid = net(x, t, control, **extra)
                    down2, mid2 = net(x, t, control, **extra)
                out, again, single = mid, mid2, None
        if not r.ok:
            return
        if kind == "diffusion":
            check(list(out.shape) == [n, kw["out_channels"]] + [8] * dims, "The MAISI diffusion network gives another output size than its input", "maisi: diffusion shape",
                  [n, kw["out_channels"]] + [8] * dims, list(out.shape))
            check(close(out[1:], single, 1e-3), "The MAISI diffusion network gives another output for an item alone than in a batch", "maisi: diffusion batch", single, out[1:])
        else:
            check(len(down) >= 2 and mid.shape[0] == n and all(torch.equal(a, b) for a, b in zip(down, down2)), "The MAISI ControlNet gives other residuals for the same "
                  "input", "maisi: controlnet residuals", None, None)
        check(torch.equal(out, again) and torch.isfinite(out).all(), "A MAISI network gives another output for the same input, or values that are not finite",
              "maisi: same input", None, None)


# --------------------------------------------------------------------------- search


def mode_search(p, seed, work):
    torch.manual_seed(seed)
    dims = p.int(2, 3)
    blocks, depths = p.int(2, 4), p.int(2, 3)
    kw = dict(channel_mul=p.pick([0.25, 0.5]), num_blocks=blocks, num_depths=depths, spatial_dims=dims, use_downsample=p.bool())
    harness.note("search space", kw)
    harness.feature("search", dims, blocks, depths)
    with harness.rejects(strict=True) as r:
        space = TopologySearch(**kw)
        net = DiNTS(dints_space=space, in_channels=1, num_classes=2, spatial_dims=dims, use_downsample=kw["use_downsample"]).eval()
        size = 32 if kw["use_downsample"] else 16
        x = torch.rand(1, 1, *[size] * dims)
        with torch.no_grad():
            out = net(x)
        probs = space.get_prob_a(child=True)
        entropy = space.get_topology_entropy(probs[0])
        ram = space.get_ram_cost_usage(x.shape, full=p.bool())
        node_a, arch_code_a, arch_code_c, arch_code_a_max = space.decode()
    if not r.ok:
        return
    check(list(out.shape) == [1, 2] + [size] * dims and torch.isfinite(out).all(), "DiNTS gives another output size than its input, or values that are not finite",
          "search: output", [1, 2] + [size] * dims, list(out.shape))
    pa = probs[0]
    check(float(pa.min()) >= 0 and float(pa.max()) <= 1, "The search space reports a path probability outside 0 to 1", "search: probabilities", "0..1",
          (float(pa.min()), float(pa.max())))
    check(np.isfinite(float(ram)) and float(ram) >= 0 and np.isfinite(float(entropy)), "The search space reports a memory cost or an entropy that is "
          "not a finite number", "search: cost", None, float(ram))
    check(np.asarray(arch_code_a).shape == (blocks, 3 * depths - 2) and np.asarray(arch_code_c).shape[0] == blocks and set(np.unique(arch_code_a)) <= {0, 1},
          "The decoded architecture has another size than the search space", "search: decoded shape", (blocks, 3 * depths - 2), np.asarray(arch_code_a).shape)
    check(np.asarray(arch_code_a).sum(1).min() >= 1, "The decoded architecture has a block without any active path", "search: connected", ">= 1 path per block",
          np.asarray(arch_code_a).sum(1).tolist(), why="The network built from the search result has a layer with no input.")
    with harness.rejects(strict=True) as r:
        inst = TopologyInstance(arch_code=[arch_code_a, arch_code_c], channel_mul=kw["channel_mul"], num_blocks=blocks, num_depths=depths, spatial_dims=dims,
                                use_downsample=kw["use_downsample"])
        final = DiNTS(dints_space=inst, in_channels=1, num_classes=2, spatial_dims=dims, use_downsample=kw["use_downsample"], node_a=torch.as_tensor(node_a)).eval()
        with torch.no_grad():
            out2 = final(x)
    check(r.ok, "The network class refuses the architecture that the search space decoded", "search: decoded network builds", "a network", str(r.error)[:300])
    check(list(out2.shape) == list(out.shape), "The network of the decoded architecture gives another output size", "search: decoded network output", list(out.shape),
          list(out2.shape))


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
            out.append(bytes([(5 * i + 19 * j + 41 * k + j * k) % 256 for j in range(160)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
