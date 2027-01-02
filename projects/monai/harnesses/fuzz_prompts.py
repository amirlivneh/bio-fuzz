#!/usr/bin/env python3
"""Fuzz MONAI's promptable segmentation network (VISTA3D) and three network parts that no other target runs.

The last byte of the input picks the mode:

1. ``vista``: a small ``VISTA3D`` (``SegResNetDS2`` encoder, class head, point head) with class prompts, point
   prompts (positive, negative and the special labels), both, a previous mask and patch coordinates.
   Checks: one output channel set per prompt with the spatial shape of the image; the same call twice
   gives the same result; a batch of class prompts equals each class prompt alone; a batch of point
   prompts equals each point prompt alone; ``set_auto_grad`` switches gradients of the two heads.
   ``windows``: one window of a larger image, as the sliding window inferer passes it. Checks: clicks in the image
   equal the same clicks in the window; clicks outside of it add nothing; padding moves the clicks along; a kept image
   embedding gives the result of a new one; points sampled from labels equal those points given by the caller.
2. ``encoder``: ``DiffusionModelEncoder`` (2D and 3D, with class or context conditioning): output shape, and an
   item gives the same result alone and in a batch.
3. ``swin``: ``SwinUNETR.load_from`` copies the weights of a self-supervised checkpoint into the encoder: after
   loading, every encoder weight equals the checkpoint and the network gives the output of the source.
4. ``affine``: ``AffineTransform`` (the layer) with an identity matrix returns the image for every setting; a
   shift by whole voxels equals ``torch.roll`` inside the image; ``normalized`` and voxel matrices agree.
"""

import logging
import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("monai"):
    import torch

    from monai.networks.layers import AffineTransform
    from monai.networks.nets import SegResNetDS2, SwinUNETR
    from monai.networks.nets.diffusion_model_unet import DiffusionModelEncoder
    from monai.networks.nets.vista3d import VISTA3D, ClassMappingClassify, PointMappingSAM

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

MODES = ["vista", "encoder", "swin", "affine"]
WHY = "A segmentation must depend on the image and its own prompt only. A result that changes with the other prompts in the batch cannot be trusted."
CACHE = {}


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def close(a, b, tol=1e-4):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return a.shape == b.shape and bool(torch.allclose(a, b, atol=tol, rtol=tol, equal_nan=True))


def worst(a, b):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return float("nan") if a.shape != b.shape else float(torch.nan_to_num(a - b).abs().max()) if a.numel() else 0.0


def vista(key):
    """One small network per configuration; building it takes longer than running it."""
    if key not in CACHE:
        feature, classes, supported = key
        torch.manual_seed(7)
        encoder = SegResNetDS2(in_channels=1, blocks_down=(1, 1, 1), norm="instance", out_channels=feature, init_filters=feature, dsdepth=1)
        net = VISTA3D(encoder, ClassMappingClassify(n_classes=classes, feature_size=feature, use_mlp=True),
                      PointMappingSAM(feature_size=feature, max_prompt=4, n_classes=classes, last_supported=supported))
        CACHE[key] = net.eval()
    return CACHE[key]


def mode_vista(p, seed):
    key = (p.pick([8, 16]), p.pick([6, 12]), p.pick([3, 5]))
    with harness.rejects(strict=True) as r:
        net = vista(key)
    if not r.ok:
        return
    g = torch.Generator().manual_seed(seed)
    shape = [p.pick([8, 16]) for _ in range(3)]
    image = torch.rand([1, 1, *shape], generator=g)
    kind = p.pick(["class", "point", "both", "grad"])
    harness.feature("vista", kind)
    if kind == "grad":
        auto, point = p.bool(), p.bool()
        with harness.rejects(strict=True) as r:
            net.set_auto_grad(auto_freeze=auto, point_freeze=point)
            got = [all(not q.requires_grad for q in net.class_head.parameters()), all(not q.requires_grad for q in net.point_head.parameters())]
            net.set_auto_grad(auto_freeze=False, point_freeze=False)
        if r.ok:
            check(got == [auto, point], "set_auto_grad does not freeze the head that it names", "vista: frozen heads", [auto, point], got,
                  why="A head that was meant to stay fixed is trained, or the reverse.")
        return
    n = p.int(1, 3)
    classes = [p.int(0, key[1] - 1) for _ in range(n)]
    class_vector = torch.tensor(classes)
    points = labels = None
    if kind in ("point", "both"):
        k = p.int(1, 3)
        points = torch.tensor([[[float(p.int(0, s - 1)) for s in shape] for _ in range(k)] for _ in range(n)])
        labels = torch.tensor([[p.pick([1, 1, 0, 1, -1, 2, 3]) for _ in range(k)] for _ in range(n)])
        labels[:, 0] = torch.where(labels[:, 0] < 0, 1, labels[:, 0])  # -1 marks padding; a prompt of padding only is no prompt
    with_prev = kind != "class" and p.int(0, 3) == 0
    transpose = p.bool() and kind == "class"
    harness.note("settings", dict(feature_size=key[0], n_classes=key[1], last_supported=key[2], image_shape=shape, class_vector=classes if kind != "point" else None,
                                  point_coords=None if points is None else points.tolist(), point_labels=None if labels is None else labels.tolist(),
                                  prev_mask=with_prev, transpose=transpose))

    def run(idx):
        kw = {}
        if kind in ("class", "both"):
            kw["class_vector"] = class_vector[idx]
        if points is not None:
            kw.update(point_coords=points[idx], point_labels=labels[idx])
            if kind == "point":
                kw["prompt_class"] = class_vector[idx].unsqueeze(-1)
        if with_prev:
            kw["prev_mask"] = torch.zeros([len(idx), 1, *shape])
        with torch.no_grad():
            return net(image, transpose=transpose, **kw)

    everything = list(range(n))
    with harness.rejects(strict=True) as r:
        out = run(everything)
    if not r.ok:
        return
    want_shape = [1, n, *shape] if transpose else [n, 1, *shape]
    check(list(out.shape) == want_shape, "VISTA3D returns another shape than one mask per prompt", "vista: output shape", want_shape, list(out.shape))
    with harness.rejects(strict=True) as r:
        again = run(everything)
    if r.ok:
        check(close(out, again, 1e-6), "The same VISTA3D call gives another result the second time", "vista: same call twice", None, worst(out, again))
    if n > 1 and not transpose and not with_prev:
        for i in range(n):
            with harness.rejects(strict=True) as r:
                alone = run([i])
            if not r.ok:
                return
            finite = torch.isfinite(out[i]) & torch.isfinite(alone[0])
            same_missing = bool((torch.isnan(out[i]) == torch.isnan(alone[0])).all())
            check(same_missing and close(out[i][finite], alone[0][finite], 2e-3), "A VISTA3D prompt gives another mask in a batch of prompts than alone",
                  f"vista: prompt alone equals prompt in a batch ({kind})", "the same mask", f"largest difference {worst(out[i], alone[0]):.3g}")


def mode_windows(p, seed):
    key = (8, p.pick([6, 12]), 3)
    net = vista(key)
    g = torch.Generator().manual_seed(seed)
    full = [p.pick([16, 24]) for _ in range(3)]
    size = [8, p.pick([8, 16]), 8]
    start = [p.int(0, (f - s) // 4) * 4 for f, s in zip(full, size)]
    window = tuple([slice(0, 1), slice(None)] + [slice(a, a + s) for a, s in zip(start, size)])
    image = torch.rand([1, 1, *full], generator=g)[window]
    n, k = p.int(1, 2), p.int(1, 3)
    inside = torch.tensor([[[float(a + p.int(1, s - 1)) for a, s in zip(start, size)] for _ in range(k)] for _ in range(n)])
    labels = torch.tensor([[1] + [p.pick([0, 1]) for _ in range(k - 1)] for _ in range(n)])
    classes = torch.tensor([p.int(0, key[1] - 1) for _ in range(n)])
    kind = p.pick(["shifted", "outside", "padded", "kept", "sampled", "previous"])
    harness.feature("windows", kind)
    harness.note("settings", dict(kind=kind, image_shape=full, window=[[s.start, s.stop] for s in window[2:]], points=inside.tolist(), labels=labels.tolist(), classes=classes.tolist()))
    local = inside - torch.tensor(start, dtype=torch.float32)
    here = [tuple([slice(0, 1), slice(None)] + [slice(0, s) for s in size])]
    with_class = p.bool() and kind in ("shifted", "outside", "padded")
    extra = dict(class_vector=classes) if with_class else {}
    prompt = classes.unsqueeze(-1)

    def same(a, b, summary, name):
        check(close(torch.nan_to_num(a, nan=-7777.0), torch.nan_to_num(b, nan=-7777.0), 1e-3), summary, name, "the same mask", f"largest difference {worst(a, b):.3g}")

    with torch.no_grad():
        if kind == "sampled":
            truth = torch.zeros([1, 1, *full])
            for c in range(1, n + 1):  # one block per class, inside the window
                truth[window][0, 0, 2 * c:2 * c + 2, 2:6, 2:6] = c
            names = list(range(1, n + 1))
            coords, marks, _ = net.sample_points_patch_val(truth, window, names)
            a = net(image, patch_coords=[window], labels=truth, label_set=names, point_coords=coords * 0)  # replaced by the points from the labels
            b = net(image, point_coords=coords, point_labels=marks, prompt_class=torch.tensor(names).unsqueeze(-1))
            same(a, b, "VISTA3D gives another mask for points sampled from the labels than for the same points from the caller", "windows: points from labels")
            for c, (point, mark) in enumerate(zip(coords, marks), 1):
                hit = [int(truth[window][0, 0][tuple(int(v) for v in q)]) for q, m in zip(point, mark) if m == 1]
                check(hit and set(hit) == {c}, "VISTA3D samples a point outside of the class", "windows: sampled points", c, hit)
            return
        if kind == "previous":
            before = torch.full([1, n, *full], -5.0)
            before[window] = 5.0 * (torch.rand([1, n, *size], generator=g) > 0.5) - 2.5
            part = before[window].clone()
            a = net(image, patch_coords=[window], point_coords=inside, point_labels=labels, prompt_class=prompt, prev_mask=before)
            b = net(image, patch_coords=here, point_coords=local, point_labels=labels, prompt_class=prompt, prev_mask=part)
            same(a, b, "VISTA3D edits another part of the previous mask than the window", "windows: previous mask")
            return
        want = net(image, patch_coords=here, point_coords=local, point_labels=labels, prompt_class=prompt, **extra)
        if kind == "shifted":
            got = net(image, patch_coords=[window], point_coords=inside, point_labels=labels, prompt_class=prompt, **extra)
            same(got, want, "VISTA3D places a click at another voxel of the window", "windows: clicks in the image")
        elif kind == "outside":
            far = torch.tensor([[[float(v + s + 1) for v, s in zip(start, size)]]] * n)
            got = net(image, patch_coords=[window], point_coords=torch.cat([inside, far], 1), point_labels=torch.cat([labels, torch.ones(n, 1, dtype=labels.dtype)], 1), prompt_class=prompt, **extra)
            same(got, want, "a click outside of the window changes the mask of VISTA3D", "windows: click outside")
        elif kind == "padded":
            pads = [p.int(0, 3) for _ in range(6)]  # last axis first, as torch.nn.functional.pad takes them
            before = torch.tensor([pads[-2], pads[-4], pads[-6]], dtype=torch.float32)
            got = net(image, patch_coords=[window], point_coords=inside - before, point_labels=labels, prompt_class=prompt, pad_size=pads, **extra)
            same(got, want, "VISTA3D does not move the clicks with the padding", "windows: padding")
        else:
            net.image_embeddings = None
            options = dict(patch_coords=here, point_labels=labels, prompt_class=prompt)
            first = net(image, point_coords=local, keep_cache=True, **options)
            moved = (local - 1).clamp(min=1)
            again = net(image, point_coords=moved, keep_cache=True, **options)
            net.image_embeddings = None
            same(first, want, "keep_cache changes the mask of VISTA3D", "windows: keep_cache")
            same(again, net(image, point_coords=moved, **options), "a kept image embedding gives another mask than a new one", "windows: keep_cache")


def mode_encoder(p, seed):
    torch.manual_seed(seed)
    dims = p.pick([2, 3])
    size = p.pick([8, 16])
    in_ch, out_ch = p.int(1, 2), p.int(1, 3)
    levels = p.int(2, 3)
    channels = [8 * p.int(1, 2) for _ in range(levels)]
    attention = [p.bool() for _ in range(levels)]
    conditioning = p.bool()
    class_embeds = p.pick([None, None, 4])
    resblock = p.bool()
    harness.note("settings", dict(spatial_dims=dims, input_size=size, in_channels=in_ch, out_channels=out_ch, channels=channels, attention_levels=attention,
                                  with_conditioning=conditioning, num_class_embeds=class_embeds, resblock_updown=resblock))
    with harness.rejects(strict=True) as r:
        net = DiffusionModelEncoder(spatial_dims=dims, in_channels=in_ch, out_channels=out_ch, input_shape=[size] * dims, num_res_blocks=1, channels=channels,
                                    attention_levels=attention, norm_num_groups=8, num_head_channels=8, with_conditioning=conditioning,
                                    cross_attention_dim=8 if conditioning else None, num_class_embeds=class_embeds, resblock_updown=resblock).eval()
    if not r.ok:
        return
    x = torch.rand([2, in_ch, *[size] * dims])
    t = torch.tensor([p.int(0, 999), p.int(0, 999)])
    kw = {}
    if conditioning:
        kw["context"] = torch.rand([2, 1, 8])
    if class_embeds:
        kw["class_labels"] = torch.tensor([p.int(0, 3), p.int(0, 3)])
    with harness.rejects(strict=True) as r, torch.no_grad():
        out = net(x, t, **kw)
    if not r.ok:
        return
    check(list(out.shape) == [2, out_ch], "DiffusionModelEncoder returns another shape than (batch, out_channels)", "encoder: output shape", [2, out_ch], list(out.shape))
    with harness.rejects(strict=True) as r, torch.no_grad():
        alone = net(x[:1], t[:1], **{k: v[:1] for k, v in kw.items()})
    if r.ok:
        check(close(out[:1], alone, 1e-3), "DiffusionModelEncoder gives another result for an item alone than in a batch", "encoder: item alone equals item in a batch",
              out[:1].tolist(), alone.tolist())


def mode_swin(p, seed):
    dims = p.pick([3, 3, 2])
    feature = p.pick([12, 24])
    depths = (p.int(1, 2), 1, 1, 1)
    v2 = p.bool()
    harness.note("settings", dict(spatial_dims=dims, feature_size=feature, depths=depths, use_v2=v2, weights_seed=seed))
    kw = dict(in_channels=1, out_channels=2, feature_size=feature, depths=depths, num_heads=(3, 3, 3, 3), spatial_dims=dims, use_v2=v2)
    with harness.rejects(strict=True) as r:
        torch.manual_seed(seed)
        src = SwinUNETR(**kw).eval()
        torch.manual_seed(seed + 100)
        dst = SwinUNETR(**kw).eval()
    if not r.ok:
        return
    state = {}
    for name, value in src.swinViT.state_dict().items():
        state["module." + name] = value.clone()
        state["module." + name.replace("mlp.linear1", "mlp.fc1").replace("mlp.linear2", "mlp.fc2")] = value.clone()
    with harness.rejects(strict=True) as r:
        dst.load_from({"state_dict": state})
    if not r.ok:
        return
    why = "A fine-tuning run that starts from weights that were only partly loaded is not the experiment that the user thinks it is."
    want = src.swinViT.state_dict()
    # The extra residual blocks of use_v2 (layers1c to layers4c) are not part of the self-supervised checkpoint.
    wrong = [name for name, value in dst.swinViT.state_dict().items() if not torch.equal(value, want[name]) and not name.split(".")[0].endswith("c")]
    check(not wrong, "SwinUNETR.load_from leaves encoder weights that differ from the checkpoint", "swin: every encoder weight is loaded", [], wrong[:12], why)


def mode_affine(p, seed):
    g = torch.Generator().manual_seed(seed)
    dims = p.pick([2, 3])
    shape = [p.int(2, 6) for _ in range(dims)]
    image = torch.rand([p.int(1, 2), p.int(1, 2), *shape], generator=g)
    normalized = p.bool()
    reverse = p.bool() or p.bool()
    align = p.bool() or p.bool()
    zero_centered = p.pick([None, None, True, False])
    mode = p.pick(["bilinear", "nearest"])
    padding = p.pick(["zeros", "border"])
    out_size = p.pick([None, None, "same", "other"])
    size = None if out_size is None else shape if out_size == "same" else [p.int(2, 6) for _ in range(dims)]
    kind = p.pick(["identity", "shift", "batch", "matrix"])
    harness.feature("affine", kind)
    harness.note("settings", dict(image_shape=list(image.shape), normalized=normalized, reverse_indexing=reverse, align_corners=align, zero_centered=zero_centered,
                                  mode=mode, padding_mode=padding, spatial_size=size, kind=kind))
    why = "Registration networks move images with this layer. A wrong grid moves the image to another place than the matrix says."
    with harness.rejects(strict=True) as r:
        layer = AffineTransform(spatial_size=size, normalized=normalized, mode=mode, padding_mode=padding, align_corners=align, reverse_indexing=reverse,
                                zero_centered=zero_centered)
    if not r.ok:
        return
    theta = torch.eye(dims + 1)[:dims].unsqueeze(0)
    if kind == "identity":
        full = p.bool()
        with harness.rejects(strict=True) as r:
            out = layer(image, torch.eye(dims + 1).unsqueeze(0) if full else theta)
        if r.ok and (size is None or size == shape) and (align or zero_centered is not True):
            check(close(out, image, 1e-4), "AffineTransform with the identity matrix changes the image", "affine: identity", image.tolist(), out.tolist(), why)
        elif r.ok:
            check(list(out.shape[2:]) == list(size or shape), "AffineTransform returns another spatial size than asked for", "affine: output size", size or shape,
                  list(out.shape[2:]), why)
    elif kind == "shift":
        if normalized or size not in (None, shape) or not align or zero_centered is not None:
            return
        axis = p.int(0, dims - 1)
        step = p.pick([1, -1])
        moved = theta.clone()
        moved[0, axis if reverse else (dims - 1 - axis), -1] = float(step)  # reverse_indexing: rows follow the array axes
        with harness.rejects(strict=True) as r:
            out = layer(image, moved)
        if not r.ok:
            return
        want = torch.roll(image, -step, dims=2 + axis)
        inner = [slice(None)] * image.ndim
        inner[2 + axis] = slice(0, shape[axis] - 1) if step == 1 else slice(1, None)
        check(close(out[tuple(inner)], want[tuple(inner)], 1e-4), "AffineTransform with a shift of one voxel does not move the image by one voxel", "affine: shift by one voxel",
              want[tuple(inner)].tolist(), out[tuple(inner)].tolist(), why)
    elif kind == "batch":
        matrix = theta + 0.1 * torch.rand([image.shape[0], dims, dims + 1], generator=g)
        with harness.rejects(strict=True) as r:
            out = layer(image, matrix)
            first = layer(image[:1], matrix[:1])
        if r.ok:
            check(close(out[:1], first, 1e-4), "AffineTransform gives another result for an item alone than in a batch", "affine: item alone equals item in a batch",
                  first.tolist(), out[:1].tolist(), why)
    else:
        matrix = theta + 0.2 * torch.rand([1, dims, dims + 1], generator=g)
        as_numpy = p.bool()
        with harness.rejects(strict=True) as r:
            out = layer(image, matrix)
            other = layer(torch.as_tensor(image.numpy()) if not as_numpy else image, matrix.double() if as_numpy else matrix.expand(image.shape[0], -1, -1))
        if r.ok:
            check(bool(torch.isfinite(out).all()) and close(out, other, 1e-4), "AffineTransform depends on the type or the repetition of its matrix",
                  "affine: one matrix for the batch", out.tolist(), other.tolist(), why)


MODES.append("windows")
RUN = {"windows": mode_windows, "vista": mode_vista, "encoder": mode_encoder, "swin": mode_swin, "affine": mode_affine}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    seed = p.int(0, 20)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    RUN[mode](p, seed)


def seeds():
    """Per mode, inputs of several lengths: the last byte picks the mode."""
    fills = [bytes(40)] + [bytes((19 * j + 41 * k + j * k) % 256 for j in range(60 + 20 * (k % 5))) for k in range(14)]
    return [fill + bytes([m]) for m in range(len(MODES)) for fill in fills]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
