#!/usr/bin/env python3
"""Fuzz MONAI's detection pipeline: transforms that move an image and its boxes together, and RetinaNet.

``detection`` covers the box tools one at a time. This target runs them the way a detection
pipeline does: on a dictionary with an image, its boxes and their labels.

The main oracle draws each box into the image as a filled rectangle. Whatever a transform does, the
rectangles in the transformed image must still be where the transformed boxes say they are.

1. Chains of ``FlipBoxd``, ``RotateBox90d``, their random versions and ``ZoomBoxd``: every box still
   frames its rectangle; ``inverse`` in reverse order gives back the image and the boxes.
2. ``RandCropBoxByPosNegLabeld``: each sample has the requested size; each kept box frames its
   rectangle in the cropped image and keeps its label.
3. ``ConvertBoxModed`` and ``ConvertBoxToStandardModed`` round trip and invert;
   ``AffineBoxToImageCoordinated`` then ``AffineBoxToWorldCoordinated`` gives back the boxes;
   ``ClipBoxToImaged`` keeps boxes inside the image; ``BoxToMaskd`` then ``MaskToBoxd`` gives back
   boxes and labels; ``StandardizeEmptyBoxd`` gives empty boxes the right shape.
4. ``RetinaNetDetector``: in evaluation, boxes lie inside the image, scores fall, labels are valid
   and a batch tensor gives the same detections as a list of images; in training, the losses are
   finite for every matcher and sampler, also for images without boxes.
"""

import logging
import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("monai"):
    import torch

    from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector, retinanet_resnet50_fpn_detector
    from monai.apps.detection.transforms import dictionary as D
    from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
    from monai.data import MetaTensor

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)

MODES = ["chain", "crop", "modes", "affine", "mask", "detector", "resnet"]
WHY = ("A detection model learns from boxes that must stay on their objects through every augmentation. A box that drifts "
       "from its object teaches the model the wrong place, with no error.")


def check(cond, summary, name, expected=None, got=None):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY)


def scene(p, nd, size, count):
    """Whole-voxel boxes that do not touch, an image with box i filled with the value i + 1, and labels."""
    image = np.zeros([size] * nd, dtype=np.float32)
    out = []
    for _ in range(count):
        lo = [p.int(0, size - 2) for _ in range(nd)]
        hi = [min(size, a + p.int(1, max(1, size // 3))) for a in lo]
        region = tuple(slice(max(a - 1, 0), b + 1) for a, b in zip(lo, hi))
        if image[region].any():  # would touch another box: the rectangles could not be told apart
            continue
        image[tuple(slice(a, b) for a, b in zip(lo, hi))] = len(out) + 1
        out.append(lo + hi)
    boxes = torch.as_tensor(out, dtype=torch.float32).reshape(len(out), 2 * nd)
    labels = torch.as_tensor([p.int(0, 2) for _ in out], dtype=torch.long)
    return torch.as_tensor(image)[None], boxes, labels


def frames(image, boxes, values=None, tol=0.01, name="chain"):
    """Each box must frame the rectangle that carries its value in the image."""
    nd = image.ndim - 1
    img = np.asarray(image)[0]
    for i, box in enumerate(np.asarray(boxes, dtype=float)):
        value = (i + 1) if values is None else values[i]
        where = np.argwhere(np.abs(img - value) < 0.25)
        if not len(where):
            continue
        want = np.concatenate([where.min(0), where.max(0) + 1])
        check(np.abs(box - want).max() <= tol, "A box no longer frames its object after the transforms", f"{name}: box frames object", want.tolist(), box.tolist())
    return nd


def mode_chain(p, nd, size, seed):
    image, boxes, labels = scene(p, nd, size, p.int(1, 4))
    steps, spec = [], []
    for _ in range(p.int(1, 4)):
        kind = p.pick(["flip", "rot90", "randflip", "randrot90", "zoom", "randzoom"])
        keys = dict(image_keys="image", box_keys="box", box_ref_image_keys="image")
        if kind == "flip":
            kw = dict(spatial_axis=p.pick([None, 0, nd - 1, list(range(nd))]))
            steps.append(D.FlipBoxd(**keys, **kw))
        elif kind == "rot90":
            kw = dict(k=p.int(0, 4), spatial_axes=(0, nd - 1) if p.bool() else (nd - 1, 0))
            steps.append(D.RotateBox90d(**keys, **kw))
        elif kind == "randflip":
            kw = dict(prob=p.pick([1.0, 0.5, 0.0]), spatial_axis=p.pick([None, 0, nd - 1]))
            steps.append(D.RandFlipBoxd(**keys, **kw))
        elif kind == "randrot90":
            kw = dict(prob=p.pick([1.0, 0.5, 0.0]), max_k=p.int(1, 3), spatial_axes=(0, nd - 1))
            steps.append(D.RandRotateBox90d(**keys, **kw))
        elif kind == "zoom":
            factor = p.pick([2.0, 1.0, 3.0])
            kw = dict(zoom=[factor] * nd if p.bool() else factor, keep_size=False, mode="nearest")
            steps.append(D.ZoomBoxd(**keys, **kw))
        else:
            kw = dict(prob=p.pick([1.0, 0.5]), min_zoom=2.0, max_zoom=2.0, keep_size=False, mode="nearest")
            steps.append(D.RandZoomBoxd(**keys, **kw))
        if hasattr(steps[-1], "set_random_state"):
            steps[-1].set_random_state(seed + len(steps))
        spec.append((type(steps[-1]).__name__, kw))
    as_numpy = p.bool()
    harness.note("boxes", boxes.tolist())
    harness.note("image", f"{nd}-D, size {size}; box i is filled with the value i + 1")
    harness.note("transforms", spec)
    harness.note("boxes passed as", "NumPy" if as_numpy else "tensor")
    d = {"image": MetaTensor(image.clone()), "box": boxes.numpy().copy() if as_numpy else boxes.clone()}
    with harness.rejects(strict=True) as r:
        for step in steps:
            d = step(d)
        moved_image, moved = d["image"], torch.as_tensor(np.asarray(d["box"]))
        frames(moved_image, moved)
        for step in reversed(steps):
            d = step.inverse(d)
    if not r.ok or not len(boxes):
        return
    check(len(moved) == len(boxes), "A transform chain changes the number of boxes", "chain: box count", len(boxes), len(moved))
    back = torch.as_tensor(np.asarray(d["box"])).float()
    check(back.shape == boxes.shape and torch.allclose(back, boxes, atol=0.01), "Inverting a transform chain does not give back the boxes", "chain: inverse boxes", boxes, back)
    check(d["image"].shape == image.shape and torch.equal(torch.as_tensor(d["image"]).round(), image), "Inverting a transform chain does not give back the image",
          "chain: inverse image", got=d["image"].shape)


def mode_crop(p, nd, size, seed):
    image, boxes, labels = scene(p, nd, size, p.int(1, 4))
    kw = dict(spatial_size=[p.int(2, size + 2) for _ in range(nd)], pos=p.pick([1.0, 0.0, 3.0]), neg=p.pick([1.0, 0.0]), num_samples=p.int(1, 3),
              whole_box=harness.setting("whole_box", p.bool(), True))
    harness.note("boxes", boxes.tolist())
    harness.note("labels", labels.tolist())
    harness.note("image", f"{nd}-D, size {size}; box i is filled with the value i + 1")
    harness.note("RandCropBoxByPosNegLabeld", kw)
    d = {"image": MetaTensor(image.clone()), "box": boxes.clone(), "label": labels.clone(), "id": torch.arange(len(boxes)) + 1}
    with harness.rejects(strict=True) as r:
        crop = D.RandCropBoxByPosNegLabeld(image_keys="image", box_keys="box", label_keys=["label", "id"], **kw)
        crop.set_random_state(seed)
        samples = crop(d)
    if not r.ok:
        return
    check(len(samples) == kw["num_samples"], "RandCropBoxByPosNegLabeld returns the wrong number of samples", "crop: sample count", kw["num_samples"], len(samples))
    want = tuple(min(s, size) for s in kw["spatial_size"])
    for s in samples:
        check(tuple(s["image"].shape[1:]) == want, "RandCropBoxByPosNegLabeld returns a patch of the wrong size", "crop: patch size", want, tuple(s["image"].shape[1:]))
        ids = [int(i) for i in s["id"]]
        check(len(s["box"]) == len(ids) == len(s["label"]), "RandCropBoxByPosNegLabeld returns different numbers of boxes and labels", "crop: boxes and labels", got=(len(s["box"]), ids))
        check(all(int(lab) == int(labels[i - 1]) for lab, i in zip(s["label"], ids)), "RandCropBoxByPosNegLabeld gives a box another box's label", "crop: labels follow boxes",
              got=s["label"])
        frames(s["image"], s["box"], values=ids, name="crop")
        b = np.asarray(s["box"], dtype=float)
        check(not len(b) or (b[:, :nd].min() >= 0 and (b[:, nd:] <= np.asarray(want)).all()), "RandCropBoxByPosNegLabeld returns a box outside the patch", "crop: box in patch", got=b)
        present = {int(v) for v in np.unique(np.asarray(s["image"])) if v}
        check(present <= set(ids), "RandCropBoxByPosNegLabeld drops the box of an object that is in the patch", "crop: no object without box", sorted(present), ids)


def mode_modes(p, nd, size, seed):
    image, boxes, labels = scene(p, nd, size, p.int(0, 4))
    names = ["xyxy", "xxyy", "xywh", "ccwh"] if nd == 2 else ["xyzxyz", "xxyyzz", "xyzwhd", "cccwhd"]
    src, dst = p.pick(names), p.pick(names)
    harness.note("boxes", boxes.tolist())
    harness.note("modes", dict(src_mode=names[0], via=src, dst_mode=dst))
    with harness.rejects(strict=True) as r:
        first = D.ConvertBoxModed(box_keys="box", src_mode=names[0], dst_mode=src)
        second = D.ConvertBoxModed(box_keys="box", src_mode=src, dst_mode=dst)
        d = second(first({"box": boxes.clone()}))
        standard = D.ConvertBoxToStandardModed(box_keys="box", mode=dst)(dict(d))
        back = first.inverse(second.inverse(dict(d)))
        again = D.ConvertBoxToStandardModed(box_keys="box", mode=dst)
        there_and_back = again.inverse(again(dict(d)))
        empty = D.StandardizeEmptyBoxd(box_keys="box", box_ref_image_keys="image")({"box": boxes[:0].reshape(0), "image": image})
        clip = D.ClipBoxToImaged(box_keys="box", label_keys="label", box_ref_image_keys="image", remove_empty=p.bool())
        clipped = clip({"box": boxes * p.pick([1.0, 1.5]) - p.pick([0.0, 3.0]), "label": labels.clone(), "image": image})
    if not r.ok:
        return
    for name, got, want in (("ConvertBoxToStandardModed", standard["box"], boxes), ("ConvertBoxModed.inverse", back["box"], boxes),
                            ("ConvertBoxToStandardModed.inverse", there_and_back["box"], d["box"])):
        check(torch.allclose(torch.as_tensor(got).float(), torch.as_tensor(want).float(), atol=1e-3), f"{name} does not give back the boxes", "modes: round trip", want, got)
    check(tuple(empty["box"].shape) == (0, 2 * nd), "StandardizeEmptyBoxd returns empty boxes of the wrong shape", "modes: empty boxes", (0, 2 * nd), tuple(empty["box"].shape))
    b = np.asarray(clipped["box"], dtype=float)
    check(len(b) == len(clipped["label"]) and (not len(b) or (b.min() >= 0 and b.max() <= size)), "ClipBoxToImaged leaves a box outside the image or loses a label", "modes: clipped",
          got=b)


def mode_affine(p, nd, size, seed):
    image, boxes, labels = scene(p, nd, size, p.int(1, 4))
    affine = np.eye(nd + 1)
    perm = p.pick([list(range(nd)), list(range(nd))[::-1]])
    for i in range(nd):
        affine[i, :nd] = 0
        affine[i, perm[i]] = p.pick([1.0, 0.5, 2.0, 3.0]) * (-1 if p.bool() else 1)
        affine[i, nd] = p.pick([0.0, 10.0, -25.5])
    lps = p.bool()
    meta_tensor = p.bool()
    harness.note("boxes", boxes.tolist())
    harness.note("affine", affine.tolist())
    harness.note("settings", dict(affine_lps_to_ras=lps, affine_from="MetaTensor" if meta_tensor else "meta dictionary"))
    full = np.eye(4)
    full[:nd, :nd], full[:nd, 3] = affine[:nd, :nd], affine[:nd, nd]
    use = torch.as_tensor(full if nd == 3 else affine)
    d = {"image": MetaTensor(image, affine=use) if meta_tensor else image, "image_meta_dict": {"affine": use}, "box": boxes.clone()}
    kw = dict(box_keys="box", box_ref_image_keys="image", affine_lps_to_ras=lps)
    with harness.rejects(strict=True) as r:
        to_world = D.AffineBoxToWorldCoordinated(**kw)
        to_image = D.AffineBoxToImageCoordinated(**kw)
        world = to_world(dict(d))
        back = to_image(dict(world))
        undone = to_world.inverse(dict(world))
    if not r.ok:
        return
    w = torch.as_tensor(world["box"]).double()
    check((w[:, nd:] >= w[:, :nd]).all(), "AffineBoxToWorldCoordinated returns a box whose end is before its start", "affine: ordered corners", got=w)
    scale = np.abs(affine[:nd, :nd]).sum(1)
    sizes = (boxes[:, nd:] - boxes[:, :nd]).double()[:, perm] * torch.as_tensor(scale)
    check(torch.allclose(w[:, nd:] - w[:, :nd], sizes, atol=1e-3), "AffineBoxToWorldCoordinated does not scale the box sizes by the voxel sizes", "affine: box size", sizes,
          w[:, nd:] - w[:, :nd])
    for name, got in (("AffineBoxToImageCoordinated after AffineBoxToWorldCoordinated", back["box"]), ("AffineBoxToWorldCoordinated.inverse", undone["box"])):
        check(torch.allclose(torch.as_tensor(got).float(), boxes, atol=1e-3), f"{name} does not give back the boxes", "affine: round trip", boxes, got)


def mode_mask(p, nd, size, seed):
    image, boxes, labels = scene(p, nd, size, p.int(1, 4))
    ellipse = p.bool()
    min_fg = p.pick([0, 1])
    labels = labels + min_fg
    harness.note("boxes", boxes.tolist())
    harness.note("labels", labels.tolist())
    harness.note("settings", dict(min_fg_label=min_fg, ellipse_mask=ellipse))
    d = {"image": image, "box": boxes.clone(), "label": labels.clone()}
    with harness.rejects(strict=True) as r:
        d = D.BoxToMaskd(box_keys="box", box_mask_keys="mask", label_keys="label", box_ref_image_keys="image", min_fg_label=min_fg, ellipse_mask=ellipse)(d)
        mask = torch.as_tensor(d["mask"]).clone()
        d = D.MaskToBoxd(box_keys="box", box_mask_keys="mask", label_keys="label", min_fg_label=min_fg)(d)
    if not r.ok or not len(boxes):
        return
    check(tuple(mask.shape) == (len(boxes), *image.shape[1:]), "BoxToMaskd does not return one mask per box", "mask: shape", (len(boxes), *image.shape[1:]), tuple(mask.shape))
    if not ellipse:
        # BoxToMaskd shifts the labels so that the background is 0
        want = torch.stack([torch.where(image[0] == i + 1, int(labels[i]) - min_fg + 1, 0) for i in range(len(boxes))])
        check(torch.equal(mask.long(), want.long()), "BoxToMaskd does not fill exactly the voxels inside each box with its label", "mask: filled boxes", want, mask)
        check(torch.allclose(torch.as_tensor(d["box"]).float(), boxes) and torch.equal(torch.as_tensor(d["label"]).long(), labels),
              "MaskToBoxd after BoxToMaskd does not give back the boxes and labels", "mask: round trip", (boxes, labels), (d["box"], d["label"]))


class TinyNetwork(torch.nn.Module):
    """One convolution per head: fast, deterministic, and its outputs depend on the image."""

    def __init__(self, spatial_dims, num_classes, num_anchors, channels, stride, seed):
        super().__init__()
        torch.manual_seed(seed)
        conv = torch.nn.Conv2d if spatial_dims == 2 else torch.nn.Conv3d
        self.spatial_dims, self.num_classes, self.num_anchors = spatial_dims, num_classes, num_anchors
        self.cls_key, self.box_reg_key, self.size_divisible = "cls", "box_reg", stride
        self.cls = conv(channels, num_classes * num_anchors, 3, stride=stride, padding=1)
        self.reg = conv(channels, 2 * spatial_dims * num_anchors, 3, stride=stride, padding=1)

    def forward(self, images):
        return {self.cls_key: [self.cls(images)], self.box_reg_key: [self.reg(images) * 0.1]}


def detector_checks(detector, images, targets, nd, classes, limit, p):
    """Evaluation and training of one detector on ``images`` (B, C, ...)."""
    size = list(images.shape[2:])
    with harness.rejects(strict=True) as r:
        detector.eval()
        with torch.no_grad():
            batch = detector(images)
            listed = detector([im for im in images])
    if r.ok:
        check(len(batch) == len(images), "RetinaNetDetector does not return one result per image", "detector: one result per image", len(images), len(batch))
        for res, other in zip(batch, listed):
            b, s, lab = res["boxes"], res["label_scores"] if "label_scores" in res else res["labels_scores"], res["labels"] if "labels" in res else res["label"]
            check(len(b) == len(s) == len(lab) <= limit, "RetinaNetDetector returns more detections than detections_per_img, or uneven lists", "detector: detection count", limit, len(b))
            if len(b):
                top = torch.as_tensor(size, dtype=b.dtype).repeat(2)
                check((b >= 0).all() and (b <= top).all() and (b[:, nd:] >= b[:, :nd]).all(), "RetinaNetDetector returns a box outside the image", "detector: boxes in image", size, b)
                check(torch.isfinite(s).all() and (lab >= 0).all() and (lab < classes).all(), "RetinaNetDetector returns an invalid score or label", "detector: scores and labels", got=(s, lab))
            ob = other["boxes"]
            check(ob.shape == b.shape and torch.allclose(ob, b, atol=1e-3), "RetinaNetDetector gives different detections for a batch tensor and a list of the same images",
                  "detector: tensor vs list", b, ob)
    matcher = p.pick(["atss", "regular", "atss centre"])
    sampler = p.pick(["hard negative", "balanced", "none"])
    harness.note("training", dict(matcher=matcher, sampler=sampler))
    with harness.rejects(strict=True) as r:
        if matcher == "regular":
            detector.set_regular_matcher(fg_iou_thresh=p.pick([0.5, 0.3]), bg_iou_thresh=p.pick([0.4, 0.3]), allow_low_quality_matches=p.bool())
        else:
            detector.set_atss_matcher(num_candidates=p.int(1, 6), center_in_gt=matcher == "atss centre")
        if sampler == "hard negative":
            detector.set_hard_negative_sampler(batch_size_per_image=p.int(1, 16), positive_fraction=p.pick([0.5, 0.25, 1.0]), min_neg=p.int(0, 2), pool_size=p.pick([10.0, 1.0]))
        elif sampler == "balanced":
            detector.set_balanced_sampler(batch_size_per_image=p.int(1, 16), positive_fraction=p.pick([0.5, 0.25]))
        detector.train()
        losses = detector(images, targets)
        total = sum(losses.values())
        total.backward()
    if r.ok:
        check(set(losses) == {detector.cls_key, detector.box_reg_key} and all(torch.isfinite(v).all() for v in losses.values()), "RetinaNetDetector returns a loss that is not finite",
              "detector: finite loss", got={k: float(v) for k, v in losses.items()})


def targets_for(p, nd, size, batch, classes):
    out = []
    for _ in range(batch):
        _, boxes, _ = scene(p, nd, size, p.int(0, 3))
        out.append({"boxes": boxes, "labels": torch.as_tensor([p.int(0, classes - 1) for _ in boxes], dtype=torch.long)})
    return out


def mode_detector(p, nd, size, seed):
    classes, batch, channels, stride = p.int(1, 3), p.int(1, 3), p.int(1, 2), p.pick([1, 2])
    shapes = [tuple(p.pick([2, 4, 6]) for _ in range(nd)) for _ in range(p.int(1, 2))]
    select = dict(score_thresh=p.pick([0.05, 0.0, 0.5]), topk_candidates_per_level=p.pick([1000, 5, 1]), nms_thresh=p.pick([0.5, 0.1, 1.0]), detections_per_img=p.pick([300, 3, 1]))
    harness.note("detector", dict(spatial_dims=nd, num_classes=classes, anchor_shapes=shapes, stride=stride, image=[batch, channels] + [size] * nd, seed=seed))
    harness.note("box selector", select)
    torch.manual_seed(seed)
    images = torch.rand(batch, channels, *[size] * nd)
    targets = targets_for(p, nd, size, batch, classes)
    harness.note("target boxes", [t["boxes"].tolist() for t in targets])
    with harness.rejects(strict=True) as r:
        anchors = AnchorGeneratorWithAnchorShape(feature_map_scales=(stride,), base_anchor_shapes=shapes)
        detector = RetinaNetDetector(network=TinyNetwork(nd, classes, len(shapes), channels, stride, seed), anchor_generator=anchors)
        detector.set_box_selector_parameters(**select)
        if p.bool():
            detector.set_box_coder_weights(tuple(p.pick([1.0, 10.0]) for _ in range(2 * nd)))
    if r.ok:
        detector_checks(detector, images, targets, nd, classes, select["detections_per_img"], p)


def mode_resnet(p, nd, size, seed):
    nd, size = 2, 32  # a ResNet-50 with a feature pyramid: 2-D and small, so one input takes well under a second
    classes, batch = p.int(1, 3), p.int(1, 2)
    kw = dict(num_classes=classes, n_input_channels=p.int(1, 2), spatial_dims=2, pretrained=False, returned_layers=p.pick([[1], [1, 2]]),
              conv1_t_stride=p.pick([[2, 2], [1, 1]]), conv1_t_size=p.pick([[7, 7], [3, 3]]))
    harness.note("retinanet_resnet50_fpn_detector", kw)
    torch.manual_seed(seed)
    images = torch.rand(batch, kw["n_input_channels"], size, size)
    targets = targets_for(p, nd, size, batch, classes)
    harness.note("target boxes", [t["boxes"].tolist() for t in targets])
    with harness.rejects(strict=True) as r:
        scales = tuple(2**i for i in range(len(kw["returned_layers"]) + 1))
        anchors = AnchorGeneratorWithAnchorShape(feature_map_scales=scales, base_anchor_shapes=((8, 8), (4, 6)))
        detector = retinanet_resnet50_fpn_detector(anchor_generator=anchors, **kw)
    if r.ok:
        detector_checks(detector, images, targets, nd, classes, 300, p)


RUN = {name: globals()["mode_" + name] for name in MODES}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    nd = p.pick([2, 3])
    size = p.pick([12, 8, 16])
    seed = p.int(0, 20)
    harness.note("mode", mode)
    harness.feature("mode", mode, nd)
    RUN[mode](p, nd, size, seed)


def seeds():
    out = []
    for i in range(len(MODES)):
        out.append(bytes(64) + bytes([i]))  # values are read from the end, so the last byte picks the mode
        for k in range(8):
            out.append(bytes([(7 * i + 13 * j + 31 * k + j * k) % 256 for j in range(120)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
