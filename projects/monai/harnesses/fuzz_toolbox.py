#!/usr/bin/env python3
"""Fuzz MONAI helpers that no other target runs: slides at a requested pixel size, the pictures of
transforms for the documentation, and geometry helpers.

The last byte of the input picks the mode:

1. ``mpp``: a small pyramid TIFF with a known pixel size per level (microns per pixel, "mpp").
   ``get_wsi_at_mpp`` must return the stored level when the requested pixel size is the size of a level,
   and an image of the matching size otherwise; a slide of one color keeps its color. ``get_data(mpp=...)``
   must read the closest level and refuse a pixel size that no level has.
2. ``docs``: ``create_transform_im`` (it draws an image before and after a transform) with several
   transforms: a readable PNG appears; ``get_images`` returns the middle slices; ``update_docstring`` adds
   the image lines once and only once.
3. ``distance``: ``distance_transform_edt`` against SciPy per channel, with pixel spacing, index output,
   output arrays that the caller provides, and the documented refusals.
4. ``geometry``: ``resize_center`` against a direct model, ``get_marching_cubes_surface`` on a ball,
   ``map_and_generate_sampling_centers`` (every crop must fit in the image), ``attach_hook`` and
   ``check_applied_operations``.
5. ``versions``: the version and import helpers that every MONAI module uses: ``version_leq``,
   ``version_geq`` and ``pytorch_after`` against the ``packaging`` library; ``optional_import`` of a
   missing module, a missing name and a version that is too old; ``instantiate`` in each mode;
   ``look_up_option`` with a near miss; the ``deprecated`` decorators for functions, classes, arguments
   and default values against the documented rules.
6. ``perceptual``: ``PerceptualLoss`` with networks that need no download (a ResNet-50 with random
   weights, and small stand-ins for the networks that MONAI loads from a model hub): the loss of an image
   with itself is zero, the loss is symmetric and not negative, the inputs are not changed, and the
   documented refusals hold.
7. ``odds``: small helpers: ``dev_collate`` against the default collate function, ``run_cmd``,
   ``progress_bar``, ``evenly_divisible_all_gather`` in one process, ``reorient_spatial_axes`` against
   the orientation codes of the two affines, the environment report of ``monai.config.check_env``, and
   ten helpers of ``monai.utils`` (edit distance, tuple sizes, window fall back, type names,
   ``save_obj``, ``is_dicom_path`` and others) against their documented results.
8. ``mixing``: the dictionary forms of the batch mixing transforms. ``MixUpd`` blends every entry with
   the same weights and partner samples; ``CutMixd`` takes each voxel from the sample or from its
   partner and blends the labels; ``CutOutd`` keeps a voxel or sets it to zero. The same seed gives the
   same result, and the inputs stay as they are.
"""

import contextlib
import io
import logging
import os
import shutil
import sys
import tempfile
import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("monai"):
    import matplotlib
    import monai.utils.nvtx  # noqa: F401  (instrumented here; used in profiling_ranges)

    matplotlib.use("Agg")
    from PIL import Image
    from scipy import ndimage
    import tifffile
    import torch

    import nibabel as nib

    from monai.data import MetaTensor, WSIReader
    from monai.data.utils import dev_collate, reorient_spatial_axes
    from monai.utils.dist import evenly_divisible_all_gather
    from monai.utils.misc import progress_bar, run_cmd
    from monai.losses import PerceptualLoss
    from monai.transforms import (
        Flip,
        Flipd,
        RandFlip,
        RandGaussianNoise,
        RandRotate90d,
        RandSpatialCropSamples,
        Rotate90,
        ScaleIntensity,
        SpatialPad,
        ThresholdIntensityd,
    )
    from monai.transforms.regularization.dictionary import CutMixd, CutOutd, MixUpd
    from monai.transforms import utils_create_transform_ims as doc_images
    from monai.transforms.utils import (
        attach_hook,
        check_applied_operations,
        distance_transform_edt,
        get_marching_cubes_surface,
        map_and_generate_sampling_centers,
        resize_center,
    )
    from monai.utils.deprecate_utils import DeprecatedError, deprecated, deprecated_arg, deprecated_arg_default
    from monai.utils.enums import TraceKeys
    from monai.utils.module import (
        OptionalImportError,
        exact_version,
        instantiate,
        look_up_option,
        min_version,
        optional_import,
        pytorch_after,
        version_geq,
        version_leq,
    )
    from packaging.version import InvalidVersion, Version
    from refusals import documented_refusals

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
MODES = ["mpp", "docs", "distance", "geometry", "versions", "perceptual", "odds", "mixing"]
TMP = tempfile.mkdtemp(prefix="biofuzz-toolbox-")


def check(cond, summary, name, expected=None, got=None, why=None):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def mode_mpp(p):
    why = "Pathology models are trained at one pixel size. A slide that is read at another size, or with other content, gives wrong predictions."
    height, width = p.pick([48, 64, 96]), p.pick([48, 80, 96])
    levels = p.int(1, 3)
    base_mpp = p.pick([0.25, 0.5, 1.0])
    flat = p.int(0, 3) == 0
    rng = np.random.default_rng(p.int(0, 255))
    if flat:
        base = np.broadcast_to(rng.integers(0, 256, 3, dtype=np.uint8), (height, width, 3)).copy()
    else:
        rows, columns = np.mgrid[0:height, 0:width]
        base = np.stack([(rows * 255 // height), (columns * 255 // width), ((rows + columns) * 255 // (height + width))], -1).astype(np.uint8)
    pyramid = [base[:: 2**i, :: 2**i] for i in range(levels)]
    path = os.path.join(TMP, "slide.tif")
    with tifffile.TiffWriter(path) as tif:
        for i, level in enumerate(pyramid):
            size = base_mpp * 2**i
            tif.write(np.ascontiguousarray(level), tile=(16, 16), photometric="rgb", subfiletype=1 if i else 0, resolution=(1e4 / size, 1e4 / size), resolutionunit="CENTIMETER")
    at_level = p.int(0, levels - 1)
    factor = p.pick([1.0, 1.0, 1.5, 3.0, 0.5, 1.03, 1.2, 6.0])
    wanted = base_mpp * 2**at_level * factor
    case = p.pick(["whole", "whole", "get_data", "refused"])
    harness.feature("mpp", f"{case} x{factor}")
    harness.note("slide", dict(height=height, width=width, levels=levels, mpp_of_level_0=base_mpp, one_color=flat))
    harness.note("request", dict(mpp=wanted, case=case))
    backend = p.pick(["tifffile", "tifffile", "openslide"])
    harness.feature("mpp backend", backend)
    harness.note("backend", backend)
    reader = WSIReader(backend=backend)
    wsi = reader.read(path)
    try:
        if case == "refused":
            with harness.rejects(ValueError) as r:
                reader.get_data(wsi, mpp=base_mpp * 2**levels * 4)
            check(not r.ok, "get_data accepts a pixel size that no level of the slide has", "mpp: unknown pixel size is refused", "ValueError", "an image", why)
            with harness.rejects(ValueError) as r:
                reader.get_data(wsi, mpp=base_mpp, level=0)
            check(not r.ok, "get_data accepts a level together with a pixel size", "mpp: level and mpp together are refused", "ValueError", "an image", why)
            return
        if case == "get_data":
            with harness.rejects(strict=True) as r:
                data, meta = reader.get_data(wsi, mpp=base_mpp * 2**at_level)
            if r.ok:
                want = np.moveaxis(pyramid[at_level], -1, 0)
                check(data.shape == want.shape and np.array_equal(np.asarray(data), want), "get_data with the pixel size of a level returns other pixels than that level",
                      "mpp: get_data reads the level of the pixel size", want.shape, tuple(data.shape), why)
            return
        with harness.rejects(strict=True) as r:
            image = reader.get_wsi_at_mpp(wsi, wanted)
        if not r.ok:
            return
        image = np.asarray(image)
        pixels = np.moveaxis(image, 0, -1)  # the reader puts the color channels first
        want_shape = (int(np.round(height * base_mpp / wanted)), int(np.round(width * base_mpp / wanted)))
        if factor == 1.0:
            check(pixels.shape == pyramid[at_level].shape and np.array_equal(pixels, pyramid[at_level]), "get_wsi_at_mpp with the pixel size of a level returns other pixels than that level",
                  "mpp: the pixel size of a level gives that level", pyramid[at_level].shape, pixels.shape, why)
            return
        if factor == 1.03:  # inside the default tolerance of 5%: the level is returned as it is
            check(pixels.shape == pyramid[at_level].shape, "get_wsi_at_mpp resizes a level whose pixel size is within the tolerance", "mpp: tolerance", pyramid[at_level].shape, pixels.shape, why)
            return
        check(all(abs(a - b) <= 1 for a, b in zip(pixels.shape[:2], want_shape)), "get_wsi_at_mpp returns an image whose size does not match the requested pixel size",
              "mpp: image size follows the pixel size", want_shape, pixels.shape[:2], why)
        if flat:
            check(np.array_equal(pixels, np.broadcast_to(base[0, 0], pixels.shape)), "A slide of one color changes its color when it is read at another pixel size", "mpp: one color stays",
                  base[0, 0].tolist(), pixels.reshape(-1, 3)[0].tolist(), why)
        else:
            check(np.abs(pixels.reshape(-1, 3).mean(0) - base.reshape(-1, 3).mean(0)).max() < 12, "The mean color of a smooth slide changes when it is read at another pixel size",
                  "mpp: mean color stays", base.reshape(-1, 3).mean(0).round(1).tolist(), pixels.reshape(-1, 3).mean(0).round(1).tolist(), why)
    finally:
        wsi.close()


def mode_docs(p):
    why = "These helpers make the example pictures in MONAI's documentation of transforms."
    out = os.path.join(TMP, "doc-images")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "transforms"))
    os.environ["MONAI_DOC_IMAGES"] = out
    size = (p.pick([8, 12]), p.pick([8, 10]), p.pick([6, 8]))
    rng = np.random.default_rng(p.int(0, 255))
    data = {"image": torch.as_tensor(rng.random((1, *size), dtype=np.float32)), "label": torch.as_tensor((rng.random((1, *size)) > 0.5).astype(np.float32))}
    keys = ["image", "label"]
    choices = {
        "Flip": (Flip, dict(spatial_axis=p.int(0, 1)), {}),
        "Flipd": (Flipd, dict(keys=keys, spatial_axis=1), {}),
        "Rotate90": (Rotate90, dict(spatial_axes=(0, 1)), {}),
        "RandFlip": (RandFlip, dict(prob=1, spatial_axis=0), {}),
        "RandRotate90d": (RandRotate90d, dict(keys=keys, prob=1), {}),
        "ScaleIntensity": (ScaleIntensity, dict(minv=0.0, maxv=float(p.int(1, 4))), dict(colorbar=True)),
        "RandGaussianNoise": (RandGaussianNoise, dict(prob=1, std=0.1), {}),
        "SpatialPad": (SpatialPad, dict(spatial_size=[s + 4 for s in size], mode="constant"), {}),
        "ThresholdIntensityd": (ThresholdIntensityd, dict(keys=["image"], threshold=0.5, above=p.bool()), {}),
        "RandSpatialCropSamples": (RandSpatialCropSamples, dict(roi_size=(4, 4, 4), num_samples=4, random_size=False), {}),
        "post": (Flip, dict(spatial_axis=0), dict(is_post=True)),
    }
    name = p.pick(sorted(choices))
    transform, arguments, extra = choices[name]
    ndim = p.pick([3, 3, 2]) if name not in ("SpatialPad", "RandSpatialCropSamples") else 3
    harness.feature("docs", name)
    harness.note("call", dict(transform=transform.__name__, arguments=str(arguments), ndim=ndim, size=size, **extra))
    with harness.rejects(strict=True) as r:
        doc_images.create_transform_im(transform, arguments, data, ndim=ndim, update_doc=False, seed=p.int(0, 9), **extra)
    if r.ok:
        file = os.path.join(out, "transforms", transform.__name__ + ".png")
        ok = os.path.exists(file)
        if ok:
            with Image.open(file) as picture:
                ok = picture.size[0] > 10 and picture.size[1] > 10
        check(ok, "create_transform_im does not write a readable picture", "docs: a picture is written", "a PNG file", "no readable file", why)
    # The middle slices that the picture shows.
    volume = data["image"]
    with harness.rejects(strict=True) as r:
        slices, shape_text = doc_images.get_images(volume.clone())
    if r.ok:
        want = [volume[0][size[0] // 2], volume[0][:, size[1] // 2], volume[0][:, :, size[2] // 2]]
        check(len(slices) == 3 and all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(slices, want)), "get_images does not return the three middle slices of a volume",
              "docs: middle slices", None, None, why)
        check(shape_text == str(volume[0].shape), "get_images describes another size than the volume has", "docs: size text", str(volume[0].shape), shape_text, why)
    # The pointer to the picture in the documentation file.
    title = p.pick(["Flip", "RandFlipd", "Rotate90"])
    present = p.int(0, 4) != 0
    lines = ["Transforms\n", "==========\n", "\n"] + ([f"`{title}`\n", '"' * (len(title) + 2) + "\n", f".. autoclass:: {title}\n", "    :members:\n"] if present else ["`Other`\n", "x\n", "y\n"])
    rst = os.path.join(TMP, "transforms.rst")
    with open(rst, "w") as f:
        f.writelines(lines)
    with harness.rejects(RuntimeError) as r:
        doc_images.update_docstring(rst, title)
    check(r.ok == present, "update_docstring does not refuse a transform that the documentation does not have, or refuses one that it has", "docs: unknown transform is refused",
          present, r.ok, why)
    if r.ok:
        once = open(rst).readlines()
        doc_images.update_docstring(rst, title)
        twice = open(rst).readlines()
        check(len(once) == len(lines) + 2 and f"{title}.png" in once[5], "update_docstring does not add the image lines after the title of the transform", "docs: image lines are added",
              len(lines) + 2, len(once), why)
        check(once == twice, "update_docstring adds the image lines a second time", "docs: image lines are added once", len(once), len(twice), why)


def mode_distance(p):
    why = "Distance maps drive boundary losses and surface metrics. A wrong distance gives a wrong loss or a wrong metric."
    spatial = [p.int(1, 7) for _ in range(p.pick([2, 2, 3]))]
    channels = p.int(1, 3)
    rng = np.random.default_rng(p.int(0, 255))
    mask = rng.random((channels, *spatial)) < p.pick([0.2, 0.5, 0.9, 1.0, 0.0])
    sampling = p.pick([None, None, 2.0, "per axis"])
    if sampling == "per axis":
        sampling = [float(p.pick([0.5, 1.0, 3.0])) for _ in spatial]
    as_tensor = p.bool()
    case = p.pick(["distances", "distances", "indices", "both", "own arrays", "neither", "wrong rank", "wrong dtype"])
    harness.feature("distance", case)
    harness.note("call", dict(shape=mask.shape, sampling=sampling, tensor=as_tensor, case=case, mask=mask.astype(int).tolist()))
    image = torch.as_tensor(mask) if as_tensor else mask
    want_distance = np.stack([ndimage.distance_transform_edt(m, sampling=sampling) for m in mask])
    want_index = np.stack([ndimage.distance_transform_edt(m, sampling=sampling, return_distances=False, return_indices=True) for m in mask])
    if case == "neither":
        with harness.rejects(RuntimeError) as r:
            distance_transform_edt(image, return_distances=False, return_indices=False)
        check(not r.ok, "distance_transform_edt returns without anything to compute", "distance: nothing asked is refused", "RuntimeError", "a result", why)
        return
    if case == "wrong rank":
        with harness.rejects(RuntimeError) as r:
            distance_transform_edt(image[0, 0] if len(spatial) == 2 else image[None, None])
        check(not r.ok, "distance_transform_edt accepts an image without a channel axis or with too many axes", "distance: wrong rank is refused", "RuntimeError", "a result", why)
        return
    if case == "wrong dtype":
        with harness.rejects(TypeError) as r:
            distance_transform_edt(mask, distances=np.zeros(mask.shape, dtype=np.float32))
        check(not r.ok, "distance_transform_edt accepts an output array of the wrong type", "distance: wrong output type is refused", "TypeError", "a result", why)
        return
    with harness.rejects(strict=True) as r:
        if case == "distances":
            got = distance_transform_edt(image, sampling=sampling)
        elif case == "indices":
            got = distance_transform_edt(image, sampling=sampling, return_distances=False, return_indices=True)
        elif case == "both":
            got = distance_transform_edt(image, sampling=sampling, return_indices=True)
        else:
            own_distance = np.zeros(mask.shape, dtype=np.float64)
            own_index = np.zeros((channels, len(spatial), *spatial), dtype=np.int32)
            got = distance_transform_edt(mask, sampling=sampling, return_indices=True, distances=own_distance, indices=own_index)
    if not r.ok:
        return
    if case == "own arrays":
        check(got is None, "distance_transform_edt returns a value when the caller provides both output arrays", "distance: own arrays, no return value", None, type(got).__name__, why)
        check(np.allclose(own_distance, want_distance) and np.array_equal(own_index, want_index), "distance_transform_edt fills the caller's arrays with other values than SciPy gives",
              "distance: own arrays hold SciPy's values", want_distance.tolist(), own_distance.tolist(), why)
        return
    if case in ("distances", "indices"):
        want = want_distance if case == "distances" else want_index
        check(isinstance(got, torch.Tensor) == as_tensor, "distance_transform_edt returns another container type than it received", "distance: container type", as_tensor, type(got).__name__, why)
        got = np.asarray(got)
        check(got.shape == want.shape and np.allclose(got, want, atol=1e-5), "distance_transform_edt differs from SciPy's result per channel", f"distance: {case} equal SciPy's",
              want.tolist(), got.tolist(), why)
        return
    check(len(got) == 2, "distance_transform_edt with return_indices does not return distances and indices", "distance: two results", 2, len(got), why)
    check(np.allclose(np.asarray(got[0]), want_distance, atol=1e-5) and np.array_equal(np.asarray(got[1]), want_index), "distance_transform_edt differs from SciPy's result per channel",
          "distance: both equal SciPy's", want_distance.tolist(), np.asarray(got[0]).tolist(), why)


def centered(image, dims, fill):
    """The centered crop or pad of ``resize_center``, written directly: the middle element stays the middle element."""
    out = np.full(dims, fill, image.dtype)
    for index in np.ndindex(*dims):
        source = tuple(j - d // 2 + s // 2 for j, d, s in zip(index, dims, image.shape))
        if all(0 <= k < s for k, s in zip(source, image.shape)):
            out[index] = image[source]
    return out


def mode_geometry(p):
    part = p.pick(["resize_center", "surface", "centers", "hooks"])
    harness.feature("geometry", part)
    rng = np.random.default_rng(p.int(0, 255))
    if part == "resize_center":
        shape = [max(p.int(1, 6), 2) for _ in range(p.int(1, 3))]
        dims = [p.pick([None, 1, 2, 3, 4, 5, 7]) for _ in shape]
        image = rng.integers(1, 100, shape).astype(np.float32)
        fill = float(p.pick([0, -1, 7]))
        harness.note("resize_center", dict(shape=shape, dims=dims, fill=fill))
        with harness.rejects(strict=True) as r:
            got = resize_center(image, *dims, fill_value=fill, inplace=False)
            view = resize_center(image, *dims, inplace=True)
        if not r.ok:
            return
        final = [d or s for d, s in zip(dims, shape)]
        want = centered(image, final, fill)
        check(got.shape == want.shape and np.array_equal(got, want), "resize_center does not keep the middle of the image in the middle of the result", "geometry: resize_center",
              want.tolist(), got.tolist(), "A centered crop or pad that is off by one shifts the image against its label.")
        crop = [min(d, s) for d, s in zip(final, shape)]
        check(list(view.shape) == crop, "resize_center in place returns another size than the part of the image that fits", "geometry: resize_center in place", crop, list(view.shape))
        return
    if part == "surface":
        n = p.pick([8, 10, 12])
        radius = p.pick([2.0, 3.0, 3.5])
        spacing = p.pick([None, 1.0, 2.0, (1.0, 2.0, 0.5)])
        grid = np.mgrid[0:n, 0:n, 0:n] - (n - 1) / 2
        ball = (np.sqrt((grid**2).sum(0)) <= radius).astype(np.float32)
        kind = p.pick(["array", "tensor", "meta", "masked", "flat", "wrong mask", "wrong method"])
        harness.note("surface", dict(size=n, radius=radius, spacing=spacing, kind=kind))
        why = "The surface mesh gives surface distances and exported shapes."
        if kind == "flat":
            with harness.rejects(ValueError) as r:
                get_marching_cubes_surface(ball[0])
            check(not r.ok, "get_marching_cubes_surface accepts a 2D image", "geometry: surface needs 3D", "ValueError", "a mesh", why)
            return
        if kind == "wrong mask":
            with harness.rejects(ValueError) as r:
                get_marching_cubes_surface(ball, mask=np.ones((n, n, n + 1), dtype=bool))
            check(not r.ok, "get_marching_cubes_surface accepts a mask of another shape", "geometry: surface mask shape", "ValueError", "a mesh", why)
            return
        if kind == "wrong method":
            with harness.rejects(ValueError) as r:
                get_marching_cubes_surface(ball, method="cubes")
            check(not r.ok, "get_marching_cubes_surface accepts an unknown method", "geometry: surface method", "ValueError", "a mesh", why)
            return
        volume = ball if kind in ("array", "masked") else torch.as_tensor(ball)
        if kind == "meta":
            volume = MetaTensor(torch.as_tensor(ball), affine=torch.diag(torch.tensor([2.0, 1.0, 3.0, 1.0])))
        mask = (grid[0] <= 0) if kind == "masked" else None
        with harness.rejects(strict=True) as r:
            vertices, faces, normals, values = get_marching_cubes_surface(volume, spacing=spacing, mask=mask, method=p.pick(["lewiner", "lorensen"]))
        if not r.ok:
            return
        check(isinstance(vertices, torch.Tensor) == (kind in ("tensor", "meta")), "get_marching_cubes_surface returns another container type than it received", "geometry: surface container",
              kind, type(vertices).__name__, why)
        scale = np.array([1.0, 1.0, 1.0] if spacing is None else np.broadcast_to(spacing, 3), dtype=float)
        if kind == "meta" and spacing is None:
            scale = np.array([2.0, 1.0, 3.0])
        points = np.asarray(vertices) / scale - (n - 1) / 2
        distance = np.sqrt((points**2).sum(1))
        check(len(points) > 0 and distance.min() >= radius - 1.01 and distance.max() <= radius + 1.01, "The surface of a ball is not at the radius of the ball", "geometry: surface of a ball",
              radius, (float(distance.min()), float(distance.max())), why)
        faces = np.asarray(faces)
        check(faces.min() >= 0 and faces.max() < len(points) and len(np.asarray(normals)) == len(points) == len(np.asarray(values)), "The faces of the surface name vertices that do not exist",
              "geometry: surface faces", len(points), int(faces.max()), why)
        if kind == "masked":
            check(points[:, 0].max() <= 0.01, "The surface leaves the mask", "geometry: surface stays in the mask", "x <= 0", float(points[:, 0].max()), why)
        return
    if part == "centers":
        spatial = [p.int(4, 9) for _ in range(p.pick([2, 3]))]
        classes = p.int(2, 3)
        label = rng.integers(0, classes, (1, *spatial))
        size = [p.int(1, s) for s in spatial]
        count = p.int(1, 5)
        one_hot = p.bool()
        as_meta = p.bool()
        given = np.eye(classes, dtype=np.int64)[label[0]].transpose(-1, *range(len(spatial))) if one_hot else label
        given = MetaTensor(torch.as_tensor(given)) if as_meta else given
        ratios = p.pick([None, None, [1] * classes, [0] + [1] * (classes - 1)])
        harness.note("centers", dict(spatial=spatial, size=size, count=count, classes=classes, one_hot=one_hot, meta=as_meta, ratios=ratios))
        with harness.rejects(strict=True) as r:
            centers = map_and_generate_sampling_centers(given, size, count, num_classes=None if one_hot else classes, ratios=ratios, rand_state=np.random.RandomState(p.int(0, 99)),
                                                        max_samples_per_class=p.pick([None, 3]))
        if not r.ok:
            return
        check(len(centers) == count, "map_and_generate_sampling_centers returns another number of centers than requested", "geometry: number of centers", count, len(centers))
        fits = all(0 <= int(c) - k // 2 and int(c) - k // 2 + k <= s for center in centers for c, k, s in zip(center, size, spatial))
        check(fits, "A crop around a sampling center does not fit in the image", "geometry: crops fit", dict(spatial=spatial, size=size), [[int(c) for c in center] for center in centers],
              "A crop that leaves the image fails, or gives a patch of another size, in training.")
        return
    calls = []
    mode = p.pick(["pre", "post", "other"])

    def function(inst, data):
        calls.append("function")
        return data + [1]

    def hook(inst, data):
        calls.append("hook")
        return data + [2]

    if mode == "other":
        with harness.rejects(ValueError) as r:
            attach_hook(function, hook, mode="around")
        check(not r.ok, "attach_hook accepts an unknown mode", "geometry: hook mode", "ValueError", "a function")
    else:
        result = attach_hook(function, hook, mode=mode)(None, [])
        want = (["hook", "function"], [2, 1]) if mode == "pre" else (["function", "hook"], [1, 2])
        check((calls, result) == want, "attach_hook runs the hook on the wrong side of the function", "geometry: hook order", want, (calls, result))
    reasons = [p.pick([None, "moved", ["a", "b"], "absent"]) for _ in range(p.int(0, 4))]
    entries = [({TraceKeys.STATUSES: {"pending_during_apply": reason}} if reason != "absent" else {"class": "Flip"}) for reason in reasons]
    nested = [entries[:1], entries[1:]] if p.bool() else entries
    want = []
    for reason in reasons:
        want += [] if reason == "absent" else ["nothing"] if reason is None else reason if isinstance(reason, list) else [reason]
    harness.note("statuses", dict(reasons=reasons, nested=nested is not entries))
    got = check_applied_operations(nested, "pending_during_apply", "nothing")
    check(got == want, "check_applied_operations does not list the recorded reasons in order", "geometry: recorded reasons", want, got)


def version_text(p):
    text = ".".join(str(p.int(0, 12)) for _ in range(p.int(1, 4)))
    return text + p.pick(["", "", "", "rc1", "a0", "+cpu", ".post1", ".dev3", "+cu121"])


def deprecations(p):
    """The decorators that mark a function, a class, an argument or a default value as deprecated, against the documented rules."""
    why = "These decorators decide whether a user of an old name gets a warning, an error or nothing."
    number = lambda: f"{p.int(1, 3)}.{p.int(0, 3)}"  # noqa: E731
    since, removed, now = p.pick([None, number()]), p.pick([None, number()]), number()
    key = lambda v: tuple(int(x) for x in v.split("."))  # noqa: E731
    kind = p.pick(["function", "class", "argument", "renamed argument", "default"])
    harness.note("case", dict(kind=kind, since=since, removed=removed, version=now))
    invalid = since is not None and removed is not None and key(since) > key(removed)
    untouched = since is not None and key(now) < key(since)
    is_removed = (since is None and removed is None) or (removed is not None and key(removed) <= key(now))
    is_deprecated = (since is None and removed is None) or (since is not None and key(since) <= key(now))
    want = "ValueError" if invalid else "plain" if untouched else "error" if is_removed else "warning" if is_deprecated else "plain"
    if kind == "default" and want in ("error", "warning"):
        want = "warning" if is_deprecated else "plain"  # a changed default never raises, and warns only from `since` on
    calls = []

    def make():
        if kind == "function":
            @deprecated(since=since, removed=removed, version_val=now)
            def thing(a, b=2):
                calls.append((a, b))
                return a + b

            return lambda: thing(1, b=5)
        if kind == "class":
            @deprecated(since=since, removed=removed, version_val=now)
            class Thing:
                def __init__(self, a, b=2):
                    calls.append((a, b))
                    self.total = a + b

            return lambda: Thing(1, b=5).total
        if kind == "argument":
            @deprecated_arg("old", since=since, removed=removed, version_val=now)
            def thing(a, b=2, old=None):
                calls.append((a, b))
                return a + b

            return lambda: thing(1, 5, old=3) if positional else thing(1, b=5, old=3)
        if kind == "renamed argument":
            @deprecated_arg("old", since=since, removed=removed, new_name="b", version_val=now)
            def thing(a, b=2, old=None):
                calls.append((a, b))
                return a + b

            return lambda: thing(1, old=5)

        @deprecated_arg_default("b", old_default=2, new_default=7, since=since, replaced=removed, version_val=now)
        def thing(a, b=2):
            calls.append((a, b))
            return a + b

        return lambda: thing(1) + 3

    positional = p.bool()
    harness.code(f"# a {kind} marked with since={since!r}, removed={removed!r}, used with version_val={now!r}")
    try:
        call = make()
    except ValueError as e:
        check(invalid, f"A deprecation decorator refuses since={since}, removed={removed}", "deprecations: valid versions", "a decorated object", repr(e), why)
        return
    check(not invalid, f"A deprecation decorator accepts since={since} later than removed={removed}", "deprecations: since after removed", "ValueError", "a decorated object", why)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = call()
            got = "warning" if any(issubclass(w.category, FutureWarning) for w in caught) else "plain"
        except DeprecatedError:
            result, got = None, "error"
    check(got == want, f"A deprecated {kind} gives {got} where the documented rule gives {want}", "deprecations: outcome", want, got, why)
    if got != "error":
        b_seen = 2 if kind == "default" or (kind == "renamed argument" and untouched) else 5  # before `since`, the old name is not forwarded
        check(result == 1 + b_seen + (3 if kind == "default" else 0) and calls == [(1, b_seen)], f"A deprecated {kind} passes other arguments to the wrapped code or returns another value",
              "deprecations: call goes through", [(1, b_seen)], (result, calls), why)
    if kind in ("argument", "default") and want != "ValueError":
        calls.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if kind == "argument":  # the old argument is not used: nothing to report
                @deprecated_arg("old", since=since, removed=removed, version_val=now)
                def quiet(a, b=2, old=None):
                    return a + b
            else:  # the default is given by the caller
                @deprecated_arg_default("b", old_default=2, new_default=7, since=since, replaced=removed, version_val=now)
                def quiet(a, b=2):
                    return a + b
            value = quiet(1, b=5)
        check(value == 6 and not caught, f"A call that does not use the deprecated {kind} still warns", "deprecations: silent when unused", "no warning", [str(w.message)[:60] for w in caught], why)


def mode_versions(p):
    why = "MONAI picks code paths by library version. A wrong comparison runs code that the installed library does not support."
    part = p.pick(["compare", "compare", "pytorch_after", "optional_import", "instantiate", "look_up_option", "deprecations"])
    harness.feature("versions", part)
    if part == "deprecations":
        deprecations(p)
        return
    if part == "compare":
        left, right = version_text(p), version_text(p)
        if p.int(0, 5) == 0:
            right = left
        if p.int(0, 9) == 0:
            left = "not a version"
        harness.note("versions", (left, right))
        try:
            want = (Version(left) <= Version(right), Version(left) >= Version(right))
        except InvalidVersion:
            want = (True, True)  # documented: a text that is not a version always passes
        got = (version_leq(left, right), version_geq(left, right))
        check(got == want, "version_leq or version_geq disagrees with the packaging library", "versions: comparison", want, got, why)
        return
    if part == "pytorch_after":
        major, minor, patch = p.int(0, 3), p.int(0, 14), p.int(0, 3)
        current = f"{p.int(0, 3)}.{p.int(0, 14)}.{p.int(0, 3)}" + p.pick(["", "", "+cpu", "rc1", "a0+git1", ".dev2"])
        harness.note("pytorch_after", dict(wanted=(major, minor, patch), current=current))
        want = Version(f"{major}.{minor}.{patch}") <= Version(current)
        got = pytorch_after(major, minor, patch, current)
        check(got == want, "pytorch_after disagrees with the packaging library", "versions: pytorch_after", want, got, why)
        return
    if part == "optional_import":
        case = p.pick(["missing module", "missing name", "too old", "present", "exact", "wrong exact"])
        harness.note("optional_import", case)
        if case == "missing module":
            thing, found = optional_import("biofuzz_no_such_module", name=p.pick(["", "thing"]))
        elif case == "missing name":
            thing, found = optional_import("json", name="no_such_name")
        elif case == "too old":
            thing, found = optional_import("numpy", "999.0", min_version)
        elif case == "wrong exact":
            thing, found = optional_import("numpy", "0.0.1", exact_version)
        elif case == "exact":
            thing, found = optional_import("numpy", np.__version__, exact_version, name="zeros")
        else:
            thing, found = optional_import("numpy", "1.0", min_version, name="zeros")
        present = case in ("present", "exact")
        check(found == present, "optional_import reports a missing import as present, or a present one as missing", "versions: optional_import flag", present, found, why)
        if present:
            check(thing is np.zeros, "optional_import returns another object than the one asked for", "versions: optional_import object", "numpy.zeros", repr(thing), why)
        else:
            with harness.rejects(OptionalImportError, AttributeError) as r:
                thing(1) if p.bool() else thing.attribute
            check(not r.ok, "The stand-in for a missing import can be used without an error", "versions: missing import fails on use", "OptionalImportError", "no error", why)
        return
    if part == "instantiate":
        case = p.pick(["default", "callable", "callable with arguments", "unknown path", "failing", "not callable", "unknown mode"])
        harness.note("instantiate", case)
        value = p.int(1, 9)
        if case == "default":
            got = instantiate("builtins.dict", "default", a=value)
            check(got == {"a": value}, "instantiate does not call the component with the arguments", "versions: instantiate", {"a": value}, got)
        elif case == "callable":
            check(instantiate("builtins.dict", "callable") is dict, "instantiate in callable mode does not return the component", "versions: instantiate callable", "dict", None)
        elif case == "callable with arguments":
            got = instantiate("builtins.dict", "callable", a=value)(b=2)
            check(got == {"a": value, "b": 2}, "instantiate in callable mode loses its arguments", "versions: instantiate partial", {"a": value, "b": 2}, got)
        elif case == "not callable":
            got = instantiate("math.pi", "default")
            check(got == np.pi, "instantiate does not return a component that cannot be called", "versions: instantiate constant", np.pi, got)
        else:
            path, mode, kw = {"unknown path": ("biofuzz_none.Thing", "default", {}), "failing": ("builtins.int", "default", {"x": "seven", "base": 99}),
                              "unknown mode": ("builtins.dict", "lazy", {})}[case]
            with harness.rejects(ModuleNotFoundError, RuntimeError, ValueError) as r:
                instantiate(path, mode, **kw)
            check(not r.ok, f"instantiate accepts a call that cannot work ({case})", "versions: instantiate refusals", "an error", "a result")
        return
    options = ["bilinear", "nearest", "bicubic", "area"]
    word = p.pick(options + ["bilinaer", " nearest ", "cubic", "zzzzzzzz", "are"])
    default = p.pick(["no_default", "no_default", "fallback"])
    harness.note("look_up_option", dict(word=word, default=default))
    with harness.rejects(ValueError) as r:
        got = look_up_option(word, options, default=default)
    known = word.strip() in options
    check(r.ok == (known or default == "fallback"), "look_up_option accepts an unknown option, or refuses a known one", "versions: look_up_option", known, r.ok)
    if r.ok:
        want = word.strip() if known else "fallback"
        check(got == want, "look_up_option returns another option than the one asked for", "versions: look_up_option value", want, got)
    elif word == "bilinaer":
        check("bilinear" in str(r.error), "look_up_option does not suggest the closest option for a typing error", "versions: look_up_option suggestion", "bilinear", str(r.error)[:160])


LOSSES = {}


def hub_stand_in(repo, model, **kwargs):
    """What ``torch.hub.load`` returns for MONAI's perceptual models, without a download: a small network with fixed weights."""
    torch.manual_seed(7)
    if model.startswith("medicalnet"):
        return torch.nn.Sequential(torch.nn.Conv3d(1, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv3d(4, 6, 3, padding=1))
    return torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(4, 6, 3, padding=1))


def perceptual_loss(**kw):
    key = tuple(sorted(kw.items()))
    if key not in LOSSES:
        original = torch.hub.load
        torch.hub.load = hub_stand_in
        try:
            LOSSES[key] = PerceptualLoss(pretrained=False, **kw)
        finally:
            torch.hub.load = original
    return LOSSES[key]


def mode_perceptual(p):
    why = "A perceptual loss trains image generators. A loss that is not zero for equal images, or that changes its inputs, corrupts the training."
    case = p.pick(["resnet50", "resnet50 3D slices", "radimagenet", "radimagenet 3D slices", "medicalnet", "medicalnet per channel", "refusals"])
    harness.feature("perceptual", case)
    if case == "refusals":
        kw = p.pick([dict(spatial_dims=1), dict(spatial_dims=2, network_type="medicalnet_resnet10_23datasets"),
                     dict(spatial_dims=3, network_type="medicalnet_resnet10_23datasets", is_fake_3d=True), dict(spatial_dims=2, network_type="resnet50", channel_wise=True),
                     dict(spatial_dims=2, network_type="resnet18"), "shape"])
        harness.note("refusal", str(kw))
        with harness.rejects(ValueError, NotImplementedError) as r:
            if kw == "shape":
                perceptual_loss(spatial_dims=2, network_type="radimagenet_resnet50")(torch.zeros(1, 3, 8, 8), torch.zeros(1, 3, 8, 9))
            else:
                PerceptualLoss(pretrained=False, **kw)
        check(not r.ok, "PerceptualLoss accepts a setting that its documentation rules out", "perceptual: refusals", "an error", "a loss", why)
        return
    volume = "3D" in case or "medicalnet" in case
    channels = p.pick([1, 3]) if "medicalnet" not in case else p.int(1, 3)
    size = [p.pick([8, 12, 16]) for _ in range(3 if volume else 2)]
    batch = p.int(1, 2)
    kw = dict(spatial_dims=3 if volume else 2, network_type={"res": "resnet50", "rad": "radimagenet_resnet50", "med": "medicalnet_resnet10_23datasets"}[case[:3]])
    if "slices" in case:
        kw.update(is_fake_3d=True, fake_3d_ratio=p.pick([1.0, 1.0, 0.5]))
    if "medicalnet" in case:
        kw.update(is_fake_3d=False, channel_wise="per channel" in case)
    rng = torch.Generator().manual_seed(p.int(0, 255))
    first = torch.rand(batch, channels, *size, generator=rng)
    second = torch.rand(batch, channels, *size, generator=rng)
    harness.note("perceptual", dict(case=case, shape=list(first.shape), **{k: str(v) for k, v in kw.items()}))
    loss = perceptual_loss(**kw)
    kept_first, kept_second = first.clone(), second.clone()
    whole = kw.get("fake_3d_ratio", 1.0) == 1.0
    with harness.rejects(strict=True) as r, torch.no_grad():
        same = loss(first.clone(), first.clone())
        torch.manual_seed(3)
        forward = loss(first, second)
        torch.manual_seed(3)
        backward = loss(kept_second.clone(), kept_first.clone())
    if not r.ok:
        return
    want_shape = [channels] if kw.get("channel_wise") and channels > 1 else []
    if not (kw.get("channel_wise") and channels == 1):  # one channel: the value per channel is a plain number
        check(list(forward.shape) == want_shape, "PerceptualLoss returns another shape than a number, or a number per channel", "perceptual: shape", want_shape, list(forward.shape), why)
    check(bool(torch.all(torch.isfinite(forward))) and float(forward.min()) >= -1e-7, "PerceptualLoss is negative or not finite", "perceptual: not negative", ">= 0",
          forward.reshape(-1).tolist()[:4], why)
    check(float(same.abs().max()) < 1e-6, "PerceptualLoss of an image with itself is not zero", "perceptual: zero for equal images", 0.0, same.reshape(-1).tolist()[:4], why)
    if whole:
        check(bool(torch.allclose(forward, backward, rtol=1e-4, atol=1e-7)), "PerceptualLoss changes when input and target are swapped", "perceptual: symmetric",
              forward.reshape(-1).tolist()[:4], backward.reshape(-1).tolist()[:4], why)
    check(bool(torch.equal(first, kept_first)) and bool(torch.equal(second, kept_second)), "PerceptualLoss changes the images that it compares", "perceptual: inputs stay unchanged",
          "unchanged tensors", "changed tensors", "A loss that changes its inputs corrupts every other loss and metric that reads the same batch.")


logging.getLogger("dev_collate").setLevel(logging.CRITICAL + 1)  # the function reports each step at the critical level


def _edit_distance(a, b):
    """Optimal string alignment distance: insert, delete, replace, and swap two neighbours, each at cost one."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def small_helpers(p, rng):
    """Small helpers of ``monai.utils`` that other MONAI code calls everywhere, against their documented results."""
    from pathlib import Path

    from monai.data.image_reader import is_dicom_path
    from monai.utils.misc import check_parent_dir, ensure_tuple_size, fall_back_tuple, is_scalar_tensor, issequenceiterable, label_union, path_to_uri, pprint_edges, save_obj
    from monai.utils.module import damerau_levenshtein_distance, get_full_type_name, get_torch_version_tuple
    from monai.utils.type_conversion import get_numpy_dtype_from_string, get_torch_dtype_from_string

    why = "Transforms, readers and handlers call these helpers on every use. A wrong answer changes a window size, a suggested name or a saved file without any message."
    what = p.pick(["distance", "tuple size", "fall back", "kinds", "union", "print edges", "paths", "dtype names", "save", "dicom path"])
    harness.note("helper", what)
    if what == "distance":
        letters = p.pick(["ab", "abc", "spacing"])
        one = "".join(p.pick(list(letters)) for _ in range(p.int(0, 7)))
        other = "".join(p.pick(list(letters)) for _ in range(p.int(0, 7)))
        harness.code(f"damerau_levenshtein_distance({one!r}, {other!r})", imports=["from monai.utils.module import damerau_levenshtein_distance"])
        got, back, want = damerau_levenshtein_distance(one, other), damerau_levenshtein_distance(other, one), _edit_distance(one, other)
        check(got == want, "damerau_levenshtein_distance gives another number of edits than the definition", "odds: edit distance", want, got, why)
        check(got == back, "damerau_levenshtein_distance depends on the order of the two words", "odds: edit distance both ways", got, back, why)
    elif what == "tuple size":
        vals = [p.int(-3, 9) for _ in range(p.int(0, 5))]
        given = p.pick([vals, tuple(vals), vals[0] if vals else 7, np.asarray(vals)])
        dim, pad, start = p.int(0, 6), p.pick([0, 1, None]), p.bool()
        harness.code(f"ensure_tuple_size({given!r}, {dim}, pad_val={pad!r}, pad_from_start={start})", imports=["from monai.utils.misc import ensure_tuple_size", "import numpy as np"])
        got = ensure_tuple_size(given, dim, pad_val=pad, pad_from_start=start)
        flat = [given] if isinstance(given, int) else [int(v) for v in given]
        fill = [pad] * max(dim - len(flat), 0)
        want = tuple((fill + flat if start else flat + fill)[:dim]) if len(flat) < dim else tuple(flat[:dim])
        check(isinstance(got, tuple) and list(got) == list(want), "ensure_tuple_size does not cut or pad to the asked size", "odds: tuple size", want, got, why)
    elif what == "fall back":
        ndim = p.int(1, 3)
        default = tuple(p.int(1, 64) for _ in range(ndim))
        kind = p.pick(["tuple", "one", "none", "wrong length"])
        if kind == "tuple":
            user = tuple(p.pick([None, 0, -1, 3, 17]) for _ in range(ndim))
        elif kind == "one":
            user = p.pick([0, -2, 5])
        elif kind == "none":
            user = None
        else:
            user = (4,) * (ndim + 1)
        harness.code(f"fall_back_tuple({user!r}, {default!r})", imports=["from monai.utils.misc import fall_back_tuple"])
        with harness.rejects(ValueError) as r:
            got = fall_back_tuple(user, default)
        if kind == "wrong length":
            check(not r.ok, "fall_back_tuple accepts a window with more axes than the data", "odds: fall back refuses a wrong length", "ValueError", None if not r.ok else got, why)
            return
        check(r.ok, "fall_back_tuple refuses a window that it documents", "odds: fall back accepts", "a tuple", str(r.error), why)
        each = user if isinstance(user, tuple) else (user,) * ndim
        want = tuple(u if u and u > 0 else d for u, d in zip(each, default))
        check(got == want, "fall_back_tuple does not replace exactly the missing or non-positive sizes by the defaults", "odds: fall back", want, got, why)
    elif what == "kinds":
        cases = [(torch.tensor(1.5), True, False), (torch.ones(1), False, True), (torch.ones(2, 2), False, True), (np.float32(2), False, False), (3, False, False), ("ab", False, False),
                 (b"ab", False, False), ([1, 2], False, True), ((1,), False, True), (np.ones(3), False, True), (np.array(4), False, False), (range(3), False, True), ({1: 2}, False, True)]
        value, scalar, seq = cases[p.int(0, len(cases) - 1)]
        harness.code(f"is_scalar_tensor({value!r}), issequenceiterable({value!r})", imports=["from monai.utils.misc import is_scalar_tensor, issequenceiterable", "import numpy as np", "import torch"])
        check(is_scalar_tensor(value) is scalar, "is_scalar_tensor gives the wrong answer", "odds: scalar tensor", scalar, is_scalar_tensor(value), why)
        check(issequenceiterable(value) is seq, "issequenceiterable gives the wrong answer (a text and a zero-dimensional array are not sequences)", "odds: sequence kind", seq,
              issequenceiterable(value), why)
        check(get_full_type_name(type(value)) == ("" if type(value).__module__ == "builtins" else type(value).__module__ + ".") + type(value).__name__,
              "get_full_type_name does not give the module path and the class name", "odds: full type name", type(value).__name__, get_full_type_name(type(value)), why)
        check(get_torch_version_tuple() == tuple(int(x) for x in torch.__version__.split(".")[:2]) and len(get_torch_version_tuple()) == 2, "get_torch_version_tuple is not (major, minor)",
              "odds: torch version tuple", torch.__version__, get_torch_version_tuple(), why)
    elif what == "union":
        ids = [p.int(0, 6) for _ in range(p.int(0, 8))]
        given = p.pick([ids, np.asarray(ids, dtype=np.int64)])
        harness.code(f"label_union({given!r})", imports=["from monai.utils.misc import label_union", "import numpy as np"])
        got = label_union(given)
        check(isinstance(got, list) and sorted(got) == sorted(set(ids)), "label_union does not give each class id once", "odds: label union", sorted(set(ids)), got, why)
    elif what == "print edges":
        import pprint

        count, n_lines = p.int(0, 40), p.int(-1, 6)
        value = {f"key number {i:02d}": "x" * 60 for i in range(count)}
        harness.code(f"pprint_edges({{f'key number {{i:02d}}': 'x' * 60 for i in range({count})}}, n_lines={n_lines})", imports=["from monai.utils.misc import pprint_edges"])
        got = pprint_edges(value, n_lines=n_lines)
        full = pprint.pformat(value).splitlines(True)
        keep = max(n_lines, 1)
        if len(full) > 2 * keep + 3:
            lines = got.splitlines(True)
            check(lines[:keep] == full[:keep] and got.endswith("".join(full[-keep:])) and f"omitted {len(full) - 2 * keep} line(s)" in got,
                  "pprint_edges does not keep the first and last lines, or counts the hidden lines wrongly", "odds: print edges cut", [full[0], len(full) - 2 * keep], got[:300], why)
        else:
            check(got == "".join(full), "pprint_edges changes a short text", "odds: print edges whole", "".join(full)[:200], got[:200], why)
    elif what == "paths":
        name = p.pick(["db.sqlite", "a b.txt", "sub/model.pt", "./x.json", "näme.bin"])
        harness.code(f"path_to_uri({name!r})", imports=["from monai.utils.misc import path_to_uri"])
        got = path_to_uri(name)
        from urllib.parse import unquote, urlparse

        parsed = urlparse(got)
        check(parsed.scheme == "file" and os.path.normpath(unquote(parsed.path)) == os.path.normpath(os.path.abspath(name)), "path_to_uri does not give a file URI of the absolute path",
              "odds: path to uri", os.path.abspath(name), got, why)
    elif what == "dtype names":
        name = p.pick(["float32", "float64", "int16", "uint8", "bool", "int64", "complex64", "float16"])
        text = p.pick([name, "torch." + name, "np." + name, "numpy." + name])
        harness.code(f"get_numpy_dtype_from_string({text!r}), get_torch_dtype_from_string({text!r})",
                     imports=["from monai.utils.type_conversion import get_numpy_dtype_from_string, get_torch_dtype_from_string"])
        check(get_numpy_dtype_from_string(text) == np.dtype(name), "get_numpy_dtype_from_string gives another type than the name says", "odds: numpy dtype from a name", name,
              str(get_numpy_dtype_from_string(text)), why)
        check(get_torch_dtype_from_string(text) == getattr(torch, name), "get_torch_dtype_from_string gives another type than the name says", "odds: torch dtype from a name", name,
              str(get_torch_dtype_from_string(text)), why)
    elif what == "save":
        work = tempfile.mkdtemp(prefix="biofuzz-save-")
        try:
            nested, atomic, create, exists = p.bool(), p.bool(), p.bool(), p.bool()
            path = os.path.join(work, "new", "model.pt") if nested else os.path.join(work, "model.pt")
            value = {"weight": torch.as_tensor(rng.random((2, 3))), "epoch": p.int(0, 9)}
            if exists and not nested:
                with open(path, "w") as handle:
                    handle.write("an older file")
            harness.code(f"save_obj(value, path, create_dir={create}, atomic={atomic})  # parent folder exists: {not nested}", imports=["from monai.utils.misc import save_obj"])
            with harness.rejects(ValueError) as r:
                save_obj(value, path, create_dir=create, atomic=atomic)
            if nested and not create:
                check(not r.ok and not os.path.exists(os.path.dirname(path)), "save_obj creates the folder though create_dir is False", "odds: save without a folder", "ValueError",
                      os.listdir(work), why)
                with harness.rejects(ValueError) as r2:
                    check_parent_dir(path, create_dir=False)
                check(not r2.ok, "check_parent_dir accepts a missing folder though create_dir is False", "odds: parent folder check", "ValueError", None, why)
                return
            check(r.ok and os.path.isfile(path), "save_obj does not write the file", "odds: save writes", path, str(r.error), why)
            back = torch.load(path, weights_only=True)
            check(back["epoch"] == value["epoch"] and torch.equal(back["weight"], value["weight"]), "The file that save_obj wrote holds other values", "odds: save keeps values",
                  value["epoch"], back["epoch"], why)
            check(os.listdir(os.path.dirname(path)) == ["model.pt"], "save_obj leaves other files beside the saved file", "odds: save leaves no other file", ["model.pt"],
                  os.listdir(os.path.dirname(path)), why)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    else:
        work = tempfile.mkdtemp(prefix="biofuzz-dcm-")
        try:
            kind = p.pick(["folder", "suffix", "upper suffix", "nifti", "text file", "missing", "list with a folder", "list of others"])
            other = os.path.join(work, "image.nii.gz")
            Path(other).write_bytes(b"not an image")
            if kind == "folder":
                given, want = work, True
            elif kind in ("suffix", "upper suffix"):
                given, want = os.path.join(work, "slice.dcm" if kind == "suffix" else "SLICE.DCM"), True
            elif kind == "nifti":
                given, want = other, False
            elif kind == "text file":
                given, want = os.path.join(work, "notes"), False
                Path(given).write_text("x" * p.int(0, 300))
            elif kind == "missing":
                given, want = os.path.join(work, "absent.png"), False
            elif kind == "list with a folder":
                given, want = [other, work], True
            else:
                given, want = [other, Path(work) / "absent.png"], False
            harness.code(f"is_dicom_path(...)  # {kind}", imports=["from monai.data.image_reader import is_dicom_path"])
            got = is_dicom_path(given)
            check(got is want, "is_dicom_path gives the wrong answer for this kind of path", "odds: dicom path", want, got, why)
        finally:
            shutil.rmtree(work, ignore_errors=True)


def profiling_ranges(p, rng):
    """Range marks a call for the NVIDIA profiler. A stand-in records the marks, so no GPU is needed."""
    import monai.utils.nvtx as nvtx_module
    from monai.data import Dataset
    from monai.transforms import Compose, Flip, ScaleIntensity
    from monai.utils.nvtx import Range

    events = []

    class Recorder:
        def rangePushA(self, name):
            events.append(("push", name))

        def rangePop(self):
            events.append(("pop",))

    kind = p.pick(["module", "transform", "dataset", "optimizer", "compose", "named methods", "context", "unknown", "error"])
    name = p.pick([None, "stage"])
    harness.note("profiling range", dict(kind=kind, name=name))
    why = ("A profiling mark must not change what the marked object computes, and every opened range must be closed. An open range nests every later range under it, "
           "so the profile shows wrong timings.")
    old = nvtx_module._nvtx
    nvtx_module._nvtx = Recorder()
    Range.name_counter.clear()  # the counter is shared by all ranges of the process
    x = torch.as_tensor(rng.random((1, 3, 4)), dtype=torch.float32)
    # The script stands in for NVTX in the same way, so it needs no CUDA. Only the failing call has its own lines below.
    harness.code("events = []", "", "class Recorder:", "    def rangePushA(self, name):", "        events.append(('push', name))", "", "    def rangePop(self):",
                 "        events.append(('pop',))", "", "nvtx._nvtx = Recorder()  # stands in for NVTX, which needs CUDA", *([] if kind == "error" else [f"# kind {kind}, Range(name={name!r})"]),
                 imports=["import monai.utils.nvtx as nvtx"] + ["from monai.utils.nvtx import Range"])
    try:
        if kind == "module":
            net = torch.nn.Linear(4, 2)
            want = net(x)
            first = Range(name)(net)
            second = Range(name)(torch.nn.Linear(4, 2))
            events.clear()
            got = first(x)
            label = name or "Linear"
            check(first is net and torch.equal(got, want), "A network with a profiling range computes another output", "ranges: a marked network computes the same", None, None, why)
            check(events == [("push", label), ("pop",)], "A call of a marked network does not open and close one range with its name", "ranges: one range per call", [("push", label), ("pop",)], events, why)
            events.clear()
            second(x)
            check(events == [("push", name or "Linear_2"), ("pop",)], "The second marked object of a class does not get a numbered name", "ranges: repeated names are numbered",
                  name or "Linear_2", events, why)
        elif kind == "transform":
            transform = ScaleIntensity(minv=0.0, maxv=2.0)
            want = transform(x)
            marked = Range(name)(transform)
            events.clear()
            got = marked(x)
            check(isinstance(marked, ScaleIntensity) and torch.equal(torch.as_tensor(got), torch.as_tensor(want)), "A transform with a profiling range gives another result, or is no longer its class",
                  "ranges: a marked transform computes the same", None, type(marked).__name__, why)
            check(events == [("push", name or "ScaleIntensity"), ("pop",)], "A call of a marked transform does not open and close one range", "ranges: one range per transform call",
                  name or "ScaleIntensity", events, why)
        elif kind == "dataset":
            data = [{"value": i} for i in range(p.int(1, 4))]
            marked = Range(name)(Dataset(data))
            events.clear()
            got = [marked[i] for i in range(len(data))]
            check(got == data and len(marked) == len(data), "A data set with a profiling range returns other items", "ranges: a marked data set returns the same items", data, got, why)
            check(events == [("push", name or "Dataset"), ("pop",)] * len(data), "Reading an item of a marked data set does not open and close one range", "ranges: one range per item",
                  len(data), events, why)
        elif kind == "optimizer":
            weight = torch.nn.Parameter(torch.ones(2))
            optimizer = Range(name)(torch.optim.SGD([weight], lr=0.5))
            weight.grad = torch.ones(2)
            events.clear()
            optimizer.step()
            check(torch.allclose(weight.detach(), torch.full((2,), 0.5)) and events == [("push", name or "SGD"), ("pop",)], "A marked optimizer does not step, or does not mark its step",
                  "ranges: a marked optimizer steps inside one range", [0.5, 0.5], (weight.tolist(), events), why)
        elif kind == "compose":
            chain = Compose([ScaleIntensity(minv=0.0, maxv=2.0), Flip(spatial_axis=0)])
            want = chain(x)
            marked = Range(recursive=True)(chain)
            events.clear()
            got = marked(x)
            check(torch.equal(torch.as_tensor(got), torch.as_tensor(want)), "A chain of transforms with profiling ranges gives another result", "ranges: a marked chain computes the same", None, None, why)
            names = [event[1] for event in events if event[0] == "push"]
            check(names == ["Compose", "ScaleIntensity", "Flip"] and events[1:3] == [("push", "ScaleIntensity"), ("pop",)] and events[-1] == ("pop",) and len(events) == 6,
                  "A recursive range does not mark the chain and each transform in it, in order", "ranges: recursive marks every transform", ["Compose", "ScaleIntensity", "Flip"], events, why)
        elif kind == "named methods":
            class Two:
                def forward(self, value):
                    return value + 1

                def extra(self, value):
                    return value * 2

            methods = p.pick([("forward", "extra"), "extra", ("forward",)])
            marked = Range(name or "two", methods=methods)(Two())
            events.clear()
            got = (marked.forward(1), marked.extra(3))
            listed = (methods,) if isinstance(methods, str) else methods
            label = name or "two"
            want_events = [event for method in ("forward", "extra") if method in listed for event in ((("push", f"{label}.{method}" if len(listed) > 1 else label)), ("pop",))]
            check(got == (2, 6) and events == want_events, "Ranges on named methods change a result, or carry other names than <name>.<method>", "ranges: named methods", want_events, (got, events), why)
        elif kind == "context":
            with Range(name):
                inside = list(events)
            label = name or "context_1"
            check(inside == [("push", label)] and events == [("push", label), ("pop",)], "A range used in a with statement does not open on entry and close on exit", "ranges: with statement",
                  [("push", label), ("pop",)], events, why)
        elif kind == "unknown":
            with harness.rejects(ValueError, strict=True) as r:
                Range(name)(object())
            check(not r.ok, "Range accepts an object that has no method to mark", "ranges: an object without a known method is refused", "ValueError", None, why)
        else:
            class Failing(torch.nn.Module):
                def forward(self, value):
                    raise KeyError("no such key")

            harness.code("class Failing(torch.nn.Module):", "    def forward(self, value):", "        raise KeyError('no such key')", "", f"marked = Range({name!r})(Failing())",
                         "try:", "    marked(torch.rand(1))", "except KeyError:", "    pass", imports=["import torch"])
            marked = Range(name)(Failing())
            events.clear()
            try:
                marked(x)
            except KeyError:
                pass
            pushes, pops = sum(event[0] == "push" for event in events), sum(event[0] == "pop" for event in events)
            harness.check(pushes == pops, "A profiling range stays open when the marked call raises an error", check="ranges: a failing call closes its range", expected=f"{pushes} closed ranges",
                          got=f"{pops} closed ranges", why=why, priority=harness.LOW)
    finally:
        nvtx_module._nvtx = old


def mode_odds(p):
    part = p.pick(["collate", "collate", "command", "progress", "gather", "reorient", "reorient", "diagnostics", "ranges", "helpers", "helpers"])
    harness.feature("odds", part)
    rng = np.random.default_rng(p.int(0, 255))
    if part == "helpers":
        return small_helpers(p, rng)
    if part == "ranges":
        return profiling_ranges(p, rng)
    if part == "collate":
        count = p.int(1, 4)
        kind = p.pick(["tensors", "arrays", "numbers", "texts", "dicts", "lists", "ragged tensors", "ragged lists", "objects"])
        harness.note("collate", dict(kind=kind, count=count))
        shape = (p.int(1, 3), p.int(1, 3))
        if kind == "tensors":
            batch = [torch.as_tensor(rng.random(shape)) for _ in range(count)]
        elif kind == "arrays":
            batch = [rng.random(shape) for _ in range(count)]
        elif kind == "numbers":
            batch = [float(i) for i in range(count)]
        elif kind == "texts":
            batch = [f"item {i}" for i in range(count)]
        elif kind == "dicts":
            batch = [{"image": torch.as_tensor(rng.random(shape)), "label": i, "name": f"n{i}"} for i in range(count)]
        elif kind == "lists":
            batch = [[torch.as_tensor(rng.random(shape)), torch.zeros(2)] for _ in range(count)]
        elif kind == "ragged tensors":
            batch = [torch.zeros(2, 2), torch.zeros(3, 2)]
        elif kind == "ragged lists":
            batch = [[torch.zeros(2)], [torch.zeros(2), torch.zeros(2)]]
        else:
            batch = [object(), object()]
        with harness.rejects(strict=True) as r:
            got = dev_collate(batch)
        if not r.ok:
            return
        why = "dev_collate explains why a batch cannot be built. It must build the same batch as the default function when the batch is fine."
        if kind in ("ragged tensors", "objects"):
            check(got is None, "dev_collate returns a batch for items that cannot be stacked", "odds: dev_collate on a bad batch", None, type(got).__name__, why)
        elif kind in ("tensors", "arrays"):
            want = torch.stack([torch.as_tensor(b) for b in batch])
            check(isinstance(got, torch.Tensor) and torch.equal(got, want), "dev_collate stacks tensors into another batch than torch.stack", "odds: dev_collate stacks", list(want.shape),
                  list(got.shape) if isinstance(got, torch.Tensor) else type(got).__name__, why)
        elif kind in ("numbers", "texts"):
            check(got == batch, "dev_collate changes a batch of numbers or texts", "odds: dev_collate keeps plain values", batch, got, why)
        elif kind == "dicts":
            check(sorted(got) == ["image", "label", "name"] and torch.equal(got["image"], torch.stack([b["image"] for b in batch])) and got["name"] == [b["name"] for b in batch],
                  "dev_collate builds another batch per key than the items hold", "odds: dev_collate per key", ["image", "label", "name"], sorted(got), why)
        elif kind == "lists":
            check(len(got) == 2 and torch.equal(got[0], torch.stack([b[0] for b in batch])), "dev_collate builds another batch per position than the items hold", "odds: dev_collate per position",
                  2, len(got), why)
        return
    if part == "diagnostics":
        from monai.config import check_env

        text = "".join(p.pick("abc /:") for _ in range(p.int(0, 12)))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            check_env.fprint(f"home of {check_env.USER} on {check_env.HOST}:", text)
            first = out.getvalue()
            check_env.print_platform()
            fine = check_env.check_torch() and check_env.check_torch_cuda()
        why = "People paste this report into public bug reports. It promises to hide the user name and the host name."
        part_of_other = check_env.USER in check_env.HOST or check_env.HOST in check_env.USER  # then no replacement can find both
        check(part_of_other or first == f"home of <user> on <host>: {text}\n", "The environment report prints the user name or the host name", "odds: report hides user and host", "home of <user> on <host>",
              first[:80].replace(check_env.USER, "(user name)").replace(check_env.HOST, "(host name)"), why)
        check(fine, "The environment check reports a broken PyTorch on a working installation", "odds: environment check passes", True, err.getvalue()[:200])
        return
    if part == "command":
        code = p.pick([0, 0, 3])
        text = "".join(p.pick("abc xyz") for _ in range(p.int(1, 8)))
        command = [sys.executable, "-c", f"import sys; print({text!r}); sys.stderr.write('problem'); sys.exit({code})"]
        check_flag = p.bool()
        harness.note("run_cmd", dict(exit_code=code, check=check_flag, text=text))
        with harness.rejects(RuntimeError) as r:
            done = run_cmd(command, check=check_flag, capture_output=True, run_cmd_verbose=p.bool())
        fails = bool(code and check_flag)
        check(r.ok != fails, "run_cmd raises for a command that worked, or hides one that failed with check=True", "odds: run_cmd failure", not fails, r.ok)
        if r.ok:
            check(done.returncode == code and done.stdout.decode().strip() == text.strip(), "run_cmd returns another exit code or output than the command gave", "odds: run_cmd output",
                  (code, text.strip()), (done.returncode, done.stdout.decode().strip()))
        else:
            check("problem" in str(r.error) and text.strip() in str(r.error), "The error of run_cmd lacks the output of the failed command", "odds: run_cmd error text", "problem", str(r.error)[:120])
        return
    if part == "progress":
        count, length = p.int(1, 20), p.int(1, 40)
        index = p.int(0, count)
        described = p.pick([None, "load"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            progress_bar(index, count, desc=described, bar_len=length, newline=p.bool())
        text = out.getvalue()
        filled = length * index // count
        want = f"{index}/{count} " + (f"{described} " if described else "") + "[" + "=" * filled + " " * (length - filled) + "]"
        check(text.startswith(want), "progress_bar prints another bar than the share of finished steps", "odds: progress bar", want, text[:80])
        return
    if part == "gather":
        kind = p.pick(["vector", "matrix", "number", "list"])
        value = {"vector": torch.arange(p.int(1, 5)), "matrix": torch.ones(p.int(1, 3), 2), "number": torch.tensor(1.5), "list": [1, 2]}[kind]
        with harness.rejects(ValueError) as r:
            got = evenly_divisible_all_gather(value, concat=p.bool())
        check(r.ok == (kind != "list"), "evenly_divisible_all_gather accepts data that is not a tensor, or refuses a tensor", "odds: gather input", kind != "list", r.ok)
        if r.ok:
            check(isinstance(got, torch.Tensor) and torch.equal(got, value), "evenly_divisible_all_gather changes the data in a run with one process", "odds: gather in one process",
                  value.tolist(), got.tolist() if isinstance(got, torch.Tensor) else type(got).__name__)
        return
    dims = p.pick([3, 3, 2])
    shape = [max(p.int(1, 6), 2) for _ in range(dims)]

    def affine():
        order = list(rng.permutation(dims))
        matrix = np.zeros((dims + 1, dims + 1))
        for row, column in enumerate(order):
            matrix[row, column] = float(p.pick([1.0, -1.0, 2.0, -0.5]))
        matrix[:dims, dims] = rng.integers(-5, 5, dims)
        matrix[dims, dims] = 1.0
        return matrix

    start, target = affine(), affine()
    as_tensor = p.bool()
    harness.note("reorient", dict(shape=shape, start=start.tolist(), target=target.tolist(), tensor=as_tensor))
    with harness.rejects(strict=True) as r:
        transform, new_affine = reorient_spatial_axes(shape, torch.as_tensor(start) if as_tensor else start, target)
    if not r.ok:
        return
    why = "Reorientation must end in the orientation of the target. A wrong axis or flip mirrors the anatomy."
    check(isinstance(new_affine, torch.Tensor) == as_tensor, "reorient_spatial_axes returns another container type than the input affine", "odds: reorient container", as_tensor,
          type(new_affine).__name__, why)
    got_codes = nib.orientations.aff2axcodes(np.asarray(new_affine))
    want_codes = nib.orientations.aff2axcodes(target)
    check(got_codes == want_codes, "The affine after reorientation does not have the orientation of the target", "odds: reorient ends in the target orientation", want_codes, got_codes, why)
    data = rng.random(shape)
    moved = nib.orientations.apply_orientation(data, transform)
    corner = np.array([0] * dims + [1.0])
    index = np.argwhere(moved == data[(0,) * dims])[0]
    check(np.allclose(np.asarray(new_affine) @ np.array([*index, 1.0]), start @ corner), "A voxel has another world position after reorientation", "odds: reorient keeps world positions",
          (start @ corner).tolist(), (np.asarray(new_affine) @ np.array([*index, 1.0])).tolist(), why)


def mode_mixing(p):
    why = "Mixing transforms build the training batch and its labels; a wrong mix trains the network on wrong targets."
    rng = np.random.default_rng(p.int(0, 9999))
    batch = p.int(1, 4)
    dims = p.pick([2, 3])
    shape = (batch, p.int(1, 2)) + tuple(p.int(1, 6) for _ in range(dims))
    classes = p.int(2, 4)
    as_meta = p.bool()
    image = torch.from_numpy(rng.uniform(0.5, 2.0, size=shape).astype(np.float32))
    other = torch.from_numpy(rng.uniform(0.5, 2.0, size=shape).astype(np.float32))
    label = torch.nn.functional.one_hot(torch.from_numpy(rng.integers(0, classes, size=batch)), classes).float()
    if as_meta:
        image, other = MetaTensor(image), MetaTensor(other)
    kind = p.pick(["mixup", "cutmix", "cutout", "refusals"])
    alpha = p.pick([1.0, 0.3, 5.0])
    seed = p.int(0, 999)
    harness.note("case", f"{kind}, batch shape {shape}, alpha {alpha}, seed {seed}, {'MetaTensor' if as_meta else 'Tensor'}")
    data = {"image": image, "other": other, "label": label}
    before = {k: torch.as_tensor(v).clone() for k, v in data.items()}

    def unchanged(name):
        check(all(torch.equal(torch.as_tensor(data[k]), before[k]) for k in data), f"{name} changes the batch it was given", f"mixing: {kind} keeps its input")

    if kind == "refusals":
        which = p.pick(["alpha", "batch size", "dims"])
        harness.note("refusal", which)
        with harness.rejects(ValueError) as r:
            if which == "alpha":
                MixUpd(keys="image", batch_size=batch, alpha=p.pick([0.0, -1.0]))
            elif which == "batch size":
                cls = p.pick([MixUpd, CutMixd, CutOutd])
                extra = {"label_keys": "label"} if cls is CutMixd else {}
                cls(keys="image", batch_size=batch + 1, **extra).set_random_state(seed)(data)
            else:
                MixUpd(keys="image", batch_size=batch).set_random_state(seed)({"image": image[:, 0, 0]})
        check(not r.ok, f"A mixing transform accepts a wrong {which}", "mixing: refusal", "ValueError", "accepted")
        return
    if kind == "mixup":
        harness.code(f"t = MixUpd(keys=['image', 'other'], batch_size={batch}, alpha={alpha}).set_random_state({seed})", "out = t(data)")
        t = MixUpd(keys=["image", "other"], batch_size=batch, alpha=alpha).set_random_state(seed)
        out = t(data)
        weight, perm, _ = t.mixup._params
        check(bool(((weight >= 0) & (weight <= 1)).all()) and sorted(perm.tolist()) == list(range(batch)), "MixUpd draws weights outside 0 to 1 or partners that are not a reordering",
              "mixing: mixup draw", got=(weight.tolist(), perm.tolist()))
        for key in ("image", "other"):
            w = weight.reshape((batch,) + (1,) * (len(shape) - 1))
            want = w * before[key] + (1 - w) * before[key][perm]
            check(torch.allclose(torch.as_tensor(out[key]), want, atol=1e-6), f"MixUpd does not blend {key!r} with the weights and partners of the other entry", "mixing: mixup blend",
                  want.flatten()[:6].tolist(), torch.as_tensor(out[key]).flatten()[:6].tolist(), why)
            check(type(out[key]) is type(data[key]), "MixUpd returns another tensor type than it was given", "mixing: tensor type", type(data[key]).__name__, type(out[key]).__name__)
        check(out["label"] is label, "MixUpd changes an entry that is not in its keys", "mixing: other entries")
        again = MixUpd(keys=["image", "other"], batch_size=batch, alpha=alpha).set_random_state(seed)(data)
        check(torch.equal(torch.as_tensor(again["image"]), torch.as_tensor(out["image"])), "MixUpd gives another result for the same seed", "mixing: same seed")
        unchanged("MixUpd")
        return
    if kind == "cutmix":
        with_label = p.bool()
        harness.code(f"t = CutMixd(keys=['image', 'other'], batch_size={batch}, label_keys={['label', 'label'] if with_label else None}, alpha={alpha}).set_random_state({seed})",
                     "out = t(data)")
        t = CutMixd(keys=["image", "other"], batch_size=batch, label_keys=["label", "label"] if with_label else None, alpha=alpha).set_random_state(seed)
        if with_label:
            data = {"image": image, "label": label}  # one label per image
            t = CutMixd(keys="image", batch_size=batch, label_keys="label", alpha=alpha).set_random_state(seed)
        out = t(data)
        weight, perm, coords = t.mixer._params
        for key in [k for k in ("image", "other") if k in data]:
            got = torch.as_tensor(out[key])
            want = torch.as_tensor(t.mixer.apply(before[key]))
            harness.check(torch.equal(got, want), "CutMixd without label_keys returns the images as they were: no region comes from the partner sample" if not with_label
                          else "CutMixd does not cut the drawn region into the image", check="mixing: cutmix image", expected=want.flatten()[:8].tolist(),
                          got=got.flatten()[:8].tolist(), why=why, priority=harness.MID)
            own, partner = got == before[key], got == before[key][perm]
            check(bool((own | partner).all()), f"CutMixd gives a voxel of {key!r} that comes from neither the sample nor its partner", "mixing: cutmix voxels",
                  got=got.flatten()[:6].tolist(), why=why)
            for i in range(batch):
                if int(perm[i]) != i:  # values are random, so the two sources differ in every voxel
                    region = ~own[i]
                    check(bool((region == region[:1]).all()), "CutMixd cuts another region in each channel of one sample", "mixing: cutmix one region per sample")
        if with_label:
            w = weight.reshape(batch, 1)
            want = w * before["label"] + (1 - w) * before["label"][perm]
            got = torch.as_tensor(out["label"])
            harness.check(torch.allclose(got, want, atol=1e-6) and torch.allclose(got.sum(1), torch.ones(batch), atol=1e-5),
                          "CutMix gives every sample the whole label of its partner sample instead of a blend of the two labels", check="mixing: cutmix labels",
                          expected=f"weights {[round(float(v), 3) for v in weight]}, partners {perm.tolist()}: {want.tolist()}", got=got.tolist(), priority=harness.HIGH,
                          why="The label says how much of each class the mixed image holds. With the partner label alone, a sample that keeps most of its own image is "
                              "trained with the class of another image.")
        if with_label:
            again = CutMixd(keys="image", batch_size=batch, label_keys="label", alpha=alpha).set_random_state(seed)(data)
        else:
            again = CutMixd(keys=["image", "other"], batch_size=batch, alpha=alpha).set_random_state(seed)(data)
        check(torch.equal(torch.as_tensor(again["image"]), torch.as_tensor(out["image"])), "CutMixd gives another result for the same seed", "mixing: same seed")
        unchanged("CutMixd")
        return
    harness.code(f"t = CutOutd(keys=['image', 'other'], batch_size={batch}).set_random_state({seed})", "out = t(data)")
    t = CutOutd(keys=["image", "other"], batch_size=batch).set_random_state(seed)
    out = t(data)
    for key in ("image", "other"):
        got = torch.as_tensor(out[key])
        kept = got == before[key]
        check(bool((kept | (got == 0)).all()) and got.shape == before[key].shape, f"CutOutd gives a voxel of {key!r} that is neither kept nor zero", "mixing: cutout voxels",
              got=got.flatten()[:6].tolist(), why=why)
        check(bool((kept == kept[:, :1]).all()), "CutOutd cuts another region in each channel of one sample", "mixing: cutout one region per sample")
    check(out["label"] is label, "CutOutd changes an entry that is not in its keys", "mixing: other entries")
    again = CutOutd(keys=["image", "other"], batch_size=batch).set_random_state(seed)(data)
    check(torch.equal(torch.as_tensor(again["image"]), torch.as_tensor(out["image"])), "CutOutd gives another result for the same seed", "mixing: same seed")
    unchanged("CutOutd")


RUN = {"mpp": mode_mpp, "docs": mode_docs, "distance": mode_distance, "geometry": mode_geometry, "versions": mode_versions, "perceptual": mode_perceptual, "odds": mode_odds, "mixing": mode_mixing}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    RUN[mode](p)
    if p.remaining() and p.int(0, 3) == 3:  # after all other draws, so that saved inputs decode as before
        documented_refusals(p)


def seeds():
    """Per mode, inputs of several lengths: the last byte picks the mode."""
    fills = [bytes(48)] + [bytes((23 * j + 37 * k + j * k) % 256 for j in range(40 + 8 * (k % 4))) for k in range(16)]
    return [fill + bytes([m]) for m in range(len(MODES)) for fill in fills]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
