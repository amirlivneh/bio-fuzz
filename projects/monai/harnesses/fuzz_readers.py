#!/usr/bin/env python3
"""Fuzz MONAI's image readers: what a reader returns must be what another library wrote to the file.

``io`` covers NIfTI through nibabel. This target writes each file with the format's own library
(nibabel, ITK, pydicom, pynrrd, Pillow, NumPy, tifffile) and reads it with every MONAI reader that
accepts it. Each voxel must come back with its value, at the world (scanner) position the file
gives it. Two readers of one file must agree.

1. NIfTI: ``NibabelReader`` and ``ITKReader`` return the voxels that were written and the same
   affine, over voxel sizes, flips, axis permutations, dtypes, 4-D data and reader options.
2. DICOM series and single slices written with pydicom: ``PydicomReader`` and ``ITKReader`` return
   each pixel at the position that ImagePositionPatient, ImageOrientationPatient and PixelSpacing
   give it, with rescale slope and intercept applied.
3. NRRD written with pynrrd: ``NrrdReader`` and ``ITKReader`` agree with the header's space
   directions and origin; MetaImage written with ITK.
4. PNG, TIFF, BMP and JPEG through ``PILReader``; ``.npy`` and ``.npz`` through ``NumpyReader``;
   several files stack into one image.
5. Whole-slide images written as pyramidal TIFF: ``WSIReader`` with the tifffile and the OpenSlide
   backend returns the requested region of the requested level, and the level sizes and
   downsample ratios of the file.
6. ``itk_image_to_metatensor`` and ``metatensor_to_itk_image`` round trip.
7. A DICOM segmentation file written with pydicom: ``PydicomReader`` returns one channel per
   segment with the frames of that segment in slice order, also with ``label_dict``, and refuses
   a file without the frame descriptions.
8. A fastMRI HDF5 file written with h5py: ``FastMRIReader`` (also through ``LoadImage``) returns the
   k-space, the sampling mask and the header fields of the file.
"""

import logging
import os
import shutil
import tempfile
import warnings

from biofuzz import harness
import itk
import nibabel as nib
import nrrd
import numpy as np
from PIL import Image
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
import tifffile

with harness.instrumented_imports("monai"):
    import torch

    from monai.data import ITKReader, MetaTensor, NibabelReader, NrrdReader, NumpyReader, PILReader, PydicomReader, WSIReader
    from monai.data.itk_torch_bridge import itk_image_to_metatensor, metatensor_to_itk_image
    from monai.transforms import LoadImage, LoadImaged

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)
itk.ProcessObject.SetGlobalWarningDisplay(False)

MODES = ["nifti", "dicom", "nrrd", "pil", "numpy", "wsi", "bridge"]
try:  # OpenSlide is a second backend of WSIReader; the tifffile backend runs without it
    import openslide  # noqa: F401

    HAS_OPENSLIDE = True
except Exception:  # noqa: BLE001
    HAS_OPENSLIDE = False
WORK = tempfile.mkdtemp(prefix="fuzz_readers_")
WHY = ("Every pipeline starts by reading an image. A voxel that comes back with another value, or at another place in the "
       "patient, makes every later step wrong with no error.")
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


def check(cond, summary, name, expected=None, got=None):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY)


def geometry(p, nd=3):
    """A RAS affine made of voxel sizes, flips, a permutation of the axes and a translation (no shear)."""
    perm = p.pick([[0, 1, 2], [1, 0, 2], [2, 1, 0], [0, 2, 1], [1, 2, 0]]) if nd == 3 else [0, 1, 2]
    aff = np.zeros((4, 4))
    aff[3, 3] = 1
    for i in range(3):
        aff[perm[i], i] = p.pick([1.0, 0.5, 2.0, 3.0, 0.75]) * (-1 if p.bool() else 1)
        aff[i, 3] = p.pick([0.0, 10.0, -25.5, 100.0])
    return aff


def volume(p, shape, dtype, seed):
    n = int(np.prod(shape))
    top = {"uint8": 200, "int16": 3000, "uint16": 5000, "float32": 1000, "float64": 1000, "int32": 100000}[dtype]
    return (np.random.default_rng(seed).permutation(n) % top).astype(dtype).reshape(shape)


def compare(name, img, want, want_affine, tol=1e-3):
    got = np.asarray(img)
    check(got.shape == want.shape and np.allclose(got, want, atol=tol, rtol=1e-5), f"{name} returns voxels that differ from the file", f"{name}: voxels", want, got)
    if want_affine is not None:
        aff = np.asarray(img.affine)
        check(aff.shape == want_affine.shape and np.allclose(aff, want_affine, atol=1e-3), f"{name} returns an affine that differs from the file's geometry", f"{name}: affine",
              want_affine, aff)


def mode_nifti(p, seed, work):
    rank = p.pick([3, 2, 4])
    shape = [max(p.int(1, 5), 2) for _ in range(rank)]
    dtype = harness.setting("dtype", p.pick(["float32", "int16", "uint8", "float64"]), "float32")
    affine = geometry(p)
    data = volume(p, shape, dtype, seed)
    path = os.path.join(work, "img.nii.gz" if p.bool() else "img.nii")
    canonical = harness.setting("as_closest_canonical", p.bool(), False)
    squeeze = harness.setting("squeeze_non_spatial_dims", p.bool(), False)
    slope = p.pick([None, 2.0, 0.5])
    harness.note("image", f"shape {shape}, dtype {dtype}, values (np.random.default_rng({seed}).permutation(n) % top)")
    harness.note("affine", affine.tolist())
    harness.note("NibabelReader", dict(as_closest_canonical=canonical, squeeze_non_spatial_dims=squeeze, scl_slope=slope))
    image = nib.Nifti1Image(data, affine)
    if slope is not None and dtype == "int16":
        image.header.set_slope_inter(slope, 10.0)
    nib.save(image, path)
    truth = np.asanyarray(nib.load(path).dataobj).astype(np.float64)
    with harness.rejects(strict=True) as r:
        via_nib = LoadImage(reader=NibabelReader(as_closest_canonical=canonical, squeeze_non_spatial_dims=squeeze), image_only=True, dtype=np.float64)(path)
        default = LoadImage(image_only=True, dtype=np.float64)(path)
        via_dict = LoadImaged(keys="img", reader="NibabelReader", dtype=np.float64, ensure_channel_first=p.bool())({"img": path})["img"]
    if r.ok:
        if not canonical:
            want = truth.reshape([s for i, s in enumerate(truth.shape) if i < 3 or s != 1]) if squeeze else truth
            compare("NibabelReader", via_nib, want, affine)
        else:
            want = np.asanyarray(nib.as_closest_canonical(nib.load(path)).dataobj)
            check(np.asarray(via_nib).size == want.size and np.allclose(np.asarray(via_nib).reshape(want.shape), want), "NibabelReader with as_closest_canonical differs from nibabel",
                  "NibabelReader: canonical", want, via_nib)
        compare("LoadImage", default, truth, affine)
        check(np.asarray(via_dict).size == truth.size, "LoadImaged returns a different number of voxels than the file holds", "LoadImaged: size", truth.size, np.asarray(via_dict).size)
    if rank == 2:  # ITK reads a 2-D NIfTI file as a 2-D image with a 3 x 3 affine
        return
    with harness.rejects(strict=True) as r:
        via_itk = LoadImage(reader=ITKReader(), image_only=True, dtype=np.float64)(path)
    if r.ok:
        want = truth if rank == 3 else None
        if want is not None:
            compare("ITKReader", via_itk, want, affine)


def dicom_slice(pixels, position, orientation, spacing, thickness, series, study, number, slope, intercept, bits):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("", {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.PatientName, ds.PatientID = "CT", "Fuzz", "1"
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, study + ".1"
    ds.InstanceNumber, ds.SeriesNumber = number, 1
    ds.ImagePositionPatient = [float(v) for v in position]
    ds.ImageOrientationPatient = [float(v) for v in orientation]
    ds.PixelSpacing = [float(spacing[0]), float(spacing[1])]  # row spacing (between rows), column spacing
    ds.SliceThickness = float(thickness)
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = bits
    ds.HighBit, ds.PixelRepresentation = bits - 1, 1
    ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
    ds.PixelData = pixels.astype(f"<i{bits // 8}").tobytes()
    return ds


def mode_dicom(p, seed, work):
    rows, cols, slices = p.int(2, 6), p.int(2, 6), p.int(1, 5)
    spacing = [p.pick([1.0, 0.5, 2.0, 0.75]), p.pick([1.0, 0.5, 2.0, 1.25])]
    step = p.pick([1.0, 2.5, 0.5]) * (-1 if p.bool() else 1)
    axes = p.pick([[0, 1, 2], [1, 0, 2], [0, 2, 1], [2, 1, 0], [1, 2, 0]])  # axial, swapped, coronal, sagittal ...
    signs = [-1 if p.bool() else 1, -1 if p.bool() else 1]
    row_cos, col_cos = np.eye(3)[axes[0]] * signs[0], np.eye(3)[axes[1]] * signs[1]
    normal = np.cross(row_cos, col_cos)
    origin = np.asarray([p.pick([0.0, -100.0, 12.5]) for _ in range(3)])
    slope, intercept = p.pick([1.0, 2.0, 0.5]), p.pick([0.0, -1024.0, 10.0])
    bits = 16
    order = p.pick(["by position", "reversed"])
    lps_to_ras = harness.setting("affine_lps_to_ras", p.bool(), True)
    swap = harness.setting("swap_ij", p.bool(), True)
    stored = volume(p, (slices, rows, cols), "int16", seed)
    harness.note("series", dict(rows=rows, columns=cols, slices=slices, PixelSpacing=spacing, slice_step=step, row_cosines=row_cos.tolist(), column_cosines=col_cos.tolist(),
                                first_position=origin.tolist(), RescaleSlope=slope, RescaleIntercept=intercept, file_order=order))
    harness.note("readers", dict(affine_lps_to_ras=lps_to_ras, swap_ij=swap))
    folder = os.path.join(work, "series")
    os.makedirs(folder)
    series, study = generate_uid(), generate_uid()
    for k in range(slices):
        name = f"{k if order == 'by position' else slices - 1 - k:03d}.dcm"
        dicom_slice(stored[k], origin + k * step * normal, list(row_cos) + list(col_cos), spacing, abs(step), series, study, k + 1, slope, intercept, bits).save_as(
            os.path.join(folder, name), enforce_file_format=True)
    values = stored.astype(np.float64) * slope + intercept
    # World position (LPS) of pixel (row r, column c) of slice k: position_k + c * column_spacing * row_cosines + r * row_spacing * column_cosines.
    lps = np.eye(4)
    lps[:3, 0], lps[:3, 1], lps[:3, 2], lps[:3, 3] = row_cos * spacing[1], col_cos * spacing[0], normal * step, origin
    target = folder if slices > 1 or p.bool() else os.path.join(folder, "000.dcm")
    single = target != folder
    want = np.transpose(values, (2, 1, 0))  # indexed [column, row, slice], which the affine above describes
    flat = single or slices == 1  # one slice comes back as a 2-D image

    def expect(affine_lps, to_ras):
        return (LPS_TO_RAS @ affine_lps) if to_ras else affine_lps

    def placed(name, img):
        """Each voxel must hold the value of the pixel that the DICOM headers put at its world position.

        Readers may sort the slices, so compare through world positions and not through array indices.
        """
        got, aff = np.asarray(img), np.asarray(img.affine)
        check(got.shape == want.shape, f"{name} returns a DICOM series with the wrong shape", f"{name}: DICOM shape", want.shape, got.shape)
        index = np.stack(np.meshgrid(*[np.arange(n) for n in got.shape], indexing="ij"), -1).reshape(-1, 3)
        world = (aff @ np.c_[index, np.ones(len(index))].T).T
        back = np.rint((np.linalg.inv(expect(lps, lps_to_ras)) @ world.T).T[:, :3]).astype(int)
        inside = ((back >= 0) & (back < np.asarray(want.shape))).all(1)
        check(inside.all() and np.allclose(want[tuple(back.T)], got.reshape(-1), atol=1e-3), f"{name} puts a DICOM voxel at another world position than the DICOM headers give",
              f"{name}: DICOM voxel positions", expected=expect(lps, lps_to_ras), got=aff)

    with harness.rejects(strict=True) as r:
        via_pydicom = LoadImage(reader=PydicomReader(affine_lps_to_ras=lps_to_ras, swap_ij=swap), image_only=True, dtype=np.float64)(target)
    if r.ok:
        if flat or not swap:
            got = np.asarray(via_pydicom)
            ordered = want[:, :, 0] if flat else want
            ordered = ordered if swap else np.swapaxes(ordered, 0, 1)
            if flat or order == "by position":
                check(got.shape == ordered.shape and np.allclose(got, ordered, atol=1e-3), "PydicomReader returns pixels that differ from the DICOM files (after rescale slope and intercept)",
                      "PydicomReader: voxels", ordered, got)
        else:
            placed("PydicomReader", via_pydicom)
    with harness.rejects(strict=True) as r:
        via_itk = LoadImage(reader=ITKReader(affine_lps_to_ras=lps_to_ras), image_only=True, dtype=np.float64)(target)
    if r.ok and not flat:
        placed("ITKReader", via_itk)


def mode_nrrd(p, seed, work):
    shape = [max(p.int(1, 5), 2) for _ in range(3)]
    dtype = p.pick(["float32", "int16", "uint8"])
    data = volume(p, shape, dtype, seed)
    affine = geometry(p)
    space = harness.setting("space", p.pick(["left-posterior-superior", "right-anterior-superior", None]), "left-posterior-superior")
    index_order = harness.setting("index_order", p.pick(["F", "C"]), "F")
    lps_to_ras = harness.setting("affine_lps_to_ras", p.bool(), True)
    as_mha = p.bool()
    harness.note("image", f"shape {shape}, dtype {dtype}")
    harness.note("file geometry (index to world, in the file's space)", affine.tolist())
    harness.note("header and reader", dict(space=space, index_order=index_order, affine_lps_to_ras=lps_to_ras, format="MetaImage" if as_mha else "NRRD"))
    if as_mha:
        # ITK takes an array that is both C- and Fortran-contiguous (any axis of size 1) in Fortran order, so avoid size 1 here.
        shape = [max(2, s) for s in shape]
        data = volume(p, shape, dtype, seed)
        path = os.path.join(work, "img.mha")
        image = itk.image_from_array(np.ascontiguousarray(data.transpose(2, 1, 0)))  # ITK arrays are indexed [z, y, x]
        spacing = np.linalg.norm(affine[:3, :3], axis=0)
        image.SetSpacing([float(v) for v in spacing])
        image.SetOrigin([float(v) for v in affine[:3, 3]])
        image.SetDirection(itk.matrix_from_array(np.ascontiguousarray(affine[:3, :3] / spacing)))
        itk.imwrite(image, path)
        with harness.rejects(strict=True) as r:
            got = LoadImage(reader=ITKReader(affine_lps_to_ras=lps_to_ras), image_only=True, dtype=np.float64)(path)
        if r.ok:
            compare("ITKReader (MetaImage)", got, data.astype(np.float64), LPS_TO_RAS @ affine if lps_to_ras else affine)
        return
    path = os.path.join(work, "img.nrrd")
    header = {"space directions": affine[:3, :3].T.copy(), "space origin": affine[:3, 3].copy()}
    if space:
        header["space"] = space
    nrrd.write(path, data, header, index_order="F")
    in_lps = space != "right-anterior-superior"
    with harness.rejects(strict=True) as r:
        got = LoadImage(reader=NrrdReader(index_order=index_order, affine_lps_to_ras=lps_to_ras, dtype=np.float64), image_only=True, dtype=np.float64)(path)
    if r.ok and index_order == "F":
        compare("NrrdReader", got, data.astype(np.float64), LPS_TO_RAS @ affine if (lps_to_ras and in_lps) else affine)
    elif r.ok:
        check(np.array_equal(np.asarray(got), data.transpose(2, 1, 0)), "NrrdReader with index_order='C' does not return the axes in reverse order", "NrrdReader: C order", got=got.shape)
    if space:
        with harness.rejects(strict=True) as r:
            via_itk = LoadImage(reader=ITKReader(affine_lps_to_ras=True), image_only=True, dtype=np.float64)(path)
        if r.ok:  # ITK converts every NRRD space to LPS, and MONAI then to RAS
            compare("ITKReader (NRRD)", via_itk, data.astype(np.float64), LPS_TO_RAS @ affine if in_lps else affine)


def mode_pil(p, seed, work):
    height, width = p.int(1, 8), p.int(1, 8)
    kind = p.pick(["L", "RGB", "RGBA", "I;16"])
    ext = p.pick(["png", "tif", "bmp"] if kind != "I;16" else ["png", "tif"])
    if kind == "RGBA" and ext == "bmp":
        ext = "png"
    reverse = harness.setting("reverse_indexing", p.bool(), True)
    count = p.int(1, 3)
    converter = p.pick([None, "L"]) if kind in ("RGB", "RGBA") else None
    rng = np.random.default_rng(seed)
    harness.note("image", dict(height=height, width=width, mode=kind, format=ext, files=count, seed=seed))
    harness.note("PILReader", dict(reverse_indexing=reverse, converter=f"convert({converter!r})" if converter else None))
    paths, arrays = [], []
    for i in range(count):
        channels = {"L": (), "RGB": (3,), "RGBA": (4,), "I;16": ()}[kind]
        arr = rng.integers(0, 60000 if kind == "I;16" else 256, (height, width, *channels)).astype(np.uint16 if kind == "I;16" else np.uint8)
        path = os.path.join(work, f"img{i}.{ext}")
        Image.fromarray(arr, mode=kind if kind != "I;16" else None).save(path)
        paths.append(path)
        arrays.append(np.asarray(Image.open(path).convert(converter)) if converter else arr)
    with harness.rejects(strict=True) as r:
        reader = PILReader(reverse_indexing=reverse, converter=(lambda im: im.convert(converter)) if converter else None)
        got = LoadImage(reader=reader, image_only=True, dtype=np.float64)(paths if count > 1 else paths[0])
        default = LoadImage(reader="PILReader", image_only=True, dtype=np.float64, ensure_channel_first=True)(paths[0])
    if not r.ok:
        return
    want = [a.swapaxes(0, 1) if reverse else a for a in arrays]
    # Several files: gray images stack on a new first axis, colour images join along their channel axis.
    want = want[0] if count == 1 else np.stack(want) if want[0].ndim == 2 else np.concatenate(want, axis=-1)
    compare("PILReader", got, want.astype(np.float64), None)
    first = arrays[0] if converter is None else np.asarray(Image.open(paths[0]))
    chan = first.swapaxes(0, 1)
    chan = chan[None] if chan.ndim == 2 else np.moveaxis(chan, -1, 0)
    compare("LoadImage with PILReader, channel first", default, chan.astype(np.float64), None)


def mode_numpy(p, seed, work):
    shape = [max(p.int(1, 5), 2) for _ in range(p.int(1, 4))]
    dtype = p.pick(["float32", "int16", "uint8", "float64"])
    kind = p.pick(["npy", "npz", "npz keys", "several"])
    channel_dim = harness.setting("channel_dim", p.pick([None, 0, -1]), None)
    a, b = volume(p, shape, dtype, seed), volume(p, shape, dtype, seed + 1)
    harness.note("arrays", dict(shape=shape, dtype=dtype, file=kind))
    harness.note("NumpyReader", dict(channel_dim=channel_dim))
    with harness.rejects(strict=True) as r:
        if kind == "npy":
            path = os.path.join(work, "a.npy")
            np.save(path, a)
            got, want = LoadImage(reader=NumpyReader(channel_dim=channel_dim), image_only=True, dtype=None)(path), a
        elif kind == "npz":
            path = os.path.join(work, "a.npz")
            np.savez(path, first=a) if p.bool() else np.savez_compressed(path, first=a)
            got, want = LoadImage(reader=NumpyReader(channel_dim=channel_dim), image_only=True, dtype=None)(path), a
        elif kind == "npz keys":
            path = os.path.join(work, "a.npz")
            np.savez(path, first=a, second=b)
            got, want = LoadImage(reader=NumpyReader(npz_keys=("second", "first")), image_only=True, dtype=None)(path), np.stack([b, a])
        else:
            paths = [os.path.join(work, "a.npy"), os.path.join(work, "b.npy")]
            np.save(paths[0], a)
            np.save(paths[1], b)
            got, want = LoadImage(reader=NumpyReader(), image_only=True, dtype=None)(paths), np.stack([a, b])
        first = LoadImage(image_only=True, ensure_channel_first=True, dtype=None)(path if kind != "several" else paths[0])
    if not r.ok:
        return
    compare("NumpyReader", got, want, None)
    check(np.asarray(first).size == (a.size if kind != "npz keys" else 2 * a.size), "LoadImage returns a different number of values than the NumPy file holds",
          "NumpyReader: default reader", a.size, np.asarray(first).size)
    check(str(np.asarray(got).dtype) == dtype, "LoadImage with dtype=None changes the dtype of a NumPy file", "NumpyReader: dtype", dtype, str(np.asarray(got).dtype))


def mode_wsi(p, seed, work):
    height, width = p.pick([64, 96, 128]), p.pick([64, 96, 160])
    levels = p.int(1, 3)
    tile = p.pick([32, 16, 64])
    mpp = p.pick([0.25, 0.5, None])
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    path = os.path.join(work, "slide.tif")
    pyramid = [base[::2**i, ::2**i] for i in range(levels)]
    with tifffile.TiffWriter(path) as tif:
        extra = dict(resolution=(1e4 / mpp, 1e4 / mpp), resolutionunit="CENTIMETER") if mpp else {}
        tif.write(pyramid[0], tile=(tile, tile), photometric="rgb", **extra)  # one page per level, which the tifffile backend reads as the levels
        for i, lower in enumerate(pyramid[1:], start=1):
            sub = dict(resolution=(1e4 / (mpp * 2**i), 1e4 / (mpp * 2**i)), resolutionunit="CENTIMETER") if mpp else {}
            tif.write(lower, subfiletype=1, tile=(tile, tile), photometric="rgb", **sub)
    level = p.int(0, levels - 1)
    lh, lw = pyramid[level].shape[:2]
    size = (p.int(1, lh), p.int(1, lw))
    location = (p.int(0, height - 1), p.int(0, width - 1))
    channel_dim = harness.setting("channel_dim", p.pick([0, -1]), 0)
    mode = harness.setting("mode", p.pick(["RGB", "RGBA"]), "RGB")
    whole = p.bool()
    backend = harness.setting("backend", p.pick(["tifffile", "openslide"]) if HAS_OPENSLIDE else "tifffile", "tifffile")
    harness.feature("wsi backend", backend)
    harness.note("slide", dict(height=height, width=width, levels=levels, tile=tile, mpp=mpp, seed=seed))
    harness.note("WSIReader", dict(backend=backend, level=level, channel_dim=channel_dim, mode=mode))
    harness.note("region", "whole level" if whole else dict(location=location, size=size))
    with harness.rejects(strict=True) as r:
        reader = WSIReader(backend=backend, level=level, channel_dim=channel_dim, mode=mode)
        wsi = reader.read(path)
        sizes = [tuple(reader.get_size(wsi, i)) for i in range(reader.get_level_count(wsi))]
        ratios = [reader.get_downsample_ratio(wsi, i) for i in range(len(sizes))]
        if whole:
            data, meta = reader.get_data(wsi)
        else:
            data, meta = reader.get_data(wsi, location=location, size=size)
        if mpp:
            found = reader.get_mpp(wsi, level)
    if not r.ok:
        return
    check(sizes == [q.shape[:2] for q in pyramid], "WSIReader reports level sizes that differ from the file", "WSIReader: level sizes", [q.shape[:2] for q in pyramid], sizes)
    check(np.allclose(ratios, [height / q.shape[0] for q in pyramid], rtol=0.05), "WSIReader reports downsample ratios that differ from the file", "WSIReader: downsample ratios",
          [height / q.shape[0] for q in pyramid], ratios)
    if mpp:
        check(np.allclose(found, mpp * 2**level, rtol=0.02), "WSIReader reports a pixel size (mpp) that differs from the file's resolution", "WSIReader: mpp", mpp * 2**level, found)
    got = np.asarray(data)
    got = np.moveaxis(got, 0, -1) if channel_dim == 0 else got
    if whole:
        want = pyramid[level]
    else:
        ratio = height / lh
        top, left = round(location[0] / ratio), round(location[1] / ratio)  # the reader rounds to the nearest pixel
        if backend == "openslide" and (location[0] % ratio or location[1] % ratio):
            # OpenSlide takes the location in pixels of the first level. Between two pixels of the
            # requested level it blends them, so only the shape is known.
            check(got.shape[:2] == size, "WSIReader returns a region of another size than requested", "WSIReader: region size between pixels", size, got.shape)
            return
        if top + size[0] > lh or left + size[1] > lw:
            return  # a region that leaves the level; readers differ on how they fill it
        want = pyramid[level][top : top + size[0], left : left + size[1]]
    check(got.shape[:2] == want.shape[:2] and np.array_equal(got[..., :3], want), "WSIReader returns pixels that are not the requested region of the requested level",
          "WSIReader: region", want, got)
    check(got.shape[-1] == (4 if mode == "RGBA" else 3), "WSIReader returns the wrong number of channels for its mode", "WSIReader: channels", mode, got.shape)


def mode_bridge(p, seed, work):
    shape = [p.int(2, 5) for _ in range(p.pick([3, 2]))]  # the bridge drops trailing axes of size 1
    nd = len(shape)
    data = volume(p, shape, "float32", seed)
    full = geometry(p)
    affine = full if nd == 3 else np.array([[full[0, 0] or 1.0, 0, full[0, 3]], [0, full[1, 1] or 1.0, full[1, 3]], [0, 0, 1]])
    if nd == 2 and (full[0, 0] == 0 or full[1, 1] == 0):
        affine = np.diag([2.0, -0.5, 1.0])
    channels = p.pick([None, 1, 2])
    harness.note("image", dict(shape=shape, channels=channels, affine=affine.tolist()))
    tensor = torch.as_tensor(data if channels is None else np.stack([data + i for i in range(channels)]))
    with harness.rejects(strict=True) as r:
        image = metatensor_to_itk_image(MetaTensor(tensor, affine=torch.as_tensor(affine)), channel_dim=None if channels is None else 0)
        back = itk_image_to_metatensor(image, dtype=np.float32)  # the channel axis is found from the ITK image
    if not r.ok:
        return
    vector = channels is not None and channels > 1
    size = shape + [1] * (3 - nd) if vector else shape  # a vector image is written with three spatial axes
    check(list(itk.size(image)) == size, "metatensor_to_itk_image returns an ITK image of another size", "bridge: ITK size", size, list(itk.size(image)))
    want = (tensor if channels is not None else tensor[None]).reshape([channels or 1] + size)
    check(back.shape == want.shape and torch.allclose(torch.as_tensor(back), want), "itk_image_to_metatensor(metatensor_to_itk_image(x)) does not give back the voxels",
          "bridge: voxels", want, back)
    if not (vector and nd == 2):
        # A new MetaTensor is in RAS space and ITK is in LPS space: the first two world axes change sign.
        lps = np.diag([-1.0, -1.0] + [1.0] * (nd - 1)) @ affine
        check(np.allclose(np.asarray(back.affine), lps, atol=1e-4), "itk_image_to_metatensor(metatensor_to_itk_image(x)) does not give back the affine in LPS space",
              "bridge: affine", lps, np.asarray(back.affine))


def mode_fastmri(p, seed, work):
    """``FastMRIReader`` reads the k-space, the mask and the header fields of a fastMRI HDF5 file."""
    import h5py

    from monai.apps.reconstruction.fastmri_reader import FastMRIReader

    rng = np.random.default_rng(seed)
    multicoil = p.bool()
    slices, coils, height, width = p.int(1, 3), p.int(1, 3), p.int(2, 6), p.int(2, 6)
    shape = (slices, coils, height, width) if multicoil else (slices, height, width)
    kspace = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(p.pick(["complex64", "complex128"]))
    with_mask, with_recon = p.bool(), p.bool()
    mask = (rng.random(width) < 0.5) if with_mask else None
    recon = rng.random((slices, height, width)).astype("float32")
    attrs = {}
    if p.bool():
        attrs["acquisition"] = p.pick(["CORPD_FBK", "CORPDFS_FBK", "AXT2"])
    if p.bool():
        attrs["max"] = float(p.int(1, 9999)) / 1e7
    if p.bool():
        attrs["norm"] = float(p.int(1, 9999)) / 1e4
    if p.bool():
        attrs["patient_id"] = f"patient{p.int(0, 999)}"
    extra = p.bool()
    name = p.pick(["file1000001.h5", "case.h5", "scan.v2.h5"])
    path = os.path.join(work, name)
    with h5py.File(path, "w") as f:
        f.create_dataset("kspace", data=kspace)
        if with_mask:
            f.create_dataset("mask", data=mask)
        if with_recon:
            f.create_dataset("reconstruction_rss", data=recon)
        if extra:
            f.create_dataset("ismrmrd_header", data=np.bytes_(b"<header/>"))
        f.attrs.update(attrs)
    how = p.pick(["reader", "list", "load", "loadd"])
    tail = p.int(0, 7) == 0
    harness.note("settings", dict(kspace=list(shape), dtype=str(kspace.dtype), mask=with_mask, reconstruction=with_recon, attributes=sorted(attrs), other_dataset=extra, file=name, through=how))
    harness.code(f"data, header = FastMRIReader().get_data(FastMRIReader().read({name!r}))  # or LoadImage(reader=FastMRIReader())",
                 imports=["from monai.apps.reconstruction.fastmri_reader import FastMRIReader"])
    reader = FastMRIReader()
    if how in ("reader", "list"):
        data, header = reader.get_data(reader.read([path] if how == "list" else path))
    elif how == "load":
        data, header = LoadImage(reader=FastMRIReader(), image_only=False, dtype=None)(path)
    else:
        out = LoadImaged("kspace", reader=FastMRIReader(), image_only=False, dtype=None)({"kspace": path})
        data, header = out["kspace"], out["kspace_meta_dict"]
    got = np.asarray(data)
    check(got.shape == kspace.shape and np.allclose(got, kspace), "FastMRIReader returns another k-space than the file holds", "fastmri: k-space", kspace, got)
    want_mask = mask.astype(bool).reshape(1, 1, width, 1) if with_mask else np.zeros(shape)
    got_mask = np.asarray(header["mask"])
    check(got_mask.shape == want_mask.shape and np.array_equal(got_mask.astype(bool), want_mask.astype(bool)),
          "FastMRIReader does not return the sampling mask of the file along the width axis, or zeros of the k-space shape for a file without mask", "fastmri: mask",
          dict(shape=list(want_mask.shape), mask=want_mask.ravel()[:8].tolist()), dict(shape=list(got_mask.shape), mask=got_mask.ravel()[:8].tolist()))
    check(str(header["filename"]) == name, "FastMRIReader does not report the name of the file", "fastmri: file name", name, str(header["filename"]))
    for key, value in attrs.items():
        ok = key in header and (str(header[key]) == value if isinstance(value, str) else abs(float(header[key]) - value) < 1e-12)
        check(ok, f"FastMRIReader loses or changes the header field {key!r}", "fastmri: header fields", {key: value}, {key: header.get(key)})
    if with_recon:
        check(np.allclose(np.asarray(header["reconstruction_rss"]), recon), "FastMRIReader returns another reference reconstruction than the file holds", "fastmri: reconstruction", recon,
              np.asarray(header["reconstruction_rss"]))
    known = {"kspace", "mask", "filename", "reconstruction_rss", "acquisition", "max", "norm", "patient_id"}
    foreign = sorted(k for k in header if k not in known and how in ("reader", "list"))
    check(not foreign, "FastMRIReader puts fields into the header that are not fastMRI fields", "fastmri: header keys", sorted(known), foreign)
    if tail:  # a known finding that fires for every file, so only some inputs ask for it
        harness.check(reader.verify_suffix(path), "FastMRIReader.verify_suffix refuses every .h5 file", check="fastmri: suffix", expected=True, got=reader.verify_suffix(path),
                      priority=harness.LOW, why="The reader lists its suffix as '.h5', but the comparison takes suffixes without the dot. The reader works only when it is named explicitly.")


def mode_dicom_seg(p, seed, work):
    """A DICOM segmentation file: one frame per slice and segment, read into one channel per segment."""
    from pydicom.dataset import Dataset
    from pydicom.uid import SegmentationStorage

    rows, cols, slices, classes = p.int(2, 5), p.int(2, 5), p.int(1, 4), p.int(1, 3)
    rng = np.random.default_rng(seed)
    masks = rng.integers(0, 2, (classes, slices, rows, cols)).astype(np.uint8)
    names = ["liver", "tumor", "vessel"][:classes]
    order = p.pick(["by segment", "by slice"])
    described = p.bool()
    spacing = [p.pick([1.0, 0.5, 2.0]), p.pick([1.0, 0.75, 2.5])]
    step = p.pick([1.0, 2.5])
    damage = p.pick(["none", "none", "none", "no frame groups", "no segment of a frame"])
    pairs = [(c, k) for c in range(classes) for k in range(slices)] if order == "by segment" else [(c, k) for k in range(slices) for c in range(classes)]
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SegmentationStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("", {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = SegmentationStorage, meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.PatientName, ds.PatientID = "SEG", "Fuzz", "1"
    ds.StudyInstanceUID, ds.SeriesInstanceUID = generate_uid(), generate_uid()
    ds.Rows, ds.Columns, ds.NumberOfFrames = rows, cols, len(pairs)
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit, ds.PixelRepresentation = 7, 0
    ds.SegmentationType = "FRACTIONAL"
    segments = []
    for c, name in enumerate(names):
        item = Dataset()
        item.SegmentNumber, item.SegmentLabel = c + 1, name
        if described:
            item.SegmentDescription = "about " + name
        segments.append(item)
    ds.SegmentSequence = segments
    groups = []
    for c, k in pairs:
        group, ident, place = Dataset(), Dataset(), Dataset()
        ident.ReferencedSegmentNumber = c + 1
        if not (damage == "no segment of a frame" and (c, k) == pairs[-1]):
            group.SegmentIdentificationSequence = [ident]
        place.ImagePositionPatient = [0.0, 0.0, float(k * step)]
        group.PlanePositionSequence = [place]
        groups.append(group)
    if damage != "no frame groups":
        ds.PerFrameFunctionalGroupsSequence = groups
    shared, orient, measure = Dataset(), Dataset(), Dataset()
    orient.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    measure.PixelSpacing, measure.SliceThickness = spacing, float(step)
    shared.PlaneOrientationSequence, shared.PixelMeasuresSequence = [orient], [measure]
    ds.SharedFunctionalGroupsSequence = [shared]
    ds.PixelData = np.stack([masks[c, k] for c, k in pairs]).tobytes()
    path = os.path.join(work, "seg.dcm")
    ds.save_as(path, enforce_file_format=True)
    labels = [("about " + n) if described else n for n in names]
    swap = harness.setting("swap_ij", p.bool(), True)
    mapping = None
    if p.bool():
        mapping = {label: classes - 1 - i for i, label in enumerate(labels)}  # the caller asks for the channels in reverse order
    harness.note("segmentation", dict(rows=rows, columns=cols, slices=slices, segments=labels, frame_order=order, swap_ij=swap, label_dict=mapping, damage=damage))
    harness.code(f"img = LoadImage(reader=PydicomReader(swap_ij={swap}, label_dict={mapping!r}), image_only=True)('seg.dcm')")
    with harness.rejects(NotImplementedError) as r:
        img = LoadImage(reader=PydicomReader(swap_ij=swap, label_dict=dict(mapping) if mapping else None), image_only=True)(path)
    if damage != "none":
        check(not r.ok, "PydicomReader reads a segmentation file that lacks the frame descriptions it needs", "PydicomReader: damaged segmentation refused", "NotImplementedError", "an image")
        return
    if not r.ok:
        check(False, "PydicomReader refuses a valid DICOM segmentation file", "PydicomReader: segmentation is read", "an image", repr(r.error)[:200])
        return
    got = np.asarray(img)
    want = np.zeros((rows, cols, slices, classes), dtype=np.uint8)
    for c in range(classes):
        channel = c if mapping is None else mapping[labels[c]]
        want[..., channel] = np.transpose(masks[c], (1, 2, 0))
    if swap:
        want = np.swapaxes(want, 0, 1)
    check(got.shape == want.shape, "PydicomReader returns a segmentation with another shape than rows, columns, slices and segments", "PydicomReader: segmentation shape", want.shape, got.shape)
    if got.shape != want.shape:
        return
    check(np.array_equal(got, want), "PydicomReader puts the frames of a segment into the wrong channel or slice", "PydicomReader: segmentation voxels", want.tolist(), got.tolist())
    stored = img.meta.get("labels")
    expected = mapping if mapping is not None else {label: i for i, label in enumerate(labels)}
    check(dict(stored or {}) == expected, "PydicomReader reports other channel numbers for the segments than it used", "PydicomReader: segmentation labels", expected, stored)


MODES.append("dicom_seg")
MODES.append("fastmri")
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
        for k in range(8):
            out.append(bytes([(7 * i + 13 * j + 31 * k + j * k) % 256 for j in range(120)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
