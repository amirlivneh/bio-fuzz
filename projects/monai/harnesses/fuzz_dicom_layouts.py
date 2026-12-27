#!/usr/bin/env python3
"""Fuzz ``PydicomReader`` with DICOM files other than gray CT and MR slices.

Ultrasound, endoscopy and skin images are DICOM files with three colors per pixel. A radiotherapy dose (RTDOSE) is one
file with all its frames, and it holds the pixel spacing, position and orientation that ``PydicomReader`` asks for. The
colors must become channels, as they do with ``ITKReader``, and each dose value must be at the position in the patient
that the file gives.
"""

import logging
import os
import shutil
import tempfile
import warnings

from biofuzz import harness
import numpy as np
import pydicom

with harness.instrumented_imports("monai"):
    from monai.data import PydicomReader
    from monai.transforms import LoadImage

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
TMP = tempfile.mkdtemp(prefix="monai-dicom-")
IMPORTS = ["import os", "import numpy as np", "import pydicom", "from monai.data import PydicomReader", "from monai.transforms import LoadImage"]
LAYOUTS = ["gray slice", "color slice", "color series", "dose"]
KINDS = {"gray slice": ("1.2.840.10008.5.1.4.1.1.2", "CT"), "color slice": ("1.2.840.10008.5.1.4.1.1.6.1", "US"), "color series": ("1.2.840.10008.5.1.4.1.1.6.1", "US"), "dose": ("1.2.840.10008.5.1.4.1.1.481.2", "RTDOSE")}
WRITE = '''
def write(name, pixels, number, position, **more):
    meta = pydicom.dataset.FileMetaDataset()
    meta.MediaStorageSOPClassUID = "{uid}"
    meta.MediaStorageSOPInstanceUID = f"1.2.3.{{number}}"
    meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    file = pydicom.dataset.FileDataset(name, {{}}, file_meta=meta, preamble=bytes(128))
    bits = 8 * pixels.dtype.itemsize
    tags = dict(SOPClassUID=meta.MediaStorageSOPClassUID, SOPInstanceUID=meta.MediaStorageSOPInstanceUID, Modality="{modality}",
                StudyInstanceUID="1.2.4", SeriesInstanceUID="1.2.5", InstanceNumber=number, SamplesPerPixel=1, PhotometricInterpretation="MONOCHROME2",
                PixelRepresentation=0, BitsAllocated=bits, BitsStored=bits, HighBit=bits - 1, PixelSpacing={spacing},
                ImageOrientationPatient=[1, 0, 0, 0, 1, 0], ImagePositionPatient=position, PixelData=pixels.tobytes())
    for tag, value in {{**tags, **more}}.items():
        setattr(file, tag, value)
    file.save_as(name, enforce_file_format=True)
'''


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    layout = p.pick(LAYOUTS)
    rows, columns, slices, seed = p.int(5, 12), p.int(5, 12), p.int(4, 8), p.int(0, 999)
    spacing, step, origin = [p.pick([0.5, 1.0, 2.5]), p.pick([0.5, 1.5, 2.0])], p.pick([1.0, 3.0]), [p.int(-90, 90) for _ in range(3)]
    swap = p.pick([True, True, False])
    uid, modality = KINDS[layout]
    lines = [WRITE.format(uid=uid, modality=modality, spacing=spacing)]
    color = "SamplesPerPixel=3, PhotometricInterpretation='RGB', PlanarConfiguration=0"
    rng = f"np.random.default_rng({seed})"
    if layout == "gray slice":
        lines += [f"pixels = {rng}.integers(0, 4000, {(rows, columns)}).astype(np.uint16)", f"write('image.dcm', pixels, 1, {origin}, Rows={rows}, Columns={columns})"]
    elif layout == "color slice":
        lines += [f"pixels = {rng}.integers(0, 256, {(rows, columns, 3)}).astype(np.uint8)", f"write('image.dcm', pixels, 1, {origin}, Rows={rows}, Columns={columns}, {color})"]
    elif layout == "color series":
        lines += [
            f"pixels = {rng}.integers(0, 256, {(slices, rows, columns, 3)}).astype(np.uint8)\nos.makedirs('series')",
            f"for i in range({slices}):\n    write(f'series/{{i}}.dcm', pixels[i], i + 1, [{origin[0]}, {origin[1]}, {origin[2]} + i * {step}], Rows={rows}, Columns={columns}, {color})",
        ]
    else:
        lines += [
            f"dose = {rng}.permutation({slices * rows * columns}).reshape({slices}, {rows}, {columns}).astype(np.uint32)  # frames, rows, columns",
            f"write('image.dcm', dose, 1, {origin}, Rows={rows}, Columns={columns}, NumberOfFrames={slices}, FrameIncrementPointer=0x3004000C,\n"
            f"      GridFrameOffsetVector=[i * {step} for i in range({slices})], DoseUnits='GY', DoseType='PHYSICAL', DoseSummationType='PLAN', DoseGridScaling=0.001)",
        ]
    lines.append(f"image = LoadImage(reader=PydicomReader(swap_ij={swap}), image_only=True, ensure_channel_first=True)({'series' if layout == 'color series' else 'image.dcm'!r})")
    if layout == "dose":
        frame, row, column = slices - 1, p.int(1, rows - 1), p.int(1, columns - 1)
        lines += [
            f"index = np.argwhere(np.asarray(image[0]) == dose[{frame}, {row}, {column}])[0]  # where the dose of this frame, row and column is",
            "found = np.asarray(image.affine) @ [*index, 1]",
            f"expected = [-({origin[0]} + {column} * {spacing[1]}), -({origin[1]} + {row} * {spacing[0]}), {origin[2]} + {frame} * {step}, 1]  # MONAI uses RAS",
        ]
    else:
        # The last axis of the file holds the colors, and swap_ij puts the columns first.
        order = {("gray slice", True): "pixels.T[None]", ("gray slice", False): "pixels[None]", ("color slice", True): "pixels.transpose(2, 1, 0)", ("color slice", False): "pixels.transpose(2, 0, 1)",
                 ("color series", True): "pixels.transpose(3, 2, 1, 0)", ("color series", False): "pixels.transpose(3, 1, 2, 0)"}[layout, swap]
        lines += [f"expected = {order}  # channels first", "found = np.asarray(image)"]
    work = os.path.join(TMP, "work")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    harness.feature("dicom layouts", layout, swap)
    harness.code(*lines, imports=IMPORTS)
    space = {"os": os, "np": np, "pydicom": pydicom, "PydicomReader": PydicomReader, "LoadImage": LoadImage}
    here = os.getcwd()
    os.chdir(work)
    try:
        exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    finally:
        os.chdir(here)
    found, expected = space["found"], space["expected"]
    if layout == "dose":
        harness.check(np.allclose(found, expected, atol=1e-3), "PydicomReader puts the values of a radiotherapy dose file at wrong positions in the patient", check="dicom layouts: dose position", expected=[float(v) for v in expected],
                      got=found.tolist(), why="A dose that does not line up with the CT gives a wrong dose for the tumor and the organs. There is no warning.", priority=harness.HIGH)
        return
    name = "gray slice" if layout == "gray slice" else "color channels"
    harness.check(found.shape == expected.shape, "PydicomReader loads the colors of a DICOM image as a spatial axis" if name != "gray slice" else "PydicomReader returns a slice with the wrong shape", check=f"dicom layouts: {name}",
                  expected=expected.shape, got=found.shape, why="Ultrasound and skin images are in color. A network gets one channel and an extra axis, while ITKReader gives three channels.", priority=harness.MID)
    harness.check(np.array_equal(found, expected), f"PydicomReader returns other pixels than the file holds ({layout})", check=f"dicom layouts: {name} pixels", expected=expected.tolist(), got=found.tolist(), why="The pixels are the image.", priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(LAYOUTS), per=8))
