#!/usr/bin/env python3
"""Fuzz ``PydicomReader`` with DICOM segmentations that leave out empty frames, and with palette images.

Programs such as highdicom store a frame of a segment only for the slices that the segment covers, so two organs have
frames at other positions. Each marked voxel must be at the position in the patient that its frame gives. A palette
image holds numbers of colors, and the file holds the table of the colors.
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
TMP = tempfile.mkdtemp(prefix="monai-segments-")
IMPORTS = ["import numpy as np", "import pydicom", "from pydicom.dataset import Dataset", "from monai.data import PydicomReader", "from monai.transforms import LoadImage"]
LAYOUTS = ["same slices", "other slices", "palette"]
START = '''
def item(**tags):
    data = Dataset()
    for tag, value in tags.items():
        setattr(data, tag, value)
    return data

def write(name, pixels, uid, **tags):
    meta = pydicom.dataset.FileMetaDataset()
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID, meta.TransferSyntaxUID = uid, "1.2.3", pydicom.uid.ExplicitVRLittleEndian
    file = pydicom.dataset.FileDataset(name, {}, file_meta=meta, preamble=bytes(128))
    tags = dict(SOPClassUID=uid, SOPInstanceUID="1.2.3", StudyInstanceUID="1.2.4", SeriesInstanceUID="1.2.5", InstanceNumber=1, SamplesPerPixel=1, PixelRepresentation=0,
                BitsAllocated=8, BitsStored=8, HighBit=7, Rows=pixels.shape[-2], Columns=pixels.shape[-1], PixelData=pixels.tobytes(), **tags)
    for tag, value in tags.items():
        setattr(file, tag, value)
    file.save_as(name, enforce_file_format=True)
'''


def segments(p, layout):
    rows, columns = p.int(4, 8), p.int(4, 8)
    spacing, step, origin = [p.pick([0.5, 1.0, 2.0]), p.pick([0.75, 1.0, 2.5])], p.pick([1.0, 3.0]), [p.int(-90, 90) for _ in range(3)]
    first = p.int(2, 4)
    liver = range(0, first)
    # The second organ covers the same slices, or as many slices from another start, without a gap to the first organ.
    start = 0 if layout == "same slices" else p.int(1, first)
    spleen = range(start, start + first)
    marks = [(p.int(0, rows - 1), p.int(0, columns - 1)) for _ in range(2)]
    frames = [(0, k) for k in liver] + [(1, k) for k in spleen]
    lines = [
        START, f"frames = {frames!r}  # segment and slice of each frame, without the empty frames",
        f"masks = np.zeros(({len(frames)}, {rows}, {columns}), np.uint8)", f"for i, (segment, _) in enumerate(frames):\n    masks[i][{marks!r}[segment]] = 1  # one marked pixel",
        f"groups = [item(SegmentIdentificationSequence=[item(ReferencedSegmentNumber=segment + 1)], PlanePositionSequence=[item(ImagePositionPatient=[{origin[0]}, {origin[1]}, {origin[2]} + k * {step}])]) for segment, k in frames]",
        f"shared = item(PlaneOrientationSequence=[item(ImageOrientationPatient=[1, 0, 0, 0, 1, 0])], PixelMeasuresSequence=[item(PixelSpacing={spacing}, SliceThickness={step})])",
        "write('seg.dcm', masks, '1.2.840.10008.5.1.4.1.1.66.4', Modality='SEG', PhotometricInterpretation='MONOCHROME2', NumberOfFrames=len(frames), SegmentationType='FRACTIONAL',\n"
        "      SegmentSequence=[item(SegmentNumber=1, SegmentLabel='liver'), item(SegmentNumber=2, SegmentLabel='spleen')], PerFrameFunctionalGroupsSequence=groups, SharedFunctionalGroupsSequence=[shared])",
        "image = LoadImage(reader=PydicomReader(), image_only=True)('seg.dcm')",
        "marked = [np.argwhere(np.asarray(image[..., channel]) > 0) for channel in range(2)]",
        "found = [sorted((np.asarray(image.affine) @ [*voxel, 1])[:3].round(3).tolist() for voxel in voxels) for voxels in marked]",
    ]
    want = [sorted([-(origin[0] + c * spacing[1]), -(origin[1] + r * spacing[0]), origin[2] + k * step] for k in slices) for (r, c), slices in zip(marks, (liver, spleen))]
    want = [[[round(float(v), 3) for v in place] for place in organ] for organ in want]
    lines.append(f"expected = {want!r}  # positions of the liver and of the spleen in the patient, in RAS")
    return lines, want


def palette(p):
    rows, columns, seed = p.int(4, 9), p.int(4, 9), p.int(0, 999)
    lines = [
        START, f"rng = np.random.default_rng({seed})", f"numbers = rng.integers(0, 256, ({rows}, {columns})).astype(np.uint8)", "colors = rng.integers(0, 256, (256, 3)).astype(np.uint16)  # red, green and blue of each number",
        "tables = {f'{name}PaletteColorLookupTableData': (colors[:, i] * 257).astype(np.uint16).tobytes() for i, name in enumerate(['Red', 'Green', 'Blue'])}",
        "sizes = {f'{name}PaletteColorLookupTableDescriptor': [256, 0, 16] for name in ['Red', 'Green', 'Blue']}",
        "write('palette.dcm', numbers, '1.2.840.10008.5.1.4.1.1.6.1', Modality='US', PhotometricInterpretation='PALETTE COLOR', **sizes, **tables)",
        "image = LoadImage(reader=PydicomReader(), image_only=True)('palette.dcm')",
        "found = tuple(image.shape)", f"expected = ({columns}, {rows}, 3)  # three colors for each pixel, as ITKReader gives",
    ]
    return lines, (columns, rows, 3)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    layout = p.pick(LAYOUTS)
    lines, want = palette(p) if layout == "palette" else segments(p, layout)
    if layout == "palette":
        summary, why, priority = "PydicomReader returns the numbers of a palette image instead of its colors", "The numbers have no order, so a network sees a random gray image. ITKReader returns the colors.", harness.MID
    else:
        summary, why, priority = "PydicomReader puts the slices of a segment at wrong positions when another segment covers other slices", "Most programs leave out the empty frames of a segment, so this is the usual case. The organs move without a warning. With other numbers of slices, the reader fails.", harness.HIGH
    harness.feature("dicom segments", layout)
    harness.code(*lines, imports=IMPORTS)
    space = {"np": np, "pydicom": pydicom, "Dataset": pydicom.dataset.Dataset, "PydicomReader": PydicomReader, "LoadImage": LoadImage}
    work = os.path.join(TMP, "work")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    here = os.getcwd()
    os.chdir(work)
    try:
        exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    except Exception as e:  # noqa: BLE001 -- the file is valid, so any error is a finding
        harness.check(False, summary, check=f"dicom segments: {layout}", expected=want, got=repr(e)[:200], why=why, priority=priority)
    finally:
        os.chdir(here)
    found = space["found"]
    same = found == want if layout == "palette" else [len(f) for f in found] == [len(w) for w in want] and all(np.allclose(f, w, atol=2e-3) for f, w in zip(found, want))
    harness.check(same, summary, check=f"dicom segments: {layout}", expected=want, got=found, why=why, priority=priority)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(LAYOUTS), per=10))
