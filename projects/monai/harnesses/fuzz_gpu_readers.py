#!/usr/bin/env python3
"""Fuzz ``to_gpu=True`` of ``NibabelReader`` and ``PydicomReader``: the same image as without it.

With this option, the readers take the bytes of the image from the file with KvikIO and decode them with CuPy. A runner has no
graphics card, so small stand-ins replace the two libraries: NumPy for CuPy, which has the same functions, and a class that
reads the bytes of a file for ``kvikio.CuFile``. The decoding is MONAI's own code. Each input writes one file and reads it in both ways:

1. ``nifti``: plain and compressed files of several number types.
2. ``scaled nifti``: files with a scale factor and an offset (``scl_slope`` and ``scl_inter``).
3. ``canonical nifti``: ``as_closest_canonical=True``, for images that need a new orientation and for others.
4. ``dicom``: one or several frames, with and without ``RescaleSlope`` and ``RescaleIntercept``.
5. ``compressed dicom``: pixel data with RLE compression. A clear refusal is fine.
6. ``color dicom``: three samples per pixel.
"""

import tempfile
import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.data.image_reader as readers

warnings.filterwarnings("ignore")
IMPORTS = ["import tempfile", "import types", "import nibabel as nib", "import numpy as np", "import monai.data.image_reader as readers"]
DICOM_IMPORTS = ["from pydicom.dataset import Dataset, FileMetaDataset", "from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, RLELossless, generate_uid"]
STAND_INS = '''# Stand-ins, so that the script needs no graphics card: NumPy for CuPy, and plain file reading for KvikIO.
class CuFile:
    def __init__(self, name, mode="r"):
        self.file = open(name, mode + "b")
    def read(self, buffer, size=None, file_offset=0):
        self.file.seek(file_offset)
        found = self.file.read(buffer.nbytes if size is None else size)
        buffer.view(np.uint8).reshape(-1)[:len(found)] = np.frombuffer(found, np.uint8)
    def write(self, buffer):
        self.file.write(buffer.tobytes())
    def close(self):
        self.file.close()
    def __enter__(self):
        return self
    def __exit__(self, *_):
        self.close()
readers.cp = types.SimpleNamespace(**{k: getattr(np, k) for k in dir(np) if not k.startswith("_")}, asnumpy=np.asarray)
readers.kvikio = types.SimpleNamespace(CuFile=CuFile)
readers.has_cp = readers.has_kvikio = True'''
MODES = ["nifti", "scaled nifti", "canonical nifti", "dicom", "compressed dicom", "color dicom"]
WHY = {
    "scaled nifti": "_get_array_data returns the stored numbers and never applies the scale and the offset of the file. A CT image then has other values than Hounsfield units, without a warning.",
    "canonical nifti": "nibabel gives the reoriented image as an array in memory, which has no position in the file. The option as_closest_canonical therefore stops every image that needs a new orientation.",
    "compressed dicom": "_get_array_data_from_gpu takes the compressed bytes as pixels and does not look at the transfer syntax of the file. The image is noise, without a warning.",
    "color dicom": "_get_array_data_from_gpu counts the samples per pixel in the size but not in the shape, so color images such as ultrasound cannot be loaded.",
}


def nifti(p, mode):
    kind = p.pick(["int16", "uint8", "int32", "float32"])
    slope = (p.pick([0.5, 2.0, 0.1]), p.pick([0.0, -1024.0, 10.0])) if mode == "scaled nifti" else (1, 0)
    signs = [p.pick([1, -1]) for _ in range(3)] if mode == "canonical nifti" else [1, 1, 1]
    return "NibabelReader", [
        f"image = nib.Nifti1Image(random.integers(0, 200, {tuple(p.int(1, 9) for _ in range(3))}).astype('{kind}'), np.diag({[*signs, 1]}))",
        f"image.header.set_slope_inter{slope}", f"file = folder + '/image.{p.pick(['nii', 'nii.gz'])}'", "nib.save(image, file)",
    ], ", as_closest_canonical=True" if mode == "canonical nifti" else ""


def dicom(p, mode):
    color = mode == "color dicom"
    kind = "uint8" if color else p.pick(["int16", "uint16", "uint8"])
    frames = p.int(2, 4) if mode == "dicom" and p.bool() else 1
    size = p.pick([(12, 9), (240, 230), (400, 300)])  # MONAI leaves values above 100 KB in the file
    shape = (*((frames,) if frames > 1 else ()), *size, *((3,) if color else ()))
    lines = [
        f"pixels = random.integers(0, 200, {shape}).astype('{kind}')", "ds = Dataset()", "ds.file_meta = FileMetaDataset()", "ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian",
        "ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, generate_uid()", "ds.file_meta.MediaStorageSOPClassUID, ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPClassUID, ds.SOPInstanceUID",
        f"ds.Rows, ds.Columns, ds.NumberOfFrames, ds.SamplesPerPixel = {size[0]}, {size[1]}, {frames}, {3 if color else 1}",
        f"ds.BitsAllocated = ds.BitsStored = 8 * pixels.itemsize\nds.HighBit, ds.PixelRepresentation = ds.BitsStored - 1, {int(kind == 'int16')}",
        f"ds.PhotometricInterpretation = '{'RGB' if color else 'MONOCHROME2'}'", *(["ds.PlanarConfiguration = 0"] if color else []),
        "ds.PixelSpacing, ds.ImagePositionPatient, ds.ImageOrientationPatient = [1, 1], [0, 0, 0], [1, 0, 0, 0, 1, 0]",
        *([f"ds.RescaleSlope, ds.RescaleIntercept = {p.pick([1, 2, 0.5])}, {p.pick([0, -1024])}"] if p.bool() else []), "ds.PixelData = pixels.tobytes()",
        *(["ds.compress(RLELossless, encoding_plugin='pydicom')"] if mode == "compressed dicom" else []), "file = folder + '/image.dcm'", "ds.save_as(file, enforce_file_format=True)",
    ]
    return "PydicomReader", lines, ""


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    seed = p.int(0, 9999)
    reader, lines, option = (nifti if "nifti" in mode else dicom)(p, mode)
    harness.feature("gpu readers", mode, len(lines), option)
    lines = [
        f"random = np.random.default_rng({seed})", "folder = tempfile.mkdtemp()", *lines,
        "def load(**options):", f"    reader = readers.{reader}(**options{option})", "    return np.asarray(reader.get_data(reader.read(file))[0], dtype=float)",
        "expected = load()", "try:", "    found = load(to_gpu=True)", "except (AttributeError, NotImplementedError, TypeError, ValueError) as error:", "    found = f'{type(error).__name__}: {error}'",
        "print('found', found)", "print('expected', expected)",
    ]
    imports = IMPORTS + (DICOM_IMPORTS if "dicom" in mode else [])
    harness.code(STAND_INS, *lines, imports=imports)
    space = {}
    saved = {k: getattr(readers, k) for k in ("cp", "kvikio", "has_cp", "has_kvikio")}
    try:
        with tempfile.TemporaryDirectory() as folder:
            exec("\n".join(imports), space)  # noqa: S102 -- source from the lines above
            space["tempfile"] = type("T", (), {"mkdtemp": staticmethod(lambda: folder)})
            exec("\n".join([STAND_INS, *lines]), space)  # noqa: S102
    finally:
        for key, value in saved.items():
            setattr(readers, key, value)
    found, expected = space["found"], space["expected"]
    refused = isinstance(found, str)
    if refused and mode == "compressed dicom":
        return
    same = not refused and found.shape == expected.shape and np.allclose(found, expected, rtol=1e-4, atol=1e-3)
    harness.check(
        same, f"{reader} with to_gpu=True gives another image than without it ({mode})", check=f"gpu readers: {mode}", expected=str(expected.ravel()[:6]), got=found if refused else str(found.ravel()[:6]),
        why=WHY.get(mode, "The option only promises faster loading, so the image has to stay the same."), priority=harness.HIGH if mode in ("scaled nifti", "compressed dicom") else harness.MID,
    )


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
