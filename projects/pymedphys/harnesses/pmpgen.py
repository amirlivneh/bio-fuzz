"""Shared by the PyMedPhys harnesses: realistic dose grids, DICOM datasets and comparisons, with the code that builds them.

The bulk of the data (dose values, positions of leaves) comes from a random generator whose seed the fuzzer draws, so an
input that runs out of bytes still gives an ordinary treatment. The fuzzer draws the choices: sizes, spacings,
orientations and settings.
"""

from __future__ import annotations

import importlib
import inspect
import io
import os
import sys
import warnings

import numpy as np
import pydicom

from biofuzz import harness

warnings.filterwarnings("ignore")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def compiled_kernels() -> None:
    """Load PyMedPhys's Numba loops without Atheris, so that they stay compiled. Call after ``instrumented_imports``.

    Numba cannot compile the bytecode that Atheris rewrites, and gamma is far too slow with loops in plain Python. The
    ``interpolation`` target runs the same loops as Python, so they are fuzzed and measured there.
    """
    importlib.reload(sys.modules["pymedphys._interp.interp"])


# ----------------------------------------------------------------------- comparisons and code


def text(values) -> str:
    """An array as code: nested lists of short numbers"""
    return repr(np.asarray(values).tolist())


def close(got, want, rtol: float = 1e-9, atol: float = 1e-9) -> bool:
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    return got.shape == want.shape and bool(np.allclose(got, want, rtol=rtol, atol=atol, equal_nan=True))


def equal(got, want, summary: str, check: str, why: str, rtol: float = 1e-9, atol: float = 1e-9) -> None:
    harness.check(close(got, want, rtol, atol), summary, check=check, expected=want, got=got, why=why)


def exact(got, want, summary: str, check: str, why: str) -> None:
    harness.check(got == want, summary, check=check, expected=want, got=got, why=why)


# ----------------------------------------------------------------------- dose


def axis(p, gen, low: int, high: int) -> np.ndarray:
    """Evenly spaced positions in mm, off the origin, as a planning system exports them"""
    spacing = p.pick([1.0, 1.25, 2.0, 2.5, 3.0, 5.0])
    start = round(float(gen.integers(-1500, 1500)) / 10, 1)
    return np.round(start + spacing * np.arange(p.int(low, high)), 4)


class Beam:
    """A smooth dose distribution: a few broad peaks on a low background, in Gy"""

    def __init__(self, gen, axes, peaks: int = 2):
        self.background = float(gen.uniform(0.02, 0.2))
        self.peaks = []
        for _ in range(peaks):
            center = [float(gen.uniform(a[0], a[-1])) for a in axes]
            width = [float(max(4.0, gen.uniform(0.3, 1.0) * abs(a[-1] - a[0]))) for a in axes]
            self.peaks.append((float(gen.uniform(0.5, 2.0)), center, width))

    def __call__(self, axes, shift=0.0) -> np.ndarray:
        mesh = np.meshgrid(*axes, indexing="ij")
        out = np.full(mesh[0].shape, self.background)
        for height, center, width in self.peaks:
            out += height * np.exp(-sum(((m - c - shift) / w) ** 2 for m, c, w in zip(mesh, center, width)))
        return out


def linear_sample(axes, values, points) -> np.ndarray:
    """Multilinear interpolation from its definition, for ``points`` of shape (n, dimensions) inside the grid"""
    import itertools

    points = np.asarray(points, dtype=float)
    low, share = [], []
    for d, a in enumerate(axes):
        if len(a) == 1:
            low.append(np.zeros(len(points), dtype=int))
            share.append(np.zeros(len(points)))
            continue
        i = np.clip(np.searchsorted(a, points[:, d], side="right") - 1, 0, len(a) - 2)
        low.append(i)
        share.append((points[:, d] - a[i]) / (a[i + 1] - a[i]))
    out = np.zeros(len(points))
    for corner in itertools.product((0, 1), repeat=len(axes)):
        weight = np.ones(len(points))
        index = []
        for d, side in enumerate(corner):
            weight = weight * (share[d] if side else 1 - share[d])
            index.append(np.minimum(low[d] + side, len(axes[d]) - 1))
        out += np.where(weight == 0, 0.0, weight * values[tuple(index)])
    return out


# ----------------------------------------------------------------------- DICOM


def source(function) -> str:
    """The text of a helper, for a reproducer that stands alone"""
    return inspect.getsource(function).rstrip()


ORIENTATIONS = {  # Image Orientation (Patient) of the eight positions, from DICOM PS3.3 C.7.6.1.1.1 and C.7.3.1.1.2
    "HFS": [1, 0, 0, 0, 1, 0], "HFP": [-1, 0, 0, 0, -1, 0], "FFS": [-1, 0, 0, 0, 1, 0], "FFP": [1, 0, 0, 0, -1, 0],
    "HFDL": [0, -1, 0, 1, 0, 0], "HFDR": [0, 1, 0, -1, 0, 0], "FFDL": [0, 1, 0, 1, 0, 0], "FFDR": [0, -1, 0, -1, 0, 0],
}


IMPORTS_DICOM = ["import numpy as np", "import pydicom", "import pymedphys"]


def item(**elements):
    """A DICOM dataset, or an item of a sequence, from keywords"""
    out = pydicom.Dataset()
    for keyword, value in elements.items():
        setattr(out, keyword, value)
    return out


def rt_dose(pixels, scaling, position, orientation, spacing, offsets, **more):
    """An RT Dose dataset. ``pixels`` is indexed [slice, row, column], ``spacing`` is (between rows, between columns)."""
    pixels = np.asarray(pixels, dtype=np.uint32)
    ds = pydicom.Dataset()
    ds.file_meta = pydicom.dataset.FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    ds.SOPClassUID, ds.SOPInstanceUID = pydicom.uid.RTDoseStorage, "1.2.3.4"
    ds.Modality, ds.PatientID, ds.FrameOfReferenceUID = "RTDOSE", "TEST", "1.2.3"
    ds.ImagePositionPatient, ds.ImageOrientationPatient, ds.PixelSpacing = position, orientation, spacing
    ds.GridFrameOffsetVector = offsets
    ds.NumberOfFrames, ds.Rows, ds.Columns = pixels.shape
    ds.BitsAllocated = ds.BitsStored = 32
    ds.HighBit, ds.PixelRepresentation, ds.SamplesPerPixel = 31, 0, 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.DoseUnits, ds.DoseType, ds.DoseSummationType, ds.DoseGridScaling = "GY", "PHYSICAL", "PLAN", scaling
    ds.PixelData = pixels.tobytes()
    for keyword, value in more.items():
        setattr(ds, keyword, value)
    return ds


def rt_plan(beams, boundaries):
    """An RT Plan dataset with one fraction group.

    ``beams`` is a list of (monitor units, final weight, control points), a control point is
    (weight, gantry, collimator, jaw positions Y, leaf positions X: bank 1 then bank 2).
    """
    sequence, references = [], []
    for number, (units, final, points) in enumerate(beams, 1):
        items = []
        for index, (weight, gantry, collimator, jaw, leaves) in enumerate(points):
            items.append(item(ControlPointIndex=index, CumulativeMetersetWeight=weight, NominalBeamEnergy=6,
                              GantryAngle=gantry, GantryRotationDirection="NONE", BeamLimitingDeviceAngle=collimator,
                              BeamLimitingDeviceRotationDirection="NONE",
                              BeamLimitingDevicePositionSequence=[item(RTBeamLimitingDeviceType="ASYMY", LeafJawPositions=jaw),
                                                                  item(RTBeamLimitingDeviceType="MLCX", LeafJawPositions=leaves)]))
        sequence.append(item(BeamNumber=number, BeamName=f"beam {number}", BeamType="DYNAMIC", RadiationType="PHOTON",
                             TreatmentDeliveryType="TREATMENT", PrimaryDosimeterUnit="MU", FinalCumulativeMetersetWeight=final,
                             NumberOfControlPoints=len(items), ControlPointSequence=items,
                             BeamLimitingDeviceSequence=[item(RTBeamLimitingDeviceType="ASYMY", NumberOfLeafJawPairs=1),
                                                         item(RTBeamLimitingDeviceType="MLCX", NumberOfLeafJawPairs=len(boundaries) - 1, LeafPositionBoundaries=boundaries)]))
        references.append(item(ReferencedBeamNumber=number, BeamMeterset=units))
    plan = item(Modality="RTPLAN", PatientID="TEST", SOPClassUID=pydicom.uid.RTPlanStorage, SOPInstanceUID="1.2.3.5",
                BeamSequence=sequence, FractionGroupSequence=[item(FractionGroupNumber=1, NumberOfBeams=len(sequence), ReferencedBeamSequence=references)])
    plan.file_meta = pydicom.dataset.FileMetaDataset()
    plan.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    return plan


def saved(dataset):
    """The dataset after writing it to a file and reading it"""
    buffer = io.BytesIO()
    dataset.save_as(buffer, enforce_file_format=True)
    buffer.seek(0)
    return pydicom.dcmread(buffer)
