#!/usr/bin/env python3
"""Fuzz the de-identification engine of PyMedPhys through its pilot command, the way that upstream runs it.

Upstream has not enabled the engine in ``pymedphys`` yet. Each input is a small export: one to three files of upstream's
own synthetic collection (CT, MR, PET, plans, doses, structures, reports and more), edited as real exports differ: other
names and dates, missing attributes, private elements, other pixels, another transfer syntax. Checks:

1. No released file, report or message holds the name, identifiers, dates or comments of the patient.
2. Pixels, doses, geometry and machine settings of a released file are the ones of its source.
3. One source identifier becomes one new identifier in all files, so that references still fit.
4. With modified dates, all dates move by the same number of days.
5. A run ends with a documented status, never with an internal error.
"""

import contextlib
import datetime
import io
import logging
import os
import pathlib
import pickle
import shutil
import subprocess
import sys
import tempfile
import warnings

import pydicom
from pmpgen import exact, rng

from biofuzz import harness

logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")

# Loaded without Atheris, whose tracing makes one run take half a minute. ``features`` tells the fuzzer what a run did.
from pymedphys._dicom.deidentify import pilot_command, run_report  # noqa: E402

_BUILD = """
import pickle, sys
from pymedphys._dicom.deidentify.synthetic_corpus import build_corpus
with open(sys.argv[1], "wb") as out:
    pickle.dump({f.manifest.name: f.data for f in build_corpus().files}, out)
"""


def collection():
    """Upstream's synthetic files. Another process builds them, once per version, because that takes ten seconds."""
    stamp = int(os.stat(pilot_command.__file__).st_mtime)
    path = pathlib.Path(tempfile.gettempdir(), f"biofuzz-pymedphys-collection-{os.getuid()}-{stamp}.pkl")
    if not path.exists():
        part = f"{path}.{os.getpid()}"
        subprocess.run([sys.executable, "-W", "ignore", "-c", _BUILD, part], check=True, env={k: v for k, v in os.environ.items() if not k.startswith("BIOFUZZ")})
        os.replace(part, path)
    return pickle.loads(path.read_bytes())


FILES = collection()
FILES.pop("07-rtdose-review.dcm", None)  # holds a marker of the plan where the profile keeps it, to be found only together with the plan
SCRATCH = tempfile.mkdtemp(prefix="pymedphys-deid-")
STATEMENT = run_report.ReleaseReporter.conformance_statement
WHY = "The engine promises to release no value that identifies the patient, and to leave pixels, doses and geometry as they are. A leak names a patient in shared data."

NAMES = ["Quillfeather^Jo", "Brackenbury^Ann^Lee", "Ostrowska^Ewa", "Thistlewood^Ali^^Dr"]
WORDS = ["Brackenbury ward 7", "seen by Quillfeather", "Ostrowska clinic", "phone 555-0142-77"]
CODES = ["QXK-4431-Z", "MRN88120043", "ZD7781-KK"]
DATES = ["19510203", "20011231", "20230115", "20240229"]
# What the Basic Profile (PS3.15 Table E.1-1) removes, empties or replaces under every option that the harness selects
HIDDEN = {
    "PatientName": NAMES, "OtherPatientNames": NAMES, "PatientBirthName": NAMES, "PatientMotherBirthName": NAMES, "ReferringPhysicianName": NAMES,
    "OperatorsName": NAMES, "PhysiciansOfRecord": NAMES, "PerformingPhysicianName": NAMES, "NameOfPhysiciansReadingStudy": NAMES,
    "PatientID": CODES, "AccessionNumber": CODES, "StudyID": CODES, "AdmissionID": CODES, "IssuerOfPatientID": CODES, "PatientTelephoneNumbers": CODES,
    "PatientAddress": WORDS, "ReferringPhysicianAddress": WORDS, "MedicalRecordLocator": CODES,
}
# Kept or cleaned with some options
OPTIONAL = {
    "PatientComments": WORDS, "ImageComments": WORDS, "StudyDescription": WORDS, "SeriesDescription": WORDS, "ProtocolName": WORDS,
    "InstitutionName": WORDS, "StationName": CODES, "DeviceSerialNumber": CODES, "RTPlanDescription": WORDS, "RTPlanName": WORDS,
}
SHARED = ["PatientID", "IssuerOfPatientID"]  # one value for all files: a study of several patients is refused
FREE_TEXT = ["ConvolutionKernel", "ManufacturerModelName", "ScanningSequence"]  # no row in the table, so they stay
KEPT = ["Rows", "Columns", "BitsAllocated", "BitsStored", "PixelRepresentation", "PixelData", "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing",
        "SliceThickness", "RescaleSlope", "RescaleIntercept", "DoseGridScaling", "GridFrameOffsetVector", "DoseUnits", "ContourData", "ROINumber",
        "GantryAngle", "LeafJawPositions", "BeamMeterset", "CumulativeMetersetWeight", "NominalBeamEnergy", "BeamNumber", "NumberOfFractionsPlanned"]
OPTIONS = ["clean_graphics", "clean_structured_content", "clean_descriptors", "retain_longitudinal_modified_dates", "retain_longitudinal_full_dates",
           "retain_patient_characteristics", "retain_device_identity", "retain_institution_identity", "retain_safe_private"]
STRICT = {"clean_graphics"}  # with these alone, every marker of upstream's collection must go


def edit(p, gen, ds, patient):
    """Edits as code, and the texts that must not come out: (always, unless an option keeps them)"""
    lines, secret, soft = [], [], []
    if patient and "PatientID" in ds:
        ds.PatientID = patient
        lines.append(f"ds.PatientID = {patient!r}")
        secret.append(patient)
    for _ in range(p.int(0, 6)):
        kind = p.pick(["hidden", "hidden", "optional", "remove", "private", "pixels", "free text", "date"])
        known = len(lines)
        if kind in ("hidden", "optional"):
            table = HIDDEN if kind == "hidden" else OPTIONAL
            keyword = p.pick(sorted(table))
            if keyword not in ds or keyword in SHARED:
                continue
            value = p.pick(table[keyword])
            lines.append(f"ds.{keyword} = {value!r}")
            (secret if kind == "hidden" else soft).append(value.split("^")[0])
        elif kind == "remove":
            names = [e.keyword for e in ds if e.keyword in HIDDEN or e.keyword in OPTIONAL]
            if names and (name := p.pick(names)) not in SHARED:
                lines.append(f"del ds.{name}")
        elif kind == "private":
            value = p.pick(WORDS)
            lines.append(f"ds.private_block(0x0029, 'MAKER', create=True).add_new({p.int(1, 9)}, 'LO', {value!r})")
            soft.append(value)
        elif kind == "pixels" and "PixelData" in ds:
            lines.append(f"ds.PixelData = bytes.fromhex({gen.bytes(len(ds.PixelData)).hex()!r})")
        elif kind == "free text":
            name, value = p.pick(FREE_TEXT), str(ds.get("PatientID", ""))
            if name in ds and len(value) > 6:
                lines.append(f"ds.{name} = {value[:16]!r}")
                secret.append(value[:16])
        elif kind == "date" and "StudyDate" in ds:
            lines.append(f"ds.StudyDate = {p.pick(DATES)!r}")
        for line in lines[known:]:
            exec(line, {"ds": ds})  # the reproducer runs the same lines
    return lines, secret, soft


def leaves(dataset, path=()):
    for e in dataset:
        if e.VR == "SQ":
            for i, x in enumerate(e.value):
                yield from leaves(x, (*path, (e.keyword, i)))
        else:
            yield (*path, e.keyword or str(e.tag)), e


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gen = rng(p)
    names = []
    for _ in range(p.pick([1, 1, 2, 3])):
        names.append(p.pick(sorted(FILES)[:13] if p.bool() else sorted(FILES)))
    names = sorted(set(names))
    policy = p.pick(["basic", "basic", "options", "options", "options", "tps-import"])
    patient = p.pick([None, *CODES])
    options = sorted({p.pick(OPTIONS) for _ in range(p.int(1, 3))}) if policy == "options" else []
    if "retain_longitudinal_modified_dates" in options:  # the standard has no order between these options, so the engine refuses them together
        options = [o for o in options if o not in ("retain_longitudinal_full_dates", "retain_device_identity")]
    arguments = [x for o in options for x in ("--option", o)] if options else ["--preset", policy]
    harness.code("import io, os, tempfile", "import pydicom", "from pymedphys._dicom.deidentify import pilot_command", "from pymedphys._dicom.deidentify.synthetic_corpus import build_corpus", "",
                 "work = tempfile.mkdtemp()", "os.mkdir(work + '/in')", "files = {f.manifest.name: f.data for f in build_corpus().files}")
    work = tempfile.mkdtemp(dir=SCRATCH)
    os.mkdir(work + "/in")
    sources, secret, soft = {}, [], []
    try:
        for name in names:
            ds = pydicom.dcmread(io.BytesIO(FILES[name]))
            lines, hard, maybe = edit(p, gen, ds, patient)
            syntax = p.pick([None, None, "ExplicitVRLittleEndian", "ImplicitVRLittleEndian"])
            if syntax:
                lines.append(f"ds.file_meta.TransferSyntaxUID = pydicom.uid.{syntax}")
                ds.file_meta.TransferSyntaxUID = getattr(pydicom.uid, syntax)
            secret += hard
            soft += maybe
            harness.code(f"ds = pydicom.dcmread(io.BytesIO(files[{name!r}]))", *lines, f"ds.save_as(work + '/in/{name}')")
            ds.save_as(f"{work}/in/{name}")
            sources[str(ds.SOPClassUID)] = None if str(ds.SOPClassUID) in sources else pydicom.dcmread(f"{work}/in/{name}")
        harness.code(f"print(pilot_command.main([work + '/in', '--release', work + '/out', '--qc-pack', work + '/qc', *{arguments}]))")
        # The statement describes the options, not the files, and takes longer than all the rest.
        run_report.ReleaseReporter.conformance_statement = STATEMENT if p.int(0, 15) == 15 else lambda self: ""
        out, err = io.StringIO(), io.StringIO()
        status = pilot_command.main([work + "/in", "--release", work + "/out", "--qc-pack", work + "/qc", *arguments], stdout=out, stderr=err)
        harness.check(status in (0, 1, 3), "the run ends with an internal error", check="deidentify: status", expected="0, 1 or 3", got=(status, err.getvalue()[-600:]), why=WHY)
        features(names, arguments, status, out.getvalue())
        released(pathlib.Path(work), sources, secret, soft, set(options) if options else {policy}, out.getvalue() + err.getvalue())
    finally:
        shutil.rmtree(work, ignore_errors=True)


def features(names, arguments, status, summary):
    for name in names:
        for argument in arguments[1::2]:
            harness.feature("file and policy", name, argument, status)
    for line in summary.splitlines():
        harness.feature("summary", line.rpartition(":")[0].strip())


def released(work, sources, secret, soft, options, messages):
    strict = options <= STRICT | {"basic"}
    words = list(dict.fromkeys(secret + (soft + ["SYNMK"] if strict else [])))
    texts = {"messages": messages.encode()}
    made = []
    for path in sorted((work / "out").rglob("*")):
        if path.suffix == ".dcm":
            ds = pydicom.dcmread(path)
            made.append(ds)
            plain = io.BytesIO()
            if ds.file_meta.TransferSyntaxUID.is_deflated:
                ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
            ds.save_as(plain)
            texts[f"released {ds.SOPClassUID.name}"] = plain.getvalue()
        elif path.is_file():
            texts[path.name] = path.read_bytes()
    found = [(word, where) for where, text in texts.items() for word in (words + ["SYNMK"] if where == "messages" or not where.startswith("released") else words) if word.encode() in text]
    exact(found, [], "a value that identifies the patient comes out", "deidentify: leak", WHY)
    new_of, shifts, place = {}, {}, {}
    for ds in made:
        old = sources.get(str(ds.SOPClassUID))
        if old is None:
            continue
        before, after = dict(leaves(old)), dict(leaves(ds))
        for path, e in before.items():
            if path[-1] in KEPT and (len(path) == 1 or path in after):
                harness.check(path in after and after[path].value == e.value, f"de-identification changes {path[-1]}", check="deidentify: data kept", expected=(path, e.value), got=after[path].value if path in after else None, why=WHY)
            elif e.VR == "UI" and path in after and e.value and isinstance(e.value, str) and not e.value.startswith("1.2.840.10008."):
                place.setdefault(str(e.value), path)
                exact(new_of.setdefault(str(e.value), str(after[path].value)), str(after[path].value), "one identifier becomes two", "deidentify: references", WHY)
            elif e.VR == "DA" and path in after and e.value and after[path].value and "retain_longitudinal_modified_dates" in options and path[-1] in ("StudyDate", "SeriesDate", "AcquisitionDate", "ContentDate"):
                with contextlib.suppress(ValueError):
                    shifts[path] = (datetime.datetime.strptime(after[path].value, "%Y%m%d") - datetime.datetime.strptime(e.value, "%Y%m%d")).days
    exact([(k, place[k]) for k, v in new_of.items() if k == v and not ("Device" in place[k][-1] and "retain_device_identity" in options)], [], "an identifier of the source comes out", "deidentify: leak", WHY)
    exact(len(set(new_of.values())), len(new_of), "two identifiers become one", "deidentify: references", WHY)
    harness.check(len(set(shifts.values())) <= 1, "dates move by different numbers of days", check="deidentify: dates", expected="one shift", got=shifts, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=12))
