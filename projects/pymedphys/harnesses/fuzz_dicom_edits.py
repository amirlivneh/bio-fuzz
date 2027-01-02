#!/usr/bin/env python3
"""Fuzz the PyMedPhys functions that write a changed DICOM dataset.

Checks:

1. ``dicom.anonymise`` gives every listed attribute, at every depth, its dummy or empty value, and changes nothing else.
2. ``pseudonymise`` hides every listed value, gives one value one pseudonym, and keeps the days between dates.
3. New machine names and electron densities reach the right beams and structures, and no others.
4. An extended CT series continues the spacing of each end, with new identifiers and the pixels of the end slices.
5. A sum of doses is the sum of the doses at every voxel, and names the plans that it adds up.
"""

import copy
import datetime
import logging
import os
import tempfile

import numpy as np
import pydicom
from pmpgen import equal, exact, item, rng, rt_dose, saved, source

from biofuzz import harness

_HOME = tempfile.mkdtemp(prefix="pymedphys-")
os.environ["PYMEDPHYS_CONFIG_DIR"] = os.environ["HOME"] = _HOME  # pseudonyms keep a secret there

with harness.instrumented_imports("pymedphys"):
    import pymedphys
    from pymedphys._dicom import anonymise as anon
    from pymedphys._dicom import dose_sum, header
    from pymedphys._dicom.ct import extend
    from pymedphys._experimental import pseudonymisation

logging.disable(logging.CRITICAL)
IMPORTS = ["import pydicom", "import pymedphys"]
WHY_ANON = "The documentation promises that every listed attribute gets a dummy or empty value, also in nested sequences. A value that stays can name the patient, and a value that changes damages the treatment data."
WHY_EDIT = "The edited file goes back to a planning system, so a value at the wrong beam, structure or position changes a treatment."

NAMES = ["Adams^Jo", "Baker^Lee^Ann", "Cho^Kim", "Diaz^Ali^^Dr"]
WORDS = ["Ward 7", "Clinic North", "left knee", "QX-4431", "follow up", "B12"]
# Listed attributes, with the values that real files have for them
LISTED = {
    "PatientName": NAMES, "ReferringPhysicianName": NAMES, "OperatorsName": NAMES, "PatientBirthName": NAMES,
    "PatientID": ["QX-4431", "100234"], "AccessionNumber": ["A7781", "B12"], "StudyID": ["S-881", "42"],
    "InstitutionName": WORDS, "InstitutionAddress": WORDS, "StudyDescription": WORDS, "SeriesDescription": WORDS,
    "PatientComments": WORDS, "StationName": ["LINAC2", "CT-EAST"], "DeviceSerialNumber": ["88123", "SN-7"],
    "PatientBirthDate": ["19510203", "20011231"], "StudyDate": ["20230115", "20240229"], "SeriesDate": ["20230117", "20240301"],
    "StudyTime": ["101500", "235959.123"], "AcquisitionDateTime": ["20230115101500", "20240229080000.5"],
    "PatientAge": ["063Y", "014Y", "007Y", "005M", "002W", "005D"], "PatientWeight": ["71.5", "8", "104.25"], "PatientSize": ["1.75", "0.9"],
    "PatientSex": ["F", "M"], "PregnancyStatus": [1, 4], "PerformedStationAETitle": ["LINAC2", "CTEAST"],
}
DUMMY = {"PN": "ANONYMOUS^PATIENT", "AS": "100Y", "CS": "ANON", "DA": "20190303", "DS": "12345678.9", "DT": "20190303000900.000000", "TM": "000900.000000", "US": 12345}
KEPT = {"Modality": ["CT", "RTPLAN"], "RTPlanLabel": ["boost", "plan 1"], "Manufacturer": ["Maker"], "SliceThickness": ["2.5", "3"], "ApprovalStatus": ["APPROVED"], "TreatmentMachineName": ["LINAC2"]}
HOLDERS = ["BeamSequence", "DoseReferenceSequence", "ReferencedRTPlanSequence", "StructureSetROISequence"]  # not listed: their items are processed
LISTED_SEQUENCES = ["RequestAttributesSequence", "ReferencedImageSequence", "ReferencedStudySequence"]


def record(p, depth=0):
    """A nested description: {keyword: value or [descriptions]}"""
    out = {}
    for table, most in ((LISTED, 7), (KEPT, 3)):
        for _ in range(p.int(1, most)):
            keyword = p.pick(sorted(table))
            out[keyword] = p.pick(table[keyword])
    if depth < 3 and p.int(0, 2):
        for _ in range(p.int(1, 2)):
            out[p.pick(HOLDERS)] = [record(p, depth + 1) for _ in range(p.int(1, 2))]
    if p.int(0, 3) == 0:
        out[p.pick(LISTED_SEQUENCES)] = [{"ReferencedSOPInstanceUID": "1.2.3.9"}]
    return dict(sorted(out.items()))


def built(tree):
    return item(**{k: [built(x) for x in v] if isinstance(v, list) else v for k, v in tree.items()})


def written(tree):
    return "item(" + ", ".join(f"{k}=[{', '.join(written(x) for x in v)}]" if isinstance(v, list) else f"{k}={v!r}" for k, v in tree.items()) + ")"


def plain(dataset):
    """{keyword or tag: text, or [the same of each item]}"""
    return {e.keyword or str(e.tag): [plain(x) for x in e.value] if e.VR == "SQ" else str(e.value or "") for e in dataset}


def dummy(tree, replace, keep):
    out = {}
    for keyword, value in tree.items():
        listed = keyword in LISTED or keyword in LISTED_SEQUENCES
        if listed and keyword not in keep:
            if isinstance(value, list):
                out[keyword] = [{}] if replace else []
            else:
                out[keyword] = str(DUMMY.get(pydicom.datadict.dictionary_VR(keyword), "Anonymous")) if replace else ""
        else:
            out[keyword] = [dummy(x, replace, keep) for x in value] if isinstance(value, list) else str(value)
    return out


def start(tree):
    harness.code(source(item), "", f"ds = {written(tree)}", imports=IMPORTS)
    return built(tree)


def anonymise(p, gen):
    tree = record(p)
    ds = start(tree)
    private = p.bool()
    if private:
        harness.code("ds.private_block(0x0029, 'MAKER', create=True).add_new(1, 'LO', 'serial 9')")
        ds.private_block(0x0029, "MAKER", create=True).add_new(1, "LO", "serial 9")
    replace = p.int(0, 3) > 0
    keep = sorted({p.pick(sorted(LISTED) + LISTED_SEQUENCES) for _ in range(p.int(0, 2))})
    drop = p.int(0, 3) > 0
    before = plain(ds)
    options = f"replace_values={replace}, keywords_to_leave_unchanged={keep}, delete_private_tags={drop}"
    in_file = p.int(0, 3) == 0
    if in_file:
        ds.SOPClassUID, ds.SOPInstanceUID = pydicom.uid.CTImageStorage, "1.2.3.44"
        folder = tempfile.mkdtemp(dir=_HOME)
        path = os.path.join(folder, "scan.dcm")
        ds.file_meta = pydicom.dataset.FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
        ds.save_as(path, enforce_file_format=True)
        harness.code("# the same through a file: pymedphys._dicom.anonymise.anonymise_file")
        name = p.bool()
        made = anon.anonymise_file(path, anonymise_filename=name, replace_values=replace, keywords_to_leave_unchanged=keep, delete_private_tags=drop)
        exact(os.path.basename(made), "CT.1.2.3.44_Anonymised.dcm" if name else "scan_Anonymised.dcm", "anonymise_file writes another file name than documented", "anonymise: file name", WHY_ANON)
        new = pydicom.dcmread(made)
        for f in (path, made):
            os.remove(f)
        os.rmdir(folder)
    else:
        harness.code(f"new = pymedphys.dicom.anonymise(ds, {options})", "print(new)")
        new = pymedphys.dicom.anonymise(ds, replace_values=replace, keywords_to_leave_unchanged=keep, delete_private_tags=drop)
        exact(plain(ds), before, "anonymise changes the dataset that it was given", "anonymise: input unchanged", WHY_ANON)
    want = dummy(tree, replace, keep)
    if in_file:
        want.update(SOPClassUID=pydicom.uid.CTImageStorage, SOPInstanceUID="1.2.3.44")
    if private and not drop:
        want.update({"(0029,0010)": "MAKER", "(0029,1001)": "serial 9"})
    exact(plain(new), want, "anonymise leaves a listed value, or changes another one", "anonymise: values", WHY_ANON)
    if not keep:
        harness.code("from pymedphys._dicom.anonymise import is_anonymised_dataset", "print(is_anonymised_dataset(new))")
        exact(anon.is_anonymised_dataset(new, ignore_private_tags=not drop), True, "is_anonymised_dataset refuses the output of anonymise", "anonymise: is_anonymised_dataset", WHY_ANON)


def values(dataset, out=None):
    """[(keyword, text)] at every depth, in order"""
    out = [] if out is None else out
    for e in dataset:
        if e.VR == "SQ":
            for x in e.value:
                values(x, out)
        else:
            out.append((e.keyword, str(e.value)))
    return out


DATES = ["PatientBirthDate", "StudyDate", "SeriesDate", "AcquisitionDateTime"]
HIDDEN = [k for k in LISTED if k not in ("PatientSex", "PregnancyStatus", "StudyTime", "PatientAge", "PatientWeight", "PatientSize")]
LENGTH = {"AE": 16, "AS": 4, "CS": 16, "DS": 16, "LO": 64, "PN": 64, "SH": 16}


def pseudonyms(p, gen):
    tree = record(p)
    for keyword in LISTED_SEQUENCES:
        tree.pop(keyword, None)
    tree["SOPInstanceUID"] = "1.2.3.44"
    tree["ReferencedRTPlanSequence"] = [{"ReferencedSOPInstanceUID": "1.2.3.44"}]
    ds = start(tree)
    harness.code("from pymedphys._experimental.pseudonymisation import pseudonymise", "new = pseudonymise(ds)", "print(new)")
    new = pseudonymisation.pseudonymise(ds)
    why = "Pseudonyms must hide each value, stay the same for the same value, and keep valid DICOM and the days between dates, or the records of a patient no longer fit together."
    old, got = values(ds), values(new)
    exact([k for k, _ in got], [k for k, _ in old], "pseudonymise adds or removes an attribute", "pseudonymise: attributes", why)
    names, days = {}, set()
    for (keyword, before), (_, after) in zip(old, got):
        vr = pydicom.datadict.dictionary_VR(keyword)
        if keyword in KEPT or keyword == "PatientSex":
            exact((keyword, after), (keyword, before), "pseudonymise changes an attribute that is not listed", "pseudonymise: other attributes", why)
            continue
        if keyword in HIDDEN:
            harness.check(after != before and after != "", f"pseudonymise leaves the {keyword}", check="pseudonymise: hidden", expected="another value", got=after, why=why)
            exact(names.setdefault((vr, before), after), after, "pseudonymise gives one value two pseudonyms", "pseudonymise: same value", why)
        harness.check(len(after) <= LENGTH.get(vr, 10**6), f"pseudonymise writes a {vr} value that is too long", check="pseudonymise: valid value", expected=LENGTH.get(vr), got=after, why=why)
        if keyword in DATES:
            days.add((datetime.datetime.strptime(after[:8], "%Y%m%d") - datetime.datetime.strptime(before[:8], "%Y%m%d")).days)
        if vr == "AS":
            harness.check(after[:3].isdigit() and after[3:] in ("D", "W", "M", "Y"), "pseudonymise writes an age that is not valid", check="pseudonymise: age", expected="nnnD, nnnW, nnnM or nnnY", got=after, why=why)
    harness.check(len(days) <= 1, "pseudonymise shifts dates by different numbers of days", check="pseudonymise: dates", expected="one shift", got=sorted(days), why=why)
    exact(new.SOPInstanceUID, new.ReferencedRTPlanSequence[0].ReferencedSOPInstanceUID, "pseudonymise breaks a reference between files", "pseudonymise: same value", why)


STRUCTURES = ["PTV", "Lung_L", "Couch", "Bolus RED=1.05", "Support red : 0.2", "RED marker", "Stent RED = 8", "Infrared=3 zone", "Air RED=0.001"]


def density_in_name(name):
    left, sign, number = name.replace(":", "=").rpartition("=")
    number = number.strip()
    return float(number) if sign and left.rstrip().upper().endswith("RED") and number.replace(".", "", 1).isdigit() else None


def densities(p, gen):
    names = [STRUCTURES[i] for i in gen.permutation(len(STRUCTURES))[: p.int(1, 6)]]
    numbers = [int(n) for n in gen.permutation(20)[: len(names)] + 1]
    kinds = ["REL_ELEC_DENSITY", "REL_MASS_DENSITY", "EFFECTIVE_Z"]
    held = [{k: round(float(gen.uniform(0.1, 3)), 3) for k in kinds if p.bool()} for _ in names]
    rois = [{"ROINumber": n, "ROIName": name} for n, name in zip(numbers, names)]
    notes = [{"ObservationNumber": i, "ReferencedROINumber": n, **({"ROIPhysicalPropertiesSequence": [{"ROIPhysicalProperty": k, "ROIPhysicalPropertyValue": v} for k, v in h.items()]} if h else {})} for i, (n, h) in enumerate(zip(numbers, held))]
    notes = [notes[i] for i in gen.permutation(len(notes))]
    ds = start({"StructureSetROISequence": rois, "RTROIObservationsSequence": notes})
    before = plain(ds)
    if p.bool():
        change = {n: density_in_name(n) for n in names if density_in_name(n) is not None}
        harness.code("from pymedphys._dicom import header", "new = header.adjust_RED_by_structure_name(ds)")
        new = header.adjust_RED_by_structure_name(ds)
    else:
        change = {n: round(float(gen.uniform(0.1, 3)), 3) for n in names if p.bool()}
        given = dict(change)
        missing = p.bool()
        if missing:
            given["Not there"] = 1.0
        harness.code("from pymedphys._dicom import header", f"new = header.adjust_rel_elec_density(ds, {given}, ignore_missing_structure={missing})")
        new = header.adjust_rel_elec_density(ds, given, ignore_missing_structure=missing)
    harness.code("print(new)")
    want = {}
    for name, number, h in zip(names, numbers, held):
        want[number] = {**h, **({"REL_ELEC_DENSITY": change[name]} if name in change else {})}
    got = {int(o.ReferencedROINumber): {q.ROIPhysicalProperty: float(q.ROIPhysicalPropertyValue) for q in o.get("ROIPhysicalPropertiesSequence", [])} for o in new.RTROIObservationsSequence}
    exact(got, want, "the electron density reaches another structure, or changes another property", "adjust_rel_elec_density: values", WHY_EDIT)
    exact(plain(ds), before, "adjust_rel_elec_density changes the dataset that it was given", "adjust_rel_elec_density: input unchanged", WHY_EDIT)


def machine(p, gen):
    beams = [{"BeamNumber": i, "TreatmentMachineName": p.pick(["LINAC1", "LINAC2"]), "BeamName": f"beam {i}"} for i in range(1, p.int(1, 4) + 1)]
    ds = start({"PatientID": "A", "BeamSequence": beams})
    before = plain(ds)
    harness.code("from pymedphys._dicom import header", "new = header.adjust_machine_name(ds, 'LINAC9')", "print(new)")
    new = header.adjust_machine_name(ds, "LINAC9")
    want = {"PatientID": "A", "BeamSequence": [{k: "LINAC9" if k == "TreatmentMachineName" else str(v) for k, v in b.items()} for b in beams]}
    exact(plain(new), want, "adjust_machine_name changes something else, or misses a beam", "adjust_machine_name: values", WHY_EDIT)
    exact(plain(ds), before, "adjust_machine_name changes the dataset that it was given", "adjust_machine_name: input unchanged", WHY_EDIT)


def series(p, gen):
    n, extra = p.int(2, 6), p.int(1, 4)
    step = np.full(n - 1, p.pick([1.0, 1.25, 2.5, 3.0, 0.7]))
    if p.int(0, 2) == 0:
        step[-1] *= 2  # thicker slices at one end, as in many head and neck scans
    z = np.round(float(gen.integers(-3000, 3000)) / 10 + np.concatenate([[0], np.cumsum(step)]), 4)
    offset = p.pick([None, 0.0, 12.5])
    slices = []
    for i in gen.permutation(n):
        more = {} if offset is None else {"SliceLocation": str(round(float(z[i]) + offset, 4))}
        slices.append({"PatientPosition": "HFS", "ImageOrientationPatient": [1, 0, 0, 0, 1, 0], "ImagePositionPatient": [-100.0, -120.5, float(z[i])],
                       "InstanceNumber": int(i) + 1, "SeriesInstanceUID": "1.2.3", "SOPInstanceUID": f"1.2.3.{i + 1}", "ImageComments": f"slice {i}", **more})
    code = "[" + ", ".join("item(" + ", ".join(f"{k}={v!r}" for k, v in s.items()) + ")" for s in slices) + "]"
    harness.code(source(item), "", f"series = {code}", "from pymedphys._dicom.ct import extend", f"new = extend.extend(series, {extra})", "print([(x.InstanceNumber, x.ImagePositionPatient[2]) for x in new])", imports=IMPORTS)
    new = list(extend.extend([item(**s) for s in slices], extra))
    low, high = z[1] - z[0], z[-1] - z[-2]
    want = np.concatenate([z[0] - low * np.arange(extra, 0, -1), z, z[-1] + high * np.arange(1, extra + 1)])
    equal([float(x.ImagePositionPatient[2]) for x in new], want, "the added slices do not continue the series", "extend: positions", WHY_EDIT, atol=1e-6)
    exact([x.ImageComments for x in new], ["slice 0"] * extra + [f"slice {i}" for i in range(n)] + [f"slice {n - 1}"] * extra, "extend copies another slice", "extend: copied slice", WHY_EDIT)
    exact([list(map(float, x.ImagePositionPatient[:2])) for x in new], [[-100.0, -120.5]] * len(want), "extend moves a slice sideways", "extend: positions", WHY_EDIT)
    exact((len({x.SOPInstanceUID for x in new}), len({x.SeriesInstanceUID for x in new})), (len(want), 1), "extend gives two slices one identifier", "extend: identifiers", WHY_EDIT)
    exact(np.unique(np.diff([int(x.InstanceNumber) for x in new])).tolist(), [1], "extend numbers the slices out of order", "extend: identifiers", WHY_EDIT)
    if offset is not None and all("SliceLocation" in x for x in new):
        equal([float(x.SliceLocation) for x in new], want + offset, "extend writes a Slice Location that does not fit the position", "extend: Slice Location", WHY_EDIT, atol=1e-6)


def total(p, gen):
    shape = (p.int(2, 4), p.int(2, 5), p.int(2, 5))
    doses, facts = [], []
    flip = p.bool()
    for i in range(p.int(1, 4)):
        scaling = p.pick([1e-3, 2.5e-5, 1e-6, 0.01])
        pixels = gen.integers(0, 60000, shape)
        if p.int(0, 4) == 0:
            pixels[:] = 0
        plan = f"1.2.3.{i + 5}"
        facts.append((pixels.tolist(), scaling, plan))
        ds = rt_dose(pixels, str(scaling), [-10.0, 5.5, 20.0], [1, 0, 0, 0, 1, 0], [2.0, 2.5], [3.0 * k * (-1 if flip else 1) for k in range(shape[0])],
                     PatientPosition="HFS", ReferencedRTPlanSequence=[item(ReferencedSOPClassUID=pydicom.uid.RTPlanStorage, ReferencedSOPInstanceUID=plan)])
        ds.SOPInstanceUID = f"1.2.4.{i + 1}"
        doses.append(saved(ds) if p.bool() else ds)
    harness.code("import numpy as np", source(item), source(rt_dose), f"facts = {facts}", "doses = []", "for i, (pixels, scaling, plan) in enumerate(facts):",
                 f"    ds = rt_dose(pixels, str(scaling), [-10.0, 5.5, 20.0], [1, 0, 0, 0, 1, 0], [2.0, 2.5], {[3.0 * k * (-1 if flip else 1) for k in range(shape[0])]}, PatientPosition='HFS',",
                 "                 ReferencedRTPlanSequence=[item(ReferencedSOPClassUID=pydicom.uid.RTPlanStorage, ReferencedSOPInstanceUID=plan)])",
                 "    ds.SOPInstanceUID = f'1.2.4.{i + 1}'", "    doses.append(ds)",
                 "from pymedphys._dicom.dose_sum import sum_doses_in_datasets", "new = sum_doses_in_datasets(doses)", "print((new.pixel_array * float(new.DoseGridScaling)).tolist())", imports=IMPORTS)
    before = [copy.deepcopy(d) for d in doses]
    new = dose_sum.sum_doses_in_datasets(doses)
    why = "The sum of plan doses is the dose that the patient gets, so each voxel must hold the sum, for the plans that the file names."
    want = sum(np.asarray(f[0]) * f[1] for f in facts)
    new = saved(new) if p.bool() else new
    equal(new.pixel_array * float(new.DoseGridScaling), want, "the summed dose is not the sum of the doses", "sum_doses: values", why, rtol=1e-7, atol=1e-8 + float(want.max()) * 1e-9)
    exact([str(r.ReferencedSOPInstanceUID) for r in new.ReferencedRTPlanSequence], [f[2] for f in facts], "the summed dose names other plans", "sum_doses: plans", why)
    exact(new.DoseSummationType, "PLAN" if len(facts) == 1 else "MULTI_PLAN", "the summed dose has another summation type than documented", "sum_doses: plans", why)
    exact([list(map(float, x)) for x in (new.ImagePositionPatient, new.PixelSpacing, new.GridFrameOffsetVector)], [list(map(float, x)) for x in (doses[0].ImagePositionPatient, doses[0].PixelSpacing, doses[0].GridFrameOffsetVector)], "the summed dose lies elsewhere", "sum_doses: position", why)
    exact(all(a == b for a, b in zip(doses, before)), True, "sum_doses_in_datasets changes a dose that it was given", "sum_doses: input unchanged", why)


MODES = [anonymise, pseudonyms, densities, series, total, machine]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    p.pick(MODES)(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=24))
