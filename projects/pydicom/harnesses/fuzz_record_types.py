#!/usr/bin/env python3
"""Fuzz DICOMDIR file sets that hold more than images: doses, plans, reports, presentation states, waveforms, and so on.

Each input is a list of files of random kinds for one to three patients. PS3.3, annex F, says for each kind which record
describes it in the DICOMDIR, and which elements the record holds. Checks:

1. The record of a file has the type and the elements that the standard gives for its kind.
2. The offsets in the written DICOMDIR lead from record to record, and reach each record once, under its parent.
3. A file set that is read from the DICOMDIR loads the same files, and finds them by an element of the record.
4. Records that a user defines, with any number of levels, hold their place.
5. The names and the identifier of a file set are kept.
"""

import os
import tempfile

from dcmgen import EXPLICIT, IMPLICIT, Script, date, clock, moment, person, rng, words

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom  # noqa: F401
    import pydicom.fileset

WHY = "A file on the CD of a patient cannot be found, or its entry says something wrong."
TERM = "[term('113030', 'DCM', 'Manifest')]"
CONTENT = {"ContentDate": "DA", "ContentTime": "TM"}
LABEL = {**CONTENT, "ContentLabel": "CS", "ContentDescription": "LO?", "ContentCreatorName": "PN?"}
DOCUMENT = {**CONTENT, "CompletionFlag": "=COMPLETE", "VerificationFlag": "=VERIFIED", "VerificationDateTime": "DT!", "ConceptNameCodeSequence": "term"}
# {type of the record: [(storage class, modality, {element: type of its value})]}. ?: can be missing, then the record has it empty. !: can be missing, also in the record.
KINDS = {
    "IMAGE": [("CTImageStorage", "CT", {})],
    "RT DOSE": [("RTDoseStorage", "RTDOSE", {"DoseSummationType": "=PLAN"})],
    "RT STRUCTURE SET": [("RTStructureSetStorage", "RTSTRUCT", {"StructureSetLabel": "SH", "StructureSetDate": "DA?", "StructureSetTime": "TM?"})],
    "RT PLAN": [("RTPlanStorage", "RTPLAN", {"RTPlanLabel": "SH", "RTPlanDate": "DA?", "RTPlanTime": "TM?"})],
    "RT TREAT RECORD": [(f"RT{x}Storage", "RTRECORD", {"TreatmentDate": "DA?", "TreatmentTime": "TM?"}) for x in ("BeamsTreatmentRecord", "BrachyTreatmentRecord", "TreatmentSummaryRecord", "IonBeamsTreatmentRecord")],
    "PRESENTATION": [(f"{x}PresentationStateStorage", "PR", {"PresentationCreationDate": "DA", "PresentationCreationTime": "TM", "ContentLabel": "CS", "ContentDescription": "LO?", "ContentCreatorName": "PN?"}) for x in ("GrayscaleSoftcopy", "ColorSoftcopy", "PseudoColorSoftcopy", "BlendingSoftcopy")],
    "WAVEFORM": [(f"{x}WaveformStorage", "ECG", CONTENT) for x in ("TwelveLeadECG", "GeneralECG", "AmbulatoryECG", "Hemodynamic", "ArterialPulse", "Respiratory")],
    "SR DOCUMENT": [(f"{x}Storage", "SR", DOCUMENT) for x in ("BasicTextSR", "EnhancedSR", "ComprehensiveSR", "MammographyCADSR", "XRayRadiationDoseSR", "Comprehensive3DSR")],
    "KEY OBJECT DOC": [("KeyObjectSelectionDocumentStorage", "KO", {**CONTENT, "ConceptNameCodeSequence": "term"})],
    "SPECTROSCOPY": [("MRSpectroscopyStorage", "MR", {**CONTENT, "ImageType": "type", "NumberOfFrames": "IS", "Rows": "US", "Columns": "US", "DataPointRows": "US", "DataPointColumns": "US"})],
    "RAW DATA": [("RawDataStorage", "OT", CONTENT)],
    "REGISTRATION": [("SpatialRegistrationStorage", "REG", LABEL), ("DeformableSpatialRegistrationStorage", "REG", LABEL)],
    "FIDUCIAL": [("SpatialFiducialsStorage", "FID", LABEL)],
    "ENCAP DOC": [("EncapsulatedPDFStorage", "DOC", {"ContentDate": "DA?", "ContentTime": "TM?", "DocumentTitle": "ST?", "MIMETypeOfEncapsulatedDocument": "=application/pdf", "HL7InstanceIdentifier": "ST!", "ConceptNameCodeSequence": "term"})],
    "VALUE MAP": [("RealWorldValueMappingStorage", "RWV", LABEL)],
    "STEREOMETRIC": [("StereometricRelationshipStorage", "SMR", {})],
    "MEASUREMENT": [(f"{x}MeasurementsStorage", "OAM", LABEL) for x in ("Lensometry", "Autorefraction", "Keratometry", "VisualAcuity", "OphthalmicAxial")],
    "SURFACE": [("SurfaceSegmentationStorage", "SEG", LABEL)],
    "SURFACE SCAN": [("SurfaceScanMeshStorage", "M3D", CONTENT)],
    "TRACT": [("TractographyResultsStorage", "MR", LABEL)],
    "ASSESSMENT": [("ContentAssessmentResultsStorage", "ASMT", {"InstanceCreationDate": "DA", "InstanceCreationTime": "TM?"})],
    "RADIOTHERAPY": [("RTPhysicianIntentStorage", "RTINTENT", {"UserContentLabel": "SH!", "UserContentLongLabel": "LO!", "ContentDescription": "LO?", "ContentCreatorName": "PN?"})],
    # these stand at the top, without a patient
    "HANGING PROTOCOL": [("HangingProtocolStorage", "", {"HangingProtocolCreator": "LO", "HangingProtocolCreationDateTime": "DT", "HangingProtocolDefinitionSequence": "term", "NumberOfPriorsReferenced": "US"})],
    "PALETTE": [("ColorPaletteStorage", "", {"ContentLabel": "CS", "ContentDescription": "LO?"})],
    "IMPLANT": [("GenericImplantTemplateStorage", "", {"Manufacturer": "LO", "ImplantName": "LO", "ImplantSize": "SH!", "ImplantPartNumber": "LO"})],
    "IMPLANT ASSY": [("ImplantAssemblyTemplateStorage", "", {"ImplantAssemblyTemplateName": "LO", "Manufacturer": "LO", "ProcedureTypeCodeSequence": "term"})],
    "IMPLANT GROUP": [("ImplantTemplateGroupStorage", "", {"ImplantTemplateGroupName": "LO", "ImplantTemplateGroupIssuer": "LO"})],
}
TOP = ("HANGING PROTOCOL", "PALETTE", "IMPLANT", "IMPLANT ASSY", "IMPLANT GROUP")
NO_NUMBER = ("STEREOMETRIC", "SURFACE SCAN", *TOP)
VALUE = {"DA": date, "TM": clock, "DT": moment, "PN": person, "SH": lambda g: words(g, 16), "LO": lambda g: words(g, 64), "ST": lambda g: words(g, 60), "CS": lambda g: words(g, 16).upper(), "US": lambda g: int(g.integers(1, 99)), "IS": lambda g: str(g.integers(1, 99)), "type": lambda g: ["ORIGINAL", "PRIMARY"]}

HELPERS = '''def term(value, scheme, meaning):
    item = pydicom.Dataset()
    item.CodeValue, item.CodingSchemeDesignator, item.CodeMeaning = value, scheme, meaning
    return item
def scan(storage, number, syntax, place=None, **values):
    ds = pydicom.Dataset()
    ds.SOPClassUID, ds.SOPInstanceUID = getattr(uid, storage), f'1.2.826.0.1.{number}'
    if place:
        patient, study, series = place
        ds.PatientID, ds.PatientName = f'P{patient}', f'Smith^{patient}'
        ds.StudyInstanceUID, ds.StudyID = f'1.2.826.0.1.{patient}.{study}', f'S{study}'
        ds.StudyDate, ds.StudyTime = '20260102', '101500'
        ds.SeriesInstanceUID, ds.SeriesNumber = f'1.2.826.0.1.{patient}.{study}.{series}', series
    for name, value in values.items():
        setattr(ds, name, value)
    ds.file_meta = pydicom.dataset.FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = syntax
    ds.file_meta.MediaStorageSOPClassUID, ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPClassUID, ds.SOPInstanceUID
    return ds'''
# Follows the offsets of PS3.3, F.2.2, and gives (level, type, file) of each record.
WALK = '''def walk(path):
    ds = pydicom.dcmread(path)
    records = {item.seq_item_tell: item for item in ds.DirectoryRecordSequence}
    def level(offset, depth):
        while offset:
            record = records.pop(offset)
            yield depth, record.DirectoryRecordType, str(record.get('ReferencedSOPInstanceUIDInFile', '')), record
            yield from level(record.OffsetOfReferencedLowerLevelDirectoryEntity, depth + 1)
            offset = record.OffsetOfTheNextDirectoryRecord
    found = list(level(ds.OffsetOfTheFirstDirectoryRecordOfTheRootDirectoryEntity, 0))
    return found, len(records)'''


def drawn(p, gen, kind):
    storage, modality, elements = KINDS[kind][p.int(0, len(KINDS[kind]) - 1)]
    values, record = {}, {}
    if kind not in NO_NUMBER:
        values["InstanceNumber"] = record["InstanceNumber"] = str(p.int(1, 99))
    for name, vr in elements.items():
        if vr[-1] in "?!" and p.bool():
            if vr[-1] == "?":
                record[name] = None
            continue
        vr = vr.rstrip("?!")
        values[name] = record[name] = vr[1:] if vr[0] == "=" else ... if vr == "term" else VALUE[vr](gen)
    if kind == "ENCAP DOC":
        values["EncapsulatedDocument"] = b"%PDF"
    if kind == "HANGING PROTOCOL":
        record["HangingProtocolUserIdentificationCodeSequence"] = []
    if modality:
        values["Modality"] = modality
    return storage, values, record


def custom(p, gen, s, model):
    """A file under records that the user defines. Each level has its own record."""
    s.run("from pydicom.fileset import RecordNode")
    number = len(model) + 1
    levels = p.int(1, 6)
    s.run("above = None")
    for level in range(levels):
        s.run("record = pydicom.Dataset()", f"record.DirectoryRecordType = {'PATIENT' if level == 0 and levels > 1 else 'PRIVATE'!r}")
        if level == 0 and levels > 1:
            s.run(f"record.PatientID, record.PatientName = 'X{number}', 'Custom^{number}'")
        else:
            s.run(f"record.PrivateRecordUID = '1.2.3.{number}.{level + 1}'")
        s.run("node = RecordNode(record)", "node.parent = above" if level else "pass", "above = node")
    s.run(f"_ = fs.add_custom(scan('CTImageStorage', {number}, {EXPLICIT!r}), above)")
    model[f"1.2.826.0.1.{number}"] = ("PRIVATE", levels - 1, {}, None)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gen = rng(p)
    s = Script("import os", "from pydicom import uid", "from pydicom.fileset import FileSet")
    with tempfile.TemporaryDirectory() as folder:
        s.names["folder"] = folder
        harness.code("import tempfile\nfolder = tempfile.mkdtemp()")
        s.run(*HELPERS.replace("\ndef scan", "\0def scan").split("\0"), WALK, "fs = FileSet()")
        model: dict = {}  # {instance: (type, level, elements of the record, place)}
        for _ in range(p.int(1, 6)):
            if p.int(0, 9) == 9:
                custom(p, gen, s, model)
                continue
            kind = p.pick(list(KINDS))
            storage, values, record = drawn(p, gen, kind)
            place = None if kind in TOP else (p.int(1, 2), p.int(1, 2), p.int(1, 2))
            if place:  # a series has one modality
                values["Modality"], place = values["Modality"], (*place[:2], 10 * sorted(KINDS).index(kind) + place[2])
            number = len(model) + 1
            code = ", ".join(f"{k}={TERM if v is ... else repr(v)}" for k, v in values.items())
            s.run(f"_ = fs.add(scan({storage!r}, {number}, {p.pick([EXPLICIT, IMPLICIT])!r}, {place}, {code}))")
            model[f"1.2.826.0.1.{number}"] = (kind, 3 if place else 0, record, place)
            harness.feature("record type", kind)
        name = p.pick([None, "", "CD 1", "BACKUP_2026"])
        if name is not None:
            s.run(f"fs.ID = {name!r}")
        number = f"1.2.826.0.1.999.{p.int(1, 99)}"
        s.run(f"fs.UID = uid.UID({number!r})")
        s.run("path = os.path.join(folder, 'set')", "os.mkdir(path)", "fs.write(path)", "found, lost = walk(os.path.join(path, 'DICOMDIR'))")
        harness.note("kinds", ", ".join(x[0] for x in model.values()))
        s.check("sorted((file, depth, kind) for depth, kind, file, _ in found if file)", sorted((u, level, kind) for u, (kind, level, *_) in model.items()), "A file stands in the DICOMDIR under another type or at another level", "record types: type", WHY)
        s.check("lost", 0, "The offsets of the DICOMDIR do not reach each record", "record types: offsets", WHY)
        for u, (kind, _, record, place) in model.items():
            names = sorted(k for k, v in record.items() if v is not ...)
            if names:
                want = [None if record[k] is None else record[k] if isinstance(record[k], list) else str(record[k]) for k in names]
                s.check(f"[None if not e.value and e.VR != 'SQ' else list(e.value) if e.VR == 'SQ' or e.VM > 1 else str(e.value) for r in found if r[2] == {u!r} for e in map(r[3].__getitem__, {names})]", want, f"The record of a file ({kind}) has other values than the file", "record types: values", WHY)
            if place:
                s.check(f"[(i.PatientID, i.StudyInstanceUID, int(i.SeriesNumber)) for i in fs if str(i.SOPInstanceUID) == {u!r}]", [(f"P{place[0]}", f"1.2.826.0.1.{place[0]}.{place[1]}", place[2])], "A file stands under another patient, study or series", "record types: place", WHY)
        s.run("back = FileSet(os.path.join(path, 'DICOMDIR'))")
        s.check("sorted((str(i.SOPInstanceUID), str(i.load().SOPInstanceUID)) for i in back)", sorted((u, u) for u in model), "A file set that is read again loads other files", "record types: load", WHY)
        s.check("[back.ID or None, str(back.UID)]", [name or None, number], "The name of a file set is not kept", "record types: name", WHY)
        u = p.pick(sorted(model))
        keys = [(k, v) for k, v in model[u][2].items() if isinstance(v, str)]
        if keys:
            key, value = p.pick(keys)
            same = sorted(x for x, m in model.items() if m[2].get(key) == value)
            s.check(f"sorted(str(i.SOPInstanceUID) for i in back.find({key}={value!r}))", same, "find gives other files than those with the value", "record types: find", WHY)
        text = s.value("str(back)")
        for kind in {m[0] for m in model.values()}:
            count = sum(m[0] == kind for m in model.values())
            harness.check(kind in text, "The text of a file set does not name each kind of file", check="record types: text", expected=f"{count} {kind}", got=text[-600:], why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(6, 8, per=3), time_limit=25)
