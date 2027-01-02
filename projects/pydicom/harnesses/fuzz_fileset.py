#!/usr/bin/env python3
"""Fuzz DICOMDIR file sets, the index of the scans on a CD or a USB stick (PS3.10 and PS3.3, annex F).

Each input is a group of patients with studies, series and images, and a list of steps: add, write, read again, remove,
copy. Checks:

1. The file set lists every image that was added and not removed, under its patient, study and series.
2. Each entry loads the image that it stands for, before and after the file set is written.
3. The folder on the disk holds one file for each image, and nothing that was removed.
4. ``find`` gives the images with a value, and ``find_values`` the values that there are.
"""

import os
import tempfile

from dcmgen import EXPLICIT, IMPLICIT, Script, meta, person, rng

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom  # noqa: F401
    import pydicom.fileset

WHY = "A scan on the CD of a patient cannot be found, or stands under another patient."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gen = rng(p)
    s = Script("import os", "from pydicom.fileset import FileSet")
    with tempfile.TemporaryDirectory() as folder:
        s.names["folder"] = folder
        harness.code("import tempfile\nfolder = tempfile.mkdtemp()")
        s.run(
            "def scan(patient, name, study, series, number, syntax):\n"
            "    ds = pydicom.Dataset()\n"
            "    ds.SOPClassUID, ds.SOPInstanceUID = '1.2.840.10008.5.1.4.1.1.2', f'1.2.826.0.1.{patient}.{study}.{series}.{number}'\n"
            "    ds.PatientID, ds.PatientName = f'P{patient}', name\n"
            "    ds.StudyInstanceUID, ds.StudyID = f'1.2.826.0.1.{patient}.{study}', f'S{study}'\n"
            "    ds.StudyDate, ds.StudyTime, ds.StudyDescription, ds.AccessionNumber = '20260102', '101500', 'Chest', ''\n"
            "    ds.SeriesInstanceUID, ds.SeriesNumber, ds.Modality = f'1.2.826.0.1.{patient}.{study}.{series}', series, 'CT'\n"
            "    ds.InstanceNumber = number\n"
            "    ds.file_meta = pydicom.dataset.FileMetaDataset()\n"
            "    ds.file_meta.TransferSyntaxUID = syntax\n"
            "    ds.file_meta.MediaStorageSOPClassUID, ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPClassUID, ds.SOPInstanceUID\n"
            "    return ds"
        )
        s.run("fs = FileSet()")
        model: dict = {}
        names = {i: person(gen) for i in range(1, 4)}
        written, places = None, 0
        steps = []

        def look(name, check):
            s.check(f"sorted(str(i.SOPInstanceUID) for i in {name})", sorted(model), "A file set lists other images than were added", f"{check}: list", WHY)
            s.check(f"[u for u, i in ((str(i.SOPInstanceUID), i.load()) for i in {name}) if str(i.SOPInstanceUID) != u]", [], "An entry of a file set loads another image", f"{check}: load", WHY)
            s.check(f"sorted((i.PatientID, i.StudyInstanceUID, i.SeriesNumber, i.InstanceNumber) for i in {name})", sorted((f"P{a}", f"1.2.826.0.1.{a}.{b}", c, d) for a, b, c, d in model.values()), "An image of a file set stands under another patient, study or series", f"{check}: records", WHY)
            s.check(f"sorted({name}.find_values('PatientID'))", sorted({f"P{a}" for a, *_ in model.values()}), "find_values gives other values than the images have", f"{check}: find_values", WHY)
            if model:
                patient = sorted(model.values())[p.int(0, len(model) - 1)][0]
                s.check(f"sorted(str(i.SOPInstanceUID) for i in {name}.find(PatientID='P{patient}'))", sorted(u for u, v in model.items() if v[0] == patient), "find gives other images than those with the value", f"{check}: find", WHY)

        for _ in range(p.int(2, 6)):
            act = p.pick(["add", "write", "remove", "reload", "copy", "add", "update"])
            if act == "add":
                for _ in range(p.int(1, 4)):
                    a, b, c, d = p.int(1, 3), p.int(1, 2), p.int(1, 2), p.int(1, 4)
                    s.run(f"_ = fs.add(scan({a}, {names[a]!r}, {b}, {c}, {d}, {p.pick([EXPLICIT, IMPLICIT])!r}))")
                    model[f"1.2.826.0.1.{a}.{b}.{c}.{d}"] = (a, b, c, d)
            elif act == "remove" and model:
                victim = sorted(model)[p.int(0, len(model) - 1)]
                s.run(f"fs.remove(fs.find(SOPInstanceUID={victim!r}))")
                del model[victim]
            elif act == "write" and model:
                if written:
                    s.run("fs.write()")
                else:
                    places += 1
                    s.run(f"path = os.path.join(folder, 'set{places}')", "os.mkdir(path)", "fs.write(path)")
                    written = True
                s.check("sum(len(files) for _, _, files in os.walk(path)) - 1  # images on the disk", len(model), "The folder of a file set holds another number of images than the file set", "write: files", WHY)
            elif act == "reload" and written and "write" in steps[-1:]:
                s.run(p.pick(["fs = FileSet(os.path.join(path, 'DICOMDIR'))", "fs = FileSet(pydicom.dcmread(os.path.join(path, 'DICOMDIR')))"]))
            elif act == "update" and written and "reload" in steps[-1:] and len(model) > 1:  # only the DICOMDIR is written again
                victim = sorted(model)[p.int(0, len(model) - 1)]
                s.run(f"fs.remove(fs.find(SOPInstanceUID={victim!r}))", "fs.write(use_existing=True)")
                del model[victim]
                s.check("sum(len(files) for _, _, files in os.walk(path)) - 1  # images on the disk", len(model), "The folder of a file set holds another number of images than the file set", "update: files", WHY)
            elif act == "copy" and model and written:
                places += 1
                s.run(f"other = os.path.join(folder, 'set{places}')", "os.mkdir(other)", "twin = fs.copy(other)")
                look("twin", "copy")
            else:
                continue
            steps.append(act)
            look("fs", act)
        harness.note("steps", ", ".join(steps))
        harness.note("images left", len(model))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(5, 6, per=2), time_limit=25)
