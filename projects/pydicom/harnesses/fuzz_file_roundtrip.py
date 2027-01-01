#!/usr/bin/env python3
"""Fuzz writing and reading of DICOM data sets.

Each input is a data set with random elements of every value representation, nested sequences and private elements, in
one of the four uncompressed transfer syntaxes. Checks:

1. The written bytes are those of a small independent encoder (PS3.5, section 7).
2. A file from pydicom, and one from that encoder (sequences with or without lengths), is read with the values it holds.
3. A file that was read and written again, with or without a look at its values, does not change.
4. A file in one transfer syntax, saved in another, keeps every value.
5. ``defer_size``, ``specific_tags`` and ``stop_before_pixels`` give the same values as a full read.
"""

from dcmgen import BIG, DEFLATED, EXPLICIT, IMPLICIT, SYNTAX_NAMES, Element, Script, build, elements, encode, meta, note, rng, same_dataset, save

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom

WHY = "The file no longer says what the scanner or the clinic wrote into it."
SYNTAXES = [EXPLICIT, IMPLICIT, BIG, DEFLATED]
# Bytes of a value that depends on the byte order. pydicom documents that the caller swaps it (Dataset.save_as).
SWAPPED = ("OW", "OL", "OF", "OD", "OV")


def write(p, gen):
    syntax = harness.setting("transfer syntax", p.pick(SYNTAXES), EXPLICIT)
    implicit, big = syntax == IMPLICIT, syntax == BIG
    model = elements(p, gen, private=True)
    note(model)
    harness.note("transfer syntax", SYNTAX_NAMES[syntax])
    s = Script()
    build(s, model)
    meta(s, syntax)
    s.run("file = io.BytesIO()", f"pydicom.filewriter.write_dataset(raw := pydicom.filebase.DicomFileLike(file), (setattr(raw, 'is_implicit_VR', {implicit}), setattr(raw, 'is_little_endian', {not big}), ds)[-1])")
    s.check("file.getvalue()", encode(model, implicit, big), "A data set is written with other bytes than the DICOM standard gives", "write: bytes", WHY)
    save(s)
    s.run("back = pydicom.dcmread(file)")
    same_dataset(s, "back", model, "A value ({vr}) differs after the data set is written to a file and read back", "write: read back", WHY, implicit=implicit)
    if p.bool():
        s.run("again = io.BytesIO()", "back.save_as(again)")
        s.check("again.getvalue() == file.getvalue()", True, "A file changes when it is read and saved without an edit", "write: saved again", WHY)


def read(p, gen):
    """A file of another program."""
    syntax = harness.setting("transfer syntax", p.pick(SYNTAXES[:3]), EXPLICIT)
    implicit, big = syntax == IMPLICIT, syntax == BIG
    undefined = p.bool()
    model = elements(p, gen, private=True)
    note(model)
    harness.note("transfer syntax", SYNTAX_NAMES[syntax])
    harness.note("sequences", "with delimiters" if undefined else "with lengths")
    s = Script()
    s.run("head = pydicom.Dataset()")
    meta(s, syntax, "head")
    save(s, "head", "start")
    body = encode(model, implicit, big, undefined)
    s.run(f"content = start.getvalue() + {body!r}", "back = pydicom.dcmread(io.BytesIO(content))")
    if p.bool():  # the values are converted at the first access, and written from the converted form
        s.run("str(back)")
    s.run("again = io.BytesIO()", "back.save_as(again)")
    s.check("again.getvalue() == content", True, "A file changes when it is read and saved without an edit", "read: saved again", WHY)
    same_dataset(s, "back", model, "A value ({vr}) of a file is read wrongly", "read: values", WHY, implicit=implicit)


def convert(p, gen):
    first, second = p.pick(SYNTAXES), p.pick(SYNTAXES)
    model = elements(p, gen, private=IMPLICIT != first, skip=SWAPPED if BIG in (first, second) else ())
    note(model)
    harness.note("transfer syntaxes", f"{SYNTAX_NAMES[first]}, then {SYNTAX_NAMES[second]}")
    s = Script()
    build(s, model)
    meta(s, first)
    save(s)
    s.run("ds = pydicom.dcmread(file)", f"ds.file_meta.TransferSyntaxUID = {second!r}", "second = io.BytesIO()")
    s.run(f"pydicom.dcmwrite(second, ds, implicit_vr={second == IMPLICIT}, little_endian={second != BIG})", "second.seek(0)", "back = pydicom.dcmread(second)")
    same_dataset(s, "back", model, "A value ({vr}) changes when a file is saved in another transfer syntax", "convert: values", WHY, implicit=second == IMPLICIT)


def in_order(model):
    """The elements in the order of their tags, as a file holds them: digital signatures follow the pixel data."""
    return sorted(model, key=lambda e: e.tag)


def partly(p, gen):
    syntax = p.pick(SYNTAXES)
    model = elements(p, gen)
    if not any(e.tag == 0x7FE00010 for e in model) and syntax != DEFLATED:
        model.append(Element(0x7FE00010, "PixelData", "OW", [bytes(range(64))]))
    note(model)
    s = Script()
    build(s, model[:-1] if model[-1].keyword == "PixelData" else model)
    if model[-1].keyword == "PixelData":
        s.run("ds.add_new(0x7FE00010, 'OW', bytes(range(64)))")
    meta(s, syntax)
    how = p.pick(["defer", "tags", "stop"])
    harness.note("option", how)
    if how == "defer":
        s.run("import os, tempfile", "path = os.path.join(folder := tempfile.mkdtemp(), 'image.dcm')", "ds.save_as(path, enforce_file_format=True)")
        try:
            s.run(f"back = pydicom.dcmread(path, defer_size={p.pick([8, 16, 40])})")
            same_dataset(s, "back", in_order(model), "A value ({vr}) differs when it is read late (defer_size)", "partly: defer_size", WHY, implicit=syntax == IMPLICIT)
        finally:
            s.run("import shutil", "shutil.rmtree(folder)")
        return
    save(s)
    if how == "tags":
        chosen = [e for e in model if p.bool()] or model[:1]
        s.run(f"back = pydicom.dcmread(file, specific_tags={[e.keyword for e in chosen]})")
        model = chosen
    else:
        s.run("back = pydicom.dcmread(file, stop_before_pixels=True)")
        # As documented, pydicom also leaves out what follows the pixel data, such as (FFFA,FFFA) DigitalSignaturesSequence.
        if any(e.keyword == "PixelData" for e in model):
            model = [e for e in model if e.tag < 0x7FE00010]
    same_dataset(s, "back", in_order(model), "A value ({vr}) differs when only a part of the file is read", f"partly: {how}", WHY, implicit=syntax == IMPLICIT)


MODES = [write, read, convert, partly]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("scenario", mode.__name__)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12), time_limit=20)
