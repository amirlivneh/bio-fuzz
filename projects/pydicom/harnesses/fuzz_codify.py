#!/usr/bin/env python3
"""Fuzz ``pydicom codify``, which writes the Python code that creates a DICOM file.

Each input is a data set with random elements, nested sequences and private elements. Checks:

1. The code runs, and the data set that it creates has every value of the original.
2. ``code_file`` does the same for a file.
"""

import os
import tempfile

from dcmgen import EXPLICIT, IMPLICIT, Script, build, elements, meta, note, rng, same_dataset

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom  # noqa: F401
    import pydicom.util.codify

WHY = "A file that is made from the code has other values than the file that the code describes."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gen = rng(p)
    model = elements(p, gen, private=True)
    note(model)
    s = Script("from pydicom.util import codify")
    build(s, model)
    syntax = p.pick([EXPLICIT, IMPLICIT])
    meta(s, syntax)
    with tempfile.TemporaryDirectory() as folder:
        s.names["path"] = os.path.join(folder, "scan.dcm")
        harness.code("path = 'scan.dcm'")
        s.run("ds.save_as(path, enforce_file_format=True)")
        if p.bool():
            s.run("code = codify.code_file(path, include_private=True)")
        else:
            s.run("code = codify.code_file_from_dataset(pydicom.dcmread(path), include_private=True)")
        harness.note("code", s["code"][-1500:])
        s.run("made = {}", "exec(code, made)", "made = made['ds']")
        same_dataset(s, "made", model, "The code of codify creates a data set with another value ({vr})", "codify: values", WHY, implicit=syntax == IMPLICIT, numbers=True)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, 4, per=3), time_limit=20)
