#!/usr/bin/env python3
"""Fuzz the JSON form of DICOM (PS3.18, annex F), which web services exchange.

Each input is a data set with random elements of every value representation. Checks:

1. ``to_json_dict`` gives the JSON that a small model of annex F gives.
2. ``from_json`` of pydicom's JSON, and of the model's JSON, gives the values back.
3. Bulk data that is kept apart, behind a URI, comes back in the right element.
"""

import base64
import json

from dcmgen import BINARY, Element, Script, build, elements, note, person, rng, same_dataset

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom  # noqa: F401

WHY = "A web service or an archive gets other values than the file holds."


def model_json(model) -> dict:
    out = {}
    for e in model:
        entry = {"vr": e.vr}
        if e.vr == "SQ":
            if e.values:
                entry["Value"] = [model_json(item) for item in e.values]
        elif e.vr in BINARY:
            if e.values and e.values[0]:
                entry["InlineBinary"] = base64.b64encode(e.values[0]).decode()
        elif e.values:
            if e.vr == "PN":
                entry["Value"] = [{k: part for k, part in zip(("Alphabetic", "Ideographic", "Phonetic"), v.split("=")) if part} for v in e.values]
            elif e.vr == "AT":
                entry["Value"] = [f"{v:08X}" for v in e.values]
            elif e.vr == "DS":
                entry["Value"] = [float(v) for v in e.values]
            elif e.vr == "IS":
                entry["Value"] = [int(v) for v in e.values]
            else:
                entry["Value"] = e.values
        out[f"{e.tag:08X}"] = entry
    return out


def first_difference(got, want, path=""):
    """(path, expected, actual) of the first difference of two JSON values."""
    if isinstance(want, dict) and isinstance(got, dict):
        if sorted(want) != sorted(got):
            return path, sorted(want), sorted(got)
        pairs = [(f"[{k!r}]", want[k], got[k]) for k in want]
    elif isinstance(want, list) and isinstance(got, list):
        if len(want) != len(got):
            return path, want, got
        pairs = [(f"[{i}]", a, b) for i, (a, b) in enumerate(zip(want, got))]
    else:
        return None if want == got and isinstance(want, str) == isinstance(got, str) else (path, want, got)
    for step, a, b in pairs:
        found = first_difference(b, a, path + step)
        if found:
            return found
    return None


def asian(p, model):
    """Some of the names get their ideographic and phonetic parts."""
    for e in model:
        if e.vr == "SQ":
            for item in e.values:
                asian(p, item)
        elif e.vr == "PN" and e.values and p.bool():
            e.values = [v + p.pick(["=山田^太郎", "=山田^太郎=やまだ^たろう"]) for v in e.values]


def there(p, gen):
    model = elements(p, gen, private=True)
    if not any(e.vr == "PN" for e in model) and p.bool():
        model = sorted([e for e in model if e.tag != 0x00100010] + [Element(0x00100010, "PatientName", "PN", [person(gen)])], key=lambda e: e.tag)
    asian(p, model)
    note(model)
    s = Script("import json")
    build(s, model)
    way = p.pick(["ds.to_json_dict()", "json.loads(ds.to_json())"])
    s.run(f"text = {way}")
    found = first_difference(json.loads(json.dumps(s["text"])), model_json(model))
    if found:
        path, want, got = found
        s.check(f"sorted(text{path})" if isinstance(s.names["text"], dict) and isinstance(want, list) and isinstance(eval(f"text{path}", s.names), dict) else f"text{path}", want, "A value differs in the JSON of a data set", "to JSON", WHY)
    s.run(f"back = pydicom.Dataset.from_json({p.pick(['text', 'json.dumps(text)'])})")
    same_dataset(s, "back", model, "A value ({vr}) changes when a data set goes to JSON and back", "to JSON and back", WHY, numbers=True)


def bulk(p, gen):
    model = elements(p, gen, private=True)
    note(model)
    s = Script("import json")
    build(s, model)
    threshold = p.pick([1, 8, 16])
    s.run("store = {}")
    s.run("def keep(element):\n    store[f'https://example.org/bulk/{len(store)}'] = element.value\n    return f'https://example.org/bulk/{len(store) - 1}'")
    s.run(f"text = ds.to_json(bulk_data_threshold={threshold}, bulk_data_element_handler=keep)")
    s.run(p.pick(["back = pydicom.Dataset.from_json(text, bulk_data_uri_handler=lambda uri: store[uri])", "back = pydicom.Dataset.from_json(text, bulk_data_uri_handler=lambda tag, vr, uri: store[uri])"]))
    same_dataset(s, "back", model, "A value ({vr}) changes when its bulk data is kept behind a URI", "bulk data", WHY, numbers=True)


MODES = [there, bulk]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("scenario", mode.__name__)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=20), time_limit=20)
