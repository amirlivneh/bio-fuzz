#!/usr/bin/env python3
"""Fuzz the Python values of DICOM elements: numbers as text, dates, times and names.

Checks, with Python's own ``datetime``, ``decimal`` and ``float`` as the reference:

1. DS and IS keep the text and the number, also after a pickle, a copy and a file.
2. ``format_number_as_ds`` and ``auto_format`` give a valid text of at most 16 characters that is as close as Python's
   own formats of that length.
3. DA, TM and DT have the date, the time and the time zone of their text, and give the text back.
4. The parts of a person name are those of its text, and ``from_named_components`` puts them together again.
5. ``MultiValue`` behaves like a list.
6. A name from bytes in a character set, and a number from a number of another kind, keep their value.
"""

import datetime
import math

from dcmgen import EXPLICIT, Script, clock, date, decimal, moment, one, person, rng, save, meta

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom  # noqa: F401
    import pydicom.valuerep

WHY = "A dose, a position or a date of the patient changes without a word."


def number(p, gen):
    """A float as a program computes it."""
    kind = p.int(0, 5)
    x = float(gen.normal() * 10.0 ** p.int(-12, 10))
    return [x, float(round(x, 3)), math.pi * 10.0 ** p.int(-8, 12), -x, float(gen.integers(-(10**6), 10**6)) / 7, float(gen.integers(1, 10**12))][kind]


def shortest_error(x: float) -> float:
    """The error of the best text with at most 16 characters from Python's own formats."""
    best = math.inf
    for digits in range(1, 18):
        for text in (f"{x:.{digits}g}", f"{x:.{digits}f}", f"{x:.{digits}e}"):
            if len(text) <= 16:
                best = min(best, abs(float(text) - x))
    return best


def formatted(p, gen):
    x = number(p, gen)
    s = Script("from pydicom.valuerep import DSdecimal, DSfloat, format_number_as_ds", "from decimal import Decimal")
    way = p.pick([f"format_number_as_ds({x!r})", f"str(DSfloat({x!r}, auto_format=True))", f"str(DSdecimal(Decimal({str(x)!r}), auto_format=True))", f"format_number_as_ds(Decimal({str(x)!r}))"])
    text = s.value(way)
    harness.check(len(text) <= 16, "A number becomes a decimal string of more than 16 characters", check="format: length", expected="at most 16", got=len(text), why=WHY)
    harness.check(abs(float(text) - x) <= 10.001 * shortest_error(x) + abs(x) * 1e-15, "A number loses more digits than a decimal string of 16 characters has to", check="format: digits", expected=x, got=float(text), why=WHY)
    if p.bool():
        s.run("ds = pydicom.Dataset()", f"ds.SliceThickness = {way.removeprefix('str(').removesuffix(')') if way.startswith('str(') else way}")
        meta(s, EXPLICIT)
        save(s)
        s.check("float(pydicom.dcmread(file).SliceThickness)", float(text), "A decimal string has another value after a file round trip", "format: file", WHY)


def numbers(p, gen):
    s = Script("import copy, pickle", "from pydicom.valuerep import DSdecimal, DSfloat, IS")
    if p.int(0, 2) == 2:
        text = one(gen, "IS")
        text = p.pick([text, "+" + text.lstrip("-"), text + " " if len(text) < 12 else text])[:12]
        s.run(f"value = IS({text!r})")
        s.check("int(value)", int(text), "IS has another number than its text", "numbers: IS", WHY)
    else:
        text = decimal(gen)
        kind = p.pick(["DSfloat", "DSdecimal"])
        s.run(f"value = {kind}({text!r})")
        s.check("float(value)", float(text), f"{kind} has another number than its text", f"numbers: {kind}", WHY)
        s.check("str(value)", text.strip(), f"{kind} does not keep its text", f"numbers: {kind} text", WHY)
        s.check(f"value == {float(text)!r}" if kind == "DSfloat" else f"value == __import__('decimal').Decimal({text!r})", True, f"{kind} is not equal to its number", f"numbers: {kind} equal", WHY)
    way = p.pick(["pickle.loads(pickle.dumps(value))", "copy.deepcopy(value)", "copy.copy(value)"])
    s.run(f"other = {way}")
    if type(s["value"]).__name__ == "DSdecimal":  # a copy has the same number, but may write it without its plus sign
        s.check("(other == value, type(other) is type(value))", (True, True), "A number differs after a copy or a pickle", "numbers: copy", WHY)
        return
    s.check("(str(other), other == value, hash(other) == hash(value), type(other) is type(value))", (str(s["value"]), True, True, True), "A number differs after a copy or a pickle", "numbers: copy", WHY)


def dates(p, gen):
    s = Script("import copy, pickle", "from pydicom.valuerep import DA, DT, TM")
    kind = p.pick(["DA", "TM", "DT"])
    if kind == "DA":
        text = date(gen)
        want = datetime.date(int(text[:4]), int(text[4:6]), int(text[6:8]))
        shown = "value.isoformat()"
    elif kind == "TM":
        text = clock(gen)
        whole, _, part = text.partition(".")
        want = datetime.time(*(int(whole[i : i + 2]) for i in range(0, len(whole), 2)), microsecond=int(part.ljust(6, "0")) if part else 0) if len(whole) == 6 else datetime.time(*(int(whole[i : i + 2]) for i in range(0, len(whole), 2)))
        shown = "value.isoformat()"
    else:
        text = moment(gen)
        sign = next((c for c in "+-" if c in text), "")
        rest, _, zone = text.partition(sign) if sign else (text, "", "")
        whole, _, part = rest.partition(".")
        tz = datetime.timezone((-1 if sign == "-" else 1) * datetime.timedelta(hours=int(zone[:2]), minutes=int(zone[2:]))) if zone else None
        fields = [int(whole[8 + i : 10 + i]) for i in range(0, len(whole) - 8, 2)]
        fields += [0] * (3 - len(fields))
        want = datetime.datetime(int(whole[:4]), int(whole[4:6]), int(whole[6:8]), *fields, int(part.ljust(6, "0")) if part else 0, tz)
        shown = "value.isoformat()"
    if zone_refused(text):
        return
    s.run(f"value = {kind}({text!r})")
    s.check(shown, want.isoformat(), f"{kind} has another date or time than its text", f"dates: {kind}", WHY)
    s.check("str(value)", text, f"{kind} does not keep its text", f"dates: {kind} text", WHY)
    s.run(f"other = {p.pick(['pickle.loads(pickle.dumps(value))', 'copy.deepcopy(value)', f'{kind}(value)'])}")
    s.check("(str(other), other == value)", (text, True), f"{kind} differs after a copy or a pickle", f"dates: {kind} copy", WHY)
    # From a Python object, which has no text.
    s.run("import datetime", f"made = {kind}({want!r})", f"again = {kind}(str(made))")
    s.check("again.isoformat()", want.isoformat(), f"The text of a {kind} that is made from a Python object has another date or time", f"dates: {kind} from Python", WHY)
    s.run("pydicom.config.datetime_conversion = True")
    try:
        s.run("ds = pydicom.Dataset()", f"ds.add_new({ {'DA': '0x00080020', 'TM': '0x00080030', 'DT': '0x0008002A'}[kind] }, {kind!r}, {want!r})")
        meta(s, EXPLICIT)
        save(s)
        s.check(f"pydicom.dcmread(file)[{ {'DA': '0x00080020', 'TM': '0x00080030', 'DT': '0x0008002A'}[kind] }].value.isoformat()", want.isoformat(), f"A {kind} changes in a file", f"dates: {kind} file", WHY)
    finally:
        pydicom.config.datetime_conversion = False


def zone_refused(text):
    """-0000 is not a valid time zone (PS3.5, table 6.2-1)."""
    return text.endswith("-0000")


def names(p, gen):
    s = Script("import copy, pickle", "from pydicom.valuerep import PersonName")
    groups = [person(gen), "山田^太郎", "やまだ^たろう"][: p.pick([1, 2, 3])]
    text = "=".join(groups)
    s.run(f"name = PersonName({text!r})")
    s.check("str(name)", text, "A person name does not keep its text", "names: text", WHY)
    s.check("[name.alphabetic, name.ideographic, name.phonetic]", groups + [""] * (3 - len(groups)), "A person name has other groups than its text", "names: groups", WHY)
    parts = groups[0].split("^")
    parts += [""] * (5 - len(parts))
    s.check("[name.family_name, name.given_name, name.middle_name, name.name_prefix, name.name_suffix]", parts, "A person name has other parts than its text", "names: parts", WHY)
    s.run(f"made = PersonName.from_named_components(family_name={parts[0]!r}, given_name={parts[1]!r}, middle_name={parts[2]!r}, name_prefix={parts[3]!r}, name_suffix={parts[4]!r}" + "".join(f", {k}_{kind}={v!r}" for kind, group in zip(("ideographic", "phonetic"), groups[1:]) for k, v in zip(("family_name", "given_name"), group.split("^"))) + ")")
    s.check("(str(made), made == name)", (text, True), "from_named_components puts a person name together wrongly", "names: components", WHY)
    s.run(f"other = {p.pick(['pickle.loads(pickle.dumps(name))', 'copy.deepcopy(name)', 'PersonName(name)'])}")
    s.check("(str(other), other == name, hash(other) == hash(name))", (text, True, True), "A person name differs after a copy or a pickle", "names: copy", WHY)


def lists(p, gen):
    """A MultiValue of an element, next to a list with the same changes."""
    s = Script("import copy, pickle")
    values = [float(decimal(gen)) for _ in range(p.int(2, 6))]
    s.run("ds = pydicom.Dataset()", f"ds.ImageType = {[f'V{i}' for i in range(len(values))]}", f"ds.PixelSpacing = {values}")
    keyword, plain = p.pick([("PixelSpacing", values), ("ImageType", [f"V{i}" for i in range(len(values))])])
    new = (lambda: float(gen.integers(0, 99))) if keyword == "PixelSpacing" else (lambda: f"N{gen.integers(0, 99)}")
    plain = list(plain)
    for _ in range(p.int(1, 5)):
        act = p.pick(["append", "insert", "set", "del", "extend", "slice", "sort", "reverse", "pop"])
        i, v = p.int(0, max(len(plain) - 1, 0)), new()
        line = {
            "append": f"values.append({v!r})",
            "insert": f"values.insert({i}, {v!r})",
            "set": f"values[{i}] = {v!r}",
            "del": f"del values[{i}]",
            "extend": f"values.extend({[v, new()]!r})",
            "slice": f"values[{i}:{i + 2}] = {[v]!r}",
            "sort": "values.sort()",
            "reverse": "values.reverse()",
            "pop": f"values.pop({i})",
        }[act]
        if act in ("del", "pop") and len(plain) < 3:
            continue
        exec(line, {"values": plain})  # noqa: S102
        s.run(line.replace("values", f"ds.{keyword}"))
    cast = "float" if keyword == "PixelSpacing" else "str"
    s.check(f"[{cast}(v) for v in ds.{keyword}]", plain, "The values of an element differ from a list with the same changes", "lists: values", WHY)
    s.check(f"ds.{keyword} == {plain!r}", True, "The values of an element are not equal to the same list", "lists: equal", WHY)
    s.run(f"other = {p.pick(['pickle.loads(pickle.dumps(ds))', 'copy.deepcopy(ds)'])}")
    s.check(f"[{cast}(v) for v in other.{keyword}]", plain, "The values of an element differ after a copy or a pickle", "lists: copy", WHY)


def named_bytes(p, gen):
    """The parts of a name as another program stores them: bytes in the character set of the file."""
    codec, sets = p.pick([("iso2022_jp", ["", "ISO 2022 IR 87"]), ("utf-8", ["ISO_IR 192"]), ("euc_kr", ["", "ISO 2022 IR 149"])])
    family, given = ("김", "희중") if codec == "euc_kr" else ("山田", "太郎")
    first = person(gen).split("^")
    first += [""] * (2 - len(first))
    escape = (lambda text: b"\x1b$)C" + text.encode(codec)) if codec == "euc_kr" else (lambda text: text.encode(codec))
    s = Script("from pydicom.valuerep import PersonName", "from pydicom.charset import convert_encodings")
    s.run(f"name = PersonName.from_named_components(family_name={first[0].encode()!r}, given_name={first[1].encode()!r}, family_name_ideographic={escape(family)!r}, given_name_ideographic={escape(given)!r}, encodings=convert_encodings({sets!r}))")
    s.check("str(name)", f"{first[0]}^{first[1]}={family}^{given}", "from_named_components puts a person name of bytes together wrongly", "names: bytes", WHY)
    veterinary = p.bool()
    if veterinary:
        s.run("pet = PersonName.from_named_components_veterinary(responsible_party_name='Smith', patient_name='Rex')")
        s.check("str(pet)", "Smith^Rex", "from_named_components_veterinary puts a name together wrongly", "names: veterinary", WHY)


def converted(p, gen):
    """A number of one kind made from a number of another kind."""
    s = Script("from decimal import Decimal", "from pydicom.valuerep import DSdecimal, DSfloat")
    text = decimal(gen)
    first, second = p.pick(["DSfloat", "DSdecimal"]), "DSfloat"
    if first == "DSdecimal" and p.bool():  # a DSdecimal from a float is refused, as documented
        second = "DSdecimal"
    s.run(f"value = {first}({text!r})", f"other = {second}(value)")
    s.check("float(other)", float(text), f"{second} from a {first} has another number", "numbers: converted", WHY)
    if first == second:
        s.check("str(other)", text, f"{second} from a {first} does not keep its text", "numbers: converted text", WHY)
    x = number(p, gen)
    s.run(f"made = {first}({x!r}, auto_format=True)" if first == "DSfloat" else f"made = {first}(Decimal({str(x)!r}), auto_format=True)", f"again = {first}(made)")
    s.check("(str(again), again.auto_format, len(str(again)) <= 16)", (str(s["made"]), True, True), "A number with auto_format changes when it is copied", "numbers: converted auto_format", WHY)


MODES = [formatted, numbers, dates, names, lists, named_bytes, converted]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("scenario", mode.__name__)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=14), time_limit=20)
