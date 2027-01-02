#!/usr/bin/env python3
"""Fuzz the tools around pydicom's data sets. The last byte of an input picks one of them:

- ``show``: ``pydicom show`` prints the element that its path names, and the lists of one or all levels.
- ``views``: ``walk``, ``group_dataset``, slices, ``dir``, ``top``, ``formatted_lines``, ``remove_private_tags`` and ``read_partial``.
- ``private``: private blocks of several makers in one group: each maker finds its own values, before and after a file.
- ``lean``: the small reader ``leanread`` gives the elements of the file.
- ``separators``: hooks that repair numbers with a wrong separator or a wrong type.
- ``names``: names of persons and animals from their parts, in three ways of writing.
- ``legacy``: the older pixel data handlers give the image of the newer decoders.
- ``buffers``: pixel data that is written from an open file.
- ``limits``: with strict settings, values within the limits of their type are accepted and others refused.
- ``codes``: the coded terms of structured reports, by name, in the lists of PS3.16, and with their old SNOMED codes.
- ``dump``: hexadecimal listings, and the search for bytes in a file.
"""

import os
import tempfile

import numpy as np
from dcmgen import BINARY, BIG, EXPLICIT, IMPLICIT, Element, Script, build, clock, date, dictionary_table, elements, encode, encoded, image, meta, module, moment, note, one, plain, rng, same_dataset, save, words

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom  # noqa: F401
    import pydicom.cli.main
    import pydicom.cli.show
    import pydicom.pixel_data_handlers
    import pydicom.sr.codedict
    import pydicom.util.dump
    import pydicom.util.fixer
    import pydicom.util.hexutil
    import pydicom.util.leanread

WHY = "The tool shows or returns something else than the file holds."


def leaves(model, path=()):
    """Every element with the way to it: [(element, ((keyword or tag, index), ...))]."""
    for e in model:
        yield e, path
        if e.vr == "SQ":
            for i, item in enumerate(e.values):
                yield from leaves(item, (*path, (e, i)))


def spell(p, e):
    return e.keyword if e.keyword and p.bool() else f"({e.tag >> 16:04x},{e.tag & 0xFFFF:04X})"


def show(p, gen, folder):
    model = elements(p, gen, private=True)
    s = Script("import contextlib", "from pydicom.cli.main import main")
    build(s, model)
    meta(s, EXPLICIT)
    s.names["path"] = os.path.join(folder, "scan.dcm")
    harness.code("path = 'scan.dcm'")
    s.run("ds.save_as(path, enforce_file_format=True)", "ds = pydicom.dcmread(path)")
    s.run("def show(*words):\n    with contextlib.redirect_stdout(io.StringIO()) as out:\n        main(['show', *words])\n    return out.getvalue()")
    way = p.pick(["element", "element", "all", "top", "item", "no private"])
    harness.feature("show", way)
    every = list(leaves(model))
    if way == "all":
        s.check("show(path) == str(ds) + chr(10)", True, "pydicom show prints something else than the data set", "show: all", WHY)
    elif way == "top":
        s.run("lines = show(path, '--top').splitlines()")
        s.check("[x[:12].strip() for x in lines if x[:1] == '(']", ["(0002,0000)", "(0002,0001)", "(0002,0002)", "(0002,0003)", "(0002,0010)", "(0002,0012)", "(0002,0013)", *(f"({e.tag >> 16:04X},{e.tag & 0xFFFF:04X})" for e in model)], "pydicom show --top lists other elements than the top level has", "show: top", WHY)
    elif way == "no private":
        s.check("[x.strip()[:11] for x in show(path, '-x').splitlines() if x.strip()[:1] == '(' and x.strip()[:5] != '(0002']", [f"({e.tag >> 16:04X},{e.tag & 0xFFFF:04X})" for e, _ in every if e.keyword], "pydicom show -x lists other elements than the standard ones", "show: no private", WHY)
    elif way == "item":
        items = [(e, path) for e, path in every if e.vr == "SQ" and e.values]
        if items:
            e, path = p.pick(items)
            k = p.int(0, len(e.values) - 1)
            spec = ".".join([*(f"{spell(p, x)}[{i}]" for x, i in path), f"{spell(p, e)}[{k if p.bool() else k - len(e.values)}]"])
            if e.values[k]:
                s.check(f"[x[:11] for x in show(path + '::{spec}').splitlines() if x[:1] == '(']", [f"({x.tag >> 16:04X},{x.tag & 0xFFFF:04X})" for x in e.values[k]], "pydicom show prints another item than the path names", "show: item", WHY)
    else:
        for _ in range(3):
            e, path = p.pick(every)
            if e.vr == "SQ" or not e.values or e.vr in BINARY:
                continue
            spec = ".".join([*(f"{spell(p, x)}[{i}]" for x, i in path), spell(p, e)])
            code = "ds" + "".join(f"[0x{x.tag:08X}].value[{i}]" for x, i in path) + f"[0x{e.tag:08X}].value"
            zero = e.values[0] in (0, 0.0) and len(e.values) == 1 or e.vr in ("DS", "IS") and len(e.values) == 1 and float(e.values[0]) == 0
            s.check(f"show(path + '::{spec}')[:200]", (str(s.value(code)) + "\n")[:200], "pydicom show prints another value than the element has", f"show: element{' with the value 0' if zero else ''}", WHY)


def views(p, gen, folder):
    model = elements(p, gen, most=12, private=True)
    note(model)
    s = Script()
    build(s, model)
    if p.bool():  # elements of a file are read at the first access
        meta(s, EXPLICIT)
        save(s)
        s.run("ds = pydicom.dcmread(file)")
    way = p.pick(["walk", "group", "slice", "dir", "lines", "private", "partial", "pop"])
    harness.feature("views", way)
    every, tags = list(leaves(model)), [e.tag for e in model]
    if way == "walk":
        deep = p.bool()
        s.run("seen = []", f"ds.walk(lambda where, e: seen.append(int(e.tag)), recursive={deep})")
        s.check("seen", [e.tag for e, _ in every] if deep else tags, "walk visits other elements than the data set has", "views: walk", WHY)
        s.check("[int(e.tag) for e in ds.iterall()]", [e.tag for e, _ in every], "iterall gives other elements than the data set has", "views: iterall", WHY)
    elif way == "group":
        for group in sorted({t >> 16 for t in tags})[:3]:
            s.check(f"[int(e.tag) for e in ds.group_dataset(0x{group:04X})]", [t for t in tags if t >> 16 == group], "group_dataset gives other elements than the group has", "views: group", WHY)
    elif way == "slice":
        a, b = (sorted([p.pick(tags), p.pick(tags)]) if p.bool() else (None, p.pick(tags)) if p.bool() else (p.pick(tags), None))
        part = [e for e in model if (a is None or e.tag >= a) and (b is None or e.tag < b)]
        text = f"{'' if a is None else hex(a)}:{'' if b is None else hex(b)}"
        s.run(f"part = ds[{text}]")
        same_dataset(s, "part", part, "A slice of a data set has other values ({vr}) than the data set", "views: slice", WHY)
        if p.bool():
            s.run(f"del ds[{text}]")
            same_dataset(s, "ds", [e for e in model if e not in part], "The wrong elements ({vr}) stay after a slice is deleted", "views: deleted slice", WHY)
    elif way == "dir":
        word = p.pick(["patient", "DATE", "Sequence", "number", "code", ""])
        names = sorted(e.keyword for e in model if e.keyword)
        s.check(f"ds.dir({word!r})", [k for k in names if word.lower() in k.lower()], "dir finds other names than the data set has", "views: dir", WHY)
        s.check("[k for k in dir(ds) if k in ds]", names, "dir() lists other elements than the data set has", "views: dir()", WHY)
    elif way == "lines":
        s.check("[line.split()[0] for line in ds.formatted_lines('%(tag)s %(VR)s', '%(tag)s %(VR)s')]", [f"({e.tag >> 16:04X},{e.tag & 0xFFFF:04X})" for e, _ in every], "formatted_lines gives other elements than the data set has", "views: formatted_lines", WHY)
        s.check("[x.strip()[:11] for x in str(ds).splitlines() if x.strip()[:1] == '(' and x.strip()[:5] != '(0002']", [f"({e.tag >> 16:04X},{e.tag & 0xFFFF:04X})" for e, _ in every], "The text of a data set lists other elements than it has", "views: text", WHY)
    elif way == "private":
        s.run("ds.remove_private_tags()")
        keep = lambda items: [Element(e.tag, e.keyword, e.vr, [keep(x) for x in e.values] if e.vr == "SQ" else e.values) for e in items if e.keyword]  # noqa: E731
        same_dataset(s, "ds", keep(model), "remove_private_tags changes an element ({vr}) that is not private", "views: remove_private_tags", "Private data of a patient stays in a file that is shared, or other values are lost.")
    elif way == "pop":
        e = p.pick(model)
        s.run(f"taken = ds.pop({e.keyword or e.tag!r})")
        s.check("ds.get(taken.tag) is None and int(taken.tag)", e.tag, "pop takes another element", "views: pop", WHY)
        same_dataset(s, "ds", [x for x in model if x is not e], "pop changes another element ({vr})", "views: after pop", WHY)
    else:
        last = p.pick(tags)
        meta(s, EXPLICIT)
        save(s)
        s.run("from pydicom.filereader import read_partial", f"part = read_partial(file, stop_when=lambda tag, vr, length: tag == 0x{last:08X})")
        same_dataset(s, "part", [e for e in model if e.tag < last], "read_partial gives other values ({vr}) than the file has", "views: read_partial", WHY)


def private(p, gen, folder):
    """Makers of scanners store their own elements in odd groups. Each maker reserves a block of 256 elements."""
    s = Script()
    s.run("ds = pydicom.Dataset()", "ds.PatientID = 'P1'")
    makers = ["ACME 1.1", "ACME 1.2", "SCANNER CO", "Lab of Physics"][: p.int(1, 4)]
    truth: dict = {}
    groups = [0x0029, 0x0041][: p.int(1, 2)]
    for _ in range(p.int(2, 9)):
        who, group, offset = p.pick(makers), p.pick(groups), p.int(0, 255)
        act = p.pick(["add", "add", "block", "delete"])
        key = (group, who, offset)
        if act == "delete" and truth:
            key = p.pick(sorted(truth))
            group, who, offset = key
            s.run(f"del ds.private_block(0x{group:04X}, {who!r})[{offset}]")
            del truth[key]
            continue
        vr = p.pick(["LO", "DS", "US", "FD", "OB", "UT", "IS"])
        value = one(gen, vr)
        truth[key] = (vr, value)
        if act == "block":
            s.run(f"ds.private_block(0x{group:04X}, {who!r}, create=True).add_new({offset}, {vr!r}, {value!r})")
        else:
            s.run(f"ds.add_new_private({who!r}, 0x{group:04X}, {offset}, {value!r}, {vr!r})")
    implicit = False
    if p.bool():
        implicit = p.bool()
        meta(s, IMPLICIT if implicit else EXPLICIT)
        save(s)
        s.run("ds = pydicom.dcmread(file)")
    harness.feature("private", len(truth), implicit)
    for (group, who, offset), (vr, value) in sorted(truth.items()):
        want = encoded(Element(0, "", vr, [value]), False) if implicit else value
        code = f"ds.get_private_item(0x{group:04X}, {offset}, {who!r}).value"
        got = plain(eval(code, s.names), "UN" if implicit else vr)  # noqa: S307
        if got != [want]:
            s.check(f"[{code}]", [want], "A private element has another value than its maker stored", "private: value", "Values of one maker are read as those of another.")
        harness.check(True, "", check="private: value")
        s.check(f"{offset} in ds.private_block(0x{group:04X}, {who!r})", True, "A private block does not know its own element", "private: in block", WHY)
    for group in groups:
        used = [w for w in makers if any(g == group and m == w for g, m, _ in truth)]
        names = s.value(f"ds.private_creators(0x{group:04X})")
        harness.check(set(used) <= set(names) and len(set(names)) == len(names), "private_creators does not list each maker once", check="private: creators", expected=used, got=names, why=WHY)


def lean(p, gen, folder):
    syntax = p.pick([EXPLICIT, IMPLICIT, BIG])
    implicit, big = syntax == IMPLICIT, syntax == BIG
    model = elements(p, gen, private=True)
    note(model)
    s = Script("from pydicom.util.leanread import dicomfile")
    s.run("head = pydicom.Dataset()")
    meta(s, syntax, "head")
    save(s, "head", "start")
    s.names["path"] = os.path.join(folder, "scan.dcm")
    harness.code("path = 'scan.dcm'")
    s.run(f"with open(path, 'wb') as f:\n    _ = f.write(start.getvalue() + {encode(model, implicit, big)!r})")
    s.run("with dicomfile(path) as f:\n    got = [[(tag[0] << 16) + tag[1], vr and vr.decode(), length, value] for tag, vr, length, value, _ in f if tag[0] != 2]")
    want = []
    for e in model:
        data = encode([e], implicit, big)
        size = len(data) - (8 if implicit or e.vr not in ("OB", "OW", "OL", "OF", "OD", "OV", "UN", "SQ", "UC", "UR", "UT", "SV", "UV") else 12)
        want.append([e.tag, None if implicit else e.vr, size, data[len(data) - size :]])
    s.check("got", want, "leanread gives other elements than the file has", "lean: elements", WHY)


def separators(p, gen, folder):
    """Some scanners write a comma or a colon between numbers, or whole numbers as binary data in an element for text."""
    s = Script("from pydicom.hooks import hooks, raw_element_value, raw_element_value_fix_separator, raw_element_value_retry", "from pydicom.util.fixer import fix_separator")
    numbers = [str(gen.integers(-99, 999)) if p.bool() else f"{gen.normal() * 10:.3f}" for _ in range(3)]
    old, mark = p.bool(), p.pick([",", ":", ";"])
    wrong_type = not old and p.bool()
    harness.feature("separators", old, mark, wrong_type)
    whole = [int(a) * 256 + int(b) for a, b in gen.integers(0xC0, 0xFF, (3, 2))]  # no byte of it can be read as text
    number = b"".join(int(x).to_bytes(2, "little") for x in whole)
    body = encode([Element(0x00080060, "Modality", "CS", ["CT"]), Element(0x00200032, "ImagePositionPatient", "DS", [mark.join(numbers)] if not wrong_type else [number.decode("latin-1")]), Element(0x00201041, "SliceLocation", "DS", [numbers[0]])], implicit=True)
    s.run("head = pydicom.Dataset()")
    meta(s, IMPLICIT, "head")
    save(s, "head", "start")
    try:
        if old:
            s.run(f"fix_separator({mark.encode()!r})")
        elif wrong_type:
            # without the strict setting, pydicom already takes the bytes as text before the hook can try another type
            s.run("pydicom.config.settings.reading_validation_mode = pydicom.config.RAISE", "hooks.register_callback('raw_element_value', raw_element_value_retry)", "hooks.register_kwargs('raw_element_kwargs', {'target_VRs': {'DS': ('US',)}})")
        else:
            s.run("hooks.register_callback('raw_element_value', raw_element_value_fix_separator)", f"hooks.register_kwargs('raw_element_kwargs', {{'target_VRs': ('DS',), 'separator': {mark!r}}})")
        s.run(f"ds = pydicom.dcmread(io.BytesIO(start.getvalue() + {body!r}))")
        want = [float(x) for x in (whole if wrong_type else numbers)]
        s.check("[float(x) for x in ds.ImagePositionPatient]", want, "A hook that repairs numbers gives other numbers", f"separators: {'type' if wrong_type else 'old' if old else 'hook'}", "The position of an image in the body is wrong.")
        s.check("[ds.Modality, float(ds.SliceLocation)]", ["CT", float(numbers[0])], "A hook changes an element that is correct", "separators: others", WHY)
    finally:
        s.run("pydicom.config.settings.reading_validation_mode = pydicom.config.WARN")
        s.run("pydicom.config.reset_data_element_callback()" if old else "hooks.register_callback('raw_element_value', raw_element_value)")
        if not old:
            hooks = s["hooks"]
            hooks.register_kwargs("raw_element_kwargs", {})


IDEOGRAPHIC, PHONETIC = [("山田", "太郎"), ("김", "희중"), ("王", "小明")], [("やまだ", "たろう"), ("김", "희중"), ("ヤマダ", "タロウ")]


def names(p, gen, folder):
    from dcmgen import FAMILY, GIVEN

    s = Script("from pydicom.valuerep import PersonName")
    pick = lambda options: str(options[p.int(0, len(options) - 1)])  # noqa: E731
    other, sound = p.pick([("", ""), *IDEOGRAPHIC]), p.pick([("", ""), *PHONETIC])
    if p.bool():
        parts = {"family_name": pick(FAMILY), "given_name": pick([*GIVEN, ""]), "middle_name": pick(["", "Q", "Ann Lee"]), "name_prefix": pick(["", "Dr"]), "name_suffix": pick(["", "Jr", "PhD"])}
        more = {"family_name_ideographic": other[0], "given_name_ideographic": other[1], "family_name_phonetic": sound[0], "given_name_phonetic": sound[1]}
        text = ", ".join(f"{k}={v!r}" for k, v in {**parts, **more}.items() if v)
        s.run(f"name = PersonName.from_named_components({text})")
        for key, value in parts.items():
            s.check(f"name.{key}", value, "A part of a name differs from the one that was given", "names: parts", "A patient is listed under another name.")
        s.check("name.family_comma_given()", f"{parts['family_name']}, {parts['given_name']}", "family_comma_given gives another name", "names: comma", WHY)
        s.check("name.formatted('%(given_name)s %(family_name)s')", f"{parts['given_name']} {parts['family_name']}", "formatted gives another name", "names: formatted", WHY)
        first = list(parts.values())
    else:
        first = [pick(["ABC Farms", "Zoo of Basel", "Smith"]), pick(["Running On Water", "Rex"])]
        s.run(f"name = PersonName.from_named_components_veterinary({first[0]!r}, {first[1]!r}, {other[0]!r}, {other[1]!r}, {sound[0]!r}, {sound[1]!r})")
        s.check("[name.family_name, name.given_name]", first, "The name of an animal differs from the one that was given", "names: veterinary", WHY)
    s.check("[name.ideographic.rstrip('^'), name.phonetic.rstrip('^')]", ["^".join(other).rstrip("^"), "^".join(sound).rstrip("^")], "The Asian spelling of a name differs from the one that was given", "names: spellings", WHY)
    whole = "=".join("^".join(x).rstrip("^") for x in (first, other, sound)).rstrip("=")
    s.check(f"str(name) == str(PersonName({whole!r})) and name == PersonName({whole!r}) and hash(name) == hash(PersonName({whole!r}))", True, "A name from its parts is not equal to the same name as text", "names: equal", WHY)
    s.run("ds = pydicom.Dataset()", "ds.SpecificCharacterSet, ds.PatientName = 'ISO_IR 192', name")
    meta(s, EXPLICIT)
    save(s)
    s.check("str(pydicom.dcmread(file).PatientName)", whole, "A name changes when it is written to a file", "names: file", WHY)


def legacy(p, gen, folder):
    kind = p.pick(["numpy", "numpy", "pillow", "pylibjpeg", "gdcm", "rle", "rle", "jpeg_ls"])
    color = p.bool()
    bits = p.pick([8, 8, 16] if not color else [8])
    stored = p.pick([8] if bits == 8 else [16, 12])
    frames = p.pick([1, 1, 2, 3])
    signed = not color and stored in (8, 16) and p.int(0, 3) == 3 and kind in ("numpy", "rle")
    rows, columns = p.int(33, 40), p.int(33, 40)
    shape = (*([frames] if frames > 1 else []), rows, columns, *([3] if color else []))
    pixels = np.stack([image(gen, (rows, columns), stored, signed) for _ in range(frames * (3 if color else 1))])
    pixels = pixels.reshape(frames, 3 if color else 1, rows, columns).transpose(0, 2, 3, 1).reshape(shape)
    s = Script("import tempfile", "from pydicom.encaps import encapsulate")
    harness.note("image", f"{shape}, {stored} bits, {'signed' if signed else 'unsigned'}, handler {kind}")
    harness.feature("legacy", kind, color, bits, frames)
    s.run("ds = pydicom.Dataset()")
    meta(s, EXPLICIT)
    planar = int(color and kind == "numpy" and p.bool())
    module(s, (rows, columns), frames, 3 if color else 1, "RGB" if color else "MONOCHROME2", bits, stored, signed, planar)
    raw = pixels.astype(pixels.dtype.newbyteorder("<"))
    if planar:
        raw = raw.reshape(frames, rows, columns, 3).transpose(0, 3, 1, 2)
    s.data("raw", raw.tobytes() + b"\0" * (raw.nbytes % 2))
    s.run(f"ds.add_new(0x7FE00010, {'OB' if bits == 8 else 'OW'!r}, raw)", "ds['PixelData'].VR = 'OW'" if bits == 16 else "pass")
    if kind != "numpy":
        uid = {"rle": "RLELossless", "jpeg_ls": "JPEGLSLossless", "pylibjpeg": "JPEG2000Lossless", "pillow": "JPEG2000Lossless", "gdcm": "JPEGLSLossless"}[kind]
        if kind == "pillow" and bits == 16 and color:
            return
        s.run(f"ds.compress(pydicom.uid.{uid}, generate_instance_uid=False)")
    handler = {"numpy": "np_handler"}.get(kind, f"{'jpegls' if kind == 'jpeg_ls' else kind}_handler")
    if not s.value(f"pydicom.config.{handler}.is_available()"):
        return
    way = p.pick(["named", "any"])
    if way == "named":
        s.run("ds.pixel_array_options(use_v2_backend=True)", f"ds.convert_pixel_data({kind!r})", "image = ds.pixel_array")
    else:
        s.run("ds.pixel_array_options(use_v2_backend=True)", "image = ds.pixel_array")
    s.array("pixels", pixels) if pixels.size < 1300 else s.names.update(pixels=pixels)
    if pixels.size >= 1300:
        harness.code(f"pixels = np.frombuffer(raw[:{pixels.nbytes}], {pixels.dtype.newbyteorder('<').str!r}).reshape({raw.shape})" + (f".transpose(0, 2, 3, 1).reshape({shape})" if planar else f".reshape({shape})"))
    s.same_image("image", "pixels", "An older pixel data handler gives another image than was stored", f"legacy: {kind}", "The image on the screen is not the one that the scanner made.")


def buffers(p, gen, folder):
    """Large pixel data can stay in a file, and is then copied in pieces."""
    size = 2 * p.pick([1, 7, 100, 4096, 5000, 9000])
    harness.feature("buffers", size)
    s = Script()
    content = gen.integers(0, 256, size, dtype=np.uint8)
    s.names["path"] = os.path.join(folder, "pixels.bin")
    harness.code("path = 'pixels.bin'")
    s.run(f"content = (np.arange({size}) * {int(gen.integers(1, 250))} % 251).astype('uint8').tobytes()" if size > 400 else f"content = {content.tobytes()!r}")
    s.run("with open(path, 'wb') as f:\n    _ = f.write(content)")
    s.run("ds = pydicom.Dataset()", "ds.PatientID = 'P1'")
    syntax = p.pick([EXPLICIT, IMPLICIT, "1.2.840.10008.1.2.1.99"])
    meta(s, syntax)
    chunk = p.pick([None, 64, 5000])
    if chunk:
        s.run(f"pydicom.config.settings.buffered_read_size = {chunk}")
    try:
        s.run("f = open(path, 'rb')")
        s.run("ds.PixelData = f", "ds['PixelData'].VR = 'OB'")
        s.check("[ds['PixelData'].is_buffered, ds['PixelData'].is_empty, ds['PixelData'].VM]", [True, False, 1], "Pixel data in a file is described wrongly", "buffers: state", WHY)
        s.run("ds.LossyImageCompression = '00'")
        save(s)
        s.check("pydicom.dcmread(file).PixelData == content", True, "Pixel data from an open file changes when the data set is written", "buffers: bytes", "The image in the file is not the one that was stored.")
        if p.bool():
            save(s)
            s.check("pydicom.dcmread(file).PixelData == content", True, "Pixel data from an open file changes when the data set is written twice", "buffers: twice", "The image in the second file is not the one that was stored.")
    finally:
        s.run("f.close()", "pydicom.config.settings.buffered_read_size = 8192")


LIMITS = {"AE": 16, "CS": 16, "SH": 16, "LO": 64, "UI": 64, "DS": 16, "IS": 12}


def limits(p, gen, folder):
    """PS3.5, table 6.2-1."""
    vr = p.pick([*LIMITS, "US", "SS", "UL", "SL", "DA", "TM", "DT", "AS", "PN"])
    good = p.bool()
    s = Script("import datetime")
    harness.feature("limits", vr, good)
    tag, keyword, *_ = p.pick([t for t in dictionary_table()[vr] if t[2] <= 1])
    if vr in LIMITS:
        top = LIMITS[vr]
        size = top - p.int(0, 2) if good else top + p.int(1, 3)
        value = {"UI": lambda: ("1.2." + "3" * 99)[:size], "DS": lambda: ("1." + "4" * 99)[:size], "IS": lambda: ("1" + "0" * 99)[: size if not good else 9], "CS": lambda: ("ABC_ 1" * 20)[:size].rstrip() + "Z" * 0}.get(vr, lambda: ("Word " * 20)[: size - 1] + "x")()
        if vr == "CS" and not good:
            value = "A" * size
        if vr == "AE" and not good:
            value = "A" * size
    elif vr in ("US", "SS", "UL", "SL"):
        low, high = {"US": (0, 2**16 - 1), "SS": (-(2**15), 2**15 - 1), "UL": (0, 2**32 - 1), "SL": (-(2**31), 2**31 - 1)}[vr]
        value = p.pick([low, high]) if good else p.pick([low - 1, high + 1])
    elif vr == "PN":
        value = "A" * (64 if good else 65) + "=" + "B" * 9
    else:
        value = {"DA": lambda: date(gen), "TM": lambda: clock(gen), "DT": lambda: moment(gen), "AS": lambda: f"{gen.integers(0, 999):03}Y"}[vr]()
        if not good:
            value = {"DA": "20261301", "TM": "250000", "DT": "20261301101010", "AS": "12Y"}[vr]
    mode = p.pick(["assign", "read"]) if vr not in ("US", "SS", "UL", "SL") else "assign"
    if mode == "read" and vr in ("PN", "DS", "IS"):
        mode = "assign"
    alone = mode == "assign" and p.int(0, 3) == 3  # only the setting for new values is strict
    s.run("outcome = 'accepted'", "ds = pydicom.Dataset()")
    try:
        if mode == "assign":
            if not alone:
                s.run("pydicom.config.settings.reading_validation_mode = pydicom.config.RAISE")
            s.run("pydicom.config.settings.writing_validation_mode = pydicom.config.RAISE", f"try:\n    ds.{keyword} = {value!r}\nexcept ValueError:\n    outcome = 'refused'")
        else:
            s.run("pydicom.config.settings.writing_validation_mode = pydicom.config.IGNORE", f"ds.{keyword} = {value!r}")
            meta(s, EXPLICIT)
            save(s)
            s.run("pydicom.config.settings.reading_validation_mode = pydicom.config.RAISE", f"try:\n    _ = pydicom.dcmread(file).{keyword}\nexcept ValueError:\n    outcome = 'refused'")
        s.check("outcome", "accepted" if good else "refused", "The strict mode takes an invalid value for a valid one, or the reverse", f"limits: {'writing_validation_mode' if alone and not good else 'reading_validation_mode' if mode == 'read' and not good else vr} {'valid' if good else 'invalid'}", "A file with values that break the standard passes the check, or a correct one does not.")
    finally:
        s.run("pydicom.config.settings.reading_validation_mode = pydicom.config.WARN", "pydicom.config.settings._writing_validation_mode = None")


def codes(p, gen, folder):
    s = Script("from pydicom.sr.codedict import codes", "from pydicom.sr.coding import Code")
    from pydicom.sr._cid_dict import cid_concepts
    from pydicom.sr._concepts_dict import concepts
    from pydicom.sr._snomed_dict import mapping

    way = p.pick(["list", "scheme", "find", "old", "text"])
    harness.feature("codes", way)
    if way in ("list", "find", "text"):
        cid = sorted(cid_concepts)[int(gen.integers(0, len(cid_concepts)))]
        words = [(scheme, k) for scheme, ks in cid_concepts[cid].items() for k in ks]
        if not words:
            return
        scheme, word = words[int(gen.integers(0, len(words)))]
    if way == "list":
        s.run(f"code = codes.{p.pick(['cid', 'CID'])}{cid}.{word}")
        entries = concepts[scheme][word]
        want = [[value, scheme, meaning] for value, (meaning, cids) in entries.items() if len(entries) == 1 or cid in cids]
        s.check("list(code[:3])", want[0], "A coded term has another code than in the list", "codes: list", "A report says something else than the doctor chose.")
        s.check(f"[code in codes.cid{cid}, {word!r} in codes.cid{cid}]", [True, True], "A list of terms does not know its own term", "codes: in", WHY)
    elif way == "find":
        part = word[: p.int(3, 8)].lower()
        s.check(f"codes.cid{cid}.dir({part!r})", sorted({k for _, k in words if part in k.lower()}), "dir finds other terms than the list has", "codes: dir", WHY)
    elif way == "text":
        if len(words) > 200:
            return
        s.check(f"[line.split()[0] for line in str(codes.cid{cid}).splitlines()[3:]]", sorted({k for _, k in words}), "The text of a list does not hold each term once", "codes: text", WHY)
    elif way == "scheme":
        scheme = p.pick(["DCM", "UCUM", "SCT", "LN", "RADLEX", "MDC"])
        terms = concepts.get(scheme)
        if not terms:
            return
        word = list(terms)[int(gen.integers(0, len(terms)))]
        if len(terms[word]) == 1:
            [(value, (meaning, _))] = terms[word].items()
            s.check(f"list(getattr(codes.{scheme}, {word!r})[:3])", [value, scheme, meaning], "A coded term has another code than in its scheme", "codes: scheme", WHY)
    else:
        old = list(mapping["SRT"])[int(gen.integers(0, len(mapping["SRT"])))]
        s.run(f"old, new = Code({old!r}, 'SRT', 'a'), Code({mapping['SRT'][old]!r}, 'SCT', 'b')")
        s.check("[old == new, new == old, old != new]", [True, True, False], "The old and the new code of one term are not equal", "codes: old and new", "The same finding in two reports is counted as two.")
        s.check("old in {new}", True, "Two equal codes do not find each other in a set or a dictionary", "codes: hash", "The same finding in two reports is counted as two.")


def dump(p, gen, folder):
    s = Script("from pydicom.util.dump import filedump, hexdump, datadump", "from pydicom.util.hexutil import bytes2hex, hex2bytes", "from pydicom.fileutil import find_bytes, find_delimiter")
    content = bytes(gen.integers(0, 256, p.int(1, 300), dtype=np.uint8)) if p.bool() else words(gen, 300).encode()
    s.data("content", content)
    start = 16 * p.int(0, 3)
    s.check(f"[[int(x, 16) for x in line.split('  ', 1)[1][:48].split()] for line in datadump(content, {start}).splitlines()]", [list(content[i : i + 16]) for i in range(start, len(content), 16)], "A hexadecimal listing shows other bytes than the data", "dump: bytes", WHY)
    s.check("hex2bytes(bytes2hex(content)) == content", True, "Bytes change on the way to hexadecimal text and back", "dump: hex", WHY)
    at = int(gen.integers(0, len(content)))
    part = content[at : at + p.int(1, 6)]
    begin = p.int(0, 20)
    where = content.find(part, begin)
    s.run("f = io.BytesIO(content)", f"_ = f.seek({begin})")
    s.check(f"find_bytes(f, {part!r}, read_size={p.pick([8, 16, 128])}, rewind={p.bool()})", None if where < 0 else where, "find_bytes finds another place than the first one", "dump: find", WHY)


MODES = [show, views, private, lean, separators, names, legacy, buffers, limits, codes, dump]


def test_one_input(data: bytes) -> None:
    if not data:
        return
    p = harness.Params(data[:-1])
    mode = MODES[data[-1] % len(MODES)]
    harness.note("scenario", mode.__name__)
    harness.feature("mode", mode.__name__)
    with tempfile.TemporaryDirectory() as folder:
        mode(p, rng(p), folder)


def seeds():
    import random

    draw = random.Random(0)
    return [draw.randbytes(n) + bytes([m]) for m in range(len(MODES)) for n in (20, 60, 120, 200)]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds, time_limit=20)
