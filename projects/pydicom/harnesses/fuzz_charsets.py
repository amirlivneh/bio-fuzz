#!/usr/bin/env python3
"""Fuzz text in every character set of DICOM (PS3.5, section 6.1, and PS3.3, C.12.1.1.2).

Each input is a data set with names, descriptions and comments in a language, and the character sets that a scanner in
that country declares. Checks:

1. Text that the character sets can hold is the same after the data set is written and read, also in a sequence.
2. A person name keeps its alphabetic, ideographic and phonetic parts.
3. A data set that changes to UTF-8 keeps its text.
4. Text that another program wrote (Python's own codecs with the escape sequences of the standard) is read correctly.
"""

import struct

from dcmgen import EXPLICIT, IMPLICIT, Script, meta, rng, save

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom  # noqa: F401

WHY = "The name of the patient or the text of the report changes."
LATIN = "Anna Smith Berg".split()
# {language: ([character sets that a scanner declares], words, Python's codec, escape sequence)}
LANGUAGES = {
    "German": ([["ISO_IR 100"], ["ISO 2022 IR 100"], ["ISO_IR 192"]], "Müller Schädel Übersicht Größe links für Fuß".split(), "latin-1", b"\x1b-A"),
    "Polish": ([["ISO_IR 101"], ["", "ISO 2022 IR 101"]], "Łukasz Żółć Święta głowa płuca źrenica".split(), "iso8859-2", b"\x1b-B"),
    "Turkish": ([["ISO_IR 148"], ["ISO 2022 IR 148"]], "Işık Göğüs Çağrı şeker baş".split(), "iso8859-9", b"\x1b-M"),
    "Esperanto": ([["ISO_IR 109"]], "Ĝis ĉapo ŝuo ĥoro".split(), "iso8859-3", b"\x1b-C"),
    "Latvian": ([["ISO_IR 110"]], "Šķēle Ģimene ļoti".split(), "iso8859-4", b"\x1b-D"),
    "Russian": ([["ISO_IR 144"], ["", "ISO 2022 IR 144"], ["ISO 2022 IR 144"]], "Люксембург голова Грудь снимок лёгкие".split(), "iso8859-5", b"\x1b-L"),
    "Arabic": ([["ISO_IR 127"], ["", "ISO 2022 IR 127"]], "قباني لنزار صدر رأس".split(), "iso8859-6", b"\x1b-G"),
    "Greek": ([["ISO_IR 126"], ["", "ISO 2022 IR 126"], ["ISO 2022 IR 126"]], "Διονυσιος κεφαλή θώρακας Άννα".split(), "iso8859-7", b"\x1b-F"),
    "Hebrew": ([["ISO_IR 138"], ["", "ISO 2022 IR 138"]], "שרון דבורה ראש חזה".split(), "iso8859-8", b"\x1b-H"),
    "Thai": ([["ISO_IR 166"], ["", "ISO 2022 IR 166"]], "สมชาย ศีรษะ ปอด".split(), "tis-620", b"\x1b-T"),
    "Japanese": ([["", "ISO 2022 IR 87"], ["ISO 2022 IR 13", "ISO 2022 IR 87"], ["ISO_IR 192"], ["", "ISO 2022 IR 87", "ISO 2022 IR 159"]], "山田 太郎 やまだ たろう 頭部 胸部 検査".split(), "iso2022_jp", b"\x1b$B"),
    "Korean": ([["", "ISO 2022 IR 149"], ["ISO 2022 IR 149"], ["ISO_IR 192"]], "김희중 길동 홍길동 머리 가슴 검사".split(), "euc_kr", b"\x1b$)C"),
    "Chinese": ([["GB18030"], ["GBK"], ["", "ISO 2022 IR 58"], ["ISO_IR 192"]], "王 小东 张伟 头部 胸部 检查".split(), "gb2312", b"\x1b$)A"),
}
TEXT = {"LO": "StudyDescription", "SH": "StudyID", "LT": "PatientComments", "ST": "InstitutionAddress", "UT": "TextValue", "UC": "LongCodeValue"}


def phrase(gen, own, most, ascii_too=True):
    out = ""
    for _ in range(int(gen.integers(1, 5))):
        word = str(gen.choice(own if gen.random() < 0.7 or not ascii_too else LATIN))
        if len(out) + len(word) + 1 <= most:
            out += (" " if out else "") + word
    return out or str(own[0])[:most]


def name(gen, language, own, sets):
    """Family and given name. Asian names come with the Latin letters first."""
    if language in ("Japanese", "Korean", "Chinese") and gen.random() < 0.8:
        first = str(gen.choice(["Yamada^Tarou", "Hong^Gildong", "Wang^XiaoDong"]))
        text = first + "=" + "^".join(str(gen.choice(own)) for _ in range(2))
        return text + "=" + "^".join(str(gen.choice(own)) for _ in range(2)) if gen.random() < 0.6 else text
    return "^".join(phrase(gen, own, 20) for _ in range(int(gen.integers(1, 4))))


def texts(p, gen, language, own, sets):
    out = {"PatientName": name(gen, language, own, sets)}
    for vr in TEXT:
        if p.bool():
            if vr in ("LT", "ST", "UT"):
                lines = p.int(1, 3)
                out[TEXT[vr]] = p.pick(["\r\n", "\n", "\r\n\r\n", "\f"]).join(phrase(gen, own, 40) for _ in range(lines))
            elif p.int(0, 3) == 3 and vr in ("LO", "UC"):
                out["OtherPatientNames"] = [name(gen, language, own, sets) for _ in range(2)]
            else:
                out[TEXT[vr]] = phrase(gen, own, 16 if vr == "SH" else 60)
    return out


def assign(s, ds, sets, values, codes=True):
    if codes:
        s.run(f"{ds}.SpecificCharacterSet = {sets[0] if len(sets) == 1 else sets!r}" if len(sets) > 1 else f"{ds}.SpecificCharacterSet = {sets[0]!r}")
    for keyword, value in values.items():
        s.run(f"{ds}.{keyword} = {value!r}")


def compare(s, ds, values, summary, check):
    for keyword, value in values.items():
        expression = f"[str(name) for name in {ds}.{keyword}]" if isinstance(value, list) else f"str({ds}.{keyword})"
        many = any(c in str(value) for c in "\n\r\f")  # one check for all ways: the bug of a line break is the same in each
        s.check(expression, value, summary, "several lines" if many else f"{check}, name" if keyword == "PatientName" else check, WHY)


def written(p, gen, language):
    choices, own, _, _ = LANGUAGES[language]
    sets = p.pick(choices)
    harness.note("character sets", sets)
    values = texts(p, gen, language, own, sets)
    s = Script()
    s.run("ds = pydicom.Dataset()")
    assign(s, "ds", sets, values)
    inner = texts(p, gen, language, own, sets) if p.bool() else {}
    if inner:
        s.run("item = pydicom.Dataset()")
        assign(s, "item", sets, inner, codes=p.bool())
        s.run("ds.ReferencedStudySequence = [item]")
    meta(s, p.pick([EXPLICIT, IMPLICIT]))
    save(s)
    s.run("back = pydicom.dcmread(file)")
    compare(s, "back", values, "Text changes when a data set with this character set is written and read back", "written")
    compare(s, "back.ReferencedStudySequence[0]", inner, "Text in a sequence changes when a data set with this character set is written and read back", "written, sequence")
    if p.bool():  # the usual next step: save in UTF-8
        s.run("back.decode()" if p.bool() else "str(back)", "back.SpecificCharacterSet = 'ISO_IR 192'")
        for i in range(len(inner) and 1):
            s.run("if 'SpecificCharacterSet' in back.ReferencedStudySequence[0]: del back.ReferencedStudySequence[0].SpecificCharacterSet")
        s.run("second = io.BytesIO()", "back.save_as(second)", "second.seek(0)", "utf8 = pydicom.dcmread(second)")
        compare(s, "utf8", values, "Text changes when the data set is saved again in UTF-8", "to UTF-8")
        compare(s, "utf8.ReferencedStudySequence[0]", inner, "Text in a sequence changes when the data set is saved again in UTF-8", "to UTF-8, sequence")


def foreign(p, gen, language):
    """Text that another program encoded."""
    choices, own, codec, escape = LANGUAGES[language]
    sets = p.pick([c for c in choices])
    values = {k: v for k, v in texts(p, gen, language, own, sets).items() if isinstance(v, str)}
    first = {"ISO_IR 192": "utf-8", "GB18030": "gb18030", "GBK": "gbk"}.get(sets[0])
    extended = len(sets) > 1 or "2022" in sets[0]

    def encoded(text):
        if first:
            return text.encode(first)
        if not extended:
            return text.encode(codec)
        out, active = b"", False  # the escape sequence stands before the text, and again after each delimiter
        for c in text:
            if c in "\r\n\f^=":
                out, active = out + (b"\x1b(B" if codec == "iso2022_jp" and active else b"") + c.encode(), False
            elif c.isascii():
                out, active = out + (b"\x1b(B" if codec == "iso2022_jp" and active else b"") + c.encode(), active and codec != "iso2022_jp"
            else:
                raw = c.encode(codec)
                raw = raw[3:-3] if codec == "iso2022_jp" else raw
                out, active = out + (b"" if active else escape) + raw, True
        return out + (b"\x1b(B" if codec == "iso2022_jp" and active else b"")

    from pydicom.datadict import dictionary_VR, tag_for_keyword

    harness.note("character sets", sets)
    declared = "\\".join(sets).encode()
    content = struct.pack("<HH2sH", 8, 5, b"CS", len(declared) + len(declared) % 2) + declared + b" " * (len(declared) % 2)
    for tag, value in sorted((tag_for_keyword(k), v) for k, v in values.items()):
        raw = encoded(value)
        raw += b" " * (len(raw) % 2)
        vr = dictionary_VR(tag).encode()
        length = struct.pack("<2sI", b"", len(raw)) if vr in (b"UT", b"UC") else struct.pack("<H", len(raw))
        content += struct.pack("<HH", tag >> 16, tag & 0xFFFF) + vr + length + raw
    s = Script()
    s.run("head = pydicom.Dataset()")
    meta(s, EXPLICIT, "head")
    save(s, "head", "start")
    s.run(f"ds = pydicom.dcmread(io.BytesIO(start.getvalue() + {content!r}))")
    compare(s, "ds", values, "Text that another program wrote in this character set is read wrongly", "foreign")


MODES = [written, written, foreign]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    language = p.pick(sorted(LANGUAGES))
    harness.note("language", language)
    mode(p, rng(p), language)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), len(LANGUAGES), per=2), time_limit=20)
