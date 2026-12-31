"""Shared by the pydicom harnesses: realistic data sets, an independent DICOM encoder, and scripts that reproduce themselves.

:class:`Script` runs each line of code and records it, so the script in an issue is exactly what the harness did.

The fuzzer draws the choices (which elements, which transfer syntax, which settings). The bulk of the data comes from a
random generator whose seed the fuzzer draws, so an input that runs out of bytes still gives an ordinary data set.

Every value follows the rules of its value representation (PS3.5, section 6.2): pydicom may refuse anything else.
"""

from __future__ import annotations

import logging
import re
import struct
import warnings

import numpy as np

from biofuzz import harness

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)  # pydicom logs a traceback for each plugin that cannot decode a frame
np.seterr(all="ignore")

IMPLICIT, EXPLICIT, BIG, DEFLATED = "1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2", "1.2.840.10008.1.2.1.99"
SYNTAX_NAMES = {IMPLICIT: "Implicit VR Little Endian", EXPLICIT: "Explicit VR Little Endian", BIG: "Explicit VR Big Endian", DEFLATED: "Deflated Explicit VR Little Endian"}
CT_STORAGE = "1.2.840.10008.5.1.4.1.1.2"
SHOWN = 1500  # bytes of a value that a script can hold as a literal


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


class Script:
    """Runs lines of Python and records them as the reproducer of the current input."""

    def __init__(self, *imports: str):
        self.names: dict = {}
        self.imports = ("import io", "import numpy as np", "import pydicom", *imports)
        for line in self.imports:
            exec(line, self.names)  # noqa: S102 - lines of this harness
        harness.code(imports=self.imports)

    def run(self, *lines: str) -> None:
        for line in lines:
            harness.code(line)
            exec(line, self.names)  # noqa: S102

    def attempt(self, line: str, summary: str, check: str, why: str) -> None:
        """Runs a line that must not fail. One bug can end in many different errors, which then count as one finding."""
        self.run(f"outcome = 'no error'\ntry:\n    {line}\nexcept Exception as error:\n    outcome = type(error).__name__")
        if self.names["outcome"] != "no error":
            self.check("outcome", "no error", summary, check, why)

    def __getitem__(self, name: str):
        return self.names[name]

    def value(self, expression: str):
        """The value of an expression, which the script prints."""
        code, _, comment = expression.partition("  # ")
        harness.code(f"print({code})" + (f"  # {comment}" if comment else ""))
        return eval(expression, self.names)  # noqa: S307

    def check(self, expression: str, want, summary: str, check: str, why: str, same=None):
        """The expression has the expected value. The script ends with it."""
        got = self.value(expression)
        ok = same(got, want) if same else equal(got, want)
        harness.check(ok, summary, check=check, expected=want, got=got, why=why)
        return got

    def same_image(self, got: str, want: str, summary: str, check: str, why: str, error: int = 0) -> None:
        """Two arrays of the script are equal, or differ by at most ``error``. Large ones are compared by the number of wrong pixels."""
        first, second = eval(got, self.names), eval(want, self.names)  # noqa: S307
        harness.note("shapes", f"{first.shape}, expected {second.shape}")
        if first.shape != second.shape:
            self.check(f"list(({got}).shape)", list(second.shape), summary, check, why)
        elif error:
            wrong = self.value(f"int(abs({got}.astype(int) - {want}.astype(int)).max())")
            harness.check(wrong <= error, summary, check=check, expected=f"at most {error}", got=wrong, why=why)
        elif first.size <= 120:
            self.check(f"{got}.astype(int).tolist()", second.astype(int).tolist(), summary, check, why)
        else:
            self.check(f"int(({got} != {want}).sum())  # wrong pixels", 0, summary, check, why)

    def data(self, name: str, value: bytes) -> None:
        """A variable with binary data."""
        self.run(f"{name} = {value!r}")

    def array(self, name: str, array: np.ndarray) -> None:
        kind = array.dtype.newbyteorder("=").name
        self.run(f"{name} = np.array({array.tolist()}, dtype={kind!r})")


def equal(got, want) -> bool:
    if isinstance(want, np.ndarray) or isinstance(got, np.ndarray):
        got, want = np.asarray(got), np.asarray(want)
        return got.shape == want.shape and bool(np.array_equal(got, want))
    if isinstance(want, float) and isinstance(got, (int, float)):
        return got == want or (got != got and want != want)
    return type(got) is type(want) and got == want or not isinstance(want, (bool, str, bytes)) and got == want


def close(atol: float = 0.0, rtol: float = 0.0):
    def compare(got, want) -> bool:
        got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
        return got.shape == want.shape and bool(np.allclose(got, want, rtol=rtol, atol=atol, equal_nan=True))

    return compare


# ----------------------------------------------------------------------- values

WORDS = "CHEST ABDOMEN HEAD AXIAL CORONAL T1 T2 FLAIR CONTRAST LEFT RIGHT SCAN SERIES LOCALIZER PELVIS SPINE KNEE LUNG BONE SOFT TISSUE".split()
FAMILY = "Smith Garcia Tanaka Mueller O'Neil Okafor Rossi Dubois Kim Novak".split()
GIVEN = "Anna John Maria Kenji Lars Amina Paolo Claire Min Petr".split()


def words(gen, most: int, low: bool = True) -> str:
    out = ""
    for _ in range(int(gen.integers(1, 6))):
        word = str(gen.choice(WORDS))
        word = word.capitalize() if low and gen.random() < 0.6 else word
        if len(out) + len(word) + 1 > most:
            break
        out += (" " if out else "") + word
    return out


def uid(gen) -> str:
    return "1.2.826.0.1.3680043." + ".".join(str(gen.integers(1, 99999)) for _ in range(int(gen.integers(2, 5))))


def decimal(gen) -> str:
    kind = gen.integers(0, 6)
    if kind == 0:
        return str(gen.integers(-1000, 1000))
    if kind == 1:
        return f"{gen.normal() * 100:.6f}"
    if kind == 2:
        return f"{gen.normal():.5e}"
    if kind == 3:
        return f"{gen.normal():.8f}"
    if kind == 4:
        return f"{gen.integers(1, 100)}.0"
    return f"+{gen.random():.4f}"


def date(gen) -> str:
    return f"{gen.integers(1920, 2027)}{gen.integers(1, 13):02}{gen.integers(1, 29):02}"


def clock(gen) -> str:
    text = f"{gen.integers(0, 24):02}{gen.integers(0, 60):02}{gen.integers(0, 60):02}"
    return text[: int(gen.choice([2, 4, 6, 6, 6]))] if gen.random() < 0.5 else text + "." + str(gen.integers(0, 10**6)).zfill(6)[: int(gen.integers(1, 7))]


def moment(gen) -> str:
    text = date(gen) + clock(gen)
    return text + (f"{gen.choice(['+', '-'])}{gen.integers(0, 12):02}{gen.choice(['00', '30'])}" if gen.random() < 0.4 else "")


def person(gen) -> str:
    parts = [str(gen.choice(FAMILY)), str(gen.choice(GIVEN)), str(gen.choice(["", "Q", "Lee"])), str(gen.choice(["", "Dr"])), str(gen.choice(["", "Jr", "PhD"]))]
    return "^".join(parts).rstrip("^")


def binary(gen, size: int, most: int = 24) -> bytes:
    return gen.integers(0, 256, size * int(gen.integers(1, most // size + 1)), dtype=np.uint8).tobytes()


INTEGERS = {"US": (0, 2**16 - 1, "H"), "SS": (-(2**15), 2**15 - 1, "h"), "UL": (0, 2**32 - 1, "I"), "SL": (-(2**31), 2**31 - 1, "i"), "UV": (0, 2**64 - 1, "Q"), "SV": (-(2**63), 2**63 - 1, "q")}


def integer(gen, vr: str) -> int:
    low, high, _ = INTEGERS[vr]
    kind = gen.integers(0, 5)
    if kind == 0:
        return low if gen.random() < 0.5 else high
    if kind == 1:
        return int(gen.integers(low, high, dtype=np.uint64 if vr == "UV" else np.int64))
    return int(gen.integers(max(low, -500), 500))


def one(gen, vr: str):
    """One ordinary value of a value representation, as plain Python."""
    if vr in INTEGERS:
        return integer(gen, vr)
    if vr == "FL":
        return float(np.float32(gen.normal() * 10.0 ** gen.integers(-3, 6)))
    if vr == "FD":
        return float(gen.normal() * 10.0 ** gen.integers(-8, 9))
    if vr == "AT":
        return int(gen.choice([0x00100010, 0x00080060, 0x00280010, 0x300A00B0, 0x54000100]))
    return {
        "AE": lambda: f"{gen.choice(['STORE', 'CT', 'PACS'])}_{gen.integers(1, 99)}",
        "AS": lambda: f"{gen.integers(0, 120):03}{gen.choice(list('DWMY'))}",
        "CS": lambda: words(gen, 16, low=False).upper(),
        "DA": lambda: date(gen),
        "DS": lambda: decimal(gen),
        "DT": lambda: moment(gen),
        "IS": lambda: str(gen.integers(-(2**31), 2**31)) if gen.random() < 0.2 else str(gen.integers(-500, 2000)),
        "LO": lambda: words(gen, 64),
        "LT": lambda: "\r\n".join(words(gen, 60) for _ in range(int(gen.integers(1, 4)))),
        "PN": lambda: person(gen),
        "SH": lambda: words(gen, 16),
        "ST": lambda: words(gen, 60) + str(gen.choice(["", "\r\n" + words(gen, 60), " C:\\data\\scan"])),
        "TM": lambda: clock(gen),
        "UC": lambda: words(gen, 60),
        "UI": lambda: uid(gen),
        "UR": lambda: f"https://example.org/studies/{gen.integers(1, 999)}?series={gen.integers(1, 9)}",
        "UT": lambda: "\n".join(words(gen, 60) for _ in range(int(gen.integers(1, 4)))),
        "OB": lambda: binary(gen, 2),
        "OW": lambda: binary(gen, 2),
        "OL": lambda: binary(gen, 4),
        "OF": lambda: struct.pack("<3f", *gen.normal(size=3)),
        "OD": lambda: struct.pack("<2d", *gen.normal(size=2)),
        "OV": lambda: binary(gen, 8),
        "UN": lambda: binary(gen, 2),
    }[vr]()


SINGLE = {"LT", "ST", "UT", "UR", "OB", "OW", "OL", "OF", "OD", "OV", "UN"}
BINARY = {"OB", "OW", "OL", "OF", "OD", "OV", "UN"}
LONG = {"OB", "OW", "OL", "OF", "OD", "OV", "UN", "SQ", "UC", "UR", "UT", "SV", "UV"}
VRS = "AE AS AT CS DA DS DT FD FL IS LO LT OB OD OF OL OV OW PN SH SL SQ SS ST SV TM UC UI UL UR US UT UV".split()


def dictionary() -> dict:
    """{VR: [(tag, keyword, least values, most values, values come in groups of)]} from pydicom's data dictionary."""
    from pydicom.datadict import DicomDictionary

    out: dict = {}
    for tag, (vr, vm, _name, retired, keyword) in DicomDictionary.items():
        group = tag >> 16
        # Groups 0 to 6 have their own rules. Retired elements and the pixel data are for other targets.
        if group < 8 or group == 0xFFFC or retired or not keyword or group == 0x7FE0 or tag in (0x00080005, 0x00280103, 0x54001010) or vr not in VRS:
            continue
        if vr == "UL" and "Length" in keyword or keyword.endswith("OffsetTable"):
            continue
        low, _, high = vm.partition("-")
        step = 1
        if high.endswith("n"):
            step = int(high[:-1] or 1)
            top = int(low) + 3 * step
        else:
            top = int(high or low)
        out.setdefault(vr, []).append((tag, keyword, int(low), top, step))
    return out


class Element:
    """One element of the model: tag, keyword ("" for a private one), VR and a list of plain values, or of items (lists of elements)."""

    def __init__(self, tag: int, keyword: str, vr: str, values: list, single: bool = False):
        self.tag, self.keyword, self.vr, self.values = tag, keyword, vr, values
        self.undefined = single  # a sequence that is written with undefined length

    @property
    def literal(self):
        """The value that a user assigns."""
        if not self.values:
            return None if self.vr not in BINARY else b""
        return self.values[0] if len(self.values) == 1 else self.values

    def __repr__(self) -> str:
        return f"({self.tag >> 16:04X},{self.tag & 0xFFFF:04X}) {self.keyword or 'private'} {self.vr} {self.literal!r}"


def elements(p, gen, most: int = 8, depth: int = 2, empty: bool = True, private: bool = False, skip: tuple = ()) -> list:
    """The elements of a random data set, in the order of their tags. ``skip``: VRs to leave out."""
    table, out = dictionary_table(), {}
    for _ in range(p.int(1, most)):
        vr = p.pick(VRS)
        if vr in skip or vr == "SQ" and depth <= 0:
            continue
        tag, keyword, low, top, step = table[vr][p.int(0, len(table[vr]) - 1)]
        if vr == "SQ":
            items = [elements(p, gen, 4, depth - 1, empty, private, skip) for _ in range(p.int(0 if empty else 1, 3))]
            out[tag] = Element(tag, keyword, vr, items)
            continue
        count = 1 if vr in SINGLE else low + step * int(gen.integers(0, (top - low) // step + 1)) if top <= 16 else low
        if empty and p.int(0, 11) == 11:
            count = 0
        out[tag] = Element(tag, keyword, vr, [one(gen, vr) for _ in range(count)])
    if private and p.bool():
        group = p.pick([0x0009, 0x0019, 0x0029, 0x3005])
        out[group << 16 | 0x10] = Element(group << 16 | 0x10, "", "LO", ["BIO FUZZ 1.0"])
        for _ in range(p.int(1, 3)):
            vr = p.pick([v for v in VRS if v not in ("SQ", *skip)])
            tag = group << 16 | 0x1000 | p.int(0, 255)
            out[tag] = Element(tag, "", vr, [one(gen, vr)])
    return [out[tag] for tag in sorted(out)]


_TABLE: dict = {}


def dictionary_table() -> dict:
    if not _TABLE:
        _TABLE.update(dictionary())
    return _TABLE


# ----------------------------------------------------------------------- code that builds a data set


def build(script: Script, model: list, name: str = "ds", new: bool = True, counter: list | None = None) -> None:
    """Lines that create the data set of the model."""
    counter = counter if counter is not None else [0]
    if new:
        script.run(f"{name} = pydicom.Dataset()")
    for e in model:
        if e.vr == "SQ":
            names = []
            for item in e.values:
                counter[0] += 1
                names.append(f"item{counter[0]}")
                build(script, item, names[-1], counter=counter)
            script.run(f"{name}.{e.keyword} = [{', '.join(names)}]")
            if e.undefined:
                script.run(f"{name}[{e.keyword!r}].is_undefined_length = True")
        elif e.keyword:
            script.run(f"{name}.{e.keyword} = {e.literal!r}")
        else:
            script.run(f"{name}.add_new(0x{e.tag:08X}, {e.vr!r}, {e.literal!r})")


def meta(script: Script, syntax: str, name: str = "ds", instance: str = "1.2.826.0.1.3680043.8.498.1", storage: str = CT_STORAGE) -> None:
    """The file meta information that a file needs."""
    script.run(
        f"{name}.file_meta = pydicom.dataset.FileMetaDataset()",
        f"{name}.file_meta.TransferSyntaxUID = {syntax!r}  # {SYNTAX_NAMES.get(syntax, '')}".rstrip(" #"),
        f"{name}.file_meta.MediaStorageSOPClassUID = {storage!r}",
        f"{name}.file_meta.MediaStorageSOPInstanceUID = {instance!r}",
    )


def save(script: Script, name: str = "ds", file: str = "file") -> None:
    script.run(f"{file} = io.BytesIO()", f"{name}.save_as({file}, enforce_file_format=True)", f"{file}.seek(0)")


def note(model: list, name: str = "elements") -> None:
    harness.note(name, "; ".join(map(repr, model)))


# ----------------------------------------------------------------------- comparison


def plain(value, vr: str) -> list:
    """What pydicom returns, as a list of plain Python values."""
    if value is None or isinstance(value, (str, bytes)) and not value:
        return []
    if vr == "PN" and not isinstance(value, (list, tuple)) and not hasattr(value, "append"):
        return [str(value)] if str(value) else []
    many = list(value) if hasattr(value, "append") or isinstance(value, (list, tuple)) else [value]
    if vr in ("PN", "DS", "IS") or vr not in BINARY and many and isinstance(many[0], str):
        return [str(v) for v in many]
    return [bytes(v) if isinstance(v, (bytes, bytearray)) else int(v) if isinstance(v, int) else v for v in many]


def difference(ds, model: list, path: str = "back", implicit: bool = False, vrs: bool = True, numbers: bool = False, extra: bool = True) -> tuple | None:
    """(expression, expected, actual, VR) of the first element that is not as in the model, or None.

    ``numbers`` compares DS and IS as numbers, for formats that do not keep their text. ``implicit``: private elements have no VR.
    """
    tags = [int(tag) for tag in ds.keys()]
    want = [e.tag for e in model]
    if extra and sorted(tags) != want or not set(want) <= set(tags):
        return f"[str(tag) for tag in sorted({path}.keys())]", [_tag(t) for t in want], [_tag(t) for t in sorted(tags)], "tags"
    for e in model:
        at = f"{path}.{e.keyword}" if e.keyword else f"{path}[0x{e.tag:08X}].value"
        got = ds[e.tag]
        if e.vr == "SQ":
            if len(got.value) != len(e.values):
                return f"len({at})", len(e.values), len(got.value), "SQ"
            for i, item in enumerate(e.values):
                found = difference(got.value[i], item, f"{at}[{i}]", implicit, vrs, numbers, extra)
                if found:
                    return found
            continue
        unknown = implicit and not e.keyword and e.tag & 0xFF00 != 0
        if vrs and not unknown and got.VR != e.vr:
            return f"{path}[0x{e.tag:08X}].VR", e.vr, str(got.VR), "VR"
        expected = [encoded(e, False)] if unknown and e.values else e.values
        actual = plain(got.value, "UN" if unknown else e.vr)
        if numbers and e.vr in ("DS", "IS"):
            expected, actual = [float(v) for v in expected], [float(v) for v in actual]
        if expected != actual:
            single = len(expected) == 1 and len(actual) == 1
            if single and e.vr in ("PN", "DS", "IS"):
                return f"str({at})", expected[0], actual[0], e.vr
            return (at, expected[0], actual[0], e.vr) if single else (f"{at}", expected, actual, e.vr)
    return None


def _tag(tag: int) -> str:
    return f"({tag >> 16:04X},{tag & 0xFFFF:04X})"


def same_dataset(script: Script, name: str, model: list, summary: str, check: str, why: str, **options) -> None:
    """The data set ``name`` of the script holds the elements of the model."""
    found = difference(script[name], model, name, **options)
    if found:
        expression, want, got, vr = found
        harness.code(f"print({expression})")
        harness.check(False, summary.format(vr=vr), check=check, expected=want, got=got, why=why)
    # The comparison read every value, which converts the elements of a file. A later step can depend on that.
    harness.code(f"_ = [element.value for element in {name}.iterall()]")
    harness.check(True, summary, check=check)


# ----------------------------------------------------------------------- an independent encoder


def encoded(e: Element, big: bool) -> bytes:
    """The value field of an element (PS3.5, section 6.2), padded to an even length."""
    order = ">" if big else "<"
    if not e.values:
        return b""
    if e.vr in INTEGERS:
        return struct.pack(f"{order}{len(e.values)}{INTEGERS[e.vr][2]}", *e.values)
    if e.vr in ("FL", "FD"):
        return struct.pack(f"{order}{len(e.values)}{'f' if e.vr == 'FL' else 'd'}", *e.values)
    if e.vr == "AT":
        return b"".join(struct.pack(f"{order}HH", v >> 16, v & 0xFFFF) for v in e.values)
    if e.vr in BINARY:
        return e.values[0]
    text = "\\".join(e.values).encode("latin-1")
    return text + (b"\0" if e.vr == "UI" else b" ") * (len(text) % 2)


def encode(model: list, implicit: bool = False, big: bool = False, undefined: bool = False) -> bytes:
    """A data set as bytes (PS3.5, section 7). ``undefined``: sequences and items end with a delimiter instead of having a length."""
    order, out = ">" if big else "<", []
    for e in model:
        if e.vr == "SQ":
            body = b""
            for item in e.values:
                inner = encode(item, implicit, big, undefined)
                body += struct.pack(f"{order}HHI", 0xFFFE, 0xE000, 0xFFFFFFFF if undefined else len(inner)) + inner
                body += struct.pack(f"{order}HHI", 0xFFFE, 0xE00D, 0) if undefined else b""
            length = 0xFFFFFFFF if undefined else len(body)
            body += struct.pack(f"{order}HHI", 0xFFFE, 0xE0DD, 0) if undefined else b""
        else:
            body = encoded(e, big)
            length = len(body)
        head = struct.pack(f"{order}HH", e.tag >> 16, e.tag & 0xFFFF)
        if implicit:
            head += struct.pack(f"{order}I", length)
        elif e.vr in LONG:
            head += e.vr.encode() + b"\0\0" + struct.pack(f"{order}I", length)
        else:
            head += e.vr.encode() + struct.pack(f"{order}H", length)
        out.append(head + body)
    return b"".join(out)


# ----------------------------------------------------------------------- pixels


def image(gen, shape, stored: int, signed: bool, style: str = "smooth") -> np.ndarray:
    """An image whose values use the range of ``stored`` bits: a gradient with noise, noise only, or flat areas (runs)."""
    low, high = (-(2 ** (stored - 1)), 2 ** (stored - 1) - 1) if signed else (0, 2**stored - 1)
    dtype = np.dtype(f"{'i' if signed else 'u'}{1 if stored <= 8 else 2 if stored <= 16 else 4}")
    if style == "noise":
        return gen.integers(low, high, shape, endpoint=True).astype(dtype)
    ramp = np.add.outer(np.linspace(0, 1, shape[0]), np.linspace(0, 1, shape[1])) if len(shape) == 2 else None
    if ramp is None:
        ramp = np.stack([image(gen, shape[1:], 16, False, "smooth") / 65535.0 for _ in range(shape[0])]) if len(shape) > 2 and shape[-1] != 3 else np.cumsum(gen.random(shape), axis=-3)
        ramp = ramp / ramp.max()
    else:
        ramp = ramp / 2
    if style == "runs":
        ramp = np.floor(ramp * 4) / 4
    else:
        ramp = np.clip(ramp + gen.normal(size=ramp.shape) * 0.02, 0, 1)
    return np.clip(np.round(low + ramp * (high - low)), low, high).astype(dtype)


def module(script: Script, array_shape, frames: int, samples: int, photometric: str, allocated: int, stored: int, signed: bool, planar: int = 0, name: str = "ds", number: bool = True) -> None:
    """The elements of the Image Pixel module."""
    rows, columns = array_shape
    script.run(
        f"{name}.SamplesPerPixel, {name}.PhotometricInterpretation = {samples}, {photometric!r}",
        f"{name}.Rows, {name}.Columns = {rows}, {columns}",
        f"{name}.BitsAllocated, {name}.BitsStored, {name}.HighBit = {allocated}, {stored}, {stored - 1}",
        f"{name}.PixelRepresentation = {int(signed)}",
    )
    if samples > 1:
        script.run(f"{name}.PlanarConfiguration = {planar}")
    if number or frames > 1:
        script.run(f"{name}.NumberOfFrames = {frames}")


def first_line(text: str) -> str:
    return re.split(r"[\r\n]", str(text), maxsplit=1)[0][:200]
