#!/usr/bin/env python3
"""Fuzz what pydicom does with pixel values before they are shown: look-up tables, windows and color conversion.

Each input is an image of 8 to 16 bits with the tables of its data set. A small model of the DICOM standard, written in
NumPy from the formulas in PS3.3, computes the expected image. Checks:

1. ``apply_color_lut``: tables of 8 and 16 bits, segmented tables (discrete, linear and indirect segments), and the
   palettes that the standard names (PS3.6, annex B).
2. ``apply_modality_lut`` and ``apply_voi``: a table, or a slope and an intercept.
3. ``apply_windowing``: the linear, exact linear and sigmoid windows (PS3.3, C.11.2.1).
4. ``apply_presentation_lut``: the inverse shape and a table.
5. ``convert_color_space``: the equations of ITU-T T.871 and T.601, for one frame and for many.
"""

import struct

import numpy as np

from dcmgen import EXPLICIT, Script, close, image, rng

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom  # noqa: F401
    import pydicom.pixels.processing

WHY = "The image on the screen has other gray values or colors than the file says."
PALETTES = {"HOT_IRON": 1, "PET": 2, "HOT_METAL_BLUE": 3, "PET_20_STEP": 4, "SPRING": 5, "SUMMER": 6, "FALL": 7, "WINTER": 8}


def picture(p, gen, s, stored=None):
    """The stored values, in the smallest integer type that holds them."""
    stored = stored or p.pick([8, 12, 16, 10])
    signed = p.bool() if stored > 8 else False
    style = p.pick(["smooth", "noise", "runs"])
    pixels = image(gen, (p.int(3, 9), p.int(3, 9)), stored, signed, style)
    s.array("pixels", pixels)
    return pixels, stored, signed


def table(p, gen, pixels, bits):
    """Entries of a table that covers the image, or only a part of its range. Pixels outside get the first or last entry."""
    low, high = int(pixels.min()), int(pixels.max())
    first = p.pick([low, (low + high) // 2, 0, low - 3])
    first = int(np.clip(first, -(2**15), 2**15 - 1)) if low < 0 or first < 0 else first
    count = p.pick([256, 1024, 64, 4096, max(2, min(high - first + 1, 5000))])
    ramp = np.sort(gen.integers(0, 2**bits, count))
    return first, count, ramp[::-1].copy() if p.bool() else ramp


def looked_up(pixels, first, entries):
    return entries[np.clip(pixels.astype(np.int64) - first, 0, len(entries) - 1)]


def descriptor(count, first, bits):
    return [count % 65536, first, bits]


def palette_table(p, gen, s):
    pixels, _, signed = picture(p, gen, s)
    bits = p.pick([8, 16])
    first, count, red = table(p, gen, pixels, bits)
    if first < 0 and not signed or first > 32767 and signed:
        first = 0
    green, blue = np.sort(gen.integers(0, 2**bits, (2, count)))
    padded = bits == 8 and p.bool()  # entries of 8 bits stored in 16 (C.7.6.3.1.6)
    harness.note("table", f"{count} entries of {bits} bits, first pixel value {first}")
    s.run("ds = pydicom.Dataset()", "gen = np.random.default_rng(0)")
    want = []
    for name, entries in (("Red", red), ("Green", green), ("Blue", blue)):
        s.run(f"ds.{name}PaletteColorLookupTableDescriptor = {descriptor(count, first, bits)}")
        kind = "<u2" if bits == 16 or padded else "u1"
        if count > 64:  # a table that a script can write down
            step, start = int(gen.integers(1, 9)), int(gen.integers(0, 50))
            entries = (start + np.arange(count) * step // 4) % 2**bits
            s.run(f"ds.{name}PaletteColorLookupTableData = (({start} + np.arange({count}) * {step} // 4) % {2**bits}).astype({kind!r}).tobytes()")
        else:
            s.run(f"ds.{name}PaletteColorLookupTableData = np.array({entries.tolist()}, dtype={kind!r}).tobytes()")
        want.append(looked_up(pixels, first, entries))
    s.run("colors = pydicom.pixels.processing.apply_color_lut(pixels, ds)")
    s.check("colors[..., 0].tolist()", want[0].tolist(), "apply_color_lut gives other colors than the table of the file", "palette: table", WHY)
    s.check("colors.tolist()", np.stack(want, -1).tolist(), "apply_color_lut gives other colors than the table of the file", "palette: table", WHY)


def segments(p, gen, bits):
    """(bytes, entries) of a segmented table (PS3.3, C.7.9.2)."""
    top = 2**bits - 1
    code = "<B" if bits == 8 else "<H"
    out, entries, starts = b"", [], []

    def one(kind, last):
        length = p.int(1, 40)
        if kind == 0:
            values = [int(v) for v in gen.integers(0, top + 1, length)]
            return struct.pack(code, 0) + struct.pack(code, length) + b"".join(struct.pack(code, v) for v in values), values
        end = p.pick([0, top, int(gen.integers(0, top + 1))])
        # A straight line from the last entry, which is not repeated, to the end.
        values = [last + (end - last) * (i + 1) / length for i in range(length)]
        return struct.pack(code, 1) + struct.pack(code, length) + struct.pack(code, end), values

    plan = [0] + [p.pick([0, 1, 1, 2]) for _ in range(p.int(1, 5))]
    names = []
    for kind in plan:
        if kind < 2:
            data, values = one(kind, entries[-1] if entries else 0)
            starts.append((len(out), kind, struct.unpack(code, data[-struct.calcsize(code) :])[0], values))
            names.append("linear" if kind else "discrete")
        else:  # the segments from an earlier place again. The offset is in bytes.
            index = p.int(0, len(starts) - 1)
            many, values = 0, []
            for begin, k, end, before in starts[index : index + p.int(1, 4)]:
                if many and begin != following:  # an indirect segment stands in between: it may not be repeated
                    break
                last = values[-1] if values else entries[-1]
                values += before if k == 0 else [last + (end - last) * (i + 1) / len(before) for i in range(len(before))]
                following = begin + (2 + (len(before) if k == 0 else 1)) * bits // 8
                many += 1
            data = struct.pack(code, 2) + struct.pack(code, many) + struct.pack("<I", starts[index][0])
            names.append(f"indirect ({many} from byte {starts[index][0]})")
        out += data
        entries += values
    return out, np.array(entries), names


def segmented_palette(p, gen, s):
    bits = p.pick([8, 16])
    data, entries, names = segments(p, gen, bits)
    if bits == 8:  # palette_table looks at tables of 8 bits with more entries
        entries = entries[:256]
    count = len(entries)
    harness.note("segments", ", ".join(names))
    s.run(f"pixels = np.arange({count}, dtype='uint16').reshape(1, {count})", "ds = pydicom.Dataset()", "ds.file_meta = pydicom.dataset.FileMetaDataset()", f"ds.file_meta.TransferSyntaxUID = {EXPLICIT!r}")
    s.run(f"data = {data!r}")
    for name in ("Red", "Green", "Blue"):
        s.run(f"ds.{name}PaletteColorLookupTableDescriptor = {descriptor(count, 0, bits)}", f"ds.Segmented{name}PaletteColorLookupTableData = data")
    kind = "palette: segments" if "indirect" not in str(names) else f"palette: indirect segments, {bits} bits"
    s.attempt("colors = pydicom.pixels.processing.apply_color_lut(pixels, ds)", "apply_color_lut cannot expand a valid segmented palette", kind, WHY)
    s.check(
        "colors[0, :, 0].tolist()",
        [int(np.around(v)) for v in entries],
        "apply_color_lut expands a segmented palette to other colors than the DICOM standard says",
        kind,
        WHY,
        same=close(atol=1),
    )


def named_palette(p, gen, s):
    name = p.pick(sorted(PALETTES))
    s.run("index = np.arange(256, dtype='uint8').reshape(16, 16)", f"by_name = pydicom.pixels.processing.apply_color_lut(index, palette={name!r})")
    s.run(f"by_uid = pydicom.pixels.processing.apply_color_lut(index, palette='1.2.840.10008.1.5.{PALETTES[name]}')  # the UID of this palette in PS3.6, annex B")
    s.run("from pydicom.data import get_palette_files", f"palette = pydicom.dcmread(get_palette_files({name.replace('_', '').lower() + '.dcm'!r})[0])")
    s.check("str(palette.SOPInstanceUID)", f"1.2.840.10008.1.5.{PALETTES[name]}", "A palette file has the UID of another palette", "palette: file", WHY)
    s.check("int((by_name != by_uid).sum())  # values that differ", 0, "apply_color_lut uses another palette than the one it is asked for by name", "palette: name", WHY)


def lut_item(p, gen, s, pixels, bits, sequence):
    first, count, entries = table(p, gen, pixels, bits)
    if count > 64:
        entries = (np.arange(count) * 3) % 2**bits
        s.run(f"entries = (np.arange({count}) * 3) % {2**bits}")
    else:
        s.run(f"entries = np.array({entries.tolist()})")
    s.run("item = pydicom.Dataset()", f"item.add_new('LUTDescriptor', {'SS' if first < 0 else 'US'!r}, {descriptor(count, first, bits)})")
    if p.bool():
        s.run("item.add_new('LUTData', 'OW', entries.astype('<u2').tobytes())")
    else:
        s.run("item.add_new('LUTData', 'US', entries.tolist())")
    s.run(f"ds.{sequence} = [item]")
    harness.note("table", f"{count} entries of {bits} bits, first pixel value {first}")
    return looked_up(pixels, first, entries)


def data_set(s, stored, signed):
    s.run("ds = pydicom.Dataset()", "ds.file_meta = pydicom.dataset.FileMetaDataset()", f"ds.file_meta.TransferSyntaxUID = {EXPLICIT!r}")
    s.run("ds.PhotometricInterpretation = 'MONOCHROME2'", f"ds.BitsStored, ds.PixelRepresentation = {stored}, {int(signed)}")


def modality(p, gen, s):
    pixels, stored, signed = picture(p, gen, s)
    data_set(s, stored, signed)
    if p.bool():
        want = lut_item(p, gen, s, pixels, p.pick([16, 8]), "ModalityLUTSequence")
        s.run("shown = pydicom.pixels.processing.apply_modality_lut(pixels, ds)")
        s.check("shown.tolist()", want.tolist(), "apply_modality_lut gives other values than the table of the file", "modality: table", WHY)
        return
    slope, intercept = p.pick([1.0, 0.5, 2.0, 0.0123, -1.0]), p.pick([-1024.0, 0.0, 10.5])
    s.run(f"ds.RescaleSlope, ds.RescaleIntercept = {slope}, {intercept}", "shown = pydicom.pixels.processing.apply_modality_lut(pixels, ds)")
    s.check("shown.tolist()", (pixels * slope + intercept).tolist(), "apply_modality_lut does not compute slope times pixel plus intercept", "modality: slope", WHY, same=close(rtol=1e-9, atol=1e-9))


def voi(p, gen, s):
    pixels, stored, signed = picture(p, gen, s)
    data_set(s, stored, signed)
    kind = p.pick(["table", "table", "both", "none"])
    if kind == "none":
        s.check(f"pydicom.pixels.processing.{p.pick(['apply_voi', 'apply_voi_lut', 'apply_windowing', 'apply_modality_lut'])}(pixels, ds).tolist()", pixels.tolist(), "An image without a table or a window changes", "voi: none", WHY)
        return
    want = lut_item(p, gen, s, pixels, p.pick([8, 12, 16, 10]), "VOILUTSequence")
    if kind == "both":
        s.run(f"ds.WindowCenter, ds.WindowWidth = {float(round(pixels.mean(), 1))}, {float(max(2, round(np.ptp(pixels))))}")
        prefer = p.bool()
        other = "apply_voi" if prefer else "apply_windowing"
        s.check(f"pydicom.pixels.processing.apply_voi_lut(pixels, ds, prefer_lut={prefer}).tolist() == pydicom.pixels.processing.{other}(pixels, ds).tolist()", True, "apply_voi_lut does not use the table or the window as prefer_lut says", "voi: prefer_lut", WHY)
        if not prefer:
            return
    s.run(f"shown = pydicom.pixels.processing.{p.pick(['apply_voi', 'apply_voi_lut'])}(pixels, ds)")
    s.check("shown.tolist()", want.tolist(), "apply_voi gives other values than the table of the file", "voi: table", WHY)


def window(p, gen, s):
    pixels, stored, signed = picture(p, gen, s)
    data_set(s, stored, signed)
    slope, intercept = p.pick([(1.0, 0.0), (1.0, -1024.0), (2.0, 5.0), (0.25, 0.0)])
    rescaled = p.bool()
    values = pixels.astype(float)
    if rescaled:
        s.run(f"ds.RescaleSlope, ds.RescaleIntercept = {slope}, {intercept}")
        values = values * slope + intercept
    centers = [float(round(gen.uniform(values.min(), values.max() + 1), 1)) for _ in range(2)]
    widths = [float(max(2, round((np.ptp(values) + 4) * gen.uniform(0.05, 1.2)))) for _ in range(2)]
    index = p.int(0, 1)
    function = p.pick(["", "LINEAR", "LINEAR_EXACT", "SIGMOID"])
    s.run(f"ds.WindowCenter, ds.WindowWidth = {centers}, {widths}")
    if function:
        s.run(f"ds.VOILUTFunction = {function!r}")
    low, high = (-(2 ** (stored - 1)), 2 ** (stored - 1) - 1) if signed else (0, 2**stored - 1)
    if rescaled:
        low, high = low * slope + intercept, high * slope + intercept
    c, w = centers[index], widths[index]
    if function in ("", "LINEAR"):  # C.11.2.1.2.1
        share = np.where(values <= c - 0.5 - (w - 1) / 2, 0, np.where(values > c - 0.5 + (w - 1) / 2, 1, (values - (c - 0.5)) / (w - 1) + 0.5))
    elif function == "LINEAR_EXACT":  # C.11.2.1.3.2
        share = np.where(values <= c - w / 2, 0, np.where(values > c + w / 2, 1, (values - c) / w + 0.5))
    else:  # C.11.2.1.3.1
        share = 1 / (1 + np.exp(-4 * (values - c) / w))
    want = share * (high - low) + low
    s.run(f"shown = pydicom.pixels.processing.apply_modality_lut(pixels, ds)", f"shown = pydicom.pixels.processing.apply_windowing(shown, ds, index={index})")
    s.check("shown.tolist()", want.tolist(), f"apply_windowing gives other values than the {function or 'LINEAR'} formula of the DICOM standard", "window: formula", WHY, same=close(rtol=1e-6, atol=1e-6 * (high - low)))


def presentation(p, gen, s):
    pixels, stored, signed = picture(p, gen, s, stored=p.pick([12, 8, 10]))  # P-values
    if pixels.min() == pixels.max():
        return
    s.run("ds = pydicom.Dataset()")
    if p.bool():
        s.run("ds.PresentationLUTShape = 'INVERSE'", "shown = pydicom.pixels.processing.apply_presentation_lut(pixels, ds)")
        want = int(pixels.max()) - pixels.astype(np.int64)
        s.check("shown.tolist()", want.tolist(), "apply_presentation_lut inverts an image wrongly", "presentation: inverse", WHY)
        return
    bits, count = p.pick([10, 12, 16, 8]), p.pick([64, 256, 200])
    entries = np.sort(gen.integers(0, 2**bits, count))
    s.run("item = pydicom.Dataset()", f"item.LUTDescriptor = [{count}, 0, {bits}]", f"entries = np.array({entries.tolist()}, dtype={'<u2' if bits > 8 else 'u1'!r})", "item.add_new('LUTData', 'OW', entries.tobytes())")
    s.run("ds.PresentationLUTSequence = [item]", "shown = pydicom.pixels.processing.apply_presentation_lut(pixels, ds)")
    top = s.value("int(shown[pixels == pixels.max()][0])")
    harness.check(top >= entries[-2], "apply_presentation_lut does not map the brightest pixel to the end of the table", check="presentation: end", expected=int(entries[-1]), got=top, why=WHY)
    s.check("bool((np.diff(shown.ravel()[np.argsort(pixels.ravel())].astype(int)) >= 0).all())", True, "apply_presentation_lut with a rising table makes a brighter pixel darker", "presentation: order", WHY)


# ITU-T T.871 (full range) and ITU-R BT.601 (Y 16 to 235, Cb and Cr 16 to 240)
def to_ybr(rgb, bits):
    r, g, b = np.moveaxis(rgb.astype(float), -1, 0)
    half = 2 ** (bits - 1)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return np.stack([y, (b - y) / 1.772 + half, (r - y) / 1.402 + half], -1)


def to_rgb(ybr, bits):
    half = 2 ** (bits - 1)
    y, cb, cr = ybr[..., 0].astype(float), ybr[..., 1].astype(float) - half, ybr[..., 2].astype(float) - half
    r, b = y + 1.402 * cr, y + 1.772 * cb
    return np.stack([r, (y - 0.299 * r - 0.114 * b) / 0.587, b], -1)


def colors(p, gen, s):
    partial = p.int(0, 2) == 2
    bits = 8 if partial else p.pick([8, 16, 12, 10])
    frames = p.int(1, 3)
    kind = p.pick(["YBR_PARTIAL_422", "YBR_PARTIAL_420"]) if partial else p.pick(["YBR_FULL", "YBR_FULL_422"])
    forward = p.bool()
    shape = ((frames,) if frames > 1 else ()) + (p.int(2, 6), p.int(2, 6), 3)
    pixels = gen.integers(0, 2**bits, shape).astype("uint8" if bits == 8 else "uint16")
    if partial and not forward:
        pixels = np.clip(pixels, 16, [235, 240, 240]).astype("uint8")
    s.array("pixels", pixels)
    current, desired = ("RGB", kind) if forward else (kind, "RGB")
    options = f", per_frame={p.bool()}" + (f", bit_depth={bits}" if bits in (10, 12) else "")
    s.run(f"converted = pydicom.pixels.processing.convert_color_space(pixels.copy(), {current!r}, {desired!r}{options})")
    top = 2**bits - 1
    if forward:
        want = to_ybr(pixels, bits)
        if partial:
            want = (want - [0, 128, 128]) * [219 / 255, 224 / 255, 224 / 255] + [16, 128, 128]
    elif partial:
        want = to_rgb((pixels.astype(float) - [16, 128, 128]) * [255 / 219, 255 / 224, 255 / 224] + [0, 128, 128], 8)
    else:
        want = to_rgb(pixels, bits)
    want = np.clip(np.floor(want + 0.5), 0, top).astype(int)
    s.check("converted.tolist()", want.tolist(), f"convert_color_space from {current.replace('_422', '').replace('_420', '')} to {desired.replace('_422', '').replace('_420', '')} gives other colors than the ITU equations", f"colors: {'partial' if partial else 'full'} {'to YBR' if forward else 'to RGB'}", WHY, same=close(atol=1 if bits == 8 else 2))


MODES = [palette_table, segmented_palette, named_palette, modality, voi, window, presentation, colors]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("scenario", mode.__name__)
    mode(p, rng(p), Script("import pydicom.pixels.processing"))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=10), time_limit=20)
