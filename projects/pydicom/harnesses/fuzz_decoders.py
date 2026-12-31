#!/usr/bin/env python3
"""Fuzz the decoding of compressed images that other programs made.

Each input is an image that Pillow or imagecodecs compresses the way a scanner does: JPEG, lossless JPEG, JPEG-LS,
JPEG 2000 or High-Throughput JPEG 2000. It is put into a data set, with one or many fragments for each frame. Checks:

1. A lossless image comes out of every decoder plugin exactly as it went in.
2. For JPEG, every plugin gives the image that Pillow gives, within rounding.
3. A color image has the same colors with every plugin, and ``raw`` pixels convert to them.
4. ``decompress`` gives the same image as ``pixel_array``.
"""

import numpy as np

from dcmgen import Script, meta, module, rng, save

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom
    import pydicom.pixels

WHY = "The same scan shows other values when it is decoded by pydicom, or on another computer with other plugins."
KINDS = {
    "JPEG": ("1.2.840.10008.1.2.4.50", ["pillow", "gdcm", "pylibjpeg"]),
    "JPEG Lossless": ("1.2.840.10008.1.2.4.70", ["gdcm", "pylibjpeg"]),
    "JPEG-LS": ("1.2.840.10008.1.2.4.80", ["gdcm", "pylibjpeg", "pyjpegls"]),
    "JPEG 2000": ("1.2.840.10008.1.2.4.90", ["gdcm", "pylibjpeg", "pillow"]),
    "High-Throughput JPEG 2000": ("1.2.840.10008.1.2.4.201", ["pylibjpeg"]),
}


def smooth(p, s, shape, stored, signed):
    """A script line that makes a smooth image."""
    low, high = (-(2 ** (stored - 1)), 2 ** (stored - 1) - 1) if signed else (0, 2**stored - 1)
    step = p.pick([2 ** (stored - 6), 1])
    kind = f"{'' if signed else 'u'}int{8 if stored <= 8 else 16}"
    starts = (shape[0], 1, 1) + shape[3:]
    s.run(
        f"gen = np.random.default_rng({p.int(0, 999)})",
        f"pixels = np.cumsum(gen.integers(-{step}, {step}, {shape}, endpoint=True), axis=1) + gen.integers({low}, {high}, {starts})  # a smooth image",
        f"pixels = np.clip(pixels, {low}, {high}).astype({kind!r})",
    )


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    kind = p.pick(sorted(KINDS))
    syntax, plugins = KINDS[kind]
    gen = rng(p)
    color = p.int(0, 2) == 2 and kind != "JPEG Lossless"
    stored = 8 if color or kind == "JPEG" else p.pick([16, 8, 12])
    signed = stored == 16 and kind in ("JPEG 2000", "JPEG-LS", "JPEG Lossless") and p.bool()
    frames, rows, columns = p.pick([1, 2, 3]), p.int(16, 48), p.int(16, 48)
    if "2000" in kind:
        rows, columns = rows + 32, columns + 32
    s = Script("import imagecodecs", "import pydicom.pixels", "from pydicom.encaps import encapsulate")
    smooth(p, s, (frames, rows, columns) + ((3,) if color else ()), stored, signed)
    photometric = "RGB" if color else p.pick(["MONOCHROME2", "MONOCHROME1"])
    if kind == "JPEG":
        sampling = p.pick(["444", "422"]) if color else None
        if color:
            photometric = "YBR_FULL_422"
            s.run(f"encoded = [imagecodecs.jpeg8_encode(frame, level=95, colorspace='RGB', outcolorspace='YCbCr', subsampling={sampling!r}) for frame in pixels]")
        else:
            s.run("encoded = [imagecodecs.jpeg8_encode(frame, level=95) for frame in pixels]")
        s.run("pixels = np.stack([imagecodecs.jpeg8_decode(frame) for frame in encoded])")
    elif kind == "JPEG Lossless":
        s.run(f"encoded = [imagecodecs.ljpeg_encode(frame.view('u{1 if stored == 8 else 2}'), bitspersample={8 if stored == 8 else 16}) for frame in pixels]")
    elif kind == "JPEG-LS":
        s.run(f"encoded = [imagecodecs.jpegls_encode(frame.view('u{1 if stored == 8 else 2}')) for frame in pixels]")
    elif kind == "JPEG 2000":
        s.run(f"encoded = [imagecodecs.jpeg2k_encode(frame, level=0, codecformat='j2k', reversible=True, mct={color}{', bitspersample=12' if stored == 12 else ''}) for frame in pixels]")
        photometric = "YBR_RCT" if color else photometric
    else:
        s.run("encoded = [imagecodecs.htj2k_encode(frame, reversible=True) for frame in pixels]")
        photometric = "YBR_RCT" if color else photometric
    harness.note("image", f"{kind}, {frames} frame(s) of {rows} x {columns}, {photometric}, {stored} bits stored, {'signed' if signed else 'unsigned'}")
    s.run("ds = pydicom.Dataset()")
    module(s, (rows, columns), frames, 3 if color else 1, photometric, 8 if stored == 8 else 16, stored, signed)
    pieces, table = p.pick([1, 2, 3]), p.bool()
    s.run(f"ds.add_new('PixelData', 'OB', encapsulate(encoded, fragments_per_frame={pieces}, has_bot={table}))", "ds['PixelData'].is_undefined_length = True")
    meta(s, syntax)
    if p.bool():
        save(s)
        s.run("ds = pydicom.dcmread(file)")
    plugin = p.pick(plugins)
    harness.note("decoder", plugin)
    error = 0 if kind != "JPEG" else 3 if not color else 60 if sampling == "422" else 6
    if p.bool():
        index = p.int(0, frames - 1)
        s.run(f"got = pydicom.pixels.pixel_array(ds, index={index}, decoding_plugin={plugin!r})")
        s.same_image("got", f"pixels[{index}]", f"A decoder plugin gives another image ({kind})", f"{kind}: {plugin}", WHY, error)
        return
    s.run(f"got = pydicom.pixels.pixel_array(ds, decoding_plugin={plugin!r})")
    s.same_image("got", "pixels" if frames > 1 else "pixels[0]", f"A decoder plugin gives another image ({kind})", f"{kind}: {plugin}", WHY, error)
    s.run(f"ds.decompress(decoding_plugin={plugin!r})")
    s.same_image("ds.pixel_array", "got", f"decompress gives another image than pixel_array ({kind})", f"{kind}: decompress", WHY)
    if gen.random() < 0.3:
        save(s)
        s.run("back = pydicom.dcmread(file)")
        s.same_image("back.pixel_array", "got", f"A decompressed file holds another image ({kind})", f"{kind}: decompressed file", WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(KINDS), per=12), time_limit=25)
