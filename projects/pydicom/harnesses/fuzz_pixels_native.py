#!/usr/bin/env python3
"""Fuzz the pixels of uncompressed images.

Each input is an image or a series of frames: gray, RGB or YBR, 1 to 32 bits, signed or not, pixel or plane order, with or
without data in the unused bits. The bytes are packed here with NumPy, by the rules of PS3.5, section 8. Checks:

1. ``pixel_array`` gives the image, for all frames and for one, from a data set and from a file.
2. ``iter_pixels`` with chosen frames gives the same images.
3. ``set_pixel_data`` followed by a file round trip gives the image back.
4. ``pack_bits``, ``get_packed_frame`` and ``concatenate_packed_frames`` keep every bit of a segmentation.
5. SimpleITK reads the same image from the same file.
"""

import os
import tempfile

import numpy as np

from dcmgen import BIG, EXPLICIT, IMPLICIT, Script, image, meta, module, rng, save

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom
    import pydicom.pixels

WHY = "The image that a doctor or a program sees is not the one that the scanner stored."


def describe(frames, shape, photometric, allocated, stored, signed, **more):
    harness.note("image", f"{frames} frame(s) of {shape[0]} x {shape[1]}, {photometric}, {allocated} bits allocated, {stored} stored, {'signed' if signed else 'unsigned'}")
    for key, value in more.items():
        harness.note(key, value)


def recipe(s, gen, name, array, low, high):
    """The pixel values as a literal, or as a line that draws them again."""
    if array.size <= 400:
        s.array(name, array)
        return array
    seed = int(gen.integers(0, 10**6))
    kind = array.dtype.newbyteorder("=").name
    s.run(f"{name} = np.random.default_rng({seed}).integers({low}, {high}, {array.shape}, dtype={kind!r}, endpoint=True)")
    return s[name]


def stored_image(p, gen, s, big=False):
    """A data set with pixel data that this function packs, and the image that it holds."""
    photometric = p.pick(["MONOCHROME2", "RGB", "YBR_FULL", "PALETTE COLOR", "YBR_FULL_422", "MONOCHROME1"])
    samples = 3 if photometric[:3] in ("RGB", "YBR") else 1
    allocated = p.pick([16, 8, 32] if samples == 1 else [8, 16])
    if photometric == "YBR_FULL_422":
        allocated = 8
    stored = p.pick([allocated, max(allocated - 4, 6), allocated - 1])
    signed = samples == 1 and photometric != "PALETTE COLOR" and p.bool()
    frames, rows, columns = p.pick([1, 1, 2, 3, 5]), p.int(2, 14), p.int(2, 14)
    if photometric == "YBR_FULL_422":
        columns += columns % 2
    planar = p.int(0, 1) if samples == 3 and photometric != "YBR_FULL_422" else 0
    shape = (frames, rows, columns) + ((3,) if samples == 3 else ())
    low, high = (-(2 ** (stored - 1)), 2 ** (stored - 1) - 1) if signed else (0, 2**stored - 1)
    pixels = image(gen, shape, stored, signed, p.pick(["noise", "smooth"])).astype(f"{'i' if signed else 'u'}{allocated // 8}")
    pixels = recipe(s, gen, "pixels", pixels, low, high)
    s.run("ds = pydicom.Dataset()")
    module(s, (rows, columns), frames, samples, photometric, allocated, stored, signed, planar, number=p.bool())
    order = ">" if big and allocated > 8 else "<"
    kind = f"{order}u{allocated // 8}"
    vr = "OW" if allocated > 8 else "OB"
    describe(frames, (rows, columns), photometric, allocated, stored, signed, planar=planar)
    want = pixels
    if photometric == "YBR_FULL_422":  # two pixels share Cb and Cr, which are those of the first pixel (PS3.3, C.7.6.3.1.2)
        s.run("pixels[..., 1::2, 1:] = pixels[..., 0::2, 1:]")
        s.run("raw = np.stack([pixels[..., 0::2, 0], pixels[..., 1::2, 0], pixels[..., 0::2, 1], pixels[..., 0::2, 2]], -1)")
        want = s["pixels"]
    elif planar:
        s.run("raw = np.moveaxis(pixels, -1, 1)")
    else:
        s.run("raw = pixels")
    if stored < allocated and p.bool():  # the unused high bits may hold other data, such as an overlay (PS3.5, 8.1.1)
        harness.note("unused bits", "set")
        s.run(f"raw = (raw.astype('u{allocated // 8}') & {2**stored - 1}) | {(2**allocated - 1) ^ (2**stored - 1)}")
    s.run(f"data = raw.astype({kind!r}, casting='unsafe').tobytes()", f"ds.add_new('PixelData', {vr!r}, data + bytes(len(data) % 2))")
    return want, frames, samples, photometric, allocated, stored, signed


def read(p, gen):
    s = Script("import pydicom.pixels")
    syntax = p.pick([EXPLICIT, IMPLICIT, BIG])
    want, frames, samples, photometric, *_ = stored_image(p, gen, s, syntax == BIG)
    meta(s, syntax)
    options = ", raw=True" if photometric.startswith("YBR") else ""
    from_file = p.bool()
    if from_file:
        save(s)
        source = "file"
    else:
        source = "ds"
    if photometric.startswith("YBR"):  # the color conversion has its own checks, in luts
        s.run(f"got = pydicom.pixels.pixel_array({source}, raw=True)")
    elif from_file and p.bool():
        s.run("got = pydicom.dcmread(file).pixel_array")
    else:
        s.run(f"got = pydicom.pixels.pixel_array({source})")
    s.same_image("got", "pixels" if frames > 1 else "pixels[0]", "pixel_array gives another image than the pixel data holds", "native: pixel_array", WHY)
    index = p.int(0, frames - 1)
    s.run(f"one = pydicom.pixels.pixel_array({source}, index={index}{options})")
    s.same_image("one", f"pixels[{index}]", "pixel_array gives another image for one frame than the pixel data holds", "native: index", WHY)
    if p.bool():
        chosen = [int(i) for i in gen.permutation(frames)[: p.int(1, 3)]]
        s.run(f"some = [frame.copy() for frame in pydicom.pixels.iter_pixels({source}, indices={chosen}{options})]")
        s.run("some = np.stack(some)")
        s.same_image("some", f"pixels[{chosen}]", "iter_pixels gives another image than the pixel data holds", "native: iter_pixels", WHY)


def floating(p, gen):
    double = p.bool()
    frames, rows, columns = p.pick([1, 2, 3]), p.int(2, 9), p.int(2, 9)
    s = Script("import pydicom.pixels")
    s.run(f"pixels = (np.random.default_rng({p.int(0, 999)}).normal(size=({frames}, {rows}, {columns})) * 1000).astype({'float64' if double else 'float32'!r})", "ds = pydicom.Dataset()")
    s.run("ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, 'MONOCHROME2'", f"ds.Rows, ds.Columns, ds.NumberOfFrames = {rows}, {columns}, {frames}", f"ds.BitsAllocated = {64 if double else 32}")
    s.run(f"ds.{'Double' if double else ''}FloatPixelData = pixels.tobytes()")
    if double:
        s.run("del ds.DoubleFloatPixelData", "ds.DoubleFloatPixelData = pixels.tobytes()")
    meta(s, EXPLICIT)
    save(s)
    s.run("got = pydicom.dcmread(file).pixel_array")
    s.check("int((got != pixels.squeeze()).sum())  # wrong pixels", 0, "pixel_array gives other values than the float pixel data holds", "native: float", WHY)


def written(p, gen):
    """Pixels from an array, through a file."""
    photometric = p.pick(["MONOCHROME2", "RGB", "YBR_FULL", "YBR_FULL_422"])
    samples = 1 if photometric == "MONOCHROME2" else 3
    stored = p.pick([8, 12, 16, 1, 10] if samples == 1 else [8, 12])
    if photometric == "YBR_FULL_422":
        stored = 8
    binary = stored == 1
    signed = samples == 1 and not binary and p.bool()
    frames, rows, columns = p.pick([1, 2, 3]), p.int(2, 12), p.int(2, 12)
    if photometric == "YBR_FULL_422":
        columns += columns % 2
    shape = (() if frames == 1 else (frames,)) + (rows, columns) + ((3,) if samples == 3 else ())
    s = Script("import pydicom.pixels")
    pixels = image(gen, shape, stored, signed, "noise")
    if binary:
        pixels = pixels.astype(bool)
    s.array("pixels", pixels)
    if photometric == "YBR_FULL_422":
        s.run("pixels[..., 1::2, 1:] = pixels[..., 0::2, 1:]")
    describe(frames, (rows, columns), photometric, 1 if binary else pixels.dtype.itemsize * 8, stored, signed)
    s.run("ds = pydicom.Dataset()")
    meta(s, p.pick([EXPLICIT, IMPLICIT]))
    s.run(f"ds.set_pixel_data(pixels, {photometric!r}, {stored})")
    save(s)
    s.run("back = pydicom.dcmread(file)", f"got = pydicom.pixels.pixel_array(back{', raw=True' if samples == 3 else ''})")
    s.same_image("got", "pixels", "An image from set_pixel_data differs after the data set is saved and read", "native: set_pixel_data", WHY)


def bits(p, gen):
    """Frames of single bits, whose borders are inside bytes (PS3.5, 8.1.1)."""
    frames, rows, columns = p.int(1, 6), p.int(2, 11), p.int(2, 11)
    size = rows * columns
    s = Script("import pydicom.pixels", "from pydicom.pixels.utils import concatenate_packed_frames, get_packed_frame, pack_bits, unpack_bits")
    pixels = (gen.random((frames, rows, columns)) < gen.choice([0.1, 0.5, 0.9])).astype("uint8")
    s.array("pixels", pixels)
    describe(frames, (rows, columns), "MONOCHROME2", 1, 1, False)
    flat = np.packbits(pixels.ravel(), bitorder="little").tobytes()
    s.check("pack_bits(pixels)", flat + bytes(len(flat) % 2), "pack_bits gives other bits than the image", "bits: pack", WHY)
    index = p.int(0, frames - 1)
    frame = np.packbits(pixels[index].ravel(), bitorder="little").tobytes()
    s.check(f"get_packed_frame(pack_bits(pixels), {index}, {size}, pad=False)", frame, "get_packed_frame gives other bits than the frame", "bits: one frame", WHY)
    s.check(f"concatenate_packed_frames([pack_bits(frame, pad=False) for frame in pixels], {size}, pad=False)", flat, "concatenate_packed_frames gives other bits than the frames", "bits: join", WHY)
    s.run("ds = pydicom.Dataset()")
    module(s, (rows, columns), frames, 1, "MONOCHROME2", 1, 1, False)
    s.run("ds.PixelData = pack_bits(pixels)")
    meta(s, p.pick([EXPLICIT, IMPLICIT]))
    save(s)
    s.check("pydicom.dcmread(file).pixel_array.tolist()", (pixels if frames > 1 else pixels[0]).tolist(), "pixel_array gives another image than the packed bits hold", "bits: pixel_array", WHY)
    s.check(f"pydicom.pixels.pixel_array(file, index={index}).tolist()", pixels[index].tolist(), "pixel_array gives another image for one frame of packed bits", "bits: index", WHY)


def compared(p, gen):
    """SimpleITK (GDCM) reads the file too."""
    import SimpleITK

    signed, stored = p.bool(), p.pick([12, 16, 10])
    frames, rows, columns = p.pick([1, 2, 4]), p.int(8, 20), p.int(8, 20)
    s = Script("import SimpleITK")
    shape = (rows, columns) if frames == 1 else (frames, rows, columns)
    low, high = (-(2 ** (stored - 1)), 2 ** (stored - 1) - 1) if signed else (0, 2**stored - 1)
    recipe(s, gen, "pixels", image(gen, shape, stored, signed, "noise"), low, high)
    describe(frames, (rows, columns), "MONOCHROME2", 16, stored, signed)
    s.run("ds = pydicom.Dataset()")
    storage = "1.2.840.10008.5.1.4.1.1.2" if frames == 1 else "1.2.840.10008.5.1.4.1.1.7.3"
    meta(s, p.pick([EXPLICIT, IMPLICIT]), storage=storage)
    s.run(f"ds.SOPClassUID, ds.Modality = {storage!r}, 'CT'", f"ds.set_pixel_data(pixels, 'MONOCHROME2', {stored})")
    with tempfile.TemporaryDirectory() as folder:
        s.names["path"] = os.path.join(folder, "image.dcm")
        harness.code("path = 'image.dcm'")
        s.run("ds.save_as(path, enforce_file_format=True)")
        SimpleITK.ProcessObject.GlobalWarningDisplayOff()
        s.run("other = SimpleITK.GetArrayFromImage(SimpleITK.ReadImage(path))")
        s.same_image("other.squeeze()", "pixels.squeeze()", "SimpleITK reads another image from a file that pydicom wrote", "native: SimpleITK", WHY)


MODES = [read, written, bits, floating, compared, read]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("scenario", mode.__name__)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=10), time_limit=25)
