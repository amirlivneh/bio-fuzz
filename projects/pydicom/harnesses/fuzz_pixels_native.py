#!/usr/bin/env python3
"""Fuzz the pixels of uncompressed images.

Each input is an image or a series of frames: gray, RGB or YBR, 1 to 32 bits, signed or not, pixel or plane order, with or
without data in the unused bits. The bytes are packed here with NumPy, by the rules of PS3.5, section 8. Checks:

1. ``pixel_array`` gives the image, for all frames and for one, from a data set and from a file.
2. ``iter_pixels`` with chosen frames gives the same images.
3. ``set_pixel_data`` followed by a file round trip gives the image back.
4. ``pack_bits``, ``get_packed_frame`` and ``concatenate_packed_frames`` keep every bit of a segmentation.
5. SimpleITK reads the same image from the same file.
6. A path gives the image too, and ``ds_out`` the elements that describe it. ``view_only`` gives the same numbers.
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


def swapped(p, gen):
    """Pixels of 8 bits as 16-bit words, whose bytes are swapped in a big-endian file (PS3.5, 8.1.1 and annex A.3)."""
    color = p.bool()
    frames, rows, columns = p.pick([1, 2, 3, 4]), p.int(2, 11), p.int(2, 11)
    s = Script("import pydicom.pixels")
    shape = (frames, rows, columns) + ((3,) if color else ())
    s.array("pixels", gen.integers(0, 256, shape).astype("uint8"))
    s.run("ds = pydicom.Dataset()")
    module(s, (rows, columns), frames, 3 if color else 1, "RGB" if color else "MONOCHROME2", 8, 8, False)
    describe(frames, (rows, columns), "RGB" if color else "MONOCHROME2", 8, 8, False)
    s.run("data = pixels.tobytes()", "data = np.frombuffer(data + bytes(len(data) % 2), 'u2').byteswap().tobytes()", "ds.add_new('PixelData', 'OW', data)")
    meta(s, BIG)
    source = "ds"
    if p.bool():
        save(s)
        source = p.pick(["ds", "file"])
        if source == "ds":
            s.run("ds = pydicom.dcmread(file)")
    s.run(f"got = pydicom.pixels.pixel_array({source})")
    s.same_image("got", "pixels" if frames > 1 else "pixels[0]", "pixel_array gives another image than 8-bit pixels hold that are stored as 16-bit words (OW) in big-endian order", "swapped: pixel_array", WHY)
    index = p.int(0, frames - 1)
    s.run(f"one = pydicom.pixels.pixel_array({source}, index={index})")
    s.same_image("one", f"pixels[{index}]", "pixel_array gives another image for one frame of 8-bit pixels that are stored as 16-bit words (OW) in big-endian order", "swapped: index", WHY)


def paths(p, gen):
    """The image of a file by its path, with the other elements in ``ds_out``."""
    s = Script("import os, pathlib", "import pydicom.pixels")
    _, frames, _, photometric, *_ = stored_image(p, gen, s)
    s.run("ds.PatientID, ds.WindowCenter, ds.WindowWidth = 'P1', 40, 400")
    meta(s, p.pick([EXPLICIT, IMPLICIT]))
    options = ", raw=True" if photometric.startswith("YBR") else ""
    with tempfile.TemporaryDirectory() as folder:
        s.names["path"] = os.path.join(folder, "image.dcm")
        harness.code("path = 'image.dcm'")
        s.run("ds.save_as(path, enforce_file_format=True)", "out = pydicom.Dataset()")
        source = p.pick(["path", "pathlib.Path(path)", "io.BytesIO(open(path, 'rb').read())"])
        tags = p.pick(["", ", specific_tags=[0x00100020]"])
        if p.bool():
            s.run(f"got = pydicom.pixels.pixel_array({source}, ds_out=out{tags}{options})")
            s.same_image("got", "pixels" if frames > 1 else "pixels[0]", "pixel_array gives another image for a path than the file holds", "paths: pixel_array", WHY)
        else:
            s.run(f"got = np.stack([frame.copy() for frame in pydicom.pixels.iter_pixels({source}, ds_out=out{tags}{options})])")
            s.same_image("got", "pixels", "iter_pixels gives another image for a path than the file holds", "paths: iter_pixels", WHY)
        names = ["Rows", "Columns", "SamplesPerPixel", "PhotometricInterpretation", "BitsAllocated", "BitsStored", "HighBit", "PixelRepresentation", "WindowCenter", "WindowWidth"] + (["PatientID"] if tags else [])
        s.check(f"[name for name in {names} if out.get(name) != ds[name].value]", [], "ds_out gets other values than the file holds", "paths: ds_out", WHY)
        s.check("str(out.file_meta.TransferSyntaxUID)", str(s["ds"].file_meta.TransferSyntaxUID), "ds_out gets another transfer syntax than the file has", "paths: ds_out", WHY)


def views(p, gen):
    """``view_only`` gives the same numbers without a copy, and ``pack_bits`` takes bytes too."""
    s = Script("import pydicom.pixels", "from pydicom.pixels import pack_bits, unpack_bits")
    if p.bool():
        _, frames, _, photometric, *_ = stored_image(p, gen, s)
        meta(s, EXPLICIT)
        raw = photometric.startswith("YBR")
        s.run(f"got = pydicom.pixels.pixel_array(ds, view_only=True{', raw=True' if raw else ''})")
        s.same_image("got", "pixels" if frames > 1 else "pixels[0]", "pixel_array gives another image with view_only", "views: image", WHY)
        return
    size = p.int(1, 60)
    s.run(f"bits = {(gen.random(size) < 0.5).astype('uint8').tobytes()!r}")
    want = np.packbits(np.frombuffer(s["bits"], "u1"), bitorder="little").tobytes()
    pad = p.bool()
    s.check(f"pack_bits({p.pick(['bits', 'bytearray(bits)'])}, pad={pad})", want + bytes(len(want) % 2 if pad else 0), "pack_bits gives other bits than the bytes hold", "views: pack", WHY)
    s.check(f"bytes(unpack_bits({want!r}, as_array=False))[:{size}] == bits", True, "unpack_bits gives other values than the bits", "views: unpack", WHY)


MODES = [read, written, bits, floating, compared, swapped, paths, views]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("scenario", mode.__name__)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=10), time_limit=25)
