#!/usr/bin/env python3
"""Fuzz compression of images: compress, write, read, decompress.

Each input is an image or a series of frames with its data set, one of the compressed transfer syntaxes that pydicom can
write, one of the encoders and one of the decoders for it. Checks:

1. A lossless syntax (RLE, JPEG-LS, JPEG 2000) gives the image back exactly, for all frames and for one.
2. Near-lossless JPEG-LS keeps every pixel within the error that was asked for.
3. Every decoder gives the same image.
4. ``decompress`` leaves a data set that describes its own pixels, also when it is compressed a second time.
5. pydicom's own RLE coder and decoder give back the bytes of each frame.
6. Pixels with unused bytes, arrays in both byte orders and the pixels of a big-endian file are compressed without a change.
"""

from dcmgen import EXPLICIT, Script, meta, module, rng, save

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom
    import pydicom.pixels

WHY = "The image changes although the compression promises to keep it."
RLE, JLS, NEAR, J2K = "1.2.840.10008.1.2.5", "1.2.840.10008.1.2.4.80", "1.2.840.10008.1.2.4.81", "1.2.840.10008.1.2.4.90"
NAMES = {RLE: "RLE Lossless", JLS: "JPEG-LS Lossless", NEAR: "JPEG-LS Near-lossless", J2K: "JPEG 2000 Lossless"}
# GDCM also encodes RLE, but its library sometimes crashes there.
ENCODERS = {RLE: ["pydicom", "pylibjpeg"], JLS: ["pyjpegls"], NEAR: ["pyjpegls"], J2K: ["pylibjpeg"]}
DECODERS = {RLE: ["pydicom", "pylibjpeg"], JLS: ["pyjpegls", "gdcm", "pylibjpeg"], NEAR: ["pyjpegls", "gdcm", "pylibjpeg"], J2K: ["pylibjpeg", "gdcm", "pillow"]}


def scan(p, gen, s, syntax):
    """A data set with uncompressed pixels that the syntax can hold."""
    color = p.int(0, 2) == 2
    photometric = p.pick(["RGB", "YBR_FULL"]) if color else p.pick(["MONOCHROME2", "PALETTE COLOR" if syntax != NEAR else "MONOCHROME2", "MONOCHROME1"])
    allocated = 8 if photometric == "YBR_FULL" else p.pick([16, 8])
    stored = p.pick([allocated, 12 if allocated == 16 else allocated, 10 if allocated == 16 else allocated])
    signed = not color and photometric != "PALETTE COLOR" and syntax != NEAR and p.bool()
    frames, rows, columns = p.pick([1, 2, 3]), p.int(8, 40), p.int(8, 40)
    if syntax == J2K:  # OpenJPEG refuses images that are smaller than its five wavelet levels
        rows, columns = rows + 32, columns + 32
    planar = p.int(0, 1) if color and syntax != J2K else 0  # the guide asks for 0 with JPEG 2000
    shape = (frames, rows, columns) + ((3,) if color else ())
    low, high = (-(2 ** (stored - 1)), 2 ** (stored - 1) - 1) if signed else (0, 2**stored - 1)
    step = p.pick([2 ** (stored - 6), 1, 0])
    s.run(
        f"gen = np.random.default_rng({p.int(0, 999)})",
        f"pixels = np.cumsum(gen.integers(-{step}, {step}, {shape}, endpoint=True), axis=1) + gen.integers({low}, {high}, {(frames, 1, 1) + ((3,) if color else ())})  # a smooth image",
        f"pixels = np.clip(pixels, {low}, {high}).astype('{'' if signed else 'u'}int{allocated}')",
    )
    s.run("ds = pydicom.Dataset()")
    module(s, (rows, columns), frames, 3 if color else 1, photometric, allocated, stored, signed, planar)
    s.run("data = " + ("np.moveaxis(pixels, -1, 1).tobytes()" if planar else "pixels.tobytes()"))
    s.run(f"ds.add_new('PixelData', {'OW' if allocated > 8 else 'OB'!r}, data + bytes(len(data) % 2))")
    s.run("ds.SOPClassUID, ds.SOPInstanceUID = '1.2.840.10008.5.1.4.1.1.7', '1.2.826.0.1.3680043.8.498.1'")
    meta(s, EXPLICIT, storage="1.2.840.10008.5.1.4.1.1.7")
    harness.note("image", f"{frames} frame(s) of {rows} x {columns}, {photometric}, {allocated} bits allocated, {stored} stored, {'signed' if signed else 'unsigned'}, planar configuration {planar}")
    return s["pixels"], frames, planar


def compress(p, gen, s, syntax, error=0):
    plugin = p.pick(ENCODERS[syntax])
    harness.note("encoder", plugin)
    options = f", encapsulate_ext={p.bool()}, encoding_plugin={plugin!r}" + (f", jls_error={error}" if syntax == NEAR else "")
    s.run(f"ds.compress({syntax!r}{options}, generate_instance_uid=False)  # {NAMES[syntax]}")
    return plugin


def round_trip(p, gen):
    syntax = p.pick([RLE, JLS, J2K, NEAR])
    harness.note("transfer syntax", NAMES[syntax])
    s = Script("import pydicom.pixels")
    _, frames, planar = scan(p, gen, s, syntax)
    error = p.int(1, 5) if syntax == NEAR else 0
    compress(p, gen, s, syntax, error)
    if p.bool():
        save(s)
        s.run("ds = pydicom.dcmread(file)")
    decoder = p.pick([d for d in DECODERS[syntax] if d != "pillow" or s["ds"].BitsAllocated * s["ds"].SamplesPerPixel != 48])  # Pillow has no 16-bit color
    harness.note("decoder", decoder)
    index = p.int(0, frames - 1)
    kind = "near-lossless" if error else "lossless"
    s.run(f"one = pydicom.pixels.pixel_array(ds, index={index}, raw=True, decoding_plugin={decoder!r})")
    s.same_image("one", f"pixels[{index}]", f"One frame of an image changes when it is compressed ({NAMES[syntax]}) and decoded", f"{NAMES[syntax]}: {kind}, one frame" if not planar else f"{NAMES[syntax]}: color planes", WHY, error)
    if p.bool():
        s.run(f"got = pydicom.pixels.pixel_array(ds, raw=True, decoding_plugin={decoder!r})")
    else:
        s.run(f"ds.decompress(as_rgb=False, decoding_plugin={decoder!r}, generate_instance_uid=False)", "got = pydicom.pixels.pixel_array(ds, raw=True)")
    s.same_image("got", "pixels" if frames > 1 else "pixels[0]", f"An image changes when it is compressed ({NAMES[syntax]}) and decoded", f"{NAMES[syntax]}: {kind}" if not planar else f"{NAMES[syntax]}: color planes", WHY, error)


def twice(p, gen):
    """An archive that decompresses a scan and compresses it again."""
    s = Script("import pydicom.pixels")
    first, second = p.pick([RLE, JLS, J2K]), p.pick([JLS, RLE, J2K])
    harness.note("transfer syntaxes", f"{NAMES[first]}, then {NAMES[second]}")
    _, frames, *_ = scan(p, gen, s, J2K)
    compress(p, gen, s, first)
    how = p.pick(["decompress", "set_pixel_data"])
    if how == "decompress":
        s.run("ds.decompress(as_rgb=False, generate_instance_uid=False)")
    else:
        s.run("ds.set_pixel_data(pixels if ds.NumberOfFrames > 1 else pixels[0], ds.PhotometricInterpretation, ds.BitsStored)")
    if p.bool():
        save(s)
        s.run("ds = pydicom.dcmread(file)")
    s.run(f"ds.compress({second!r}, generate_instance_uid=False)  # {NAMES[second]}")
    save(s)
    s.run("back = pydicom.dcmread(file)")
    s.attempt("got = pydicom.pixels.pixel_array(back, raw=True)", "An image that is decompressed and compressed again cannot be decoded", "twice: image", WHY)
    s.same_image("got", "pixels" if frames > 1 else "pixels[0]", "An image changes when it is decompressed and compressed again", "twice: image", WHY)


def rle(p, gen):
    """The coder that pydicom has itself, on bytes with runs of every length."""
    s = Script("from pydicom.pixels import get_decoder, get_encoder")
    samples, width = p.pick([1, 3]), p.pick([1, 2])
    rows, columns = p.int(1, 6), p.pick([p.int(2, 40), 127, 128, 129, 130, 256, 300])
    lengths = p.pick([[1, 2, 3], [1, 2, 3, 5, 127, 128, 129, 200], [128, 129, 130, 256, 257], [1]])
    size = rows * columns * samples * width
    s.run(f"gen = np.random.default_rng({p.int(0, 999)})", f"runs = [bytes([gen.integers(0, 256)]) * int(gen.choice({lengths})) for _ in range({size})]", f"data = b''.join(runs)[:{size}]")
    harness.note("frame", f"{rows} x {columns}, {samples} sample(s) of {width * 8} bits, runs of {lengths}")
    photometric = "RGB" if samples == 3 else "MONOCHROME2"
    s.run(f"options = dict(rows={rows}, columns={columns}, number_of_frames=1, samples_per_pixel={samples}, photometric_interpretation={photometric!r}, bits_allocated={width * 8}, bits_stored={width * 8}, pixel_representation=0" + (", planar_configuration=0)" if samples == 3 else ")"))
    s.run(f"encoded = get_encoder({RLE!r}).encode(data, encoding_plugin={p.pick(['pydicom', 'pylibjpeg'])!r}, **options)")
    s.run(f"decoded, _ = get_decoder({RLE!r}).as_array(pydicom.encaps.encapsulate([encoded]), decoding_plugin={p.pick(['pydicom', 'pylibjpeg'])!r}, pixel_keyword='PixelData', raw=True, **options)")
    s.check("decoded.tobytes() == data", True, "Bytes change when a frame is RLE encoded and decoded", "RLE: bytes", WHY)


def wide(p, gen):
    """Pixels in a container that is wider than they need: the encoder keeps the bytes that hold the value."""
    syntax, photometric = p.pick([JLS, J2K]), "MONOCHROME2"
    allocated = 32 if syntax == J2K and p.bool() else 16
    stored = p.pick([8, 7, 5] if allocated == 16 else [8, 12, 16, 20])
    signed = p.bool() and syntax == J2K
    frames, rows, columns = p.pick([1, 2]), p.int(40, 60), p.int(40, 60)
    low, high = (-(2 ** (stored - 1)), 2 ** (stored - 1) - 1) if signed else (0, 2**stored - 1)
    s = Script("import pydicom.pixels")
    s.run(
        f"gen = np.random.default_rng({p.int(0, 999)})",
        f"pixels = np.cumsum(gen.integers(-3, 3, {(frames, rows, columns)}, endpoint=True), axis=1) + gen.integers({low}, {high}, {(frames, 1, 1)})  # a smooth image",
        f"pixels = np.clip(pixels, {low}, {high}).astype('{'' if signed else 'u'}int{allocated}')",
        "ds = pydicom.Dataset()",
    )
    module(s, (rows, columns), frames, 1, photometric, allocated, stored, signed)
    s.run("ds.add_new('PixelData', 'OW', pixels.tobytes())")
    meta(s, EXPLICIT, storage="1.2.840.10008.5.1.4.1.1.7")
    s.run("ds.SOPClassUID, ds.SOPInstanceUID = '1.2.840.10008.5.1.4.1.1.7', '1.2.826.0.1.3680043.8.498.1'")
    harness.note("image", f"{frames} frame(s) of {rows} x {columns}, {allocated} bits allocated, {stored} stored, {'signed' if signed else 'unsigned'}")
    given = p.pick(["", "pixels, " if frames > 1 else "pixels[0], "]) if allocated == 16 else ""
    s.run(f"ds.compress({syntax!r}, {given}generate_instance_uid=False)  # {NAMES[syntax]}", "got = pydicom.pixels.pixel_array(ds, raw=True)")
    s.same_image("got", "pixels" if frames > 1 else "pixels[0]", "An image changes when it is compressed from a container with unused bytes", "wide: image", WHY)


def arrays(p, gen):
    """An image that a program gives as an array, also in the byte order of another machine."""
    s = Script("from pydicom.pixels import get_decoder, get_encoder")
    syntax = p.pick([RLE, JLS, J2K])
    _, frames, _ = scan(p, gen, s, J2K)
    way, plugin = p.pick(["array", "swapped array", "iter"]), p.pick(ENCODERS[syntax])
    harness.note("transfer syntax", NAMES[syntax])
    options = "rows=ds.Rows, columns=ds.Columns, number_of_frames=ds.NumberOfFrames, samples_per_pixel=ds.SamplesPerPixel, photometric_interpretation=ds.PhotometricInterpretation, bits_allocated=ds.BitsAllocated, bits_stored=ds.BitsStored, pixel_representation=ds.PixelRepresentation" + (", planar_configuration=0" if s["ds"].SamplesPerPixel > 1 else "")
    s.run(f"options = dict({options})", f"encoder = get_encoder({syntax!r})")
    source = {"array": "pixels", "swapped array": "pixels.astype(pixels.dtype.newbyteorder('>'))", "iter": "pixels"}[way] + ("" if frames > 1 else "[0]")
    if way == "iter":
        s.run(f"frames = list(encoder.iter_encode({source}, encoding_plugin={plugin!r}, **options))")
    else:
        s.run(f"frames = [encoder.encode({source}, index=i, encoding_plugin={plugin!r}, **options) for i in {list(range(frames)) if frames > 1 else [None]}]")
    s.run("data = pydicom.encaps.encapsulate(frames)")
    if syntax == RLE and s["ds"].SamplesPerPixel > 1:  # RLE stores each color plane on its own (PS3.5, annex G)
        s.run("options['planar_configuration'] = 1")
    s.run(f"got, _ = get_decoder({syntax!r}).as_array(data, pixel_keyword='PixelData', raw=True, decoding_plugin={DECODERS[syntax][0]!r}, **options)")
    s.same_image("got", "pixels" if frames > 1 else "pixels[0]", f"An image changes when an array is encoded ({NAMES[syntax]}) and decoded", f"arrays: {NAMES[syntax]}", WHY)


def big_endian(p, gen):
    """An old file with its most significant byte first, which a converter compresses."""
    s = Script("import pydicom.pixels")
    syntax = p.pick([RLE, JLS, J2K])
    _, frames, _ = scan(p, gen, s, J2K)
    s.run("ds.file_meta.TransferSyntaxUID = '1.2.840.10008.1.2.2'  # Explicit VR Big Endian")
    s.run("data = pixels.astype(pixels.dtype.newbyteorder('>')).tobytes()", "ds['PixelData'].value = data + bytes(len(data) % 2)")
    save(s)
    s.run("ds = pydicom.dcmread(file)", "before = ds.pixel_array")
    s.run(f"ds.compress({syntax!r}, encoding_plugin={ENCODERS[syntax][0]!r}, generate_instance_uid=False)  # {NAMES[syntax]}", "got = pydicom.pixels.pixel_array(ds, raw=True)")
    s.same_image("got", "pixels" if frames > 1 else "pixels[0]", "The image of a big-endian file changes when it is compressed", "big endian: image", WHY)


def deflated(p, gen):
    """Deflated Image Frame Compression, mostly for segmentations of one bit, whose frames may start inside a byte."""
    s = Script("import pydicom.pixels", "from pydicom.pixels import pack_bits")
    allocated = p.pick([1, 1, 8, 16, 32])
    color = allocated == 8 and p.bool()
    frames, rows, columns = p.pick([1, 2, 3]), p.int(2, 20), p.int(2, 20)
    if allocated == 1:  # a frame whose bits cross one more byte than they need cannot be read by its index, a known problem
        columns += -columns % 8
    shape = (frames, rows, columns) + ((3,) if color else ())
    s.run(f"pixels = np.random.default_rng({p.int(0, 999)}).integers(0, {2 if allocated == 1 else 2**allocated}, {shape}, dtype='uint{max(allocated, 8)}')", "ds = pydicom.Dataset()")
    module(s, (rows, columns), frames, 3 if color else 1, "RGB" if color else "MONOCHROME2", allocated, allocated, False)
    s.run("data = " + ("pack_bits(pixels)" if allocated == 1 else "pixels.tobytes()"), f"ds.add_new('PixelData', {'OB' if allocated <= 8 else 'OW'!r}, data + bytes(len(data) % 2))")
    s.run("ds.SOPClassUID, ds.SOPInstanceUID = '1.2.840.10008.5.1.4.1.1.66.4', '1.2.826.0.1.3680043.8.498.1'")
    meta(s, EXPLICIT, storage="1.2.840.10008.5.1.4.1.1.66.4")
    harness.note("image", f"{frames} frame(s) of {rows} x {columns}, {allocated} bits allocated, {'RGB' if color else 'MONOCHROME2'}")
    s.run("ds.compress('1.2.840.10008.1.2.8.1', generate_instance_uid=False)  # Deflated Image Frame Compression")
    if p.bool():
        save(s)
        s.run("ds = pydicom.dcmread(file)")
    index = p.int(0, frames - 1)
    s.run(f"one = pydicom.pixels.pixel_array(ds, index={index}, raw=True)")
    s.same_image("one", f"pixels[{index}]", "One frame of an image changes when it is deflated and decoded", "deflated: one frame", WHY)
    if p.bool():
        s.run("ds.decompress(as_rgb=False, generate_instance_uid=False)")
    s.run("got = pydicom.pixels.pixel_array(ds, raw=True)")
    s.same_image("got", "pixels" if frames > 1 else "pixels[0]", "An image changes when it is deflated and decoded", "deflated: image", WHY)


MODES = [round_trip, round_trip, twice, rle, wide, arrays, big_endian, deflated]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("scenario", mode.__name__)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=16), time_limit=25)
