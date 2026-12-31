#!/usr/bin/env python3
"""Fuzz the other data that a DICOM file holds next to the image: waveforms (an ECG) and overlays (drawings of one bit).

The bytes are packed here with NumPy, by PS3.3, C.10.9 and C.9.2. Checks:

1. ``waveform_array`` gives the samples of each channel, raw and in the unit of the channel.
2. ``overlay_array`` gives the drawing, for one frame and for many, in each of the overlay groups.
3. Both are the same after a file round trip in every byte order that the data allows.
"""

import numpy as np

from dcmgen import EXPLICIT, IMPLICIT, Script, close, meta, rng, save

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom  # noqa: F401
    import pydicom.overlays
    import pydicom.waveforms

WHY = "The ECG or the marking that the doctor sees is not the one that was recorded."
FORMATS = {"SS": ("int16", 16, "OW"), "US": ("uint16", 16, "OW"), "SB": ("int8", 8, "OB"), "UB": ("uint8", 8, "OB"), "SL": ("int32", 32, "OW"), "UL": ("uint32", 32, "OW")}


def waveform(p, gen):
    s = Script()
    s.run("ds = pydicom.Dataset()", "groups = []")
    wanted = []
    for group in range(p.int(1, 2)):
        kind = p.pick(sorted(FORMATS))
        dtype, bits, vr = FORMATS[kind]
        channels, samples = p.int(1, 6), p.int(5, 30)
        info = np.iinfo(dtype)
        s.run(f"samples = np.random.default_rng({p.int(0, 999)}).integers({max(info.min, -2000)}, {min(info.max, 2000)}, ({samples}, {channels}), dtype={dtype!r}, endpoint=True)")
        wanted.append((s["samples"], []))
        s.run("item = pydicom.Dataset()", f"item.NumberOfWaveformChannels, item.NumberOfWaveformSamples = {channels}, {samples}", "item.SamplingFrequency = 500", f"item.WaveformBitsAllocated, item.WaveformSampleInterpretation = {bits}, {kind!r}")
        s.run("item.ChannelDefinitionSequence = []")
        for _ in range(channels):
            sensitivity, correction, baseline = p.pick([1.0, 1.25, 0.005, 2.5]), p.pick([1.0, 0.98]), p.pick([0.0, -10.0, 3.5])
            wanted[-1][1].append((sensitivity, correction, baseline))
            s.run("channel = pydicom.Dataset()", f"channel.WaveformBitsStored = {bits}")
            if p.int(0, 3) != 3:
                s.run(f"channel.ChannelSensitivity, channel.ChannelSensitivityCorrectionFactor, channel.ChannelBaseline = {sensitivity}, {correction}, {baseline}")
            else:  # the unit is not known, so the samples are the values
                wanted[-1][1][-1] = (1.0, 1.0, 0.0)
            s.run("item.ChannelDefinitionSequence.append(channel)")
        s.run("data = samples.tobytes()", f"item.add_new('WaveformData', {vr!r}, data + bytes(len(data) % 2))", "groups.append(item)")
    s.run("ds.WaveformSequence = groups")
    if p.bool():
        meta(s, p.pick([EXPLICIT, IMPLICIT]))
        save(s)
        s.run("ds = pydicom.dcmread(file)")
    index = p.int(0, len(wanted) - 1)
    raw, scales = wanted[index]
    s.run("from pydicom.waveforms import generate_multiplex, multiplex_array")
    s.check(f"multiplex_array(ds, {index}, as_raw=True).tolist()", raw.tolist(), "A waveform has other samples than its data", "waveform: raw", WHY)
    want = raw.astype(float) * [a * b for a, b, _ in scales] + [c for *_, c in scales]
    s.check(f"ds.waveform_array({index}).tolist()", want.tolist(), "A waveform has other values than its samples times the sensitivity plus the baseline", "waveform: values", WHY, same=close(rtol=1e-9, atol=1e-9))
    s.check(f"list(generate_multiplex(ds, as_raw=False))[{index}].tolist()", want.tolist(), "generate_multiplex gives other values than waveform_array", "waveform: generate", WHY, same=close(rtol=1e-9, atol=1e-9))


def overlay(p, gen):
    s = Script()
    s.run("ds = pydicom.Dataset()")
    wanted = {}
    for group in sorted({p.pick([0x6000, 0x6002, 0x601E]) for _ in range(p.int(1, 2))}):
        frames, rows, columns = p.pick([1, 1, 2, 3]), p.int(2, 12), p.int(2, 12)
        drawing = (gen.random((frames, rows, columns)) < gen.choice([0.1, 0.5])).astype("uint8")
        s.array("drawing", drawing)
        wanted[group] = drawing if frames > 1 else drawing[0]
        s.run(
            f"ds.add_new(0x{group:04X}0010, 'US', {rows})",
            f"ds.add_new(0x{group:04X}0011, 'US', {columns})",
            *([f"ds.add_new(0x{group:04X}0015, 'IS', {frames})"] if frames > 1 or p.bool() else []),
            f"ds.add_new(0x{group:04X}0040, 'CS', 'G')",
            f"ds.add_new(0x{group:04X}0050, 'SS', [1, 1])",
            f"ds.add_new(0x{group:04X}0100, 'US', 1)",
            f"ds.add_new(0x{group:04X}0102, 'US', 0)",
            "data = np.packbits(drawing.ravel(), bitorder='little').tobytes()",
            f"ds.add_new(0x{group:04X}3000, 'OW', data + bytes(len(data) % 2))",
        )
    if p.bool():
        meta(s, p.pick([EXPLICIT, IMPLICIT]))
        save(s)
        s.run("ds = pydicom.dcmread(file)")
    for group, want in wanted.items():
        s.check(f"ds.overlay_array(0x{group:04X}).tolist()", want.tolist(), "overlay_array gives another drawing than the overlay data", "overlay: bits", WHY)


MODES = [waveform, overlay]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("scenario", mode.__name__)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=16), time_limit=20)
