#!/usr/bin/env python3
"""Fuzz the container of compressed frames: fragments, basic and extended offset tables (PS3.5, annex A.4).

Each input is a list of frames that end like JPEG frames, split into fragments. The container is made by pydicom, or here
with ``struct``. Checks:

1. Every frame comes back from ``get_frame`` and ``generate_frames``, by the basic table, the extended table or the count.
2. The offsets in the tables point at the first item of each frame.
3. A container from buffers (``encapsulate_buffer``) is the one from bytes, whatever the sizes of the reads.
"""

import struct

from dcmgen import Script, rng

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom.encaps  # noqa: F401

WHY = "A frame of a video or of a series of slices is lost, or mixed up with another one."


def make_frames(p, gen, s):
    count = p.int(1, 6)
    # Compressed frames have different sizes. Each ends with the end-of-image marker.
    s.run(f"gen = np.random.default_rng({p.int(0, 999)})", f"sizes = gen.integers(20, {p.pick([60, 200, 900])}, {count}) // 2 * 2")
    s.run("frames = [b'\\xff\\xd8' + gen.integers(0, 255, size, dtype='uint8').tobytes() + b'\\xff\\xd9' for size in sizes]")
    harness.note("frames", count)
    return s["frames"]


def items(data: bytes) -> list:
    """[(offset, value)] of the items of a container."""
    out, at = [], 0
    while at < len(data):
        group, element, length = struct.unpack("<HHI", data[at : at + 8])
        assert (group, element) == (0xFFFE, 0xE000), "a container holds something else than items"
        out.append((at, data[at + 8 : at + 8 + length]))
        at += 8 + length
    return out


def ours(p, gen):
    """pydicom makes and reads the container."""
    s = Script("from pydicom.encaps import encapsulate, encapsulate_extended, generate_frames, get_frame, parse_basic_offsets")
    frames = make_frames(p, gen, s)
    count = len(frames)
    if p.bool():
        pieces, table = p.int(1, 4), p.bool()
        s.run(f"data = encapsulate(frames, fragments_per_frame={pieces}, has_bot={table})")
        options = f"number_of_frames={count}"
        if table:
            first = items(s["data"])[1][0]
            starts, joined = [], b""
            for offset, value in items(s["data"])[1:]:
                if not joined:
                    starts.append(offset - first)
                joined += value
                if joined == frames[len(starts) - 1]:
                    joined = b""
            s.check("parse_basic_offsets(data)", starts, "The basic offset table does not point at the frames", "basic table", WHY)
            options = p.pick([options, ""])
    else:
        s.run("data, offsets, lengths = encapsulate_extended(frames)")
        options = "extended_offsets=(offsets, lengths)"
        table = True
    separator = ", " if options else ""
    s.check(f"[frame == want for frame, want in zip(generate_frames(data{separator}{options}), frames)]", [True] * count, "generate_frames gives other bytes than the frames that were put in", "frames: all", WHY)
    index = p.int(0, count - 1)
    s.check(f"get_frame(data, {index}{separator}{options}) == frames[{index}]", True, "get_frame gives other bytes than the frame that was put in", "frames: one", WHY)


def foreign(p, gen):
    """Another program makes the container, with any number of fragments for each frame."""
    s = Script("from pydicom.encaps import generate_fragmented_frames, generate_frames, get_frame", "import struct")
    frames = make_frames(p, gen, s)
    cuts = [p.int(1, 3) for _ in frames]
    way = p.pick(["basic table", "extended table", "count"])
    if way == "extended table":  # one fragment for each frame (PS3.3, C.7.6.3)
        cuts = [1] * len(frames)
    harness.note("fragments", cuts)
    harness.note("frames found by", way)
    s.run(f"cuts = {cuts}", "body, starts = b'', []")
    s.run(
        "for frame, count in zip(frames, cuts):\n"
        "    starts.append(len(body))\n"
        "    size = max(len(frame) // count // 2 * 2, 2)\n"
        "    for i in range(count):\n"
        "        part = frame[i * size : (i + 1) * size if i < count - 1 else None]\n"
        "        body += struct.pack('<HHI', 0xFFFE, 0xE000, len(part)) + part"
    )
    count = len(frames)
    if way == "basic table":
        s.run(f"data = struct.pack('<HHI{count}I', 0xFFFE, 0xE000, {4 * count}, *starts) + body")
        options = p.pick([f", number_of_frames={count}", ""])
    else:
        s.run("data = struct.pack('<HHI', 0xFFFE, 0xE000, 0) + body")
        options = f", number_of_frames={count}" if way == "count" else ", extended_offsets=(starts, [len(frame) for frame in frames])"
    s.check(f"[frame == want for frame, want in zip(generate_frames(data{options}), frames)]", [True] * count, "generate_frames gives other bytes than the frames of the container", "foreign: all", WHY)
    index = p.int(0, count - 1)
    s.check(f"get_frame(data, {index}{options}) == frames[{index}]", True, "get_frame gives other bytes than the frame of the container", "foreign: one", WHY)
    if way == "basic table":
        s.check(f"[len(parts) for parts in generate_fragmented_frames(data{options})]", cuts, "generate_fragmented_frames gives other fragments than the container has", "foreign: fragments", WHY)


def buffers(p, gen):
    s = Script("from pydicom.encaps import encapsulate, encapsulate_buffer, encapsulate_extended, encapsulate_extended_buffer")
    make_frames(p, gen, s)
    size = p.pick([1, 7, 8, 9, 64, 8192])
    if p.bool():
        table = p.bool()
        s.run(f"buffer = encapsulate_buffer([io.BytesIO(frame) for frame in frames], has_bot={table})")
        want = f"encapsulate(frames, has_bot={table})"
    else:
        s.run("buffer, offsets, lengths = encapsulate_extended_buffer([io.BytesIO(frame) for frame in frames])")
        want = "encapsulate_extended(frames)[0]"
        s.check("(offsets, lengths) == encapsulate_extended(frames)[1:]", True, "The extended offset table from buffers differs from the one from bytes", "buffers: table", WHY)
    s.run("parts = []", f"while part := buffer.read({size}):\n    parts.append(part)")
    s.check(f"b''.join(parts) == {want}", True, "A container from buffers differs from the one from bytes", "buffers: bytes", WHY)
    start = p.int(0, len(eval(want, s.names)) - 1)
    s.run(f"_ = buffer.seek({start})")
    s.check(f"buffer.read({size}) == {want}[{start}:{start + size}]", True, "Reading a container from a position gives other bytes", "buffers: seek", WHY)
    total = len(eval(want, s.names))  # noqa: S307
    back = p.int(1, total)
    s.run(f"_ = buffer.seek({-back}, 2)")
    s.check(f"buffer.read({size}) == {want}[{total - back}:{total - back + size}]", True, "Reading a container from a position before its end gives other bytes", "buffers: seek", WHY)
    here = min(total - back + size, total)
    step = p.int(-here, total - here)
    s.run(f"_ = buffer.seek({step}, 1)")
    s.check(f"(buffer.tell(), buffer.read({size}) == {want}[{here + step}:{here + step + size}])", (here + step, True), "Reading a container after a relative move gives other bytes", "buffers: seek", WHY)


MODES = [ours, foreign, buffers]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("scenario", mode.__name__)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=16), time_limit=20)
