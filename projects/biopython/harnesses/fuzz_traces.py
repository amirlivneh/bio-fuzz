#!/usr/bin/env python3
"""Fuzz Biopython's readers of two binary instrument formats with files that the harness writes.

Sanger sequencers store a read as an ABI trace file (``.ab1``), and Affymetrix scanners store a
microarray as a CEL file. Biopython's test files of both kinds are too large to be fuzzing inputs,
so the file-based targets hardly reach these readers. This harness writes small files from drawn
values, so it knows what every reader must return. The last byte of the input picks the mode:

1. ``abi``: an ABI trace with bases, qualities, a sample name, run dates and times and tags of every
   data type. Checks: the record holds the bases, qualities and name that were written; every tag
   comes back with its value; the record can be written as FASTQ and read again.
2. ``trim``: the ``abi-trim`` format against a direct form of the quality trimming rule (Mott's
   algorithm with a cutoff of 0.05); a file without qualities is refused.
3. ``fsa``: a fragment analysis file (no base calls): an empty sequence with the sample and the
   description from the LIMS tags.
4. ``cel``: a CEL file of version 4: the intensities, standard deviations and pixel counts come back
   as the grid that was written; documented refusals for a wrong magic number, version or header.
5. ``damaged``: one of the files above with bytes changed or cut: the reader works or refuses.
6. ``ace``: an ACE assembly file with contigs, reads and tags (CT, RT, WR, WA) written after any
   contig, as assemblers do. ``Ace.read`` and ``Ace.parse`` return the contigs, reads and tags that
   were written; ``ACEFileRecord.sort`` moves every tag to the contig or read that it names and
   loses none; ``SeqIO`` reads one record per contig.
"""

import datetime
import io
import struct

import filefuzz
from biofuzz import harness
import numpy as np

with harness.instrumented_imports("Bio"):
    from Bio import SeqIO
    from Bio.Affy import CelFile
    from Bio.Sequencing import Ace

MODES = ["abi", "trim", "fsa", "cel", "damaged", "ace"]
WHY = "A sequencing read or an array scan is the raw measurement. A base, quality or intensity that is read wrongly changes every result that is built on it."
SIZES = {1: 1, 2: 1, 3: 2, 4: 2, 5: 4, 7: 4, 8: 8, 10: 4, 11: 4, 13: 1, 18: 1, 19: 1}
FORMATS = {1: "b", 3: "H", 4: "h", 5: "i", 7: "f", 8: "d"}


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def abif(tags) -> bytes:
    """An ABIF file with the given directory entries: (name, number, element code, raw bytes, element count)."""
    header_size = 4 + struct.calcsize(">H4sI2H3I") + 94  # the reader only needs the first part of the 128 byte header
    blob = b""
    entries = []
    data_start = header_size
    for name, number, code, raw, count in tags:
        size = len(raw)
        if size <= 4:
            offset_field = raw.ljust(4, b"\0")
        else:
            offset_field = struct.pack(">I", data_start + len(blob))
            blob += raw
        entries.append(struct.pack(">4sI2H2I", name.encode(), number, code, SIZES[code], count, size) + offset_field + struct.pack(">I", 0))
    directory_offset = data_start + len(blob)
    header = b"ABIF" + struct.pack(">H4sI2H3I", 101, b"tdir", 1, 1023, 28, len(entries), 28 * len(entries), directory_offset)
    return header.ljust(header_size, b"\0") + blob + b"".join(entries)


def tag_value(p, code):
    """(raw bytes, element count, the value that the reader must return) for one element code."""
    if code == 2:
        text = bytes(p.pick(b"ACGTNacgt-_ 01") for _ in range(p.int(1, 9)))
        return text, len(text), text
    if code in FORMATS:
        count = p.int(1, 3)
        low, high = {1: (-128, 127), 3: (0, 65535), 4: (-32768, 32767), 5: (-10**6, 10**6), 7: (-64, 64), 8: (-64, 64)}[code]
        numbers = [p.int(low, high) for _ in range(count)]
        if code in (7, 8):
            numbers = [n / 4 for n in numbers]
        return struct.pack(f">{count}{FORMATS[code]}", *numbers), count, numbers[0] if count == 1 else tuple(numbers)
    if code == 10:
        date = datetime.date(p.int(1990, 2030), p.int(1, 12), p.int(1, 28))
        return struct.pack(">h2B", date.year, date.month, date.day), 1, str(date)
    if code == 11:
        time = datetime.time(p.int(0, 23), p.int(0, 59), p.int(0, 59))
        return struct.pack(">4B", time.hour, time.minute, time.second, p.int(0, 99)), 1, str(time)
    if code == 13:
        flag = p.bool()
        return struct.pack(">B", flag), 1, flag
    text = bytes(p.pick(b"abcXYZ019 ._") for _ in range(p.int(0, 8)))
    if code == 18:  # a string with its length in the first byte
        return bytes([len(text)]) + text, len(text) + 1, text
    return text + b"\0", len(text) + 1, text  # code 19: a string that ends with a zero byte


def trace(p, with_bases=True, with_quality=True, min_length=1, max_length=40):
    """(file bytes, what was written) for one trace file."""
    length = p.int(min_length, max_length)
    bases = bytes(p.pick(b"ACGTN") for _ in range(length))
    quality = bytes(p.int(0, 60) for _ in range(length))
    sample = bytes(p.pick(b"sample-01_AB") for _ in range(p.int(1, 8)))
    tags, written = [], {}
    if with_bases:
        tags.append(("PBAS", 2, 2, bases, len(bases)))
        if with_quality:
            tags.append(("PCON", 2, 2, quality, len(quality)))
    tags.append(("SMPL", 1, 18, bytes([len(sample)]) + sample, len(sample) + 1))
    dates = {}
    for name, code in (("RUND", 10), ("RUNT", 11)):
        for number in (1, 2):
            raw, count, value = tag_value(p, code)
            tags.append((name, number, code, raw, count))
            dates[f"{name}{number}"] = value
    for i in range(p.int(0, 6)):
        code = p.pick([2, 1, 3, 4, 5, 7, 8, 10, 11, 13, 18, 19])
        name = p.pick(["TUBE", "DySN", "GTyp", "MODL", "LIMS", "CTID", "DATA", "FWO_", "LANE", "User"])
        number = 1 if name in ("TUBE", "DySN", "GTyp", "MODL", "LIMS", "CTID") else p.int(1, 12)
        if name in ("TUBE", "DySN", "GTyp", "MODL", "LIMS", "CTID"):
            code = p.pick([18, 19, 2])
        if f"{name}{number}" in written:
            continue
        raw, count, value = tag_value(p, code)
        tags.append((name, number, code, raw, count))
        written[f"{name}{number}"] = (code, value)
    order = list(range(len(tags)))
    if p.bool():
        order.reverse()
    body = abif([tags[i] for i in order])
    return body, dict(bases=bases.decode(), quality=list(quality), sample=sample.decode(), dates=dates, tags=written)


def note_trace(wrote):
    harness.note("trace", dict(bases=wrote["bases"], quality=wrote["quality"], sample=wrote["sample"], dates=wrote["dates"],
                               tags={k: (c, repr(v)) for k, (c, v) in wrote["tags"].items()}))


def mode_abi(p):
    with_quality = p.int(0, 5) != 0
    body, wrote = trace(p, with_quality=with_quality)
    note_trace(wrote)
    harness.attach("input.ab1", body.decode("latin-1"))
    with harness.rejects(strict=True) as r:
        record = SeqIO.read(io.BytesIO(body), "abi")
    if not r.ok:
        return
    check(str(record.seq) == wrote["bases"], "The ABI reader returns other bases than the file holds", "abi: bases", wrote["bases"], str(record.seq))
    if with_quality:
        check(record.letter_annotations.get("phred_quality") == wrote["quality"], "The ABI reader returns other quality values than the file holds", "abi: qualities",
              wrote["quality"], record.letter_annotations.get("phred_quality"))
    check(record.id == wrote["sample"], "The ABI reader returns another sample name than the file holds", "abi: sample name", wrote["sample"], record.id)
    notes = record.annotations
    start = f"{wrote['dates']['RUND1']} {wrote['dates']['RUNT1']}"
    finish = f"{wrote['dates']['RUND2']} {wrote['dates']['RUNT2']}"
    check((notes["run_start"], notes["run_finish"]) == (start, finish), "The run start or finish differs from the dates and times in the file", "abi: run times",
          (start, finish), (notes["run_start"], notes["run_finish"]))
    raw = notes["abif_raw"]
    named = {"TUBE1": "sample_well", "DySN1": "dye", "GTyp1": "polymer", "MODL1": "machine_model"}
    for key, (code, value) in wrote["tags"].items():
        got = raw.get(key)
        same = got == value if not isinstance(value, (float, tuple)) else np.allclose(got, value, rtol=1e-6)
        check(same, "A tag of the ABI file comes back with another value", f"abi: tag value (type {code})", repr(value), repr(got))
        if key in named:
            check(notes[named[key]] == value, "A named annotation differs from its tag", "abi: named annotations", repr(value), repr(notes[named[key]]))
    check(notes.get("molecule_type") == "DNA", "An ABI record is not marked as DNA", "abi: molecule type", "DNA", notes.get("molecule_type"))
    if with_quality:
        with harness.rejects(strict=True) as r:
            text = record.format("fastq")
            back = SeqIO.read(io.StringIO(text), "fastq")
        if r.ok:
            check(str(back.seq) == wrote["bases"] and back.letter_annotations["phred_quality"] == wrote["quality"],
                  "An ABI record changes when it is written as FASTQ and read again", "abi: FASTQ round trip", wrote["bases"], str(back.seq))


def mott(quality, cutoff=0.05, segment=20):
    """The trimmed range by Mott's rule, written directly from the documentation of ``_abi_trim``."""
    if len(quality) <= segment:
        return 0, len(quality)
    scores = [cutoff - 10 ** (q / -10.0) for q in quality]
    running, start, best, best_at = 0.0, None, 0.0, 0
    for i in range(1, len(scores)):
        running = max(0.0, running + scores[i])
        if running > 0 and start is None:
            start = i
        if running > best:
            best, best_at = running, i
    return (start or 0), best_at


def mode_trim(p):
    with_quality = p.int(0, 6) != 0
    body, wrote = trace(p, with_quality=with_quality, min_length=1, max_length=70)
    note_trace(wrote)
    harness.attach("input.ab1", body.decode("latin-1"))
    with harness.rejects(ValueError) as r:
        record = SeqIO.read(io.BytesIO(body), "abi-trim")
    if not with_quality:
        check(not r.ok, "abi-trim accepts a file without quality values", "trim: qualities are needed", "ValueError", "a record")
        return
    if not r.ok:
        raise r.error
    start, finish = mott(wrote["quality"])
    want = wrote["bases"][start:finish]
    check(str(record.seq) == want, "abi-trim keeps another part of the read than Mott's rule gives", "trim: trimmed range", want, str(record.seq),
          "Trimming removes the unreliable ends of a read. A wrong range keeps bad bases or drops good ones.")
    check(record.letter_annotations["phred_quality"] == wrote["quality"][start:finish], "abi-trim returns qualities that do not belong to the kept bases",
          "trim: qualities follow the bases", wrote["quality"][start:finish], record.letter_annotations["phred_quality"])


def mode_fsa(p):
    body, wrote = trace(p, with_bases=False)
    note_trace(wrote)
    harness.attach("input.fsa", body.decode("latin-1"))
    with harness.rejects(strict=True) as r:
        record = SeqIO.read(io.BytesIO(body), "abi")
        trimmed = SeqIO.read(io.BytesIO(body), "abi-trim")
    if not r.ok:
        return
    lims = wrote["tags"].get("LIMS1")
    description = wrote["tags"].get("CTID1")
    want_id = lims[1].decode() if lims else wrote["sample"]
    want_description = description[1].decode() if description else "<unknown description>"
    check(len(record.seq) == 0 and len(trimmed.seq) == 0, "A fragment analysis file gives a sequence", "fsa: no sequence", 0, len(record.seq))
    check(record.id == want_id, "A fragment analysis record has another id than its LIMS tag, or its sample name", "fsa: id", want_id, record.id)
    check(record.description == want_description, "A fragment analysis record has another description than its CTID tag", "fsa: description", want_description,
          record.description)


def cel(p):
    rows, columns = p.int(1, 6), p.int(1, 6)
    cells = rows * columns
    rng = np.random.default_rng(p.int(0, 255))
    intensities = rng.integers(0, 60000, cells).astype(np.float32) / 4
    stdevs = rng.integers(0, 4000, cells).astype(np.float32) / 8
    pixels = rng.integers(0, 100, cells).astype(np.int16)
    fields = {"Cols": columns, "Rows": rows, "TotalX": columns, "TotalY": rows, "OffsetX": 0, "OffsetY": 0, "GridCornerUL": "1 2", "GridCornerUR": "3 4",
              "GridCornerLR": "5 6", "GridCornerLL": "7 8", "Axis-invertX": 0, "AxisInvertY": 0, "swapXY": 0,
              "DatHeader": "[0..65534] scan:CLS=1 RWS=1 XIN=3", "Algorithm": p.pick(["Percentile", "MAS5"]), "AlgorithmParameters": "Percentile:75;CellMargin:2"}
    return fields, intensities, stdevs, pixels, rows, columns


def cel_bytes(fields, intensities, stdevs, pixels, magic=64, version=4, blob=b"\x00\x01\x02\x04"):
    header = "".join(f"{k}={v}\n" for k, v in fields.items()).encode()
    rows, columns = int(fields.get("Rows", 1)), int(fields.get("Cols", 1))
    out = struct.pack("<6i", magic, version, columns, rows, len(intensities), len(header)) + header + blob + bytes(15)
    for a, b, c in zip(intensities, stdevs, pixels):
        out += struct.pack("<ffh", float(a), float(b), int(c))
    return out


def mode_cel(p):
    fields, intensities, stdevs, pixels, rows, columns = cel(p)
    case = p.pick(["ok", "ok", "ok", "magic", "version", "offset", "missing", "text mode"])
    harness.feature("cel", case)
    harness.note("settings", dict(rows=rows, columns=columns, case=case, intensities=intensities.tolist()[:8]))
    why = "The intensities of a CEL file are the expression measurements of the array."
    if case == "offset":
        fields[p.pick(["OffsetX", "OffsetY", "Axis-invertX", "AxisInvertY"])] = 1
    if case == "missing":
        del fields[p.pick(["GridCornerUL", "DatHeader", "Algorithm", "Rows"])]
    body = cel_bytes(fields, intensities, stdevs, pixels, magic=65 if case == "magic" else 64, version=3 if case == "version" else 4)
    harness.attach("input.cel", body.decode("latin-1"))
    if case == "text mode":
        with harness.rejects(ValueError) as r:
            CelFile.read(io.StringIO(body.decode("latin-1")))
        check(not r.ok, "CelFile.read accepts a version 4 file that is opened in text mode", "cel: text mode is refused", "ValueError", "a record", why)
        return
    with harness.rejects(ValueError, KeyError) as r:
        record = CelFile.read(io.BytesIO(body))
    if case != "ok":
        check(not r.ok, f"CelFile.read accepts a file with a wrong header ({case})", "cel: wrong header is refused", "an error", "a record", why)
        return
    if not r.ok:
        raise r.error
    check((record.nrows, record.ncols, record.NumberCells, record.version) == (rows, columns, rows * columns, 4), "The size of the array differs from the header",
          "cel: array size", (rows, columns, rows * columns, 4), (record.nrows, record.ncols, record.NumberCells, record.version), why)
    want = intensities.reshape(rows, columns)
    check(record.intensities.shape == want.shape and np.array_equal(record.intensities, want), "The intensities differ from the file", "cel: intensities",
          want.tolist()[:2], record.intensities.tolist()[:2], why)
    check(np.array_equal(record.stdevs, stdevs.reshape(rows, columns)) and np.array_equal(record.npix, pixels.reshape(rows, columns)),
          "The standard deviations or the pixel counts differ from the file", "cel: standard deviations and pixel counts", None, None, why)
    check((record.GridCornerUL, record.GridCornerLR, record.Algorithm) == (fields["GridCornerUL"], fields["GridCornerLR"], fields["Algorithm"]),
          "A header field of the CEL file comes back with another value", "cel: header fields", fields["Algorithm"], record.Algorithm, why)


def mode_damaged(p):
    kind = p.pick(["abi", "abi-trim", "cel"])
    if kind == "cel":
        fields, intensities, stdevs, pixels, _, _ = cel(p)
        body = bytearray(cel_bytes(fields, intensities, stdevs, pixels))
    else:
        body = bytearray(trace(p)[0])
    for _ in range(p.int(1, 4)):
        how = p.pick(["byte", "byte", "cut", "insert"])
        at = p.int(0, len(body) - 1)
        if how == "byte":
            body[at] = p.int(0, 255)
        elif how == "cut":
            del body[at:]
        else:
            body[at:at] = bytes(p.int(0, 255) for _ in range(p.int(1, 4)))
        if not body:
            break
    harness.feature("damaged", kind)
    harness.attach("input.bin", bytes(body).decode("latin-1"))
    harness.note("damaged file", dict(kind=kind, size=len(body)))
    if kind != "cel" and not filefuzz.plausible(kind, bytes(body)):
        return
    with harness.rejects():
        if kind == "cel":
            CelFile.read(io.BytesIO(bytes(body)))
        else:
            for record in SeqIO.parse(io.BytesIO(bytes(body)), kind):
                str(record.seq)


def mode_ace(p):
    why = "An assembly file holds the contigs, the reads behind them and the notes of the assembler. A tag on the wrong read marks the wrong sequence."
    letters = "ACGT*"
    contigs, tags = [], []  # tags: (kind, target name, text, placed after contig index)
    for c in range(p.int(1, 3)):
        name = f"Contig{c + 1}"
        seq = "".join(p.pick(list(letters)) for _ in range(p.int(4, 60)))
        reads = []
        for r in range(p.int(1, 3)):
            rname = f"read{c + 1}_{r + 1}"
            rseq = "".join(p.pick(list(letters)) for _ in range(p.int(4, 40)))
            reads.append({"name": rname, "seq": rseq, "strand": p.pick(["U", "C"]), "start": p.int(-5, 30), "qa": [p.int(1, 9), p.int(10, 40), p.int(1, 9), p.int(10, 40)]})
        contigs.append({"name": name, "seq": seq, "strand": p.pick(["U", "C"]), "quals": [p.int(0, 97) for ch in seq if ch != "*"], "reads": reads})
    read_names = [r["name"] for c in contigs for r in c["reads"]]
    for t in range(p.int(0, 6)):
        kind = p.pick(["CT", "RT", "WR", "WA"])
        after = p.int(0, len(contigs) - 1)
        if kind == "CT":
            target = contigs[p.int(0, len(contigs) - 1)]["name"]
            text = f"CT{{\n{target} comment prog{t} {p.int(1, 9)} {p.int(10, 40)} 020202:{t:06d}{' NoTrans' if p.bool() else ''}\ninfo line {t}\n}}\n"
        elif kind == "RT":
            target = read_names[p.int(0, len(read_names) - 1)]
            text = f"RT{{\n{target} matchElsewhere prog{t} {p.int(1, 9)} {p.int(10, 40)} 020202:{t:06d}\n}}\n"
        elif kind == "WR":
            target = read_names[p.int(0, len(read_names) - 1)]
            text = f"WR{{\n{target} unpadded prog{t} 020202:{t:06d}\n}}\n"
        else:
            target = None
            text = f"WA{{\nphrap_params prog{t} 020202:{t:06d}\nrun {t}\n}}\n"
        tags.append((kind, target, f"prog{t}", after, text))
    parts = [f"AS {len(contigs)} {len(read_names)}\n\n"]
    for index, c in enumerate(contigs):
        wrap = p.pick([50, 10, 7])
        parts.append(f"CO {c['name']} {len(c['seq'])} {len(c['reads'])} {len(c['reads'])} {c['strand']}\n")
        parts.append("".join(c["seq"][i: i + wrap] + "\n" for i in range(0, len(c["seq"]), wrap)) + "\nBQ\n " + " ".join(map(str, c["quals"])) + "\n\n")
        parts.append("".join(f"AF {r['name']} {r['strand']} {r['start']}\n" for r in c["reads"]))
        parts.append("".join(f"BS {i + 1} {i + 2} {r['name']}\n" for i, r in enumerate(c["reads"])) + "\n")
        for r in c["reads"]:
            parts.append(f"RD {r['name']} {len(r['seq'])} 0 0\n{r['seq']}\n\nQA {' '.join(map(str, r['qa']))}\nDS CHROMAT_FILE: {r['name']}.scf PHD_FILE: {r['name']}.phd.1 TIME: Fri Jan 1 00:00:00 2021\n\n")
        parts.append("".join(text + "\n" for kind, target, program, after, text in tags if after == index))
    text = "".join(parts)
    harness.attach("assembly.ace", text)
    harness.note("assembly", dict(contigs=[(c["name"], len(c["seq"]), [r["name"] for r in c["reads"]]) for c in contigs], tags=[(k, t, a) for k, t, _, a, _ in tags]))
    harness.code("record = Ace.read(open('assembly.ace'))", "record.sort()", imports=["from Bio.Sequencing import Ace"])
    with harness.rejects(strict=True) as r:
        record = Ace.read(io.StringIO(text))
    if not r.ok:
        return
    check(record.ncontigs == len(contigs) and record.nreads == len(read_names) and [c.name for c in record.contigs] == [c["name"] for c in contigs],
          "Ace.read returns other contigs than the file holds", "ace: contigs", [c["name"] for c in contigs], [c.name for c in record.contigs], why)
    for got, want in zip(record.contigs, contigs):
        check(got.sequence == want["seq"] and got.quality == want["quals"] and got.uorc == want["strand"] and got.nbases == len(want["seq"]),
              f"Ace.read returns another sequence, quality list or strand for {want['name']}", "ace: contig data", (want["seq"], want["quals"]), (got.sequence, got.quality), why)
        check([(a.name, a.coru, a.padded_start) for a in got.af] == [(x["name"], x["strand"], x["start"]) for x in want["reads"]] and [b.name for b in got.bs] == [x["name"] for x in want["reads"]],
              f"Ace.read returns other read positions for {want['name']}", "ace: read positions", [(x["name"], x["strand"], x["start"]) for x in want["reads"]],
              [(a.name, a.coru, a.padded_start) for a in got.af], why)
        check([(x.rd.name, x.rd.sequence, [x.qa.qual_clipping_start, x.qa.qual_clipping_end, x.qa.align_clipping_start, x.qa.align_clipping_end], x.ds.chromat_file) for x in got.reads]
              == [(x["name"], x["seq"], x["qa"], x["name"] + ".scf") for x in want["reads"]], f"Ace.read returns other reads for {want['name']}", "ace: reads",
              [(x["name"], x["seq"]) for x in want["reads"]], [(x.rd.name, x.rd.sequence) for x in got.reads], why)
    with harness.rejects(strict=True) as r:
        record.sort()
    if not r.ok:
        return
    got_ct = sorted((c.name, t.program) for c in record.contigs for t in (c.ct or []))
    got_rt = sorted((x.rd.name, t.program) for c in record.contigs for x in c.reads for t in (x.rt or []))
    got_wr = sorted((x.rd.name, t.program) for c in record.contigs for x in c.reads for t in (x.wr or []))
    stray = [(c.name, t.name) for c in record.contigs for t in (c.ct or []) if t.name != c.name] + [(x.rd.name, t.name) for c in record.contigs for x in c.reads for t in (x.rt or []) + (x.wr or []) if t.name != x.rd.name]
    check(not stray, "After ACEFileRecord.sort a tag sits on a contig or read that it does not name", "ace: sorted tags name their place", [], stray, why)
    for kind, got_tags in (("CT", got_ct), ("RT", got_rt), ("WR", got_wr)):
        want_tags = sorted((target, program) for k, target, program, _, _ in tags if k == kind)
        check(got_tags == want_tags, f"ACEFileRecord.sort loses or repeats a {kind} tag", f"ace: every {kind} tag kept", want_tags, got_tags, why)
    want_wa = [program for k, _, program, _, _ in tags if k == "WA"]
    check(sorted(t.program for t in (record.wa or [])) == sorted(want_wa), "After ACEFileRecord.sort the record lists a WA tag twice, or misses one", "ace: WA tags", want_wa, [t.program for t in (record.wa or [])], why)
    with harness.rejects(strict=True) as r:
        records = list(SeqIO.parse(io.StringIO(text), "ace"))
    if r.ok:
        check([rec.id for rec in records] == [c["name"] for c in contigs] and [str(rec.seq) for rec in records] == [c["seq"].replace("*", "-") for c in contigs],
              "SeqIO reads other contig records from an ACE file than the file holds", "ace: SeqIO records", [c["name"] for c in contigs], [rec.id for rec in records], why)


RUN = {"ace": mode_ace, "abi": mode_abi, "trim": mode_trim, "fsa": mode_fsa, "cel": mode_cel, "damaged": mode_damaged}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    RUN[mode](p)


def seeds():
    """Per mode, inputs of several lengths: the last byte picks the mode."""
    fills = [bytes(60)] + [bytes((19 * j + 41 * k + j * k) % 256 for j in range(120 + 40 * (k % 5))) for k in range(14)]
    return [fill + bytes([m]) for m in range(len(MODES)) for fill in fills]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
