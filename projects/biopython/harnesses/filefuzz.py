"""Shared by the Biopython harnesses that fuzz file parsers with the bytes of a file.

Input layout: byte 0 picks the format, byte 1 picks what is done with the parsed result, the rest
is the file. Seeds are cut from Biopython's own test files (``Tests/`` of the checkout): every
file is offered to every format, and a file becomes a seed for each format that reads it.
"""

import io
import re
import signal
import struct
import sys
import tempfile
import time
import warnings
import xml.etree.ElementTree as ElementTree

from biofuzz import harness

warnings.filterwarnings("ignore")  # damaged files make the parsers warn on every input

MAX_FILE = 12000  # bytes of a test file used as a seed (longer files are cut at a line end)


def split(data: bytes, formats):
    """(format, option byte, file bytes) of an input, or None when it is too short."""
    if len(data) < 3:
        return None
    return formats[data[0] % len(formats)], data[1], data[2:]


def text(body: bytes) -> str:
    return body.decode("latin-1")


# --- damage that no real file has -------------------------------------------------------------------------------------
#
# A parser that is slow, or fails with an unclear error, on bytes that no program writes has no defect
# that a user can meet. These functions tell such files from files with realistic damage (a file that
# was cut short, a missing field, a changed value), which every harness still tests.
#
# A file that promises more than it holds is the exception. The right answer is an error, and a reader that
# runs forever or makes up data has a defect: Biopython fixed one in its sequential PHYLIP reader. So
# these files are read too (see `read_promise`), but an unclear error on them is not a finding.

BINARY = ("abi", "abi-trim", "affy-cel", "bgzf", "gck", "nib", "sff", "sff-trim", "snapgene", "twobit", "xdna", "bigbed", "bigmaf", "bigpsl")
CONTROL = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
DIGITS_AS_LETTERS = ("fastq", "hhr", "maf", "stockholm", "sam")  # formats with rows of qualities or confidences, one digit per letter
LONG_NUMBER = re.compile(rb"(?<![\w.])[+-]?\d{19,}(?![\w])")  # more than 64 bits; not the digits after a decimal point, and not part of a name


def plausible(fmt, body: bytes) -> bool:
    """False for a file with damage that no real file has: see the comment above."""
    name = (fmt[-1] if isinstance(fmt, tuple) else str(fmt)).lower()
    if promises_too_much(fmt, body):
        return False
    if name in ("abi", "abi-trim") and endless_abi(body):
        return False
    if name in BINARY:
        return True
    if CONTROL.search(body) or (LONG_NUMBER.search(body) and not name.startswith(DIGITS_AS_LETTERS)):
        return False
    if name.startswith(("cif-", "pdb-")) and re.search(rb"(?<![\w.])-?\d{7,}(?![\w.])", body):
        return False  # a residue number: the reader writes an X for every residue that the numbers skip
    return True


def promises_too_much(fmt, body: bytes) -> bool:
    """True when the file says that it holds far more than it has room for."""
    name = (fmt[-1] if isinstance(fmt, tuple) else str(fmt)).lower()
    if name in ("abi", "abi-trim"):
        return not plausible_abi(body) and not endless_abi(body)
    if name == "twobit":
        return not plausible_twobit(body)
    return name.startswith("phylip") and not plausible_phylip(body)


def read_promise(fmt, body: bytes, read) -> None:
    """Read a file that promises too much with ``read()``. Every error is fine; a hang or made-up rows are not."""
    with harness.rejects() as r:
        rows = read()
    if r.ok:
        check_rows(fmt, body, rows)


def check_rows(fmt, body: bytes, rows: int) -> None:
    """A PHYLIP file has a line for each of its sequences, so a reader cannot return more sequences than lines."""
    name = (fmt[-1] if isinstance(fmt, tuple) else str(fmt)).lower()
    if not name.startswith("phylip"):
        return
    lines = max(sum(1 for ln in text(body).splitlines() if ln.strip()) - 1, 0)  # without the first line
    first = body.split(None, 2)[:2]
    if len(first) == 2 and first[1].strip(b"+-0") == b"":
        return  # sequences of length 0: no program writes such an alignment
    harness.check(rows <= lines, "The PHYLIP reader returns more sequences than the file has", check="phylip: no made-up sequences",
                  expected=f"an error, or at most {lines} sequences", got=f"{rows} sequences",
                  why="A file that was cut short looks complete: the missing sequences come back empty, without an error.")


def plausible_phylip(body: bytes) -> bool:
    """False when the first line promises far more sequences or columns than the file has room for."""
    words = body.split(None, 2)[:2]
    if len(words) == 2 and all(w.isdigit() for w in words):
        return int(words[0]) <= 1000 + len(body) and int(words[1]) <= 1000 + 10 * len(body)
    return True


def plausible_abi(body: bytes) -> bool:
    """False when the directory of an ABIF file, or one of its entries, is said to be larger than the file."""
    layout = ">H4sI2H3I"
    if len(body) < 4 + struct.calcsize(layout):
        return True
    _, _, _, _, size, count, _, offset = struct.unpack_from(layout, body, 4)
    if count * max(size, 1) > len(body):
        return False
    for i in range(count):
        start = offset + i * size
        if start + 28 <= len(body):
            _, _, _, _, items, length, _, _ = struct.unpack_from(">4sI2H4I", body, start)
            if items > len(body) or length > len(body):
                return False
    return True


def endless_abi(body: bytes) -> bool:
    """True when the directory of an ABIF file has entries of 0 bytes, and more of them than the file has bytes.

    The reader then reads one entry up to four billion times. A real entry has 28 bytes, so this takes two
    damaged numbers in one header. With one damaged number, or in a file that was cut short, the reader soon
    stops with an error, and `promises_too_much` still tests that.
    """
    if len(body) < 22:
        return False
    size, count = struct.unpack_from(">HI", body, 16)
    return size == 0 and count > len(body)


def plausible_twobit(body: bytes) -> bool:
    """False when a 2bit file is said to hold more sequences, bases or blocks than it has room for."""
    order = {b"\x1aA'C": ">", b"C'A\x1a": "<"}.get(body[:4])
    if order is None or len(body) < 16:
        return True
    count = struct.unpack_from(order + "I", body, 8)[0]
    if count * 5 > len(body):
        return False
    at = 16
    for _ in range(count):
        if at >= len(body) or at + 5 + body[at] > len(body):
            return False  # the file ends inside its index
        at += 1 + body[at]
        start = struct.unpack_from(order + "I", body, at)[0]
        at += 4
        if start + 8 > len(body):
            return False
        bases, blocks = struct.unpack_from(order + "2I", body, start)
        if start + 16 + 8 * blocks + (bases + 3) // 4 > len(body):
            return False
    return True


BLAST_PROGRAMS = ("blastn", "blastp", "blastx", "tblastn", "tblastx", "megablast", "rpsblast", "psiblast", "rpstblastn", "deltablast")
BLAST_HEADER = ("BlastOutput_program", "BlastOutput_version", "BlastOutput_reference", "BlastOutput_db", "BlastOutput_query-ID",
                "BlastOutput_query-def", "BlastOutput_query-len", "BlastOutput_param", "BlastOutput_iterations")  # required by NCBI_BlastOutput.dtd
BLAST_REPORT = ("program", "version", "reference", "search-target", "params", "results")  # the same for XML2 files
BLAST_INTEGER = re.compile(r"(?:^|_|-)(?:len|num|from|to|identity|positive|gaps|frame|score)$")
BLAST_NUMBER = re.compile(r"(?:^|_|-)(?:bit-score|evalue|expect|kappa|lambda|entropy|eff-space|gap-open|gap-extend|sc-match|sc-mismatch)$")


def _local(element) -> str:
    return element.tag.rpartition("}")[2]


def complete_blast(body: bytes) -> bool:
    """True when ``body`` is a whole BLAST XML file with the values that BLAST writes.

    That is: well-formed XML, every field that NCBI's schema requires, a known program, numbers where
    numbers belong, and alignments that lie inside their sequences. BLAST writes a file like that or no
    file. Refusing anything else is right, whatever the type of the error, so only its own files are
    used to test what Biopython does with the results.
    """
    try:
        root = ElementTree.fromstring(body)
    except (ElementTree.ParseError, ValueError, LookupError):
        return False
    reports = [e for e in root.iter() if _local(e) == "Report"]
    blocks = [(root, BLAST_HEADER)] if _local(root) == "BlastOutput" else [(e, BLAST_REPORT) for e in reports]
    if not blocks:
        return False
    for block, required in blocks:
        names = [_local(e) for e in block]
        if any(names.count(n) != 1 for n in required):
            return False
        program = next(e for e in block if _local(e) in ("BlastOutput_program", "program"))
        if (program.text or "").strip() not in BLAST_PROGRAMS:
            return False
    for element in root.iter():
        name = _local(element)
        if len(element):
            continue
        value = (element.text or "").strip()
        if BLAST_NUMBER.search(name):
            if not re.fullmatch(r"-?\d+(?:\.\d*)?(?:[eE][+-]?\d{1,3})?", value):
                return False
        elif BLAST_INTEGER.search(name) and not re.fullmatch(r"-?\d{1,15}", value):
            return False
    try:
        return all(_plausible_hit(e) for e in root.iter() if _local(e) == "Hit")
    except (TypeError, ValueError):  # an element where a number belongs
        return False


def _plausible_hit(hit) -> bool:
    fields = {_local(e).removeprefix("Hit_"): e for e in hit}
    names = [n for n in ("id", "accession") if n in fields] or ["description"]
    if "len" not in fields or any(n not in fields for n in names):
        return False
    length, found = int(fields["len"].text), False
    for hsp in hit.iter():
        if _local(hsp) != "Hsp":
            continue
        got = {_local(e).removeprefix("Hsp_"): (e.text or "").strip() for e in hsp}
        needed = ["num", "bit-score", "score", "evalue", "identity"]
        if hsp.tag == "Hsp":  # no namespace: the older layout, where every alignment has its letters
            needed += ["query-from", "query-to", "hit-from", "hit-to", "align-len", "qseq", "hseq"]
        if any(n not in got for n in needed):
            return False
        found = True
        if len(got) != len(hsp):  # a field that is there twice
            return False
        rows = got.get("qseq", ""), got.get("hseq", "")
        if any(not re.fullmatch(r"[A-Za-z*-]*", r) for r in rows) or len(rows[0]) != len(rows[1]):
            return False
        if "align-len" in got and int(got["align-len"]) != len(rows[0]):
            return False
        midline = next((e.text or "" for e in hsp if _local(e) == "Hsp_midline"), None)  # not stripped: it can start with spaces
        if midline is not None and len(midline) != len(rows[0]):
            return False
        if "align-len" in got and not all(1 <= int(got.get(n, 0)) <= length for n in ("hit-from", "hit-to")):
            return False
    return found


def keep_first(body: bytes, tag: bytes, count: int) -> bytes:
    """``body`` without the ``<tag>`` blocks after the first ``count`` ones of each parent block."""
    pattern = re.compile(rb"<" + tag + rb">.*?</" + tag + rb">\s*", re.S)
    out, last, kept = [], 0, 0
    for m in pattern.finditer(body):
        between = body[last: m.start()]
        if between.strip():  # text between two blocks: a new parent starts
            kept = 0
        out.append(between)
        if kept < count:
            out.append(m.group(0))
        kept += 1
        last = m.end()
    out.append(body[last:])
    return b"".join(out)


def small_blast_files():
    """Biopython's BLAST XML test files, cut to a few hits and alignments so that each one stays a whole file."""
    root = harness.upstream("Tests", "Blast")
    if root is None:
        return []
    out = []
    for path in sorted(root.glob("*.xml"), key=lambda q: (q.stat().st_size, q.name)):
        body = path.read_bytes()
        if len(body) > 4_000_000:
            continue
        for tag, count in ((b"Hsp", 2), (b"Hit", 3), (b"Iteration", 2), (b"BlastOutput2", 2), (b"Hit", 1), (b"Hsp", 1), (b"Iteration", 1)):
            if len(body) > 6000:
                body = keep_first(body, tag, count)
        if len(body) <= 16000:  # max_len of the targets in project.yaml, less the two option bytes
            out.append((path.name, body))
    return out


def _mauve_ids() -> list:
    """The shared list of :func:`forget_parser_state`; empty in versions without it, which bisecting runs."""
    module = sys.modules.get("Bio.AlignIO.MauveIO")
    return getattr(getattr(module, "MauveIterator", None), "_ids", [])


def forget_parser_state():
    """Undo what Biopython's parsers keep between files, so that each input gives the same result alone.

    ``Bio.AlignIO.MauveIO.MauveIterator`` keeps the ids of every Mauve file it reads in one list
    that all its instances share (a class attribute, ``_ids``). A later Mauve file then gives its
    records in the order and with the names of the earlier files. While fuzzing, that made the
    result of an input depend on the inputs before it: issue 95 was filed from such a run and
    closed and reopened, because its input alone passes. :func:`check_parser_state` reports the
    kept ids as a finding of its own.
    """
    _mauve_ids().clear()


def check_parser_state():
    """Fail if reading the files of this input left state that changes how later files are read."""
    kept = list(_mauve_ids())
    if kept:
        harness.code("from Bio.AlignIO.MauveIO import MauveIterator",
                     "print(MauveIterator._ids)  # ids kept for the next Mauve file read by this program")
    harness.check(not kept, "Reading a Mauve file changes how later Mauve files are read", check="no ids kept after reading Mauve",
                  expected=[], got=kept[:6],
                  why="A program that reads two Mauve files gets the records of the second one in the order, and with the "
                      "numbers, of the first one. Its sequences are then matched to the wrong genomes, or it is refused.")


def open_both(parse, body: bytes):
    """Call ``parse(handle)`` with a text handle, or a binary one when the format wants bytes."""
    from Bio import StreamModeError

    try:
        return parse(io.StringIO(text(body)))
    except StreamModeError:
        pass
    try:
        return parse(io.BytesIO(body))
    except io.UnsupportedOperation:  # the 2bit reader maps the file into memory, so it wants a real file
        handle = tempfile.TemporaryFile()  # closed when the records that read from it are dropped
        handle.write(body)
        handle.seek(0)
        return parse(handle)


def test_files(*dirs: str, suffixes: tuple = ()):
    """(name, bytes) of the test files under the given ``Tests/`` subdirectories, smallest first."""
    root = harness.upstream("Tests")
    if root is None:
        return []
    paths = []
    for d in dirs:
        base = root / d
        if base.is_file():
            paths.append(base)
        elif base.is_dir():
            paths += [p for p in base.rglob("*") if p.is_file()]
    if suffixes:
        paths = [p for p in paths if p.name.lower().endswith(suffixes)]
    paths = sorted(set(paths), key=lambda p: (p.stat().st_size, str(p)))
    return [(str(p.relative_to(root)), harness.head(p.read_bytes(), MAX_FILE)) for p in paths
            if not p.name.endswith((".py", ".pyc"))]


def _hinted(fmt, files):
    """``files`` with those first whose path names the format (``Fasta/output003.m10`` for fasta-m10).

    A file that matches more words of the format's name comes earlier: for ``fasta-m10`` the 13
    ``.m10`` files come before the 30 other files of ``Fasta/``, on which that parser never ends.
    Without that order the slow files used up the format's share of the time, and it got no seed.
    """
    name = (fmt[-1] if isinstance(fmt, tuple) else str(fmt)).lower()
    words = [w for w in re.split(r"[^a-z0-9]+", name) if len(w) >= 3]
    if not words:
        return files
    return sorted(files, key=lambda f: -sum(w in f[0].lower() for w in words))  # stable: smallest first within each group


def seeds(formats, accepts, files, per_format: int = 24, seconds: float = 240.0, slow: float = 0.5):
    """One seed per (format, test file the format reads): ``accepts(format, body)`` says if it reads.

    Each format keeps at most ``per_format`` files (the smallest ones, those whose path names the
    format first). Every format also gets option bytes spread over the seeds, so the operations
    after parsing are all seeded.

    The search takes at most ``seconds``, and every format gets its share of that time. Some
    parsers loop forever on a file of another format (the FASTA ``-m 10`` parser does on 300 of
    the 372 search-result test files). Without the shares, one such format used up all the time,
    and the formats after it started fuzzing with no seed at all: 14 of the 20 ``searchio`` formats
    did. A file that takes longer than ``slow`` seconds is not a seed.
    """
    class Slow(BaseException):
        pass

    def alarm(*_):
        raise Slow()

    out, end = [], time.time() + seconds
    old = signal.signal(signal.SIGALRM, alarm)  # a parser that hangs on a file of another format is not a seed either
    for i, fmt in enumerate(formats):
        kept = 0
        deadline = time.time() + (end - time.time()) / (len(formats) - i)  # time a format leaves goes to the next ones
        for n, (_name, body) in enumerate(_hinted(fmt, files)):
            if kept >= per_format or time.time() > deadline:
                break
            # The first call imports the format's reader, which can take seconds under instrumentation.
            signal.setitimer(signal.ITIMER_REAL, slow if n else 20.0)
            try:
                ok = accepts(fmt, body)
            except BaseException:  # noqa: BLE001 - a file the format does not read is not a seed
                ok = False
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            if ok:
                out.append(bytes([i, (kept * 37 + i) % 256]) + body)
                kept += 1
    signal.signal(signal.SIGALRM, old)
    return out
