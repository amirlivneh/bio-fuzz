"""Shared by the Biopython harnesses that fuzz file parsers with the bytes of a file.

Input layout: byte 0 picks the format, byte 1 picks what is done with the parsed result, the rest
is the file. Seeds are cut from Biopython's own test files (``Tests/`` of the checkout): every
file is offered to every format, and a file becomes a seed for each format that reads it.
"""

import io
import re
import signal
import sys
import tempfile
import time
import warnings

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
