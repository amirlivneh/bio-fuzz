"""Shared by the Biopython harnesses that fuzz file parsers with the bytes of a file.

Input layout: byte 0 picks the format, byte 1 picks what is done with the parsed result, the rest
is the file. Seeds are cut from Biopython's own test files (``Tests/`` of the checkout): every
file is offered to every format, and a file becomes a seed for each format that reads it.
"""

import io
import signal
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


def open_both(parse, body: bytes):
    """Call ``parse(handle)`` with a text handle, or a binary one when the format wants bytes."""
    from Bio import StreamModeError

    try:
        return parse(io.StringIO(text(body)))
    except StreamModeError:
        return parse(io.BytesIO(body))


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


def seeds(formats, accepts, files, per_format: int = 24, seconds: float = 240.0):
    """One seed per (format, test file the format reads): ``accepts(format, body)`` says if it reads.

    Each format keeps at most ``per_format`` files (the smallest ones), and the search stops after
    ``seconds``. Every format also gets option bytes spread over the seeds, so the operations after
    parsing are all seeded.
    """
    class Slow(BaseException):
        pass

    def alarm(*_):
        raise Slow()

    out, deadline = [], time.time() + seconds
    old = signal.signal(signal.SIGALRM, alarm)  # a parser that hangs on a file of another format is not a seed either
    for i, fmt in enumerate(formats):
        kept = 0
        for _name, body in files:
            if kept >= per_format or time.time() > deadline:
                break
            signal.setitimer(signal.ITIMER_REAL, 2.0)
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
