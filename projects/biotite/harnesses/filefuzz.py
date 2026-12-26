"""Shared by the Biotite harnesses that take the bytes of a file.

Input layout: byte 0 picks the format, byte 1 picks what is done with the parsed file, the rest is the
file. Seeds are cut from Biotite's own test files, one for each format that reads the file.
"""

import signal

from biofuzz import harness

MAX_FILE = 9000  # bytes of a test file used as a seed (longer files are cut at a line end)


def split(data: bytes, formats):
    """(format, option byte, file bytes) of an input, or None when it is too short."""
    if len(data) < 3:
        return None
    return formats[data[0] % len(formats)], data[1], data[2:]


def plain_text(body: bytes) -> bool:
    """Whether the bytes are printable ASCII. These formats hold nothing else, so other text only tests how damage is reported."""
    return all(32 <= b < 127 or b in b"\t\n\r" for b in body)


def seeds(formats, accepts, folder, suffixes, most: int = 14, options: int = 3):
    """Files of ``tests/<folder>`` for each format: ``suffixes[format]`` names the file endings to try."""
    root = harness.upstream("tests", *folder)
    if root is None:
        return []

    class Slow(BaseException):
        pass

    def alarm(*_):
        raise Slow

    out, old = [], signal.signal(signal.SIGALRM, alarm)
    for i, fmt in enumerate(formats):
        files = sorted((f for f in root.rglob("*") if f.is_file() and f.name.endswith(tuple(suffixes[fmt]))), key=lambda f: (f.stat().st_size, str(f)))
        kept = 0
        for f in files:
            if kept >= most:
                break
            body = f.read_bytes()
            if not f.name.endswith(".bcif"):  # a binary file cannot be cut
                body = harness.head(body, MAX_FILE)
            elif len(body) > 60_000:
                break
            signal.setitimer(signal.ITIMER_REAL, 10)
            try:
                accepts(fmt, body)
            except BaseException:  # noqa: BLE001 - a file that the format does not read is not a seed
                continue
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            for n in range(options):
                out.append(bytes([i, (kept * 37 + n * 85 + i) % 256]) + body)
            kept += 1
    signal.signal(signal.SIGALRM, old)
    return out
