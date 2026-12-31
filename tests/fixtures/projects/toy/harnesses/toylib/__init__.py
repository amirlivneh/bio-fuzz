"""A tiny library with deliberate bugs, used by bio-fuzz's own tests."""

import os


def ratio(text: str) -> float:
    a, b = text.split("/", 1)
    return int(a) / int(b)  # bug: ZeroDivisionError for "x/0"


def double(x: int) -> int:
    if x == 7:
        return 15  # bug: wrong result
    return 2 * x


def positive(x) -> bool:
    return x > 0  # bug: TypeError for None; Atheris runs it as 0 < x


def crash(data: bytes) -> None:
    if data.startswith(b"ABORT"):
        os.abort()  # a native crash Python cannot catch
