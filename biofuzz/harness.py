"""Runtime shared by every bio-fuzz harness.

A harness is an executable Python file, ``projects/<project>/harnesses/fuzz_<target>.py``::

    from biofuzz import harness

    with harness.instrumented_imports("monai"):
        import monai

    def test_one_input(data: bytes) -> None:
        p = harness.Params(data)          # draw settings, flags and values from the input
        ...
        harness.note("transform", "Flip(spatial_axis=0)")   # readable description of the input
        harness.code("out = Flip(spatial_axis=0)(img)")    # lines of a standalone reproducer
        harness.check(got == want, "Flip moved a voxel", expected=want, got=got,
                      why="Every downstream step reads the wrong voxel.")

    if __name__ == "__main__":
        harness.run(test_one_input, about=__doc__)

Modes (picked from the command line):

* fuzz (default): Atheris/libFuzzer. With ``BIOFUZZ_FINDINGS_DIR`` set, every failure is saved
  there once per signature and fuzzing *keeps going*, so a known bug never stops a run.
* ``--replay DIR...``: run every file once without Atheris (used under coverage.py).
* ``--reproduce FILE``: run one input, print what it is and what went wrong, exit 1 if it fails.
  With ``BIOFUZZ_HANG_SECONDS`` set, the Python stack is sampled and the process exits if
  the input runs longer than that, scaled by :func:`replay_scale` (used to tell where a hang is).
  Replays scale every time limit the same way, see :func:`replay_scale`.
  With ``BIOFUZZ_RSS_LIMIT_MB`` set, the process prints the Python stack and exits with
  :data:`OOM_EXIT` once its memory use passes that many megabytes (see :func:`_watch_memory`).
* ``--finding FILE``: like ``--reproduce`` but print the finding as JSON.
* ``--minimize FILE``: shrink a failing input while it keeps its signature, moving settings to
  their defaults first; write the smallest finding found to ``BIOFUZZ_MINIMIZE_OUT`` as JSON.
* ``--digest DIR...``: run every file once and write one JSON line per input to
  ``BIOFUZZ_DIGEST_FILE``: how it ended and the values its checks looked at. Two versions of the
  project are compared on these lines (the regression oracle).
* ``--prepare DIR``: write the harness's generated seeds to ``DIR/seeds`` and its dictionary
  tokens to ``DIR/auto.dict`` (see ``seeds=`` and ``tokens=`` of :func:`run`).
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import faulthandler
import hashlib
import json
import os
import re
import signal
import sys
import time
import traceback
import zlib
from typing import Any, Callable, Iterable, Iterator, Sequence

from . import asserts, bugs, search

REPLAY = "--replay" in sys.argv or "--digest" in sys.argv
_OFFLINE = REPLAY or any(f in sys.argv for f in ("--reproduce", "--finding", "--minimize", "--prepare"))
_PACKAGES: list[str] = [p for p in os.environ.get("BIOFUZZ_PACKAGES", "").split(",") if p]

# Priorities, as GitHub labels "priority: high" etc.
HIGH, MID, LOW = "high", "mid", "low"


# --------------------------------------------------------------------------- findings


class WrongResult(AssertionError):
    """A correctness violation: the code ran but returned the wrong answer.

    ``summary`` is one plain sentence saying what is wrong. ``why`` says why a user should care.
    ``expected`` and ``got`` are shown side by side in the issue. ``check`` is a short stable id
    for the property (it is part of the signature, so keep it the same across edits).
    """

    def __init__(
        self,
        summary: str,
        *,
        check: str = "",
        expected: Any = None,
        got: Any = None,
        why: str = "",
        priority: str = HIGH,
    ):
        super().__init__(summary)
        self.summary = summary
        self.check = check or summary
        self.expected = expected
        self.got = got
        self.why = why
        self.priority = priority


class Hang(Exception):
    """The input ran longer than the harness's ``time_limit``: most likely an endless loop.

    Raised inside the running code by a CPU-time alarm, so the traceback ends where the time went.
    Unlike libFuzzer's own timeout, which ends the process, fuzzing continues after it.

    ``samples`` holds the stack, outermost frame first, at each alarm. Where one alarm lands
    inside a slow loop is chance, so the signature uses the part that all samples share.
    """

    def __init__(self, message: str, samples: list | None = None):
        super().__init__(message)
        self.samples = samples or []


HANG_SAMPLES = 10  # stack samples taken of a hang ...
HANG_SAMPLE_SECONDS = 0.1  # ... this far apart


# Functions that read the next line and return at once. A reader that waits for a line that never comes calls one
# of them all the time, so every sample can land in it, but the endless loop is in the caller.
LINE_READERS = {"read_forward"}  # Biopython's SearchIO

# Functions that only go through the items their caller makes, as (end of the file name, function). The time goes to the
# caller. One slow PHYLIP file was two issues (116 and 1125), because the timer stopped it at two places.
ITEM_READERS = {("Bio/Align/__init__.py", "extend"), ("Bio/Align/__init__.py", "__init__")}


def stable_frames(samples: Sequence[Sequence[tuple[str, str]]]) -> list[tuple[str, str]]:
    """The (filename, function) frames, outermost first, that every stack sample shares.

    A hang stopped by a timer stops at a random point of a slow loop, so its innermost frame
    changes from run to run (issues 135 and 136 were one slow input stopped in two places). The
    frames that every sample shares are the loop the time goes to, and they do not change. Ten
    samples make it unlikely that all of them land in the same short call the loop makes.
    """
    if not samples:
        return []
    common = list(samples[0])
    for s in samples[1:]:
        n = 0
        while n < min(len(common), len(s)) and tuple(common[n]) == tuple(s[n]):
            n += 1
        common = common[:n]
    while len(common) > 1 and common[-1][1] in LINE_READERS:
        common.pop()
    at = next((i for i, (filename, name) in enumerate(common) if name == "extend" and _reads_items(filename, name)), None)
    if at:
        while at > 1 and _reads_items(*common[at - 1]):
            at -= 1
        common = common[:at]
    return common


def _reads_items(filename: str, name: str) -> bool:
    return any(filename.endswith(end) and name == function for end, function in ITEM_READERS)


def check(cond: Any, summary: str, **kw) -> None:
    """Raise :class:`WrongResult` unless ``cond`` holds."""
    search.count_check(kw.get("check") or summary)
    if _CTX.outputs is not None and kw.get("got") is not None:
        _CTX.outputs.append(_sample(kw.get("check") or summary, kw["got"]))
    if not cond:
        raise WrongResult(summary, **kw)


def output(name: str, value: Any) -> None:
    """Record a value the project computed, for the regression oracle.

    The last release and the development branch are run on the same corpus and their recorded
    values compared, so call this for results that have no reference to check against. ``got=``
    values passed to :func:`check` are recorded automatically.
    """
    if _CTX.outputs is not None:
        _CTX.outputs.append(_sample(name, value))


def _stable_repr(value: Any) -> str:
    """``repr``, with dictionaries and sets in sorted order: their own order can differ between equal values."""
    kind = type(value)
    if kind.__repr__ is dict.__repr__:
        return "{" + ", ".join(sorted(f"{_stable_repr(k)}: {_stable_repr(v)}" for k, v in value.items())) + "}"
    if kind in (set, frozenset):
        return "{" + ", ".join(sorted(map(_stable_repr, value))) + "}"
    if kind in (list, tuple):
        inner = ", ".join(map(_stable_repr, value))
        return f"[{inner}]" if kind is list else f"({inner})"
    return repr(value)


def _sample(name: str, value: Any) -> dict:
    """A small, comparable summary of a value: shape and up to 64 evenly spaced numbers."""
    try:
        import numpy as np

        v = value.detach().cpu().numpy() if hasattr(value, "detach") else value
        if isinstance(v, (bool, int, float, np.number, np.bool_)) or (
                isinstance(v, (np.ndarray, list, tuple)) and np.asarray(v).dtype.kind in "biuf"):
            a = np.asarray(v, dtype=np.float64)
            flat = a.reshape(-1)
            idx = np.unique(np.linspace(0, flat.size - 1, num=min(flat.size, 64)).astype(int)) if flat.size else []
            return {"id": name, "shape": list(a.shape), "values": [float(x) for x in flat[idx]],
                    "sum": float(np.nansum(np.where(np.isfinite(flat), flat, 0.0)))}
    except Exception:  # noqa: BLE001
        pass
    text = re.sub(r"0x[0-9a-fA-F]+", "<addr>", _stable_repr(value))
    text = re.sub(r"(?<![\w.])(/[^\s:'\",)\]]+)+", "<path>", text)  # temporary paths differ from run to run
    return {"id": name, "repr": text[:300]}


class _Context:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.notes: list[tuple[str, str]] = []
        self.code: list[str] = []
        self.imports: list[str] = []
        self.files: dict[str, str] = {}
        self.settings: list[tuple[str, str, str]] = []
        self.outputs: list[dict] | None = [] if "--digest" in sys.argv else None


_CTX = _Context()


def note(key: str, value: Any, limit: int = 400) -> None:
    """Record one human-readable fact about the current input (shown in issues)."""
    text = value if isinstance(value, str) else repr(value)
    if len(text) > limit:
        text = text[:limit] + " ..."
    _CTX.notes.append((key, text))
    notes_file = os.environ.get("BIOFUZZ_NOTES_FILE")
    if notes_file:  # survives a native crash or a hang, for the report
        with open(notes_file, "a") as fh:
            fh.write(json.dumps([key, text]) + "\n")


def setting(key: str, value: Any, default: Any) -> Any:
    """Record one setting of the call under test together with its default, and return ``value``.

    Issues list the settings that had to differ from their defaults for the bug to appear, and
    the minimizer moves settings back to their defaults before it shrinks the data, so a bug that
    needs no unusual setting is reported that way ("with default settings").
    """
    _CTX.settings.append((key, repr(value), repr(default)))
    return value


def attach(name: str, text: str) -> None:
    """Attach a small text file (e.g. the CSV a command read) to the reproducer of this input."""
    _CTX.files[name] = text if len(text) <= 20000 else text[:20000]


def code(*lines: str, imports: Iterable[str] = ()) -> None:
    """Append lines to the standalone reproducer of the current input."""
    for imp in imports:
        if imp not in _CTX.imports:
            _CTX.imports.append(imp)
    _CTX.code.extend(lines)


def reproducer() -> str:
    if not _CTX.code:
        return ""
    return "\n".join(_CTX.imports + ([""] if _CTX.imports else []) + _CTX.code) + "\n"


# --------------------------------------------------------------------------- reach
#
# Three things decide how much of a project a harness reaches: which inputs it starts from, which
# words the fuzzer knows, and whether garbage input ends the run before the interesting code.


class rejects(contextlib.AbstractContextManager):
    """Swallow the project's refusal of an input: ``with harness.rejects(): parse(text)``.

    A parser that raises on a damaged file is doing its job, and nearly every mutated file is
    damaged, so these errors are not findings. Code after the block runs only for inputs the
    project accepted (test ``.ok``), and that is where the checks go. Failed checks, hangs and
    native crashes are still reported. The kind of error is fed back to the fuzzer, so it keeps one
    input for each way of being rejected.

    With ``strict=True`` only a *refusal* is swallowed: an error the project raises itself with a
    ``raise`` statement, or one raised by a library the project called (PyTorch refusing a shape).
    An error on one of the project's own lines (a ``TypeError`` or ``IndexError`` in its code) is
    still a crash. Use it where the input is a combination of documented settings, not a damaged
    file: there the project should either work or refuse, not fall over.
    """

    def __init__(self, *expected: type, strict: bool = False) -> None:
        self.expected = expected or (Exception,)
        self.strict = strict
        self.ok = True
        self.error: BaseException | None = None

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is None:
            return False
        if isinstance(exc, (WrongResult, Hang)) or not isinstance(exc, self.expected):
            return False
        if self.strict and not is_refusal(exc):
            return False
        self.ok, self.error = False, exc
        feature("rejected", exc_type.__name__)
        return True


# Python's own words for a call with the wrong arguments.
_WRONG_CALL = re.compile(r"\bgot (an unexpected keyword argument|multiple values for argument)|\bmissing \d+ required |\btakes .*positional arguments? but")


def is_refusal(exc: BaseException) -> bool:
    """True when the project, or a library it called, refused the input on purpose.

    That is: the innermost frame is a ``raise`` statement of the project, or it is outside the
    project (the project passed the input on and the library said no). A library that says that it
    was called with the wrong arguments did not refuse the input: the project made a mistake.
    """
    seen = set()
    while exc.__cause__ is not None and id(exc) not in seen:
        seen.add(id(exc))
        exc = exc.__cause__
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return True
    f = frames[-1]
    if not _is_target_frame(f.filename):
        if isinstance(exc, TypeError) and _WRONG_CALL.search(str(exc)):
            return False  # the project called the library with arguments that it does not have
        return any(_is_target_frame(x.filename) for x in frames)  # a library under the project; not the harness itself
    return (f.line or "").strip().startswith("raise ") and bool(str(exc).strip())


def upstream(*parts: str):
    """Path inside the checkout of the project under test (``BIOFUZZ_UPSTREAM``), or None.

    Harnesses use it to turn the project's own test files into seeds, so fuzzing starts from every
    file format and option the project's tests already exercise.
    """
    from pathlib import Path

    root = os.environ.get("BIOFUZZ_UPSTREAM", "")
    if not root:
        return None
    path = Path(root).joinpath(*parts)
    return path if path.exists() else None


def head(data: bytes, limit: int) -> bytes:
    """``data`` cut to at most ``limit`` bytes, at a line end when there is one in the second half."""
    if len(data) <= limit:
        return data
    cut = data.rfind(b"\n", limit // 2, limit)
    return data[: cut + 1] if cut > 0 else data[:limit]


def literals(*modules: Any, min_len: int = 2, max_len: int = 32, limit: int = 1500) -> list[bytes]:
    """String constants in the source of ``modules`` (modules, or names of modules): a dictionary.

    Parsers compare the input with keywords (``"LOCUS"``, ``"ATOM  "``, ``"<Hit_id>"``) that the
    fuzzer cannot guess one byte at a time. Docstrings are left out.
    """
    import ast
    import importlib

    out: dict[bytes, None] = {}
    for mod in modules:
        try:
            if isinstance(mod, str):
                mod = importlib.import_module(mod)
            with open(mod.__file__, encoding="utf-8", errors="replace") as fh:
                tree = ast.parse(fh.read())
        except Exception:  # noqa: BLE001 - a dictionary is an optimization only
            continue
        docs = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                    docs.add(id(first.value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and id(node) not in docs and isinstance(node.value, (str, bytes)):
                raw = node.value.encode("utf-8", "replace") if isinstance(node.value, str) else node.value
                if min_len <= len(raw) <= max_len and not raw.isspace():
                    out.setdefault(raw)
    return list(out)[:limit]


def _prepare(dest: str, seeds, tokens) -> None:
    from pathlib import Path

    root = Path(dest)
    (root / "seeds").mkdir(parents=True, exist_ok=True)
    n = 0
    for blob in (seeds() if callable(seeds) else seeds or []):
        blob = bytes(blob)
        (root / "seeds" / hashlib.sha1(blob).hexdigest()).write_bytes(blob)
        n += 1
    toks = list(tokens() if callable(tokens) else tokens or [])
    if toks:
        lines = []
        for t in dict.fromkeys(t.encode("utf-8", "replace") if isinstance(t, str) else bytes(t) for t in toks):
            if t:
                lines.append('"' + "".join(chr(b) if 32 <= b < 127 and b not in (34, 92) else f"\\x{b:02x}" for b in t) + '"')
        (root / "auto.dict").write_text("\n".join(lines) + "\n")
    print(f"prepared {n} seeds and {len(toks)} dictionary tokens", file=sys.stderr)


# --------------------------------------------------------------------------- parameters


class Params:
    """Draw settings, flags and values from the fuzzer's input.

    Harnesses decode *every* knob of the API under test from the input (which transform, which
    mode, which flags, array sizes, numeric parameters, the data itself), so libFuzzer's coverage
    feedback steers the choice of settings as well as the data. Inputs that run out of bytes get
    zeros, so short inputs still decode to a valid call.
    """

    def __init__(self, data: bytes):
        import atheris

        self._fdp = atheris.FuzzedDataProvider(data)

    def remaining(self) -> int:
        return self._fdp.remaining_bytes()

    def int(self, lo: int, hi: int) -> int:
        return self._fdp.ConsumeIntInRange(lo, hi)

    def bool(self) -> bool:
        return self._fdp.ConsumeBool()

    def pick(self, options: Sequence[Any]) -> Any:
        return options[self._fdp.ConsumeIntInRange(0, len(options) - 1)]

    def float(self, lo: float, hi: float) -> float:
        """A float in [lo, hi], biased towards the ends and round numbers."""
        kind = self._fdp.ConsumeIntInRange(0, 7)
        if kind == 0:
            return lo
        if kind == 1:
            return hi
        if kind == 2 and lo <= 0.0 <= hi:
            return 0.0
        if kind == 3:
            return float(min(max(round(self._fdp.ConsumeFloatInRange(lo, hi)), lo), hi))
        return self._fdp.ConsumeFloatInRange(lo, hi)

    def _floats(self, n: int, lo: float, hi: float):
        import numpy as np

        style = self._fdp.ConsumeIntInRange(0, 5)
        if style == 0:  # constant
            return np.full(n, self.float(lo, hi))
        if style == 1:  # few distinct values (ties, plateaus)
            vals = [self.float(lo, hi) for _ in range(3)]
            return np.array([vals[self._fdp.ConsumeIntInRange(0, 2)] for _ in range(n)])
        if style == 2:  # integers
            return np.array([float(self._fdp.ConsumeIntInRange(int(max(lo, -1e6)), int(min(hi, 1e6)))) for _ in range(n)])
        raw = self._fdp.ConsumeFloatListInRange(n, lo, hi)
        out = np.zeros(n)
        out[: len(raw)] = raw
        return out

    def floats(self, n: int, lo: float, hi: float):  # noqa: F811 - wraps the drawing above
        """``n`` floats in [lo, hi] as an array: constant, few distinct values, integers or free.

        The numeric shape of what was drawn (ties, zeros, sign, magnitude) is reported to the
        fuzzer, so it keeps inputs that differ in those ways even when the code under test runs
        the same lines for all of them.
        """
        out = self._floats(n, lo, hi)
        profile("floats", out)
        return out

    def text(self, max_len: int) -> str:
        return self._fdp.ConsumeUnicodeNoSurrogates(max_len)

    def layout(self, array, readonly: bool = False):
        """The same values in a different memory layout, or the array itself (first choice).

        Libraries take shortcuts for contiguous arrays. A view with a negative or doubled stride or
        a Fortran-ordered copy (and, with ``readonly``, a read-only array) must give the same
        answer. Draw this *after* the existing draws of a harness, so saved inputs decode as before.
        """
        import numpy as np

        kind = self._fdp.ConsumeIntInRange(0, 4 if readonly else 3)
        feature("layout", kind)
        if kind == 0 or array.ndim == 0 or array.size == 0:
            return array
        if kind == 1:  # every other element of a doubled array: not contiguous
            return np.repeat(array, 2, axis=-1)[..., ::2]
        if kind == 2:  # reversed twice: negative strides underneath
            return np.ascontiguousarray(array[..., ::-1])[..., ::-1]
        if kind == 3:
            return np.asfortranarray(array)
        out = array.copy()
        out.setflags(write=False)
        return out

    def bytes(self, n: int) -> bytes:
        return self._fdp.ConsumeBytes(n)


# --------------------------------------------------------------------------- signatures


def _rel(filename: str) -> str:
    norm = filename.replace("\\", "/")
    if "/harnesses/" in norm and not _is_target_frame(filename):
        return "harnesses/" + norm.rsplit("/harnesses/", 1)[1]
    for pkg in _PACKAGES:
        marker = f"/{pkg}/"
        if marker in norm:
            return pkg + "/" + norm.rsplit(marker, 1)[1]
    if "/harnesses/" in norm:
        return "harnesses/" + norm.rsplit("/harnesses/", 1)[1]
    return os.path.basename(norm)


def _is_target_frame(filename: str) -> bool:
    norm = filename.replace("\\", "/")
    if "/harnesses/" in norm and "/site-packages/" not in norm:
        norm = norm.rsplit("/harnesses/", 1)[1]  # projects/<name>/harnesses/... is ours, not the project's
        return any(norm.startswith(f"{pkg}/") for pkg in _PACKAGES)
    return any(f"/{pkg}/" in norm for pkg in _PACKAGES)


def _is_harness_frame(filename: str) -> bool:
    return "/harnesses/" in filename.replace("\\", "/")


def message_class(exc: BaseException, limit: int = 80) -> str:
    """The first line of an exception message with its data-dependent parts replaced.

    Numbers, addresses, paths and long lists vary from input to input; the words around them say
    which failure it is. Two crashes of the same type in the same function with different message
    classes are different bugs (e.g. a broadcast error and a size mismatch in sliding-window
    inference), so this is part of the crash signature.
    """
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    if isinstance(exc, Panic):  # Rust quotes the text that it could not cut
        text = text.split("; it is inside")[0]
    text = re.sub(r"0x[0-9a-fA-F]+", "<addr>", text)
    text = re.sub(r"(?<![\w.])(/[^\s:'\"]+)+", "<path>", text)
    text = re.sub(r"(?<![A-Za-z_])-?\d+(\.\d+)?([eE][-+]?\d+)?", "N", text)
    text = re.sub(r"tensor\(N\)", "N", text)
    text = re.sub(r"([\[(])\s+", r"\1", text)
    text = re.sub(r"\s+([\])])", r"\1", text)
    text = re.sub(r"N((\s*,\s*|\s+)N)+", "N, ...", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def classify(exc: BaseException) -> tuple[str, str, str]:
    """Return (kind, signature, priority) for an exception raised by a harness.

    Crash signatures are "<exception type> in <innermost project function>: <message class>".
    They avoid line numbers inside the project under test, so a bug keeps the same signature (and
    the same issue) as upstream code moves around, and they include the message class, so a new
    crash in a function that already has a known crash gets its own issue.
    """
    if isinstance(exc, WrongResult):
        return "wrong-result", f"wrong result: {exc.check}", exc.priority
    if isinstance(exc, Hang):
        frames = [(f.filename, f.name) for f in traceback.extract_tb(exc.__traceback__)]
        target = [f for f in stable_frames(exc.samples) if _is_target_frame(f[0])]
        target = target or [f for f in frames if _is_target_frame(f[0])]
        f = (target or frames)[-1] if frames else None
        return "hang", f"hang in {_rel(f[0])}:{f[1]}" if f else "hang", LOW
    # Libraries often wrap the real error (MONAI: "RuntimeError: applying transform ..."); use the
    # innermost cause, which says what actually went wrong.
    seen = set()
    while exc.__cause__ is not None and id(exc) not in seen:
        seen.add(id(exc))
        exc = exc.__cause__
    frames = traceback.extract_tb(exc.__traceback__)
    name = type(exc).__name__
    if isinstance(exc, WrongResult):
        return "wrong-result", f"wrong result: {exc.check}", exc.priority
    if isinstance(exc, AssertionError) and not _raised_under_target(frames):
        # A bare assert in the harness is a failed check. An assert inside the target, or in a
        # library the target called (e.g. numpy.testing), is a crash of the target.
        harness_frames = [f for f in frames if _is_harness_frame(f.filename)]
        f = (harness_frames or frames)[-1]
        line = (f.line or "").strip()
        return "wrong-result", f"wrong result: {_rel(f.filename)}:{f.name}: {line[:100]}", HIGH
    msg = message_class(exc)
    suffix = f": {msg}" if msg else ""
    target = [f for f in frames if _is_target_frame(f.filename)]
    if target:
        f = target[-1]
        return "crash", f"{name} in {_rel(f.filename)}:{f.name}{suffix}", LOW if is_validation(exc) else MID
    harness_frames = [f for f in frames if _is_harness_frame(f.filename)]
    f = (harness_frames or frames)[-1] if frames else None
    where = f"{_rel(f.filename)}:{f.name}" if f else "?"
    return "crash", f"{name} in {where}{suffix}", MID


def bug_key(exc: BaseException) -> str:
    """What decides whether two crashes are one bug, see :mod:`biofuzz.bugs`. "" for a failure that is no crash."""
    kind, sig, _ = classify(exc)
    where = bugs.crash_where(sig) if kind == "crash" else ""
    if not where:
        return ""
    seen = set()
    while exc.__cause__ is not None and id(exc) not in seen:
        seen.add(id(exc))
        exc = exc.__cause__
    frames = traceback.extract_tb(exc.__traceback__)
    f = ([f for f in frames if _is_target_frame(f.filename)] or [f for f in frames if _is_harness_frame(f.filename)] or frames)[-1]
    library = bugs.library_name(frames[-1].filename, frames[-1].name) if frames[-1] is not f else ""
    return bugs.crash_key(where, f.line or "", library, str(exc))


def _raised_under_target(frames) -> bool:
    """True when the exception was raised by the target or by code the target called."""
    last_target = max((i for i, f in enumerate(frames) if _is_target_frame(f.filename)), default=-1)
    last_harness = max((i for i, f in enumerate(frames)
                        if _is_harness_frame(f.filename) and not _is_target_frame(f.filename)), default=-1)
    return last_target > last_harness


def is_validation(exc: BaseException) -> bool:
    """True when the project itself raised this exception, on purpose, with a message.

    ``raise ValueError("overlap must be < 1")`` in the project's own code is usually input
    validation, not a defect, although it is a defect when the input is one the documentation
    allows. Such findings are filed at low priority and worded as "rejects the input".
    """
    seen = set()
    while exc.__cause__ is not None and id(exc) not in seen:
        seen.add(id(exc))
        exc = exc.__cause__
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames or isinstance(exc, (AssertionError, WrongResult)) or not str(exc).strip():
        return False
    f = frames[-1]
    return _is_target_frame(f.filename) and (f.line or "").strip().startswith("raise ")


def _short(value: Any, limit: int = 1500) -> str:
    try:
        import numpy as np

        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            with np.printoptions(precision=6, threshold=60, edgeitems=4, linewidth=100):
                text = f"array(shape={value.shape}, dtype={value.dtype})\n{value}"
        else:
            text = repr(value)
    except Exception:  # noqa: BLE001
        text = repr(value)
    return text if len(text) <= limit else text[:limit] + " ..."


def _difference(expected: Any, got: Any) -> str:
    """One sentence on where two same-shaped arrays differ, or ""."""
    try:
        import numpy as np

        e = expected.detach().cpu().numpy() if hasattr(expected, "detach") else expected
        g = got.detach().cpu().numpy() if hasattr(got, "detach") else got
        e, g = np.asarray(e), np.asarray(g)
        if e.shape != g.shape or e.size < 2 or not (np.issubdtype(e.dtype, np.number) and np.issubdtype(g.dtype, np.number)):
            return ""
        bad = ~np.isclose(e.astype(np.float64), g.astype(np.float64), rtol=1e-5, atol=1e-8, equal_nan=True)
        if not bad.any():
            return ""
        idx = tuple(int(i) for i in np.argwhere(bad)[0])
        err = np.abs(e.astype(np.float64) - g.astype(np.float64))
        err = err[np.isfinite(err)]
        worst = f", largest absolute difference {err.max():.6g}" if err.size else ""
        scale = np.abs(e.astype(np.float64))
        scale = scale[np.isfinite(scale)]
        if err.size and scale.size and scale.max() > 0:
            worst += f" ({100.0 * err.max() / scale.max():.3g}% of the largest expected value)"
        return (f"{int(bad.sum())} of {e.size} values differ; the first is at index {idx}: expected "
                f"{e[idx]:.6g}, got {g[idx]:.6g}{worst}.")
    except Exception:  # noqa: BLE001
        return ""


def finding_record(exc: BaseException, data: bytes, target: str = "") -> dict:
    kind, sig, priority = classify(exc)
    root = exc
    while root.__cause__ is not None and not isinstance(root, WrongResult) and root.__cause__ is not root:
        root = root.__cause__
    rec = {
        "target": target or os.environ.get("BIOFUZZ_TARGET", ""),
        "kind": kind,
        "signature": sig,
        "bug": bug_key(exc),
        "priority": priority,
        "exception": type(root).__name__,
        "message": str(root)[:2000],
        "traceback": "".join(traceback.format_exception(exc))[-8000:],
        "input_b64": base64.b64encode(data).decode(),
        "input_len": len(data),
        "notes": list(_CTX.notes),
        "reproducer": reproducer(),
        "files": dict(_CTX.files),
        "settings": [list(x) for x in _CTX.settings],
        "non_default": [k for k, v, d in _CTX.settings if v != d],
        "validation": kind == "crash" and is_validation(exc),
    }
    if isinstance(exc, WrongResult):
        rec.update(
            summary=exc.summary,
            why=exc.why,
            difference=_difference(exc.expected, exc.got),
            expected=None if exc.expected is None else _short(exc.expected),
            got=None if exc.got is None else _short(exc.got),
            values=asserts.values(exc.expected, exc.got),
        )
    return rec


# --------------------------------------------------------------------------- modes


def no_jit_when_fuzzing(*packages: str) -> None:
    """Run Numba-compiled functions as plain Python while fuzzing. Call before importing the project.

    Atheris rewrites the bytecode of every function it instruments, and Numba cannot compile the
    rewritten bytecode (it fails with a ``TypingError``). With the JIT off the same functions run as
    Python, so they are fuzzed and measured too. Replays (``--reproduce``, ``--finding``) keep the
    JIT, so a finding is confirmed, and reproduced in its issue, the way users run the project.

    With ``packages``, only the functions of those packages run as Python and every other library
    keeps its compiled functions. Some functions cannot run as Python at all: umap-learn 0.6 and
    PyNNDescent 0.8 call Numba intrinsics, which raise ``NotImplementedError`` without the JIT.
    With ``packages``, the coverage replay (``--replay``) runs the same way as fuzzing, because
    coverage.py cannot see the lines of compiled functions.
    """
    if _OFFLINE and not (packages and "--replay" in sys.argv):
        return
    if not packages:
        os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
        return
    # One thread for the libraries that stay compiled: every fuzzing process would otherwise start
    # a thread per CPU, and the processes then spend their time waiting for each other.
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    import numba
    import numba.extending

    def plain(fn: Any) -> bool:
        return (getattr(fn, "__module__", None) or "").split(".")[0] in packages

    def selective(compile_with: Callable) -> Callable:
        def decorator(*args: Any, **kw: Any) -> Any:
            if args and callable(args[0]):  # used without arguments: @njit
                return args[0] if plain(args[0]) else compile_with(*args, **kw)
            with_options = compile_with(*args, **kw)
            return lambda fn: fn if plain(fn) else with_options(fn)

        return decorator

    numba.jit, numba.njit = selective(numba.jit), selective(numba.njit)
    numba.extending.register_jitable = selective(numba.extending.register_jitable)


@contextlib.contextmanager
def instrumented_imports(*packages: str):
    """Import the project under test inside this block so Atheris instruments it."""
    for p in packages:
        if p not in _PACKAGES:
            _PACKAGES.append(p)
    if _OFFLINE:
        yield
        return
    import atheris

    with atheris.instrument_imports(include=list(packages)):
        yield


def _instrument_late_imports() -> None:
    """Keep Atheris' import hook for the project's packages until the process ends.

    A project loads some modules on first use, with an import inside a function. The block of
    :func:`instrumented_imports` has ended by then, so Atheris left such a module without
    instrumentation and the fuzzer got no feedback from its lines. Atheris registers the counters
    of a module that is loaded during fuzzing before the next input runs.
    """
    if not _PACKAGES:
        return
    import atheris

    atheris.instrument_imports(include=list(_PACKAGES)).__enter__()


class Skipped(BaseException):
    """Ends an input with no result. A ``BaseException``, so that ``except Exception`` in a harness does not hide it."""


def _skip_deprecated(packages: Iterable[str]) -> None:
    """End an input silently when it calls a function that the project marks as deprecated.

    Such a function is about to be removed, so upstream does not take fixes for it and an issue
    would only be noise. Python marks it with ``__deprecated__`` (``warnings.deprecated``, PEP 702).
    Only the public name is replaced: the project's own calls still run the real function.
    """
    def stub(name: str) -> Callable:
        def skipped(*_args: Any, **_kw: Any) -> None:
            raise Skipped(name)

        return skipped

    for module_name, module in list(sys.modules.items()):
        parts = module_name.split(".")
        if parts[0] not in packages or any(p.startswith("_") for p in parts):
            continue
        for name, value in list(vars(module).items()):
            try:
                marked = getattr(value, "__deprecated__", None)
            except Exception:  # noqa: BLE001 - a placeholder for a missing optional package raises on every attribute
                continue
            if marked and callable(value) and not isinstance(value, type):
                setattr(module, name, stub(f"{module_name}.{name}"))


class Panic(Exception):
    """A panic in Rust code: an index out of range or an ``unwrap`` that failed.

    PyO3 raises it as ``PanicException``, which is a ``BaseException``, so that ``except Exception``
    does not hide it. A harness reports it like every other exception instead of ending the process.
    """


@contextlib.contextmanager
def _panics() -> Iterator[None]:
    try:
        yield
    except BaseException as exc:
        if type(exc).__name__ != "PanicException":
            raise
        raise Panic(str(exc)).with_traceback(exc.__traceback__) from None


def _wrap(test_one_input: Callable[[bytes], None], time_limit: float = 0) -> Callable[[bytes], None]:
    if not time_limit:
        def wrapped(data: bytes) -> None:
            _CTX.reset()
            with contextlib.suppress(Skipped), _panics():
                test_one_input(data)

        return wrapped

    armed = [False]
    samples: list = []

    def alarm(_signum, frame):
        if not armed[0]:  # an alarm that was already on its way when the input finished is dropped
            return
        samples.append([(f.filename, f.name) for f in traceback.extract_stack(frame)])
        if len(samples) >= HANG_SAMPLES:  # the earlier alarms only sample the stack; see Hang.samples
            raise Hang(f"still running after {time_limit:g} s of CPU time", list(samples))

    # CPU time, on its own signal: libFuzzer's timeout uses the wall-clock alarm. The alarm repeats,
    # in case the project catches the first one inside its loop.
    signal.signal(signal.SIGVTALRM, alarm)

    def limited(data: bytes) -> None:
        _CTX.reset()
        samples.clear()
        armed[0] = True
        signal.setitimer(signal.ITIMER_VIRTUAL, time_limit, HANG_SAMPLE_SECONDS)
        try:
            with contextlib.suppress(Skipped), _panics():
                test_one_input(data)
        finally:
            armed[0] = False
            signal.setitimer(signal.ITIMER_VIRTUAL, 0)

    return limited


def keep_going(test_one_input: Callable[[bytes], None], findings_dir: str) -> Callable[[bytes], None]:
    """Record each failure once per bug and continue fuzzing.

    Each bug (:mod:`biofuzz.bugs`) gets ``finding-<hash>.json`` holding the shortest input seen so far and a hit
    count (rewritten when a shorter input turns up and whenever the count has grown by 1%). A file
    left by an earlier restart of the same campaign is merged, not overwritten. ``found`` says where
    the failing inputs came from, see :mod:`biofuzz.search`.
    """
    os.makedirs(findings_dir, exist_ok=True)
    hits: dict[str, int] = {}
    shortest: dict[str, int] = {}
    saved: dict[str, int] = {}  # hits in the file
    found: dict[str, dict] = {}
    earlier: dict[str, dict] = {}  # what earlier restarts of this campaign recorded
    recorder = search.recorder()

    signatures: dict[str, set] = {}  # the ones kept for each bug: the lead and its variants

    def save(sig: str, rec: dict | None) -> None:
        path = os.path.join(findings_dir, f"finding-{hashlib.sha1(sig.encode()).hexdigest()[:12]}.json")
        old = None
        if os.path.exists(path):
            with open(path) as fh:
                old = json.load(fh)
        if sig not in earlier:
            earlier[sig] = {"hits": 0, "found": {}} | (old or {})
        out = old if rec is None else bugs.combine(old, rec)
        out["hits"] = earlier[sig]["hits"] + hits[sig]
        if recorder:
            out["found"] = search.merge(earlier[sig]["found"], found[sig])
        saved[sig] = hits[sig]
        with open(path + ".tmp", "w") as fh:
            json.dump(out, fh, indent=1)
        os.replace(path + ".tmp", path)

    def wrapped(data: bytes) -> None:
        origin = recorder.start(data) if recorder else ""
        try:
            test_one_input(data)
        except Exception as exc:  # noqa: BLE001 - every unexpected exception is a finding
            kind, name, priority = classify(exc)
            sig = bug_key(exc) or name
            n = hits[sig] = hits.get(sig, 0) + 1
            if recorder:
                found[sig] = search.merge(found.get(sig), recorder.failure(origin))
                if n == 1:
                    recorder.flush()
            if n == 1:
                print(f"\n*** FINDING [{priority}] {name}\n", file=sys.stderr, flush=True)
            names = signatures.setdefault(sig, set())
            variant = name not in names and len(names) <= 10
            if n == 1 or variant or len(data) < shortest[sig]:
                names.add(name)
                shortest[sig] = min(len(data), shortest.get(sig, len(data)))
                save(sig, finding_record(exc, data))
            elif n >= saved[sig] * 1.01:
                save(sig, None)

    return wrapped


def _files(paths: Iterable[str]) -> list[str]:
    out: list[str] = []
    for root in paths:
        if os.path.isfile(root):
            out.append(root)
        elif os.path.isdir(root):
            out += sorted(os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs)
    return out


def _arg_after(flag: str) -> str:
    i = sys.argv.index(flag)
    if i + 1 >= len(sys.argv):
        raise SystemExit(f"{flag} needs a file")
    return sys.argv[i + 1]


def replay_scale() -> float:
    """The share of each time limit that a replay uses (``BIOFUZZ_REPLAY_SCALE``, default 0.5).

    Fuzzing runs instrumented code on a busy machine; a replay runs plain code alone, often several
    times faster. A hang found while fuzzing is filed only if a replay at half the limit still hangs.
    The check of an open issue replays at a quarter of the limit, so an input near the filing line
    keeps its issue open instead of closing and reopening it as the machine load changes.
    """
    return float(os.environ.get("BIOFUZZ_REPLAY_SCALE", "") or 0.5)


def _sample_hang(seconds: float) -> None:
    """After ``seconds`` of wall-clock time, print samples of the main thread's stack and exit 1.

    Each sample is printed in faulthandler's layout under a "Hang sample" line, so the campaign
    can find the frames that both share (see :func:`stable_frames`). This needs the project to
    release the GIL now and then, as Python code does; for a loop inside C code that holds it,
    faulthandler's own dump a little later is the fallback.
    """
    import threading

    main = threading.main_thread().ident

    def watch() -> None:
        time.sleep(seconds)
        out = []
        for n in range(1, HANG_SAMPLES + 1):
            if n > 1:
                time.sleep(HANG_SAMPLE_SECONDS)
            frame = sys._current_frames().get(main)
            stack = traceback.extract_stack(frame) if frame is not None else []
            out.append(f"Hang sample {n} after {seconds:g} s (most recent call first):")
            out.extend(f'  File "{f.filename}", line {f.lineno} in {f.name}' for f in reversed(stack))
        sys.stderr.write("\n".join(out) + "\n")
        sys.stderr.flush()
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()
    faulthandler.dump_traceback_later(seconds + HANG_SAMPLES * HANG_SAMPLE_SECONDS + 10, exit=True)


OOM_EXIT = 3  # exit code of a replay stopped by the memory watchdog
OOM_EXITS = (OOM_EXIT, -signal.SIGUSR1)  # subprocess return codes that mean out of memory, see _watch_memory

# Runs as its own process: argv is the replay's process id and the limit in MB.
_MEMORY_GUARD = """
import os, signal, sys, time
pid, limit = int(sys.argv[1]), float(sys.argv[2])
page = os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
while os.getppid() == pid:
    try:
        with open(f"/proc/{pid}/statm") as fh:
            used = int(fh.read().split()[1]) * page
    except OSError:  # the replay just ended
        break
    if used > limit and os.getppid() == pid:
        sys.stderr.write(f"Out of memory: more than {limit:g} MB inside one call:\\n")
        sys.stderr.flush()
        os.kill(pid, signal.SIGUSR1)
        time.sleep(2)
        if os.getppid() == pid:
            os.kill(pid, signal.SIGKILL)
        break
    time.sleep(0.05)
"""


def _rss_mb() -> float:
    with open("/proc/self/statm") as fh:
        return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)


def _watch_memory(limit_mb: float) -> None:
    """Print the main thread's stack and exit with :data:`OOM_EXIT` once memory use passes ``limit_mb``.

    libFuzzer's ``-rss_limit_mb`` bounds memory only while fuzzing. A replay has no such bound, so
    one input could take all of a runner's memory, and GitHub then loses the runner and fails the
    job. The stack is printed in faulthandler's layout, without the word "Traceback", so callers
    read the exit as a native failure and can pick the frame from it.

    A thread cannot run while one C call holds the interpreter lock, for example ``b"-" * 10**10``.
    A second process therefore watches too, with a limit 10% higher. It sends SIGUSR1, for which
    faulthandler prints the stack without the lock, and the signal then ends the replay.
    """
    import subprocess
    import threading

    if not os.path.exists("/proc/self/statm"):
        return
    main = threading.main_thread().ident

    def watch() -> None:
        while _rss_mb() <= limit_mb:
            time.sleep(0.05)
        frame = sys._current_frames().get(main)
        stack = traceback.extract_stack(frame) if frame is not None else []
        out = [f"Out of memory: more than {limit_mb:g} MB (most recent call first):"]
        out.extend(f'  File "{f.filename}", line {f.lineno} in {f.name}' for f in reversed(stack))
        sys.stderr.write("\n".join(out) + "\n")
        sys.stderr.flush()
        os._exit(OOM_EXIT)

    threading.Thread(target=watch, daemon=True).start()
    faulthandler.register(signal.SIGUSR1, all_threads=False, chain=True)
    subprocess.Popen([sys.executable, "-I", "-S", "-c", _MEMORY_GUARD, str(os.getpid()), str(limit_mb * 1.1)],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)


def _reproduce(test_one_input: Callable[[bytes], None], path: str, as_json: bool) -> None:
    hang = float(os.environ.get("BIOFUZZ_HANG_SECONDS", "0") or 0)
    if hang:
        _sample_hang(hang * replay_scale())  # see the module docstring
    rss = float(os.environ.get("BIOFUZZ_RSS_LIMIT_MB", "0") or 0)
    if rss:
        _watch_memory(rss)
    with open(path, "rb") as fh:
        data = fh.read()
    try:
        test_one_input(data)
    except Exception as exc:  # noqa: BLE001
        rec = finding_record(exc, data)
        if as_json:
            print(json.dumps(rec, indent=1))
        else:
            print("Input:")
            for k, v in rec["notes"]:
                print(f"  {k}: {v}")
            print(f"\n{rec['kind']} [{rec['priority']}]: {rec['signature']}\n")
            if rec.get("expected") is not None:
                print(f"expected: {rec['expected']}\ngot:      {rec['got']}\n")
            print(rec["traceback"])
            if rec["reproducer"]:
                print("Standalone reproducer:\n\n" + rec["reproducer"])
        sys.exit(1)
    if as_json:
        print("null")
    else:
        print("Input:")
        for k, v in _CTX.notes:
            print(f"  {k}: {v}")
        print("\npassed")


# --------------------------------------------------------------------------- coverage feedback
#
# Vectorized numeric code runs the same Python lines for every input, so libFuzzer's coverage
# feedback has nothing to steer by and it keeps almost no inputs. Two things give it something:
#
# * every function of the harness is instrumented (not only ``test_one_input``), so the harness's
#   own decisions (which API, which mode, which shape) count as coverage;
# * :func:`feature` and :func:`profile` turn facts about the data (has a NaN, is constant, has
#   ties, sits on a threshold, ...) into branches the fuzzer can see.

_SLOTS = 512
_edge: Callable[[int], int] | None = None
_step_edge: Callable[[int], int] | None = None  # the same for :func:`transition`, with its own slots


def _build_edges(slots: int = _SLOTS) -> Callable[[int], int]:
    """A function with one separately-covered branch per slot (a binary tree of ifs)."""
    lines = ["def _edge(i):"]

    def emit(lo: int, hi: int, depth: int) -> None:
        pad = "    " * depth
        if hi - lo == 1:
            lines.append(f"{pad}return {lo}")
            return
        mid = (lo + hi) // 2
        lines.append(f"{pad}if i < {mid}:")
        emit(lo, mid, depth + 1)
        lines.append(f"{pad}else:")
        emit(mid, hi, depth + 1)

    emit(0, slots, 1)
    scope: dict = {}
    exec("\n".join(lines), scope)  # noqa: S102 - generated from constants above
    return scope["_edge"]


def feature(*parts: Any) -> None:
    """Tell the fuzzer that this input has a property worth keeping an example of.

    ``feature("overlap", "high", ndim)`` lights up one coverage edge per distinct combination, so
    libFuzzer keeps one corpus input for each. Use small sets of values (buckets, not raw floats).
    """
    if _edge is not None:
        _edge(zlib.crc32(repr(parts).encode()) % _SLOTS)


_STEP_SLOTS = 2048


def transition(*parts: Any) -> None:
    """:func:`feature` for the steps of a sequence (:mod:`biofuzz.stateful`).

    A machine with 20 operations has 400 pairs of consecutive operations, which would crowd the
    slots of :func:`feature`, so they have their own.
    """
    if _step_edge is not None:
        _step_edge(zlib.crc32(repr(parts).encode()) % _STEP_SLOTS)


def profile(name: str, values: Any) -> None:
    """Report the numeric shape of an array to the fuzzer: size class, sign, ties, special values."""
    if _edge is None:
        return
    try:
        import numpy as np

        a = np.asarray(values.detach().cpu().numpy() if hasattr(values, "detach") else values)
        if a.dtype.kind not in "biuf":
            return
        flat = a.reshape(-1).astype(np.float64)
        n = flat.size
        feature(name, "size", 0 if n == 0 else 1 if n == 1 else 2 if n == 2 else 3 if n < 9 else 4)
        feature(name, "ndim", a.ndim, "unit-axis", any(d == 1 for d in a.shape))
        if n == 0:
            return
        finite = flat[np.isfinite(flat)]
        feature(name, "nan", bool(np.isnan(flat).any()), "inf", bool(np.isinf(flat).any()))
        if finite.size == 0:
            return
        lo, hi = float(finite.min()), float(finite.max())
        feature(name, "constant", lo == hi, "sign", lo < 0, hi > 0, "zero", bool((finite == 0).any()))
        feature(name, "ties", int(min(3, n - np.unique(finite).size)))
        feature(name, "integers", bool((finite == np.round(finite)).all()))
        mag = max(abs(lo), abs(hi))
        feature(name, "magnitude", 0 if mag == 0 else 1 if mag < 1e-6 else 2 if mag <= 1 else 3 if mag < 1e3 else 4)
        feature(name, "spread", 0 if hi == lo else 1 if hi - lo < 1e-6 * (1 + mag) else 2)
    except Exception:  # noqa: BLE001 - feedback only
        return


def _instrument_harness(test_one_input: Callable[[bytes], None], sequences: bool = False) -> None:
    """Instrument every function defined in the harness's own files, and the feedback edges."""
    global _edge, _step_edge
    import atheris

    _edge = atheris.instrument_func(_build_edges())
    if sequences:
        _step_edge = atheris.instrument_func(_build_edges(_STEP_SLOTS))
    seen: set[int] = set()
    modules = [sys.modules.get(test_one_input.__module__)]
    modules += [m for name, m in list(sys.modules.items())
                if m is not None and _is_harness_frame(getattr(m, "__file__", None) or "")
                and not _is_target_frame(getattr(m, "__file__", None) or "")]
    for mod in modules:
        for obj in list(vars(mod).values()) if mod is not None else []:
            funcs = [obj] if callable(obj) and hasattr(obj, "__code__") else []
            if isinstance(obj, type) and getattr(obj, "__module__", None) == getattr(mod, "__name__", None):
                funcs = [v for v in vars(obj).values() if hasattr(v, "__code__")]
            for fn in funcs:
                if id(fn) in seen or getattr(fn, "__module__", None) != getattr(mod, "__name__", None):
                    continue
                seen.add(id(fn))
                try:
                    atheris.instrument_func(fn)  # patches the function's code in place
                except Exception:  # noqa: BLE001 - instrumentation is an optimization only
                    pass


# --------------------------------------------------------------------------- minimize, digest


def _outcome(test_one_input: Callable[[bytes], None], data: bytes) -> tuple[str, BaseException | None]:
    try:
        test_one_input(data)
    except Exception as exc:  # noqa: BLE001
        return bug_key(exc) or classify(exc)[1], exc
    return "", None


def _minimize(test_one_input: Callable[[bytes], None], path: str, separator: bytes = b"") -> None:
    """Shrink a failing input while it shows the same bug.

    Cost is (settings away from their defaults, length, sum of the bytes), so settings return to
    their defaults first, then the data gets shorter and simpler. Inputs that run out of bytes
    decode zeros, and harnesses put the default first, so shorter and smaller both mean simpler.
    The best input so far is written after every improvement: a timeout loses nothing.

    With ``separator``, the input is a sequence of parts (operations, see :mod:`biofuzz.stateful`).
    The number of parts then counts before everything else, and whole parts are dropped first.
    """
    budget = float(os.environ.get("BIOFUZZ_MINIMIZE_SECONDS", "60") or 60)
    out = os.environ.get("BIOFUZZ_MINIMIZE_OUT", "")
    deadline = time.time() + budget
    with open(path, "rb") as fh:
        best = fh.read()
    want, exc = _outcome(test_one_input, best)
    if exc is None:
        print("null")
        return

    def cost(data: bytes) -> tuple:
        return (data.count(separator) if separator else 0, sum(1 for _, v, d in _CTX.settings if v != d), len(data), sum(data))

    def save(data: bytes, exc: BaseException) -> None:
        if out:
            with open(out + ".tmp", "w") as fh:
                json.dump(finding_record(exc, data), fh, indent=1)
            os.replace(out + ".tmp", out)

    best_cost = cost(best)
    save(best, exc)
    tried = 0

    def attempt(cand: bytes) -> bool:
        nonlocal best, best_cost, tried
        if cand == best or time.time() > deadline:
            return False
        tried += 1
        sig, e = _outcome(test_one_input, cand)
        if sig != want or e is None:
            return False
        c = cost(cand)
        if c >= best_cost:
            return False
        best, best_cost = cand, c
        save(best, e)
        return True

    def drop_parts() -> bool:
        """Drop runs of parts, long runs first. The first part, the initial state, stays."""
        dropped = False
        size = max(1, best.count(separator) // 2)
        while size >= 1 and time.time() < deadline:
            i = 1
            while i < len(parts := best.split(separator)):
                if attempt(separator.join(parts[:i] + parts[i + size:])):
                    dropped = True
                else:
                    i += 1
            size //= 2
        return dropped

    improved = True
    while improved and time.time() < deadline:
        improved = False
        if separator and drop_parts():
            improved = True
        n = len(best)
        for keep in (0, 1, 2, 4, 8, n // 4, n // 2, n - 4, n - 2, n - 1):  # drop the tail
            if 0 <= keep < len(best) and attempt(best[:keep]):
                improved = True
                break
        size = max(1, len(best) // 2)
        while size >= 1 and time.time() < deadline:  # drop chunks
            i = 0
            while i < len(best):
                if attempt(best[:i] + best[i + size:]):
                    improved = True
                else:
                    i += size
            size //= 2
        for i in range(len(best)):  # simpler bytes
            if time.time() > deadline:
                break
            b = best[i]
            for v in (0, 1, b // 2, b - 1):
                if 0 <= v < b and attempt(best[:i] + bytes([v]) + best[i + 1:]):
                    improved = True
                    break
    _outcome(test_one_input, best)
    print(json.dumps({"input_len": len(best), "tried": tried, "non_default": best_cost[1]}))


def _digest(test_one_input: Callable[[bytes], None], roots: list[str]) -> None:
    rss = float(os.environ.get("BIOFUZZ_RSS_LIMIT_MB", "0") or 0)
    if rss:
        _watch_memory(rss)
    out = os.environ.get("BIOFUZZ_DIGEST_FILE", "")
    fh = open(out, "w") if out else sys.stdout
    files = _files(roots)
    for path in files:
        with open(path, "rb") as f:
            data = f.read()
        sig, _exc = _outcome(test_one_input, data)
        fh.write(json.dumps({"input": hashlib.sha1(data).hexdigest(), "input_b64": base64.b64encode(data).decode(),
                             "outcome": sig, "outputs": list(_CTX.outputs or []),
                             "notes": list(_CTX.notes), "reproducer": reproducer()}) + "\n")
        fh.flush()
    print(f"digested {len(files)} inputs", file=sys.stderr)


REPLAY_SAVE_EVERY = 50  # inputs between two saves of the coverage data during a replay


def _save_coverage() -> None:
    """Write the coverage data collected so far, when the process runs under coverage.py."""
    try:
        import coverage

        cov = coverage.Coverage.current()
        if cov is not None:
            cov.save()
    except Exception:  # noqa: BLE001 - a replay without coverage.py is fine
        pass


def _replay(test_one_input: Callable[[bytes], None], roots: list[str]) -> None:
    """Run every file once (``--replay``), and survive inputs that kill the process.

    A C extension that corrupts memory can end the process at any later point, often when the
    interpreter exits, and coverage.py writes its data only at a normal exit. One such input in a
    corpus then cost the target its whole coverage report. With ``BIOFUZZ_REPLAY_STATE`` set (a
    file path; the campaign sets it), the replay therefore saves the coverage data every
    :data:`REPLAY_SAVE_EVERY` inputs and at the end, records in that file how far it got, and
    leaves without the interpreter's shutdown. After a crash, the campaign starts the replay again
    at the last save (``BIOFUZZ_REPLAY_FROM``) without the input that was running
    (``BIOFUZZ_REPLAY_SKIP``, positions separated by commas).
    """
    files = _files(roots)
    state = os.environ.get("BIOFUZZ_REPLAY_STATE", "")
    start = int(os.environ.get("BIOFUZZ_REPLAY_FROM", "0") or 0)
    skip = {int(i) for i in os.environ.get("BIOFUZZ_REPLAY_SKIP", "").split(",") if i}

    def record(saved: int, current: int, done: bool = False) -> None:
        # Written to a second file and renamed: memory that an earlier input corrupted can end the
        # process right here, and a half-written file would lose the position of the replay.
        if state:
            with open(state + ".new", "w") as fh:
                json.dump({"saved": saved, "current": current, "done": done, "files": len(files)}, fh)
            os.replace(state + ".new", state)

    saved = start
    for i, path in enumerate(files):
        if i < start or i in skip:
            continue
        if state and i - saved >= REPLAY_SAVE_EVERY:
            _save_coverage()
            saved = i
        record(saved, i)
        with open(path, "rb") as fh:
            test_one_input(fh.read())
    print(f"replayed {len(files) - len(skip)} inputs", file=sys.stderr)
    if state:
        _save_coverage()
        record(len(files), len(files), done=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def mode_seeds(*counts: int, per: int = 4) -> list[bytes]:
    """Starting inputs for a harness whose first draws select a mode.

    ``counts`` holds the number of options of the first draw, of the second draw, and so on. The
    result has ``per`` inputs of several sizes for each combination, so that a short run reaches
    every mode at once. :class:`Params` reads its values from the end of an input, so the last
    byte holds the first draw. Pass it as ``seeds=lambda: harness.mode_seeds(len(MODES))``.
    """
    import itertools
    import random

    out = []
    for number, picks in enumerate(itertools.product(*(range(count) for count in counts))):
        for index in range(per):
            rng = random.Random(number * 1000 + index)
            size = (24, 96, 256, 600)[index % 4]
            out.append(bytes(rng.randrange(256) for _ in range(size)) + bytes(reversed(picks)))
    return out


def run(test_one_input: Callable[[bytes], None], about: str | None = None, *, seeds: Any = None,
        tokens: Any = None, time_limit: float = 0, separator: bytes = b"", warm_up: bytes | None = None) -> None:
    """Entry point for a harness. See the module docstring for the modes.

    ``seeds`` is a list of inputs (or a function returning one) built when a campaign starts, for
    seeds that are derived from the project itself (its test files, its registry of classes) and
    so are not committed here. ``tokens`` is a list of strings (or a function returning one) for
    the fuzzer's dictionary, see :func:`literals`. With ``time_limit`` (seconds of CPU time), an
    input that runs longer is recorded as a hang and fuzzing continues, see :class:`Hang`; use it
    for parsers, where an endless loop on a damaged file is a common bug that would otherwise
    restart the fuzzer every time it is found again. ``separator`` says that an input is a list of
    parts with these bytes between them, so the minimizer drops whole parts first
    (:mod:`biofuzz.stateful`: a part is one operation). ``warm_up`` is an input that runs once before
    the fuzzer starts, outside its time limit: use it when the first input compiles functions for longer
    than an input may take. The fuzzer meets the same input again, so a failure here is not reported.
    """
    if "--prepare" in sys.argv:
        _prepare(_arg_after("--prepare"), seeds, tokens)
        return
    _skip_deprecated(_PACKAGES)
    if not _OFFLINE:
        try:
            _instrument_harness(test_one_input, sequences=bool(separator))
        except Exception:  # noqa: BLE001 - instrumentation is an optimization only
            pass
    replay = "--reproduce" in sys.argv or "--finding" in sys.argv
    # A replay uses part of the time limit, so a slow input does not pass or fail by machine load.
    test_one_input = _wrap(test_one_input, time_limit * replay_scale() if replay else time_limit)
    if "--reproduce" in sys.argv:
        _reproduce(test_one_input, _arg_after("--reproduce"), as_json=False)
        return
    if "--finding" in sys.argv:
        _reproduce(test_one_input, _arg_after("--finding"), as_json=True)
        return
    if "--minimize" in sys.argv:
        _minimize(test_one_input, _arg_after("--minimize"), separator)
        return
    if "--digest" in sys.argv:
        _digest(test_one_input, [a for a in sys.argv[1:] if a != "--digest"])
        return
    findings_dir = os.environ.get("BIOFUZZ_FINDINGS_DIR")
    if findings_dir:
        test_one_input = keep_going(test_one_input, findings_dir)
    if REPLAY:
        _replay(test_one_input, [a for a in sys.argv[1:] if a != "--replay"])
        return
    import atheris

    _instrument_late_imports()
    if warm_up is not None:
        with contextlib.suppress(Exception):
            test_one_input(warm_up)
    atheris.Setup(sys.argv, test_one_input)
    atheris.Fuzz()


def quiet_rdkit() -> None:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
