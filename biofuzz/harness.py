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
  With ``BIOFUZZ_HANG_SECONDS`` set, a Python stack is dumped and the process exits if the input
  runs longer than that (used to tell where a hang is).
* ``--finding FILE``: like ``--reproduce`` but print the finding as JSON.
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
import sys
import traceback
from typing import Any, Callable, Iterable, Sequence

REPLAY = "--replay" in sys.argv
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


def check(cond: Any, summary: str, **kw) -> None:
    """Raise :class:`WrongResult` unless ``cond`` holds."""
    if not cond:
        raise WrongResult(summary, **kw)


class _Context:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.notes: list[tuple[str, str]] = []
        self.code: list[str] = []
        self.imports: list[str] = []


_CTX = _Context()


def note(key: str, value: Any) -> None:
    """Record one human-readable fact about the current input (shown in issues)."""
    text = value if isinstance(value, str) else repr(value)
    if len(text) > 400:
        text = text[:400] + " ..."
    _CTX.notes.append((key, text))
    notes_file = os.environ.get("BIOFUZZ_NOTES_FILE")
    if notes_file:  # survives a native crash or a hang, for the report
        with open(notes_file, "a") as fh:
            fh.write(json.dumps([key, text]) + "\n")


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

    def floats(self, n: int, lo: float, hi: float):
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

    def text(self, max_len: int) -> str:
        return self._fdp.ConsumeUnicodeNoSurrogates(max_len)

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
    if isinstance(exc, AssertionError) and not (frames and _is_target_frame(frames[-1].filename)):
        # A bare assert in the harness is a failed check; an assert inside the target is a crash.
        harness_frames = [f for f in frames if _is_harness_frame(f.filename)]
        f = (harness_frames or frames)[-1]
        line = (f.line or "").strip()
        return "wrong-result", f"wrong result: {_rel(f.filename)}:{f.name}: {line[:100]}", HIGH
    msg = message_class(exc)
    suffix = f": {msg}" if msg else ""
    target = [f for f in frames if _is_target_frame(f.filename)]
    if target:
        f = target[-1]
        return "crash", f"{name} in {_rel(f.filename)}:{f.name}{suffix}", MID
    harness_frames = [f for f in frames if _is_harness_frame(f.filename)]
    f = (harness_frames or frames)[-1] if frames else None
    where = f"{_rel(f.filename)}:{f.name}" if f else "?"
    return "crash", f"{name} in {where}{suffix}", MID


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
        "priority": priority,
        "exception": type(root).__name__,
        "message": str(root)[:2000],
        "traceback": "".join(traceback.format_exception(exc))[-8000:],
        "input_b64": base64.b64encode(data).decode(),
        "input_len": len(data),
        "notes": list(_CTX.notes),
        "reproducer": reproducer(),
    }
    if isinstance(exc, WrongResult):
        rec.update(
            summary=exc.summary,
            why=exc.why,
            difference=_difference(exc.expected, exc.got),
            expected=None if exc.expected is None else _short(exc.expected),
            got=None if exc.got is None else _short(exc.got),
        )
    return rec


# --------------------------------------------------------------------------- modes


@contextlib.contextmanager
def instrumented_imports(*packages: str):
    """Import the project under test inside this block so Atheris instruments it."""
    for p in packages:
        if p not in _PACKAGES:
            _PACKAGES.append(p)
    if REPLAY or "--reproduce" in sys.argv or "--finding" in sys.argv:
        yield
        return
    import atheris

    with atheris.instrument_imports(include=list(packages)):
        yield


def _wrap(test_one_input: Callable[[bytes], None]) -> Callable[[bytes], None]:
    def wrapped(data: bytes) -> None:
        _CTX.reset()
        test_one_input(data)

    return wrapped


def keep_going(test_one_input: Callable[[bytes], None], findings_dir: str) -> Callable[[bytes], None]:
    """Record each failure once per signature and continue fuzzing.

    Each signature gets ``finding-<hash>.json`` holding the shortest input seen so far and a hit
    count (rewritten when a shorter input turns up and at 10, 100, 1000... hits). A file left by
    an earlier restart of the same campaign is merged, not overwritten.
    """
    os.makedirs(findings_dir, exist_ok=True)
    hits: dict[str, int] = {}
    shortest: dict[str, int] = {}
    earlier: dict[str, int] = {}  # hits recorded by earlier restarts of this campaign

    def save(sig: str, rec: dict | None) -> None:
        path = os.path.join(findings_dir, f"finding-{hashlib.sha1(sig.encode()).hexdigest()[:12]}.json")
        old = None
        if os.path.exists(path):
            with open(path) as fh:
                old = json.load(fh)
        if sig not in earlier:
            earlier[sig] = old.get("hits", 0) if old else 0
        out = old if rec is None or (old and old["input_len"] <= rec["input_len"]) else rec
        out["hits"] = earlier[sig] + hits[sig]
        with open(path, "w") as fh:
            json.dump(out, fh, indent=1)

    def wrapped(data: bytes) -> None:
        try:
            test_one_input(data)
        except Exception as exc:  # noqa: BLE001 - every unexpected exception is a finding
            kind, sig, priority = classify(exc)
            n = hits[sig] = hits.get(sig, 0) + 1
            if n == 1:
                print(f"\n*** FINDING [{priority}] {sig}\n", file=sys.stderr, flush=True)
            if n == 1 or len(data) < shortest[sig]:
                shortest[sig] = len(data)
                save(sig, finding_record(exc, data))
            elif n in (10, 100, 1000, 10000, 100000):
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


def _reproduce(test_one_input: Callable[[bytes], None], path: str, as_json: bool) -> None:
    hang = float(os.environ.get("BIOFUZZ_HANG_SECONDS", "0") or 0)
    if hang:
        faulthandler.dump_traceback_later(hang, exit=True)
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


def run(test_one_input: Callable[[bytes], None], about: str | None = None) -> None:
    """Entry point for a harness. See the module docstring for the modes."""
    if not REPLAY and "--reproduce" not in sys.argv and "--finding" not in sys.argv:
        # Also give libFuzzer coverage of the harness's own decisions (which API, mode, shape), so
        # inputs that pick new settings are kept in the corpus even when the target code they reach
        # has few branches (e.g. vectorized numerics).
        try:
            import atheris

            test_one_input = atheris.instrument_func(test_one_input)
        except Exception:  # noqa: BLE001 - instrumentation is an optimization only
            pass
    test_one_input = _wrap(test_one_input)
    if "--reproduce" in sys.argv:
        _reproduce(test_one_input, _arg_after("--reproduce"), as_json=False)
        return
    if "--finding" in sys.argv:
        _reproduce(test_one_input, _arg_after("--finding"), as_json=True)
        return
    findings_dir = os.environ.get("BIOFUZZ_FINDINGS_DIR")
    if findings_dir:
        test_one_input = keep_going(test_one_input, findings_dir)
    if REPLAY:
        files = _files(a for a in sys.argv[1:] if a != "--replay")
        for path in files:
            with open(path, "rb") as fh:
                test_one_input(fh.read())
        print(f"replayed {len(files)} inputs", file=sys.stderr)
        return
    import atheris

    atheris.Setup(sys.argv, test_one_input)
    atheris.Fuzz()


def quiet_rdkit() -> None:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
