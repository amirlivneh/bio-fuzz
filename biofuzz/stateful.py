"""State-machine fuzzing: one input is an initial state and a sequence of operations on it.

Some bugs appear only after several calls on one object or file: a second append, a backed file that
was closed and reopened, an object that an error left half changed. A harness for them describes the
object as a :class:`Machine`::

    from biofuzz import harness, stateful

    class Counter(stateful.Machine):
        def __init__(self, p):                 # draw the initial state
            self.real, self.model = mylib.Counter(), 0
            harness.code("c = mylib.Counter()", imports=["import mylib"])

        @stateful.operation("a")               # one operation, with a code that never changes
        def add(self, p):
            n = p.int(0, 9)
            harness.code(f"c.add({n})")        # the step's line of the reproducer, before the call
            with harness.rejects(strict=True) as r:
                self.real.add(n)
            if not r.ok:
                return stateful.REFUSED        # the model stays as it was, and so must the object
            self.model += n

        def check(self):                       # runs after every operation
            harness.check(self.real.value == self.model, "The counter is wrong", check="value")

    if __name__ == "__main__":
        stateful.run(Counter, about=__doc__)

Rules that keep the rest of bio-fuzz (replay, corpus merge, bisect, issues) working as it is:

* The whole sequence is in one input. State is built in ``__init__`` and thrown away in ``close``,
  so nothing passes from one input to the next, and an input replays the same way in a new process.
* The *model* is an independent reference: plain NumPy, pandas or Python values that each operation
  updates by itself, never by asking the project.
* A refused operation returns :data:`REFUSED` and leaves the model alone, so the check that follows
  finds an object that an error left half changed.

Input format: parts separated by :data:`SEPARATOR`. The first part is the data of the initial state.
Every other part is an operation: one byte that names it (its code), then the data of its arguments.
A part that starts with any other byte does nothing. Mutations therefore keep most of a sequence
intact, the minimizer can drop whole operations (``separator=`` of :func:`biofuzz.harness.run`), and
a new operation does not change what saved inputs mean. Never change or reuse the code of an
operation.
"""

from __future__ import annotations

import random
import traceback
from typing import Any, Callable

from . import harness

SEPARATOR = b"\xfe\xff"

# What an operation can return. None means that it ran.
REFUSED = "refused"  # the project refused it: the model did not change
SKIPPED = "skipped"  # it makes no sense in the current state: nothing was called or recorded


def operation(code: str, blame: str = "") -> Callable:
    """Mark a method of a :class:`Machine` as an operation. ``code`` is one ASCII character.

    A check that fails after the operation names it, and one property broken by two operations is
    filed as two bugs. Give operations that share their code the same ``blame`` ("a write"), so that
    a bug in that code is filed once.
    """
    if len(code) != 1 or not 32 < ord(code) < 127:
        raise ValueError(f"an operation code is one printable ASCII character, not {code!r}")

    def mark(fn: Callable) -> Callable:
        fn._operation_code, fn._blame = code, blame or fn.__name__.replace("_", " ")
        return fn

    return mark


class Machine:
    """An object under test, its reference model, and the operations on both."""

    MAX_STEPS = 12  # operations that run per input; the rest of the input is ignored
    OPERATIONS: dict[int, str] = {}  # code byte -> method name, filled in for each subclass

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        cls.OPERATIONS = {}
        names = dict.fromkeys(n for c in reversed(cls.__mro__) for n in vars(c))
        for name in names:
            code = getattr(getattr(cls, name, None), "_operation_code", None)
            if code is None:
                continue
            if ord(code) in cls.OPERATIONS:
                raise TypeError(f"{cls.__name__}: {name} and {cls.OPERATIONS[ord(code)]} share the code {code!r}")
            cls.OPERATIONS[ord(code)] = name

    def __init__(self, p: harness.Params) -> None:
        """Draw the initial state from ``p``."""

    def check(self) -> None:
        """Compare the object with the model. Runs on the initial state and after every operation."""

    def show(self) -> list[str]:
        """Lines that print the wrong state, for the end of the reproducer."""
        return []

    def close(self) -> None:
        """Release files and undo global settings. Always runs, also after a failure, and after
        an ``__init__`` that did not finish."""


def split(data: bytes) -> tuple[bytes, list[bytes]]:
    """The data of the initial state, and one part per operation."""
    state, *steps = data.split(SEPARATOR)
    return state, steps


def join(state: bytes, steps: list[bytes]) -> bytes:
    return SEPARATOR.join([state, *steps])


def _blame(exc: harness.WrongResult, name: str, outcome: str | None) -> None:
    """Say in a failed check which operation broke the state. It is part of the signature, because
    the same property broken by two operations is two bugs."""
    what = (name.replace("a ", "a refused ", 1) if name.startswith("a ") else f"a refused {name}") if outcome == REFUSED else name
    exc.check = f"{exc.check} after {what}"
    exc.summary = f"{exc.summary} (after {what})"
    exc.args = (exc.summary,)


def _check(m: Machine, name: str, outcome: str | None) -> None:
    """Check the state after the operation ``name``; a failure names the operation."""
    try:
        try:
            m.check()
        except (harness.WrongResult, harness.Hang):
            raise
        except Exception as exc:
            frames = traceback.extract_tb(exc.__traceback__)
            if not any(harness._is_target_frame(f.filename) for f in frames):
                raise  # a mistake in the harness
            # The project fails when the state is only read. That is a broken state, also when the
            # project raises the error on purpose, which would pass for a refused input.
            raise harness.WrongResult(f"The state cannot be read: {type(exc).__name__}: {harness.message_class(exc)}",
                                      check=f"the state can be read ({type(exc).__name__})", expected="a readable state",
                                      got=f"{type(exc).__name__}: {exc}",
                                      why="An ordinary operation leaves an object or a file that no longer works.") from exc
    except harness.WrongResult as exc:
        _blame(exc, name, outcome)
        harness._CTX.code.extend(m.show())
        raise


def test(machine: type[Machine]) -> Callable[[bytes], None]:
    """The ``test_one_input`` of a machine."""

    def test_one_input(data: bytes) -> None:
        first, parts = split(data)
        m = machine.__new__(machine)
        try:
            m.__init__(harness.Params(first))
            _run(m, parts)
        finally:
            m.close()

    return test_one_input


def _run(m: Machine, parts: list[bytes]) -> None:
    ctx = harness._CTX
    _check(m, "creating it", None)
    done, previous = 0, "start"
    for part in parts:
        method = m.OPERATIONS.get(part[0]) if part else None
        if method is None:
            continue
        if done >= m.MAX_STEPS:
            break
        name, blame = method.replace("_", " "), getattr(m, method)._blame
        outcome: str | None = SKIPPED
        n_notes, n_code = len(ctx.notes), len(ctx.code)
        harness.note(f"step {done + 1}", name)  # written first, so that a native crash shows it
        try:
            outcome = "failed"
            outcome = getattr(m, method)(harness.Params(part[1:]))
        except harness.WrongResult:  # a check of the operation itself
            ctx.code.extend(m.show())
            raise
        finally:
            lines = ctx.code[n_code:]
            if outcome == REFUSED and lines and lines[0] != "try:":  # the script goes on after the error
                ctx.code[n_code:] = ["try:", *("    " + line for line in lines), "except Exception as e:", "    print('refused:', e)"]
            if outcome == SKIPPED:
                del ctx.notes[n_notes:]
            else:
                text = name + (" (refused)" if outcome == REFUSED else "")
                ctx.notes[n_notes] = (f"step {done + 1}", text + (": " + "; ".join(lines) if lines else ""))
                ctx.code.insert(n_code, f"# Step {done + 1}: {text}")
        if outcome == SKIPPED:
            continue
        done += 1
        harness.transition(previous, name, outcome)
        previous = name
        _check(m, blame, outcome)


def seeds(machine: type[Machine], count: int = 60, state_bytes: int = 48, step_bytes: int = 16) -> list[bytes]:
    """Starting inputs: each operation alone, then random sequences. The same list every time."""
    rng = random.Random(0)

    def data(n: int) -> bytes:
        return rng.randbytes(n).replace(SEPARATOR, b"\0\0")

    codes = [bytes([c]) for c in machine.OPERATIONS]
    out = [join(data(state_bytes), [c + data(step_bytes)]) for c in codes]
    for _ in range(count):
        chosen = [rng.choice(codes) for _ in range(rng.randint(2, min(8, machine.MAX_STEPS)))]
        out.append(join(data(state_bytes), [c + data(step_bytes) for c in chosen]))
    return out


def run(machine: type[Machine], about: str | None = None, **kw: Any) -> None:
    """Entry point of a stateful harness: :func:`biofuzz.harness.run` for a machine.

    The operations are generated seeds and dictionary words, so libFuzzer inserts whole operations.
    """
    harness.run(test(machine), about=about, seeds=lambda: seeds(machine), separator=SEPARATOR,
                tokens=lambda: [SEPARATOR + bytes([c]) for c in machine.OPERATIONS], **kw)
