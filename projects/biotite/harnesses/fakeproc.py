"""Shared by the Biotite harnesses for wrappers of external programs: programs that live in the harness.

``biotite.application`` starts a program with ``Popen``, hands it files and reads what it wrote. No
program starts here. ``Popen``, ``subprocess.run`` and ``shutil.which`` of
``biotite.application.localapp`` are replaced, so a "program" is a Python function of the harness:
it gets the command line, the bytes on standard input and the working folder, it reads the input
files that the command line names, and it answers with an exit code, standard output and standard
error. The output layout of each stand-in was copied from the real program (ViennaRNA 2.5,
Clustal Omega 1.2, MAFFT 7.5, MUSCLE 3.8, DSSP 4.2, tantan 49, AutoDock Vina 1.2, MMseqs2 15).

A harness installs its programs with ``TOOLS.install`` at the start of each input.
"""

from __future__ import annotations

import atexit
import io
import os
import shutil
import subprocess
import sys
import tempfile
import types

import biotite.application.localapp as _localapp


_OWNER = None


def own_tempdir() -> str:
    """The temporary folder of this process alone.

    A harness that looks for files left behind must not see, or remove, the files of the fuzzing
    process next to it.
    """
    global _OWNER
    if _OWNER != os.getpid():
        _OWNER = os.getpid()
        tempfile.tempdir = tempfile.mkdtemp(prefix="biofuzz-apps-", dir=_SYSTEM_TMP)
        atexit.register(shutil.rmtree, tempfile.tempdir, ignore_errors=True)
    return tempfile.tempdir


_SYSTEM_TMP = tempfile.gettempdir()

class Run:
    """One start of a program."""

    def __init__(self, command, stdin, cwd):
        self.command = [str(c) for c in command]
        self.name = os.path.basename(self.command[0])
        self.stdin = stdin
        self.cwd = cwd

    def after(self, key: str, default=None):
        """The value that follows the option ``key`` on the command line."""
        for i, word in enumerate(self.command[:-1]):
            if word == key:
                return self.command[i + 1]
        return default

    def all_after(self, key: str) -> list[str]:
        return [self.command[i + 1] for i, word in enumerate(self.command[:-1]) if word == key]

    def has(self, key: str) -> bool:
        return key in self.command[1:]

    def __repr__(self):
        text = " ".join(self.command)
        return text if len(text) < 600 else text[:600] + " ..."


class Tools:
    def __init__(self):
        self.reset()

    def reset(self):
        own_tempdir()
        self.programs: dict = {}
        self.versions: dict = {}
        self.runs: list[Run] = []
        self.exit_code = 0  # of the next runs
        self.stderr = b""
        self.never_ends = False  # the program is still running when asked, and a wait with a time limit runs out

    def install(self, name: str, program, version: str | None = None):
        """``program(run) -> stdout bytes`` answers every start of ``name``; ``version`` is what ``--version`` prints."""
        self.programs[name] = program
        self.versions[name] = version

    def which(self, path, *args, **kwargs):
        name = os.path.basename(str(path))
        return f"/opt/stand-in/bin/{name}" if name in self.programs else None

    def version(self, command, **kwargs):
        """Stands in for ``subprocess.run``, which ``LocalApp.version`` calls."""
        text = self.versions.get(os.path.basename(str(command[0])))
        if text is None:  # an old program that does not know the flag: usage on standard error
            return types.SimpleNamespace(stdout="", stderr="unknown option\n", returncode=1)
        return types.SimpleNamespace(stdout=text + "\n", stderr="", returncode=0)

    def execute(self, run: Run):
        self.runs.append(run)
        if self.exit_code:
            return self.exit_code, b"", self.stderr
        return 0, self.programs[run.name](run), self.stderr


TOOLS = Tools()


class _Stdin(io.BytesIO):
    def close(self):  # keep what was written
        self.written = self.getvalue()
        super().close()


class Process:
    """Stands in for ``subprocess.Popen``. The program runs when its end is first asked for."""

    def __init__(self, command, stdin=None, stdout=None, stderr=None, cwd=None, **kwargs):
        self._command, self._cwd = command, cwd
        self.stdin = self._stdin = _Stdin() if stdin is not None else None
        self.returncode = None
        self._out = self._err = b""
        self.killed = False

    def _finish(self):
        if self.returncode is None:
            data = None
            if self._stdin is not None:
                data = self._stdin.written if self._stdin.closed else self._stdin.getvalue()
            self.returncode, self._out, self._err = TOOLS.execute(Run(self._command, data, self._cwd))

    def communicate(self, input=None, timeout=None):
        if self.killed:
            return b"", b""
        if TOOLS.never_ends and timeout is not None:
            raise subprocess.TimeoutExpired(self._command, timeout)
        self._finish()
        return self._out, self._err

    def poll(self):
        if self.killed:
            return self.returncode
        if TOOLS.never_ends:
            return None
        self._finish()
        return self.returncode

    def wait(self, timeout=None):
        self.communicate(timeout=timeout)
        return self.returncode

    def kill(self):
        if self.returncode is None:
            self.killed, self.returncode = True, -9

    terminate = kill


_localapp.Popen = Process
_localapp.subprocess = types.SimpleNamespace(run=TOOLS.version, SubprocessError=subprocess.SubprocessError, TimeoutExpired=subprocess.TimeoutExpired)
_localapp.shutil = types.SimpleNamespace(which=TOOLS.which)
assert "biotite.application.localapp" in sys.modules


def read_fasta(text: str) -> list[tuple[str, str]]:
    """(header, sequence) pairs of FASTA text, read without Biotite."""
    out: list[list[str]] = []
    for line in text.splitlines():
        if line.startswith(">"):
            out.append([line[1:].strip(), ""])
        elif line.strip() and out:
            out[-1][1] += line.strip()
    return [(h, s) for h, s in out]


def fasta(entries, width: int = 60) -> str:
    lines = []
    for header, sequence in entries:
        lines.append(f">{header}")
        lines.extend(sequence[i:i + width] for i in range(0, len(sequence), width))
    return "\n".join(lines) + "\n"
