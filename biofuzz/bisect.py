"""Find the upstream commit that introduced each open issue's bug.

The saved input of an issue is replayed on older commits of the project. Only the project's source
changes from one replay to the next: Python, every dependency, the harness and the input stay the same.
So when one commit fails and its parent does not, that commit is the cause, not a dependency.

How one commit can answer (:class:`Judge`):

* ``fails``: the same bug (:func:`same_bug`);
* ``passes``: the harness reached the same check and it held;
* ``refuses``: the call is not possible yet: a function or parameter does not exist, or the project
  rejects the input. The bug came with the code that accepts it;
* ``differs``: the input fails, but in another way, which may hide the bug;
* ``unknown``: this commit does not run with these dependencies.

The search doubles its distance from the development branch until a commit does not fail, then halves
the gap down to two neighbouring commits. A merge commit is resolved further, to the commit on the merged
branch. Both neighbours are replayed twice more; answers that change mean no commit is named. If commits
that cannot answer lie between the two, the issue lists the range and does not guess.

If no commit passes, the project may still not be at fault. The development branch is then replayed with
older dependencies. If that passes, the search runs over dependency versions and names the release that
broke it. It first finds the day on which the set of releases starts to fail, then the package.

Old commits often do not run with today's Python and dependencies. The search then goes on from the
oldest commit that failed, with the Python and the dependencies of that commit's time (:class:`Eras`).
That commit must fail there too, and the environment is again the same for every commit it is used on.

The result is written once into the issue (*Introduced by*), and kept until the saved input changes or
the issue is reopened.
"""

from __future__ import annotations

import ast
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import issues, links, readiness, shim
from .project import Project

METHOD = 3  # raise it to search again for every issue
FAILS, PASSES, REFUSES, DIFFERS, UNKNOWN = "fails", "passes", "refuses", "differs", "unknown"
# Never compile these; small pure-Python packages may be built from source, since old ones have no wheel.
WHEELS = [x for n in ("numpy", "scipy", "pandas", "h5py", "numcodecs", "matplotlib", "scikit-learn", "scikit-image", "scikit-misc",
                      "numba", "llvmlite", "torch", "torchvision", "pillow", "rdkit", "itk", "igraph", "leidenalg", "statsmodels",
                      "pyarrow", "cuik-molmaker-pin", "atheris") for x in ("--only-binary", n)]
CONFIRM = 2  # extra replays of each of the two neighbouring commits
NATIVE_SUFFIXES = (".c", ".h", ".pyx", ".pxd", ".cpp", ".hpp", ".rs")
NATIVE_KINDS = ("native crash", "hang", "out of memory")


@dataclass
class Answer:
    state: str
    why: str = ""
    kind: str = ""  # of a refusal: "absent" (no such function), "parameter", "call" (some other API) or "rejected"


# --------------------------------------------------------------------------- the source at a commit


class History:
    """The project's git history, and its source at any commit, ready to import."""

    def __init__(self, project: Project, root: Path, python: Path, log=print):
        self.project, self.root, self.python, self.log = project, root.resolve(), python, log
        self.git_dir = self.root / "repo.git"
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.git_dir.exists():
            subprocess.run(["git", "clone", "--quiet", "--bare", project.repo, str(self.git_dir)], check=True)

    def git(self, *args: str, check: bool = True) -> str:
        return subprocess.run(["git", "--git-dir", str(self.git_dir), *args], check=check, capture_output=True,
                              text=True, errors="replace").stdout

    @property
    def paths(self) -> list[str]:
        """Where the package's source is, or was before a move to ``src/``, and the source of its native code."""
        return [p for pkg in self.project.packages for p in (pkg, f"src/{pkg}")] + self.project.native_sources

    def commits(self, tip: str, base: str = "") -> list[str]:
        """First-parent commits up to ``tip`` that change the package, oldest first."""
        spec = [f"{base}..{tip}"] if base else [tip]
        return self.git("rev-list", "--first-parent", "--reverse", *spec, "--", *self.paths).split()

    def parents(self, commit: str) -> list[str]:
        return self.git("rev-list", "--parents", "-n", "1", commit).split()[1:]

    def merge_base(self, a: str, b: str) -> str:
        return self.git("merge-base", a, b, check=False).strip()

    def info(self, commit: str) -> dict:
        date, subject = self.git("show", "-s", "--format=%cs%x00%s", commit).rstrip("\n").split("\0", 1)
        return {"commit": commit, "date": date, "subject": subject}

    def first_release(self, commit: str) -> str:
        """The first release tag that contains the commit, or ""."""
        tags = self.git("for-each-ref", "--sort=creatordate", "--format=%(refname:short)", "--contains", commit, "refs/tags",
                        check=False).split()
        return next((t for t in tags if re.search(r"\d$", t) and not re.search(r"\d(a|b|rc|dev|\.dev|-?alpha|-?beta)\.?\d*$", t)), "")

    def _subdir(self, commit: str) -> str:
        first = self.project.packages[0]
        return "src" if self.git("ls-tree", commit, f"src/{first}", check=False).strip() else ""

    def tree(self, commit: str) -> str:
        """Identifies the package's source, so commits with equal source are replayed once."""
        return hashlib.sha1(self.git("ls-tree", commit, *self.paths, check=False).encode()).hexdigest()

    def asks_for(self, commit: str, name: str) -> bool:
        """True when the project lists the package ``name`` as a requirement at this commit."""
        spelled = re.compile(rf"(?<![\w.-]){re.sub(r'[-_.]+', '[-_.]', name)}(?![\w.-])", re.I)
        files = [f for f in self.git("ls-tree", "--name-only", commit, check=False).splitlines()
                 if re.fullmatch(r"setup\.(py|cfg)|pyproject\.toml|.*requirements.*\.txt", f)]
        return any(spelled.search(self.git("show", f"{commit}:{f}", check=False)) for f in files)

    def python_files(self, commit: str) -> dict[str, str]:
        """{path: text} of the package's Python files at a commit, without its tests."""
        names = [f for f in self.git("ls-tree", "-r", "--name-only", commit, "--", *self.paths, check=False).splitlines()
                 if f.endswith(".py") and "test" not in f.lower()]
        return {f: self.git("show", f"{commit}:{f}", check=False) for f in names}

    def source(self, commit: str, python: Path | None = None) -> Path | None:
        """A directory to put on PYTHONPATH that holds the package at ``commit``; None if it cannot be built."""
        python = python or self.python
        key = self.tree(commit)
        if self.project.build_native:  # compiled modules fit one environment only
            key += "-" + hashlib.sha1(str(python).encode()).hexdigest()[:8]
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            dest = self.root / "source" / key
            if not (dest / "ok").exists() and not (dest / "failed").exists():
                shutil.rmtree(dest, ignore_errors=True)
                dest.mkdir(parents=True)
                sub = self._subdir(commit)
                have = [p for p in self.project.packages
                        if self.git("ls-tree", commit, f"{sub}/{p}" if sub else p, check=False).strip()]
                ok = bool(have) and self._export(commit, dest, [f"{sub}/{p}" if sub else p for p in have])
                if ok and sub:
                    for p in have:
                        (dest / sub / p).rename(dest / p)
                    shutil.rmtree(dest / sub)
                ok = ok and self._add_native(commit, dest, python)
                self._add_metadata(commit, dest)
                (dest / ("ok" if ok else "failed")).write_text(commit)
            return dest if (dest / "ok").exists() else None

    def _add_metadata(self, commit: str, dest: Path) -> None:
        """Packages ask importlib.metadata for their own version; answer with the last release before the commit."""
        tag = re.search(r"\d+(\.\d+)+", self.git("describe", "--tags", "--abbrev=0", commit, check=False))
        name, version = self.project.name, tag.group(0) if tag else "0.0.1"
        info = dest / f"{name}-{version}.dist-info"
        info.mkdir(exist_ok=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        package = dest / self.project.packages[0]
        init = package / "__init__.py"
        module = "version" if init.exists() and re.search(r"^from \.version import", init.read_text(errors="replace"), re.M) else "_version"
        generated = package / f"{module}.py"  # written by a build, so not in git
        if generated.parent.is_dir() and not generated.exists():
            generated.write_text(f"__version__ = version = {version!r}\n__version_tuple__ = version_tuple = "
                                 f"{tuple(int(x) for x in version.split('.'))}\n")

    def defaults(self, source: Path) -> str:
        """Path of the table of default arguments of a source tree, see biofuzz.shim.defaults_table."""
        path = source / "defaults.json"
        with self._guard:
            if not path.exists():
                path.write_text(json.dumps(shim.defaults_table(source, self.project.packages)))
        return str(path)

    def upstream(self, dev: str) -> Path:
        """Test data that some harnesses read: always the development branch's."""
        path = self.root / "upstream"
        if not path.exists():
            path.mkdir()
            self._export(dev, path, ["."])
        return path

    def _export(self, commit: str, dest: Path, paths: list[str]) -> bool:
        cmd = 'git --git-dir "$1" archive "$2" -- "${@:4}" | tar -x -C "$3"'
        res = subprocess.run(["bash", "-o", "pipefail", "-c", cmd, "_", str(self.git_dir), commit, str(dest), *paths],
                             capture_output=True, text=True)
        return res.returncode == 0

    def _add_native(self, commit: str, dest: Path, python: Path) -> bool:
        """Compile extension modules once per version of their source (``build_native`` in project.yaml)."""
        build = self.project.build_native
        if not build:
            return True
        native = [ln for ln in self.git("ls-tree", "-r", commit, "--", *self.paths, "setup.py").splitlines()
                  if ln.endswith((*NATIVE_SUFFIXES, *self.project.native_sources))]
        key = hashlib.sha1("\n".join([str(python), *native]).encode()).hexdigest()
        with self._guard:
            lock = self._locks.setdefault("native-" + key, threading.Lock())
        with lock:
            cache = self.root / "native" / key
            if not cache.exists():
                cache.mkdir(parents=True)
                with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                    self._export(commit, Path(tmp), ["."])
                    env = dict(os.environ, PATH=f"{python.parent}{os.pathsep}{os.environ.get('PATH', '')}",
                               PROJECT_DIR=str(self.project.path))
                    res = subprocess.run(["bash", "-ec", build], cwd=tmp, env=env, capture_output=True, text=True,
                                         errors="replace", stdin=subprocess.DEVNULL)
                    if res.returncode != 0:
                        self.log(f"{commit[:10]}: the extension modules do not build: {(res.stderr or res.stdout)[-300:]}")
                        (cache / "failed").write_text(commit)
                    else:
                        for so in Path(tmp).rglob("*.so"):
                            to = cache / so.relative_to(tmp)
                            to.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(so, to)
            if (cache / "failed").exists():
                return False
        for so in cache.rglob("*.so"):
            to = dest / re.sub(r"^src/", "", str(so.relative_to(cache)))  # as in source()
            if to.parent.is_dir():
                shutil.copy2(so, to)
        return True


# --------------------------------------------------------------------------- one replay


def same_bug(signature: str, got: str) -> bool:
    """True for the same failure, also when its function was renamed or moved to another file since."""
    if not got:
        return False
    if got == signature or signature.startswith(got + ":") or got.startswith(signature + ":"):
        return True
    if signature.startswith(NATIVE_KINDS):
        return got.startswith(NATIVE_KINDS)
    crash = re.compile(r"^(\w+) in ([^\s:]+):([^\s:]+): (.+)$")
    a, b = crash.match(signature), crash.match(got)
    return bool(a and b and a.group(1) == b.group(1) and a.group(4) == b.group(4)
                and not b.group(2).startswith("harnesses/"))


_NO_SUCH_CALL = re.compile(r"unexpected keyword argument|positional arguments? but|missing \d+ required|"
                           r"has no attribute|cannot import name|No module named|unrecognized arguments|invalid choice")
_NO_SUCH_FORMAT = re.compile(r"^(Unknown format '[^']+')")


def judge(signature: str, result: dict, log: dict, reference: dict | None) -> Answer:
    """What one replay says about the issue. ``reference`` is the log of the replay on the development branch."""
    if log.get("absent"):
        item = log["absent"][-1]
        name = item["name"]
        if item["why"] != "does not exist":
            return Answer(UNKNOWN, f"`{name}` does not import: {item['why']}"[:300])
        if item["defined"]:
            return Answer(UNKNOWN, f"`{name}` is defined in {item['defined'][0]}, which does not import")
        return Answer(REFUSES, f"`{name}` does not exist", "absent")
    if result["status"] == "untestable":
        return Answer(UNKNOWN, result.get("why", ""))
    if result["status"] == "fails":
        finding = result["finding"]
        got = finding.get("signature", "")
        if same_bug(signature, got):
            return Answer(FAILS)
        if got == "hang":
            return Answer(UNKNOWN, "the replay runs out of time")
        message = harness_line(finding)
        if shim.PYTHON_2_NAMES.search(message):
            return Answer(UNKNOWN, message)
        if shim.NO_PARAMETER.search(message):
            return Answer(REFUSES, message, "parameter")
        if (" in harnesses/" in got or re.search(r"module '?\S+ has no attribute", message)) and _NO_SUCH_CALL.search(message):
            return Answer(REFUSES, message, "call")
        return Answer(DIFFERS, got[:300])
    before = {(r["error"], r["class"]) for r in (reference or {}).get("rejected", [])}
    new = [r for r in log.get("rejected", []) if (r["error"], r["class"]) not in before]
    if new:
        r = new[0]
        if shim.NO_PARAMETER.search(r["message"]):
            return Answer(REFUSES, r["message"], "parameter")
        if shim.PYTHON_2_NAMES.search(r["message"]):
            return Answer(UNKNOWN, f"{r['error']}: {r['message']}"[:300])
        if m := _NO_SUCH_FORMAT.search(r["message"]):
            return Answer(REFUSES, f"{r['error']}: {m.group(1)}", "call")
        absent = r["in_harness"] and _NO_SUCH_CALL.search(r["message"])
        return Answer(REFUSES, f"{r['error']}: {r['message']}".splitlines()[0][:300], "call" if absent else "rejected")
    # The checks that ran before the failure must have run here too: the harness did not stop early. The
    # failing check itself may be missing, because some harnesses call it only when something is wrong.
    earlier, done = (reference or {}).get("checks", []), set(log.get("checks", []))
    if earlier and earlier[-1] not in done and any(c not in done for c in earlier[:-1]):
        return Answer(UNKNOWN, "the replay ends before the check")
    return Answer(PASSES)


def harness_line(finding: dict) -> str:
    return f"{finding.get('exception') or ''}: {finding.get('message') or ''}".strip(": ").splitlines()[0][:300] \
        if (finding.get("exception") or finding.get("message")) else finding.get("signature", "")


class Judge:
    """Replays one issue's input on any commit, remembering the answers."""

    def __init__(self, history: History, python: Path, target: str, signature: str, data: bytes, upstream: str = "",
                 deadline: float = float("inf")):
        self.history, self.python, self.target = history, python, target
        self.project = history.project  # its harnesses; biofuzz.fixed also takes those of an older bio-fuzz
        self.signature, self.data, self.upstream, self.deadline = signature, data, upstream, deadline
        self.reference: dict | None = None
        self.defaults = ""  # the development branch's default arguments, see biofuzz.shim
        key = hashlib.sha1(f"{target}|{signature}|".encode() + data).hexdigest()[:16]
        self.constants = history.root / "constants" / f"{key}.json"  # the lists that the first replay saves
        self.constants.parent.mkdir(exist_ok=True)
        self.install = None  # installs a module that a commit asks for, see Eras.install
        self.seen: dict[str, Answer] = {}
        self.replays = 0

    def replay(self, commit: str, python: Path | None = None) -> Answer:
        if time.time() > self.deadline:
            raise OutOfTime
        python = python or self.python
        source = self.history.source(commit, python if python.parent.parent.parent.name == "eras" else None)
        if source is None:
            return Answer(UNKNOWN, "the package does not exist or does not build at this commit")
        self.replays += 1
        if self.reference is None:  # the first replay is of the development branch, and saves its lists
            self.constants.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory(prefix="biofuzz-bisect-") as tmp:
            out = Path(tmp) / "log.json"
            path = os.pathsep.join([str(source), str(Path(__file__).resolve().parent.parent)])  # and bio-fuzz itself
            env = {"BIOFUZZ_SOURCE": str(source), "PYTHONPATH": path, "TMPDIR": tmp,
                   "PYTHONSAFEPATH": "1", "BIOFUZZ_UPSTREAM": self.upstream, "BIOFUZZ_DEFAULTS": self.defaults,
                   "BIOFUZZ_CONSTANTS": str(self.constants),
                   "BIOFUZZ_OLD_NAMES": json.dumps(self.history.project.renamed_parameters)}
            result = readiness.replay(python, self.project, self.target, self.data,
                                      runner=["-m", "biofuzz.shim", str(out)], extra_env=env,
                                      patient=not self.signature.startswith("hang"))
            try:
                log = json.loads(out.read_text())
            except (OSError, ValueError):  # a hang, a native crash or too much memory ends the process at once
                log = {}
        if log.get("root") and Path(log["root"]).resolve() != source:
            return Answer(UNKNOWN, f"another copy of the package was imported ({log['root']})")
        if self.reference is None:
            self.reference, self.defaults = log, self.history.defaults(source)
        result = judge(self.signature, result, log, self.reference)
        result.why = re.sub(r" at 0x[0-9a-f]+", "", result.why.replace(f"{source}/", ""))
        return result

    def __call__(self, commit: str) -> Answer:
        key = self.history.tree(commit)
        if key not in self.seen:
            self.seen[key] = self.replay(commit)
            for _ in range(5):  # each replay names one missing module
                missing = re.search(r"No module named '([\w.]+)'", self.seen[key].why)
                if not (self.install and self.seen[key].state == UNKNOWN and missing and self.install(commit, missing.group(1))):
                    break
                self.seen[key] = self.replay(commit)
        return self.seen[key]


class OutOfTime(Exception):
    pass


class BehaviorJudge(Judge):
    """For a value that changed since the latest release: "fails" means the development branch's value."""

    def __init__(self, *a, release: str, dev: str, **kw):
        super().__init__(*a, **kw)
        self.records: dict[str, dict | None] = {}
        self.old, self.new = self.record(release), self.record(dev)

    def record(self, commit: str) -> dict | None:
        source = self.history.source(commit)
        if source is None:
            return None
        self.replays += 1
        seconds = int(self.history.project.option(self.target, "timeout", 25)) * 3 + 120
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "input.bin").write_bytes(self.data)
            found = readiness.digest(self.python, self.history.project, self.target, Path(tmp), seconds,
                                     extra_env={"PYTHONPATH": str(source), "BIOFUZZ_UPSTREAM": self.upstream})
        return next(iter(found.values())) if found else None

    def replay(self, commit: str, python: Path | None = None) -> Answer:
        if time.time() > self.deadline:
            raise OutOfTime
        rec = self.record(commit)
        if rec is None or self.old is None or self.new is None:
            return Answer(UNKNOWN, "the harness does not run on this version")
        if readiness._first_difference(self.new, rec) is None:
            return Answer(FAILS)
        if readiness._first_difference(self.old, rec) is None:
            return Answer(PASSES)
        return Answer(DIFFERS, "returns a third value, neither the release's nor today's")


# --------------------------------------------------------------------------- the search


@dataclass
class Result:
    """``status``: found, range, origin (refused before), masked (failed in another way before), oldest
    (cannot look further back), dependency, unstable, no-failure."""

    status: str
    commit: str = ""  # the first commit that fails
    before: str = ""  # its neighbour
    why: str = ""
    kind: str = ""
    candidates: list[str] = field(default_factory=list)
    merge: str = ""  # the merge commit that brought ``commit`` into the branch
    package: str = ""
    good_version: str = ""
    bad_version: str = ""
    old_deps: str = ""  # also fails with the dependencies of this date
    setting: str = ""  # the environment the answer comes from, "" for today's
    proven: bool = True  # for "absent": the commit really added the code with the bug
    replays: int = 0


def edge(answer, commits: list[str]) -> tuple[int, int, int]:
    """(g, u, f) for a list whose last commit fails.

    ``f`` is the first failing commit after a commit that does not fail, ``u`` = f - 1 (or -1) and
    ``g`` is the newest commit before ``f`` that passes or refuses (-1 if none). ``g == u`` is a precise
    answer; the commits between them are unknown.
    """
    fails = lambda i: answer(commits[i]).state == FAILS  # noqa: E731
    solid = lambda i: answer(commits[i]).state in (PASSES, REFUSES)  # noqa: E731
    f, step, lo = len(commits) - 1, 1, -1
    while f - step >= 0:  # look near the development branch first: the newest change is the one that matters
        if fails(f - step):
            f, step = f - step, step * 4
        else:
            lo = f - step
            break
    else:
        lo = -1
    g = lo if lo >= 0 and solid(lo) else -1
    while True:
        while f - lo > 1:
            mid = (lo + f) // 2
            if fails(mid):
                f = mid
            else:
                lo = mid
                if solid(mid):
                    g = mid
        if lo < 0 or g == lo:
            return g, lo, f
        # commits[lo] is unknown: find the newest commit below it that answers
        top, low, jump = lo, g, 1
        probe = top
        while low < 0 and probe >= 0:  # no answer known below yet: step back, further each time
            state = answer(commits[probe]).state
            if state == FAILS:
                break
            if state not in (UNKNOWN, DIFFERS):
                low = probe
                break
            top, probe, jump = probe, max(0, probe - jump) if probe > 0 else -1, jump * 2
        else:
            if low < 0:
                probe = -1
        if probe >= 0 and low < 0:  # an older failing commit: the unknown stretch hides nothing, go on below it
            f, lo, g = probe, -1, -1
            continue
        if low < 0:
            return -1, lo, f
        again = False
        while top - low > 1:
            mid = (top + low) // 2
            state = answer(commits[mid]).state
            if state in (UNKNOWN, DIFFERS):
                top = mid
            elif state == FAILS:
                f, lo, g, again = mid, low, low, True
                break
            else:
                low = mid
        if again:
            continue
        return low, lo, f


def search(history, answer: Judge, dev: str, base: str = "") -> Result:
    """The commit that introduced the failure, on the project's own history (after ``base``, if given)."""
    first = answer(dev)
    if first.state != FAILS:
        return Result("no-failure", why=first.why, kind=first.state)
    commits, merge, base = [base, *history.commits(dev, base)] if base else history.commits(dev), "", ""
    if not commits:
        return Result("oldest", dev, why="the history has no commit that changes the package")
    if history.tree(commits[-1]) != history.tree(dev):
        commits.append(dev)
    while True:
        g, u, f = edge(answer, commits)
        bad = commits[f]
        before = commits[u] if u >= 0 else base
        if not (g == u and before):
            break
        # precise so far; if this is a merge, go down into the branch it merged
        parents = history.parents(bad)
        if len(parents) != 2 or answer(parents[1]).state != FAILS:
            break
        fork = history.merge_base(*parents)
        inner = history.commits(parents[1], fork)
        if not fork or not inner:
            break
        if answer(fork).state == FAILS:
            break
        commits, merge, base = [fork, *inner], merge or bad, fork
        continue
    if g < 0 and u < 0 and not base:
        return Result("oldest", bad, kind="root")
    last = answer(commits[u]) if u >= 0 else Answer(UNKNOWN)
    if last.state == DIFFERS:
        passed = commits[g] if g >= 0 and answer(commits[g]).state == PASSES else ""
        return Result("masked", bad, commits[u], why=last.why, merge=merge, candidates=[passed] if passed else [])
    if g < 0:
        return Result("oldest", bad, commits[u], why=last.why, merge=merge)
    good = answer(commits[g])
    if g != u:
        return Result("range", bad, commits[g], why=answer(commits[u]).why, kind=good.state,
                      candidates=commits[g + 1:f + 1], merge=merge)
    if any(answer.replay(bad).state != FAILS or answer.replay(before).state != good.state for _ in range(CONFIRM)):
        return Result("unstable", bad, before)
    if good.state == REFUSES:
        return Result("origin", bad, before, why=good.why, kind=good.kind, merge=merge)
    return Result("found", bad, before, merge=merge)


# --------------------------------------------------------------------------- dependencies


class Dependencies:
    """The development branch's dependencies: today's, and those of an earlier date."""

    AGES = (720, 540, 365, 270, 180, 90)  # days; the oldest that installs and runs is used

    def __init__(self, history: History, python: Path, dev: str, root: Path, log=print):
        self.history, self.python, self.dev, self.root, self.log = history, python, dev, root.resolve(), log
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._old: dict[str, tuple[Path, dict] | None] = {}
        self._first: dict[str, str] = {}
        self.today = self._freeze()
        self.names = [n for n in self.today if n not in self._own() and not n.startswith(("nvidia", "cuda", "triton"))]
        if not any(re.match(r"torch\b", ln) for ln in self._requirements(all_names=False)):  # PyTorch is large and not used
            self.names = [n for n in self.names if not n.startswith("torch")]

    def _own(self) -> set[str]:
        return {self.history.project.name, "biofuzz", "atheris", "coverage", "pyyaml", "pip", "uv", "setuptools", "wheel"}

    def _freeze(self) -> dict[str, str]:
        out = subprocess.run([str(self.python), "-m", "pip", "list", "--format=json"], capture_output=True, text=True, check=True)
        return {re.sub(r"[-_.]+", "-", d["name"]).lower(): d["version"] for d in json.loads(out.stdout)}

    def _requirements(self, all_names: bool = True) -> list[str]:
        """What the project asks for, and the other packages project.yaml installs next to it."""
        code = ("import importlib.metadata as m, sys\n"
                "try: print('\\n'.join(m.requires(sys.argv[1]) or []))\nexcept m.PackageNotFoundError: pass")
        out = subprocess.run([str(self.python), "-c", code, self.history.project.name], capture_output=True, text=True).stdout
        need = [ln for ln in out.splitlines() if "extra ==" not in ln]
        return need + (self.names if all_names else [])

    def _resolve(self, cutoff: str, requirements: list[str] | None = None) -> dict[str, str] | None:
        held: list[str] = []  # packages that must be newer than the date: they stay at today's version
        while True:
            extra = [x for n in held for x in ("--exclude-newer-package", f"{n}={datetime.date.today()}")]
            pinned = [f"{n}=={self.today[n].split('+')[0]}" for n in held if n in self.names]
            res = compile_pins(self.python, [*(requirements or self._requirements()), *pinned], cutoff, extra)
            if res.returncode == 0:
                break
            blocked = [n for pattern in (r"`([\w.-]+)` was filtered by `exclude-newer`", r"Wheels are required for `([\w.-]+)`")
                       for n in re.findall(pattern, res.stderr) if n not in held]
            if not blocked and requirements:  # any version will do: leave out what has none for this Python
                bad = [n for n in requirements if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", res.stderr)]
                if bad:
                    requirements = [n for n in requirements if n != bad[-1]]
                    continue
            if not blocked:
                self.log(f"dependencies of {cutoff}: {res.stderr.strip()[-300:]}")
                return None
            held += blocked[:1]
        pins = dict(re.findall(r"^([A-Za-z0-9_.-]+)==([^\s;]+)", res.stdout, re.MULTILINE))
        pins = {re.sub(r"[-_.]+", "-", k).lower(): v for k, v in pins.items()}
        return {k: v for k, v in pins.items() if k not in self._own() and not k.startswith(("nvidia", "cuda", "triton"))}

    def layer(self, pins: dict[str, str]) -> Path | None:
        """A python that sees today's environment with ``pins`` on top."""
        pins = {k: v for k, v in pins.items() if self.today.get(k, "").split("+")[0] != v.split("+")[0]}
        if not pins:
            return self.python
        key = hashlib.sha1(json.dumps(sorted(pins.items())).encode()).hexdigest()[:16]
        env_dir = self.root / key
        python = env_dir / "bin" / "python"
        with self._lock:
            if (env_dir / "ok").exists():
                return python
            if (env_dir / "failed").exists():
                return None
            readiness.child_env(self.python, env_dir)
            torch = [f"{k}=={v}" for k, v in pins.items() if k in ("torch", "torchvision")]
            rest = [f"{k}=={v}" for k, v in pins.items() if k not in ("torch", "torchvision")]
            ok = True
            for wanted, index in ((rest, []), (torch, ["--index-url", "https://download.pytorch.org/whl/cpu"])):
                while wanted and ok:
                    res = subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--quiet", "--python", str(python),
                                          "--no-deps", "--reinstall", *WHEELS, *index, *wanted], capture_output=True, text=True)
                    if res.returncode == 0:
                        break
                    broken = re.search(r"Failed to [a-z ]+ `([\w.-]+)==", res.stderr)
                    kept = [w for w in wanted if not broken or w.split("==")[0] != broken.group(1)]
                    ok = len(kept) < len(wanted)  # a damaged release: today's version stays
                    wanted = kept
                    if not ok:
                        self.log(f"dependencies do not install: {res.stderr.strip()[-300:]}")
            (env_dir / ("ok" if ok else "failed")).write_text(json.dumps(pins))
            return python if ok else None

    def old(self, judge: Judge) -> tuple[Answer, dict[str, str], str] | None:
        """The answer of the development branch with the oldest dependencies that run this target."""
        for age in self.AGES:
            cutoff = str(datetime.date.today() - datetime.timedelta(days=age))
            if cutoff not in self._old:
                pins = self._resolve(cutoff)
                python = self.layer(pins) if pins else None
                self._old[cutoff] = (python, pins) if python else None
            if self._old[cutoff] is None:
                continue
            python, pins = self._old[cutoff]
            answer = judge.replay(self.dev, python)
            if answer.state != UNKNOWN:
                return answer, pins, cutoff
        return None

    def blame(self, judge: Judge, commit: str = "", cutoff: str = "", names: list[str] | None = None) -> Result | None:
        """The dependency release that broke the development branch, or None if no dependency did.

        A result with status "oldest" and a ``why`` says how old the dependencies were that still fail.
        With ``commit``, an old commit is tested instead, with the releases of ``names`` before ``cutoff``.
        The oldest commit that fails can take older dependencies than the development branch accepts.
        """
        if commit:
            pins = self._resolve(cutoff, self.known(names or [], cutoff))
            python = self.layer(pins) if pins else None
            found = (judge.replay(commit, python), pins, cutoff) if python else None
        else:
            commit, found = self.dev, self.old(judge)
        if found is None:
            return None
        answer, old_pins, old_date = found
        if answer.state != PASSES:
            return Result("oldest", why=old_date) if answer.state == FAILS else None

        # First the day: all releases up to one day pass, one day later they fail.
        def on(day: datetime.date) -> tuple[str, dict[str, str]]:
            pins = self._resolve(str(day), self.known(names, str(day)) if names else None)
            python = self.layer(pins) if pins else None
            return (judge.replay(commit, python).state if python else UNKNOWN), pins or {}

        good, bad = datetime.date.fromisoformat(old_date), datetime.date.today()
        good_pins, bad_pins = old_pins, dict(self.today)
        while (bad - good).days > 1:
            span = (bad - good).days
            for part in (0.5, 0.25, 0.75, 0.1, 0.9):  # some days have no set of releases that runs
                day = good + datetime.timedelta(days=min(span - 1, max(1, round(span * part))))
                state, pins = on(day)
                if state in (PASSES, FAILS):
                    break
            else:
                break
            if state == PASSES:
                good, good_pins = day, pins
            else:
                bad, bad_pins = day, pins

        # Then the package: move the packages that changed between the two days one after the other.
        def version(pins: dict[str, str], name: str) -> str:
            return pins.get(name, self.today.get(name, "")).split("+")[0]

        changed = sorted(n for n in {*good_pins, *bad_pins} if n not in self._own() and version(good_pins, n) != version(bad_pins, n))

        def moved(count: int) -> str:
            pins = {n: version(bad_pins if n in changed[:count] else good_pins, n) for n in {*good_pins, *bad_pins} - self._own()}
            python = self.layer({n: v for n, v in pins.items() if v})
            return judge.replay(commit, python).state if python else UNKNOWN

        lo, hi = 0, len(changed)  # lo passes, hi fails
        while hi - lo > 1:
            mid = (lo + hi) // 2
            state = moved(mid)
            if state not in (PASSES, FAILS):
                break
            lo, hi = (mid, hi) if state == PASSES else (lo, mid)
        if hi - lo == 1:
            name = changed[lo]
            if any(moved(lo) != PASSES or moved(hi) != FAILS for _ in range(CONFIRM)):
                return None  # not this package: the input does not give the same answer every time
            return Result("dependency", commit, package=name, good_version=version(good_pins, name) or "(not installed)",
                          bad_version=version(bad_pins, name), why=str(good))
        return Result("dependency", commit, why=str(good), before=str(bad), candidates=[
            f"{n} {version(good_pins, n) or '(none)'} -> {version(bad_pins, n) or '(none)'}" for n in changed[lo:hi]])

    def known(self, names: list[str], cutoff: str) -> list[str]:
        """The names that had a release before the date."""
        return [n for n in names if self._first_upload(n) < cutoff]

    def _first_upload(self, name: str) -> str:
        if name not in self._first:
            try:
                with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=30) as res:
                    files = [f for fs in json.load(res)["releases"].values() for f in fs]
                self._first[name] = min((f["upload_time"][:10] for f in files), default="9999")
            except Exception:  # noqa: BLE001 - not on PyPI
                self._first[name] = "9999"
        return self._first[name]


def compile_pins(python: Path, requirements: list[str], cutoff: str, extra: list[str] = []) -> subprocess.CompletedProcess:
    """Resolve requirements with only the releases that existed on a date."""
    return subprocess.run([sys.executable, "-m", "uv", "pip", "compile", "-", "--quiet", "--no-header", "--no-annotate",
                           "--python", str(python), "--exclude-newer", cutoff, *WHEELS, "--prerelease", "explicit",
                           "--default-index", "https://pypi.org/simple", *extra],
                          input="\n".join(requirements), capture_output=True, text=True)


class Eras:
    """Environments with the Python and the dependencies of an earlier time, to run old commits."""

    PYTHONS = (("2025-07-01", "3.13"), ("2024-07-01", "3.12"), ("2023-07-01", "3.11"), ("", "3.10"))  # bio-fuzz needs 3.10

    def __init__(self, deps: Dependencies, root: Path, log=print):
        self.deps, self.root, self.log = deps, root.resolve() / "eras", log
        self._lock = threading.Lock()
        self._top: list[str] | None = None
        self._added: set[tuple[Path, str]] = set()

    def _wanted(self) -> list[str]:
        """The project's direct dependencies, and what project.yaml installs next to it."""
        if self._top is None:
            code = ("import importlib.metadata as m, json, re, sys\n"
                    "n = lambda s: re.sub(r'[-_.]+', '-', re.match(r'[\\w.-]+', s).group(0)).lower()\n"
                    "print(json.dumps({n(d.metadata['Name']): [n(r) for r in d.requires or []\n"
                    "    if 'extra ==' not in r or d.metadata['Name'].lower() == sys.argv[1]] for d in m.distributions()}))")
            out = subprocess.run([str(self.deps.python), "-c", code, self.deps.history.project.name], capture_output=True, text=True, check=True).stdout
            requires = json.loads(out)
            own = self.deps.history.project.name
            needed = {r for name, rs in requires.items() if name != own for r in rs}
            top = {n for n in self.deps.names if n not in needed or n in requires.get(own, [])}
            # Old code imports these without asking for them: Python came with setuptools (distutils) then.
            self._top = sorted(top | {"pyyaml", "setuptools"})
        return self._top

    def at(self, date: str, back: int = 0) -> tuple[Path, str] | None:
        """(python, description) for the start of the half-year after ``date``, or ``back`` half-years before that."""
        half = int(date[:4]) * 2 + (int(date[5:7]) > 6) + 1 - back
        cutoff = max(f"{half // 2}-{'07' if half % 2 else '01'}-01", "2022-01-01")  # before that, few packages have wheels for Python 3.10
        if cutoff > str(datetime.date.today()):
            return None
        version = next(v for since, v in self.PYTHONS if cutoff >= since)
        env_dir = self.root / cutoff
        python = env_dir / "bin" / "python"
        with self._lock:
            if not (env_dir / "ok").exists() and not (env_dir / "failed").exists():
                error = self._build(env_dir, python, version, cutoff)
                env_dir.mkdir(parents=True, exist_ok=True)
                (env_dir / ("failed" if error else "ok")).write_text(error or version)
                self.log(f"environment of {cutoff} (Python {version}): {error or 'ready'}")
        return (python, f"Python {version} and the dependencies of {cutoff}") if (env_dir / "ok").exists() else None

    def install(self, python: Path, cutoff: str, commit: str, module: str) -> bool:
        """Add a missing module to an environment, if the project asks for it at ``commit``. True when it is new."""
        name = module.split(".")[0]
        with self._lock:
            if (python, name) in self._added:
                return False
            if name in self.deps.history.project.packages or not self.deps.history.asks_for(commit, name):
                return False
            self._added.add((python, name))
            res = subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--quiet", "--python", str(python), "--exclude-newer", cutoff,
                                  *WHEELS, "--default-index", "https://pypi.org/simple", re.sub(r"[-_.]+", "-", name)], capture_output=True, text=True)
            self.log(f"{python.parent.parent.name}: {name} added" if res.returncode == 0 else f"{name} does not install: {res.stderr[-200:]}")
            return res.returncode == 0

    def _needed_then(self, cutoff: str, count: int = 4) -> set[str]:
        """What the project's releases just before and after the date ask for: an old commit can need any of it."""
        own = self.deps.history.project.name
        try:
            with urllib.request.urlopen(f"https://pypi.org/pypi/{own}/json", timeout=30) as res:
                dates = {v: min(f["upload_time"][:10] for f in fs) for v, fs in json.load(res)["releases"].items() if fs}
            order = sorted((v for v in dates if re.fullmatch(r"[\d.]+", v)), key=lambda v: dates[v])
            before = [v for v in order if dates[v] < cutoff]
            needed: set[str] = set()
            for v in before[-count:] + order[len(before):len(before) + 1]:
                with urllib.request.urlopen(f"https://pypi.org/pypi/{own}/{v}/json", timeout=30) as res:
                    asked = json.load(res)["info"].get("requires_dist") or []
                needed |= {re.sub(r"[-_.]+", "-", re.match(r"[\w.-]+", r).group(0)).lower() for r in asked if "extra ==" not in r}
            return needed - {own}
        except Exception as e:  # noqa: BLE001 - not on PyPI, or no network
            self.log(f"requirements of old releases: {type(e).__name__}: {e}")
            return set()

    def _build(self, env_dir: Path, python: Path, version: str, cutoff: str) -> str:
        uv = [sys.executable, "-m", "uv"]
        res = subprocess.run([*uv, "venv", "--quiet", "--clear", "--seed", "--python", version, "--python-preference", "managed",
                              str(env_dir)], capture_output=True, text=True)
        if res.returncode != 0:
            return res.stderr[-300:]
        # The project's own release of that time brings what it needed then; only its dependencies are installed.
        own = self.deps.history.project.name
        names = self.deps.known(sorted({*self._wanted(), *self._needed_then(cutoff), own}), cutoff)
        while True:
            res = compile_pins(python, names, cutoff)
            if res.returncode == 0:
                break
            # a package without a wheel for this Python at that date is left out; harnesses that need it do not run
            bad = [n for n in names if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", res.stderr)]
            if not bad:
                return res.stderr[-300:]
            names.remove(bad[0])
        pins = dict(re.findall(r"^([A-Za-z0-9_.-]+)==([^\s;]+)", res.stdout, re.MULTILINE))
        pins.pop(own, None)
        torch = [f"{k}=={v}" for k, v in pins.items() if k in ("torch", "torchvision", "torchaudio")]
        rest = [f"{k}=={v}" for k, v in pins.items()
                if k not in ("torch", "torchvision", "torchaudio") and not k.startswith(("nvidia", "cuda", "triton"))]
        for wanted, index in ((rest, []), (torch, ["--index-url", "https://download.pytorch.org/whl/cpu"])):
            if wanted:
                res = subprocess.run([*uv, "pip", "install", "--quiet", "--python", str(python), "--no-deps",
                                      *WHEELS, *index, *wanted], capture_output=True, text=True)
                if res.returncode != 0:
                    return res.stderr[-300:]
        # some harnesses import Atheris, although a replay does not use it
        subprocess.run([*uv, "pip", "install", "--quiet", "--python", str(python), "--no-deps", *WHEELS,
                        "atheris"], capture_output=True)
        return ""


def search_back(history: History, eras: Eras, judge: Judge, result: Result, rounds: int = 4) -> Result:
    """Go on from the oldest failing commit in the environment of its time, as often as that helps.

    If that commit passes there, its source is not the cause: a dependency is, and it is looked for."""
    tried: set[str] = set()
    environment: Result | None = None  # the commit passes in an older one, but no package could be singled out
    for _ in range(rounds):
        if result.status not in ("oldest", "masked", "range") or result.kind == "root":
            break
        better = None
        for back in (0, 1, 2, 4):  # dependencies as new as the commit first, then older ones
            env = eras.at(history.info(result.commit)["date"], back)
            if env is None or env[1] in tried:
                continue
            tried.add(env[1])
            better = _older(history, eras, env, judge, result)
            if better is not None and better.status == "no-failure":
                cutoff = env[1].rsplit(" ", 1)[-1]
                blamed = None if result.setting or better.kind != PASSES else eras.deps.blame(
                    judge, result.commit, cutoff, eras.deps.names)
                if blamed is not None and blamed.status == "dependency":
                    return blamed
                if better.kind == PASSES and not result.setting:
                    environment = environment or Result("dependency", result.commit, why=env[1])
                better = None
            if better is not None:
                break
        if better is None:
            break
        result, environment = better, None
    return environment or result


def _older(history: History, eras: Eras, env: tuple[Path, str], judge: Judge, result: Result) -> Result | None:
    """The search from ``result.commit`` on in another environment, or None if that is no better."""
    python, setting = env
    then = Judge(history, python, judge.target, judge.signature, judge.data, judge.upstream, judge.deadline)
    then.reference, then.defaults = judge.reference, judge.defaults
    then.install = lambda commit, module: eras.install(python, setting.rsplit(" ", 1)[-1], commit, module)
    older = search(history, then, result.commit)
    judge.replays += then.replays
    if older.status == "no-failure":  # this environment does not show the bug
        return older
    if older.status == "unstable":
        return None
    if older.status not in ("found", "origin") and (older.commit == result.commit or result.status == "range"):
        return None
    older.setting = setting
    older.merge = older.merge or (result.merge if older.commit == result.commit else "")
    return older


# --------------------------------------------------------------------------- one issue


def link(project: Project, info: dict) -> str:
    subject = info["subject"]
    subject = subject if len(subject) <= 140 else subject[:137].rstrip() + "..."
    text = subject.replace("@", "@\u200b").replace("[", "\\[").replace("]", "\\]")
    m = re.search(r"\(#(\d+)\)$", text)
    web = links.upstream(project.repo)
    if m:  # a bare #123 would link to an issue of this repository
        text = text[:m.start()] + f"([#{m.group(1)}]({web}/pull/{m.group(1)}))"
    text = re.sub(r"(?<![\w\[])#(\d+)", "#\u200b\\1", text)
    return f"[`{info['commit'][:10]}`]({web}/commit/{info['commit']}) ({info['date']}): {text}"


def lines_for(project: Project, history: History, r: Result, dev: str) -> list[str]:
    """The *Introduced by* text of an issue."""
    name = project.display_name or project.name
    env = r.setting or "today's Python and dependencies"
    held = f"Every replay used {env}, and the same input; only the project's source changed."
    out: list[str] = []
    if r.status == "no-failure":
        if r.kind == UNKNOWN:
            return [f"- Not searched: the replay on the development branch (`{dev[:10]}`) does not run: {_plain(r.why)}."]
        return [f"- Not searched: the saved input does not fail on the development branch (`{dev[:10]}`)."]
    if r.status == "unstable":
        return ["- **No commit named:** the saved input does not fail every time on the same commit, so a search "
                "cannot be trusted."]
    if r.status == "dependency":
        tested = f"The development branch (`{dev[:10]}`)" if r.commit == dev else f"{name} commit `{r.commit[:10]}`"
        if r.package:
            return [f"- **Caused by a dependency, not by a commit of {name}:** **{r.package} {r.bad_version}**.",
                    f"- {tested} passes with {r.package} {r.good_version} and fails with {r.package} {r.bad_version}. Only that "
                    "package changed between the two replays.",
                    f"- Every version of {name} that was tested fails with today's dependencies."]
        if not r.candidates:
            return [f"- **Caused by newer Python or dependencies, not by a commit of {name}.** {tested} passes with {r.why} and "
                    "fails with today's. bio-fuzz could not single out the package."]
        return [f"- **Caused by a dependency, not by a commit of {name}.** {tested} passes with the releases up to {r.why} "
                f"and fails with those up to {r.before}. Between the two, these changed: {', '.join(r.candidates[:15])}"
                f"{' and more' if len(r.candidates) > 15 else ''}."]
    bad = history.info(r.commit)
    where = ""
    if r.status in ("found", "origin"):
        tag = history.first_release(r.merge or r.commit)
        where = f" First release with it: {tag}." if tag else " It is not in a release yet."
    if r.status == "found":
        out += [f"- **Introduced by** {link(project, bad)}",
                f"- That commit fails and the one before it (`{r.before[:10]}`) passes, in {1 + CONFIRM} of {1 + CONFIRM} "
                f"replays each.{where}", f"- {held}"]
    elif r.status == "origin":
        if r.kind == "parameter":
            function, parameter = shim.NO_PARAMETER.search(r.why).groups()
            out += [f"- **As old as the `{parameter}` parameter of `{function}`,** which came with {link(project, bad)}",
                    f"- The input sets that parameter, and the commit before (`{r.before[:10]}`) does not have it.{where}",
                    f"- {held}"]
        elif r.kind == "call":
            out += [f"- **First commit that can run this input:** {link(project, bad)}",
                    f"- The commit before it (`{r.before[:10]}`) lacks something that the input uses: "
                    f"`{r.why.replace('`', chr(39))}`. If that existed under another name, the bug can be older.{where}",
                    f"- {held}"]
        elif r.kind == "absent" and not r.proven:
            out += [f"- **First commit that can run this input:** {link(project, bad)}",
                    f"- The commit before it (`{r.before[:10]}`) lacks something that the input uses: {r.why}. "
                    f"The code at fault may be older than that.{where}", f"- {held}"]
        elif r.kind == "absent":
            out += [f"- **Present since the code was added,** in {link(project, bad)}",
                    f"- No commit broke it. The commit before (`{r.before[:10]}`) does not have the function "
                    f"that the input uses: {r.why}.{where}", f"- {held}"]
        else:
            out += [f"- **First commit with this failure:** {link(project, bad)}",
                    f"- The commit before it (`{r.before[:10]}`) stops with an error on this input: `{r.why.replace('`', chr(39))}`. "
                    f"So the bug came with the code that lets the input through.{where}", f"- {held}"]
    elif r.status == "masked":
        out += [f"- **First commit with this failure:** {link(project, bad)}",
                f"- The commit before it (`{r.before[:10]}`) has a different result on the same input: "
                f"{_plain(r.why)}. That may hide the same bug, so it can be older.",
                *([f"- The newest older commit that passes: {link(project, history.info(r.candidates[0]))}"] if r.candidates else []),
                f"- {held}"]
    elif r.status == "range":
        good = "passes" if r.kind == PASSES else "stops with an error on the input"
        out += [f"- **Introduced by one of {len(r.candidates)} commits**, the last of which is {link(project, bad)}",
                f"- `{r.before[:10]}` {good} and `{r.commit[:10]}` fails. The commits between them cannot be tested: "
                f"{_plain(r.why)}."]
        if len(r.candidates) <= 10:
            out += [f"  - {link(project, history.info(c))}" for c in r.candidates]
        out.append(f"- {held}")
    elif r.kind == "root" and history.parents(r.commit):  # the project was renamed, or added the package later
        out += [f"- **No introducing commit found.** The bug is at least as old as {link(project, bad)}",
                "- That is the first commit that has the package under its present name.", f"- {held}"]
    elif r.kind == "root":
        out += [f"- **Present since the first commit of the package:** {link(project, bad)}", f"- {held}"]
    else:
        out += [f"- **No introducing commit found.** The bug is at least as old as {link(project, bad)}",
                f"- Older commits do not run with {env}: {_plain(r.why)}.", f"- {held}"]
    if r.merge:
        out.append(f"- It reached the `{project.branch}` branch with merge {link(project, history.info(r.merge))}")
    if r.old_deps:
        out.append(f"- Not caused by a newer dependency: `{dev[:10]}` also fails with the dependencies of {r.old_deps}.")
    return out


def _plain(text: str) -> str:
    text = text.strip().splitlines()[0] if text.strip() else "the harness does not run on them"
    return text.rstrip(".") if "`" in text or text.startswith(("the ", "returns ")) else f"`{text}`"


def fingerprint(issue: dict) -> str:
    """Changes when a new search is due: another saved input or signature, or a new METHOD."""
    body = issue.get("body") or ""
    m = issues._INPUT_RE.search(body)
    return hashlib.sha1(f"{METHOD}|{issues.issue_signature(issue)}|{m.group(1) if m else ''}".encode()).hexdigest()[:12]


def added_the_bug(history: History, r: Result, signature: str, title: str) -> bool:
    """True when ``r.commit`` added the code at fault, not only a function that the input also needs.

    The code at fault is the function in which a crash happens. It is old when most of its lines were there
    before the commit, for example in a file that the commit moved. A wrong result names no function, so the
    new function must be the one that the issue is about."""
    new = re.search(r"`([\w.]+)` does not exist", r.why)
    name = new.group(1).rsplit(".", 1)[-1] if new else ""
    crash = re.search(r" in ([^\s:]+\.py):(\w+)", signature)
    if not crash:
        return bool(name) and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", f"{signature} {title}") is not None
    file, function = crash.groups()
    sources = {f: s for f, s in history.python_files(r.commit).items() if re.search(rf"\b{re.escape(function)}\b", s)}
    same_file = {f: s for f, s in sources.items() if f.removeprefix("src/") == file}
    found = [d for s in (same_file or sources).values() for d in _definitions(s, function, name)]
    inside = [text for text, in_new in found if in_new]
    before = {ln for s in history.python_files(r.before).values() for ln in _code_lines(s)}
    kept = [len(lines & before) / len(lines) for text in inside or [t for t, _ in found] if (lines := _code_lines(text))]
    return bool(kept) and max(kept) < 0.5


def _code_lines(text: str) -> set[str]:
    return {" ".join(ln.split()) for ln in text.splitlines() if len(ln.strip()) > 12 and not ln.strip().startswith("#")}


def _definitions(source: str, function: str, owner: str) -> list[tuple[str, bool]]:
    """(text, whether it belongs to the class ``owner``) for every definition of ``function``."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(source)
    except SyntaxError:
        return []
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef)
    own = {id(n) for c in ast.walk(tree) if isinstance(c, ast.ClassDef) and c.name == owner for n in ast.walk(c)}
    return [(ast.get_source_segment(source, n) or "", id(n) in own) for n in ast.walk(tree) if isinstance(n, kinds) and n.name == function]


def bisect_issue(project: Project, history: History, deps: Dependencies | None, eras: Eras | None, issue: dict, data: bytes, dev: str,
                 upstream: str, release: str = "", deadline: float = float("inf")) -> Result:
    _, target, signature = issues.issue_signature(issue).split("|", 2)
    if signature.startswith(issues.BEHAVIOR_CHANGE):
        judge = BehaviorJudge(history, history.python, target, signature, data, upstream, deadline, release=release, dev=dev)
        deps = eras = None
    else:
        judge = Judge(history, history.python, target, signature, data, upstream, deadline)
    result = search(history, judge, dev)
    old_deps = ""
    if deps is not None and (result.status in ("origin", "oldest", "masked") or result.status == "range" and result.kind != PASSES):
        blamed = deps.blame(judge)
        if blamed is not None and blamed.status == "dependency":
            result = blamed
        elif blamed is not None:
            old_deps = blamed.why
    if eras is not None:
        result = search_back(history, eras, judge, result)
    if result.status == "origin" and result.kind == "absent":
        result.proven = added_the_bug(history, result, signature, issue.get("title") or "")
    result.old_deps = old_deps
    result.replays = judge.replays
    return result


def run(project: Project, api, dev: str, root: Path, python: Path, seconds: float = 5400, jobs: int = 2,
        only: list[int] | None = None, shard: str = "", again: bool = False, dry_run: bool = False, log=print) -> dict[int, Result]:
    """Search for every open issue that has no result yet, until the time is up. Newest issues first."""
    deadline = time.time() + seconds
    history = History(project, root / project.name, python, log=log)
    upstream = history.upstream(dev)
    tags = readiness.release_tags(project.repo, 1)
    if not dry_run:
        issues.ensure_labels(api, project.name)
    todo = []
    for issue, data in issues.open_issue_inputs(api, project.name):
        _, target, signature = issues.issue_signature(issue).split("|", 2)
        if target not in project.targets or (only and issue["number"] not in only):
            continue
        if not again and issues.bisect_fingerprint(issue) == fingerprint(issue):
            issues.sync_origin_labels(api, issue, dry_run=dry_run, log=log)
            continue
        todo.append((issue, data))
    todo.sort(key=lambda x: -x[0]["number"])
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        todo = [x for x in todo if x[0]["number"] % n == i % n]  # by number: another shard may have started already
    # Time and memory limits decide these, so they run one at a time on an otherwise idle machine.
    limited = [x for x in todo if issues.issue_signature(x[0]).split("|", 2)[2].startswith(NATIVE_KINDS)]
    plain = [x for x in todo if x not in limited]
    log(f"{project.name}: {len(todo)} open issues to search")
    if not todo:
        return {}
    deps = Dependencies(history, python, dev, history.root / "deps", log=log)
    eras = Eras(deps, history.root, log=log)
    saved_file, saving = history.root / "results.json", threading.Lock()  # a dry run's answers are not searched twice
    saved = json.loads(saved_file.read_text()) if saved_file.exists() and not again else {}
    results: dict[int, Result] = {}

    def one(item) -> None:
        issue, data = item
        number, started = issue["number"], time.time()
        key = fingerprint(issue)
        if saved.get(str(number), {}).get("key") == f"{key} {dev}":
            r = Result(**saved[str(number)]["result"])
        else:
            try:
                r = bisect_issue(project, history, deps, eras, issue, data, dev, str(upstream), tags[-1] if tags else "", deadline)
            except OutOfTime:
                log(f"#{number}: no time left; the next run searches it")
                return
            except Exception as e:  # noqa: BLE001 - one issue must not stop the others
                log(f"#{number}: the search failed: {type(e).__name__}: {e}")
                return
            with saving:
                saved[str(number)] = {"key": f"{key} {dev}", "result": asdict(r)}
                saved_file.write_text(json.dumps(saved, indent=1))
        lines = lines_for(project, history, r, dev)
        log(f"#{number}: {r.status} {r.package or r.commit[:10]} ({r.replays} replays, {time.time() - started:.0f} s)\n  "
            + "\n  ".join(lines))
        results[number] = r
        # An input that does not fail today may do so again: leave no fingerprint, so it is searched again.
        done = "" if r.status == "no-failure" else key
        issues.update_bisect(api, issue, issues.bisect_block(lines, done), dry_run=dry_run, log=log)

    for batch, width in ((plain, jobs), (limited, 1)):
        with ThreadPoolExecutor(max(1, width)) as pool:
            list(pool.map(one, batch))
    return results
