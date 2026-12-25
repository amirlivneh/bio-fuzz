"""How a bug was found: by the test alone, almost at once, or by a search through many inputs.

A new issue says which of the two it was, because a bug that a few inputs show and a bug that takes
a million inputs are found by different means. This module has the three parts of that answer:

* :class:`Recorder` runs inside each fuzzing process. It tells apart the *starting inputs* that come
  with the test, the inputs *saved* by earlier runs, and the *new* inputs that the fuzzer made. The
  processes of one campaign count new inputs in one shared file, so "the 12th new input" is counted
  over all of them.
* :func:`remember` keeps, for each target, what all earlier runs did (``tests.json`` on the dashboard).
* :func:`verdict` and :func:`section` turn both into the text of an issue. They say only what was
  recorded, and "not recorded" for the rest.
"""

from __future__ import annotations

import functools
import hashlib
import json
import mmap
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SEED, SAVED, NEW = "seed", "saved", "new"
AGAIN = "again"  # made earlier in this campaign and run again by a process that started later: counted already

AT_ONCE_INPUTS = 1_000  # a first failure within this many new inputs is "almost at once" ...
MANY_INPUTS = 100_000  # ... and one after more than this many is "after many inputs"
MAX_CHECKS = 2000  # check names kept per target; some harnesses build names from their input
FLUSH_SECONDS = 5

CHECKS: dict[str, int] | None = None  # how often each check of the harness ran (None: not recording)

LABELS = {
    "at-once": ("found: at once", "c5def5", "The test needed at most 1,000 new inputs, or none, to show the bug"),
    "some": ("found: after some inputs", "bfd4f2", "The first failure came after 1,000 to 100,000 new inputs"),
    "many": ("found: after many inputs", "0052cc", "The first failure came after more than 100,000 new inputs"),
    "unclear": ("found: cannot tell", "ededed", "What was recorded does not show how many inputs the bug needed"),
}
KNOWN = {"read": "yes, from reading the project's code", "local run": "yes, from a local run while the test was written",
         "reported": "yes, from an existing report"}


def count_check(name: str) -> None:
    if CHECKS is not None and (name in CHECKS or len(CHECKS) < MAX_CHECKS):
        CHECKS[name] = CHECKS.get(name, 0) + 1


def merge(a: dict | None, b: dict | None) -> dict:
    """Two records of one finding: failures added up, the earliest first failure kept."""
    a, b = a or {}, b or {}
    out = {k: a.get(k, 0) + b.get(k, 0) for k in (SEED, SAVED, NEW)}
    first = [r["first_new"] for r in (a, b) if r.get("first_new")]
    return out | ({"first_new": min(first)} if first else {})


def _digest(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def _files(root: str | Path, max_len: int) -> list[str]:
    out = []
    for folder, _, names in os.walk(root):
        for name in names:
            try:
                with open(os.path.join(folder, name), "rb") as fh:
                    out.append(_digest(fh.read(max_len)))  # libFuzzer cuts longer files
            except OSError:  # another process replaced it
                pass
    return out


class Campaign:
    """The folder that the fuzzing processes of one campaign share, seen from the campaign."""

    def __init__(self, folder: Path, workers: int, corpus: Path, seeds: Path, max_len: int) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "counts").write_bytes(bytes(8 * workers))
        self.origins = {h: SAVED for h in _files(corpus, max_len)}
        self.saved = len(self.origins)
        # An empty input always comes first in libFuzzer. A starting input that an earlier run also saved
        # is a starting input.
        starting = {_digest(b""), *_files(seeds, max_len)}
        self.origins.update(dict.fromkeys(starting, SEED))
        (folder / "origins.json").write_text(json.dumps(self.origins))

    def env(self, worker: int) -> dict[str, str]:
        return {"BIOFUZZ_SEARCH_DIR": str(self.folder), "BIOFUZZ_WORKER": str(worker)}

    def new_inputs(self) -> int:
        return sum(memoryview((self.folder / "counts").read_bytes()).cast("Q"))

    def failure(self, data: bytes, new_inputs: int) -> dict:
        """The record of an input that ended its process, which the process could not write itself."""
        origin = self.origins.get(_digest(data), NEW)
        return merge({origin: 1} | ({"first_new": max(new_inputs, 1)} if origin == NEW else {}), None)

    def checks(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for path in self.folder.glob("checks-*.json"):
            for name, n in json.loads(path.read_text()).items():
                out[name] = out.get(name, 0) + n
        return out


class Recorder:
    """Counts the inputs of one fuzzing process. Only this process writes its place in the shared file."""

    def __init__(self, folder: str, worker: int, argv: list[str]) -> None:
        global CHECKS
        self.max_len = next((int(a.split("=", 1)[1]) for a in argv if a.startswith("-max_len=")), 1 << 20)
        with open(os.path.join(folder, "origins.json")) as fh:
            self.origins: dict[str, str] = json.load(fh)
        for root in argv[1:]:
            if not root.startswith("-") and os.path.isdir(root):
                for h in _files(root, self.max_len):
                    self.origins.setdefault(h, AGAIN)
        with open(os.path.join(folder, "counts"), "r+b") as fh:
            self.counts = memoryview(mmap.mmap(fh.fileno(), 0)).cast("Q")
        self.worker = worker
        self.path = os.path.join(folder, f"checks-{worker}.json")
        CHECKS = {}
        if os.path.exists(self.path):  # this worker was restarted
            with open(self.path) as fh:
                CHECKS.update(json.load(fh))
        self.flushed = time.monotonic()

    def start(self, data: bytes) -> str:
        """Call before each input. Returns where the input comes from."""
        if time.monotonic() - self.flushed > FLUSH_SECONDS:
            self.flush()
        origin = self.origins.get(_digest(data), NEW)
        if origin == NEW:
            self.counts[self.worker] += 1
        return origin

    def failure(self, origin: str) -> dict:
        if origin == AGAIN:
            return {}
        return {origin: 1} | ({"first_new": sum(self.counts)} if origin == NEW else {})

    def flush(self) -> None:
        with open(self.path + ".tmp", "w") as fh:
            json.dump(CHECKS, fh)
        os.replace(self.path + ".tmp", self.path)
        self.flushed = time.monotonic()


def recorder() -> Recorder | None:
    folder = os.environ.get("BIOFUZZ_SEARCH_DIR")
    return Recorder(folder, int(os.environ.get("BIOFUZZ_WORKER", "0")), sys.argv) if folder else None


def version_of(files: dict[str, bytes], target: str) -> str:
    """Changes when the harness changes, or a module next to it that the harness names. ``files`` holds
    the Python files of the harness folder."""
    source = files.get(f"fuzz_{target}.py")
    if source is None:
        return ""
    h = hashlib.sha1(source)
    for name in sorted(files):
        if not name.startswith("fuzz_") and re.search(rb"\b" + re.escape(name[:-3]).encode() + rb"\b", source):
            h.update(files[name])
    return h.hexdigest()[:12]


def version_now(folder: Path, target: str) -> str:
    return version_of({p.name: p.read_bytes() for p in folder.glob("*.py")}, target)


@functools.lru_cache(maxsize=None)
def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], capture_output=True).stdout


def version_at(commit: str, folder: str, target: str) -> str:
    """The version of a test at a commit of bio-fuzz, "" when this clone does not have the commit."""
    tree = _git("ls-tree", commit, folder + "/").decode().splitlines() if commit else []
    blobs = {line.rsplit("/", 1)[1]: line.split()[2] for line in tree if line.endswith(".py")}
    wanted = {n for n in blobs if n == f"fuzz_{target}.py" or not n.startswith("fuzz_")}
    return version_of({n: _git("cat-file", "blob", blobs[n]) for n in wanted}, target)


# --------------------------------------------------------------------------- earlier runs


def remember(tests: dict, stats: dict, time: str) -> None:
    """Add one run of one target to ``tests`` (the content of ``tests.json``)."""
    t = tests.setdefault(f"{stats['project']}/{stats['target']}", {"since": time, "runs": 0, "inputs": 0})
    t["runs"] += 1
    t["inputs"] += stats.get("execs") or 0
    t["commit"] = stats.get("upstream_commit", "")
    version = stats.get("test_version")
    if version and version != t.get("version"):
        t.update(version=version, version_inputs=0)
    if version:
        t["version_inputs"] += stats.get("execs") or 0
    if stats.get("checks") is not None:
        t["check_runs"] = t.get("check_runs", 0) + 1
        checks = t.setdefault("checks", {})
        for name, n in stats["checks"].items():
            if name in checks or len(checks) < MAX_CHECKS:
                checks[name] = checks.get(name, 0) + n


def from_history(history: list[dict]) -> dict:
    """``tests.json`` for the runs before it existed. They recorded inputs, but no checks. The versions of
    the tests come from the git history."""
    tests: dict = {}
    for run in history:
        for project, p in run.get("projects", {}).items():
            for target, s in p.get("targets", {}).items():
                version = version_at(run.get("fuzz_commit", ""), f"projects/{project}/harnesses", target)
                remember(tests, {**s, "project": project, "target": target, "test_version": version}, run.get("time", ""))
    return tests


def load(source: str) -> dict | None:
    """``tests.json`` from a file or a URL; None when it cannot be read."""
    if not source:
        return None
    try:
        if source.startswith("http"):
            with urllib.request.urlopen(source, timeout=60) as resp:
                return json.load(resp)
        return json.loads(Path(source).read_text())
    except (OSError, ValueError) as e:
        print(f"earlier runs are not known: {source}: {e}", flush=True)
        return None


# --------------------------------------------------------------------------- the issue


def _size(inputs: int) -> str:
    return "at-once" if inputs <= AT_ONCE_INPUTS else "some" if inputs <= MANY_INPUTS else "many"


def _check_name(finding: dict, stats: dict) -> str | None:
    """The check that failed, when its runs were counted. A crash has none, and a harness can raise
    :class:`~biofuzz.harness.WrongResult` itself."""
    name = finding["signature"].removeprefix("wrong result: ")
    return name if finding.get("kind") == "wrong-result" and name in (stats.get("checks") or {}) else None


def _before(finding: dict, stats: dict, earlier: dict | None) -> int | None:
    """How often earlier runs tried this check, or this version of the test. None: not recorded.

    Runs from before checks were counted say nothing about a check. The later ones decide."""
    if earlier is None:
        return None
    if not earlier.get("runs"):
        return None if stats.get("corpus_files_before") else 0
    name = _check_name(finding, stats)
    if name is not None and earlier.get("check_runs"):
        return earlier["checks"].get(name, 0)
    if not earlier.get("version") or not stats.get("test_version"):
        return None
    return earlier["version_inputs"] if earlier["version"] == stats["test_version"] else 0


def verdict(finding: dict, stats: dict, earlier: dict | None, commit: str = "") -> tuple[str, str]:
    """(key of :data:`LABELS`, one or two plain sentences). ``earlier`` is the target's entry of
    ``tests.json``, {} for a target without earlier runs and None when that is not known."""
    f = finding.get("found") or {}
    first = f.get("first_new")
    if f.get(SEED):
        return "at-once", ("**Found at once, without a search.** One of the starting inputs that come with the test "
                           "already fails.")
    if f.get(SAVED):
        return "unclear", ("**This run cannot tell how hard the bug was to find.** An input that an earlier run had "
                           "saved fails, so the fuzzer did not have to look for one.")
    if not first:
        return "unclear", "**Not recorded:** how many inputs the fuzzer needed to find this."
    before = _before(finding, stats, earlier)
    here, total = _size(first), _size(first + (before or 0))
    if before is None and here != "many":
        return "unclear", (f"**Not recorded:** how many inputs earlier runs tried. The first failure came with new input "
                           f"number {first:,} of this run.")
    nth = f"The first failure came with new input number {first:,} of this run."
    if here != total and earlier.get("commit") != commit:
        return "unclear", (f"**This run cannot tell how hard the bug was to find.** {nth} Earlier runs did not report it, "
                           "but the project has changed since the last one, so the bug can be new.")
    text = {"at-once": "**Found almost at once.** No long search was needed.",
            "some": "**Found after some searching.**",
            "many": "**Found only after many inputs.**"}[total]
    if before == 0 and earlier and _check_name(finding, stats) is None:
        nth += " It was the first run since the test code changed."
    return total, f"{text} {nth}"


def _about(n: int) -> str:
    return f"{n / 1e6:,.0f} million" if n >= 1e7 else f"{n / 1e6:.1f} million" if n >= 1e6 else f"{n:,}"


def _often(part: int, whole: int) -> str:
    return "every one" if part >= whole else f"about 1 in {round(whole / part):,}"


def section(finding: dict, stats: dict, earlier: dict | None, commit: str = "") -> list[str]:
    """The lines of an issue's "How it was found" section."""
    f = finding.get("found") or {}
    lines = ["### How it was found", "", verdict(finding, stats, earlier, commit)[1], ""]
    new = stats.get("new_inputs") or 0
    if any(f.get(k) for k in (SEED, SAVED, NEW)):
        origin = ("a starting input that comes with the test" if f.get(SEED) else "an input saved by an earlier run"
                  if f.get(SAVED) else "a new input that the fuzzer made")
        lines.append(f"- First failing input: {origin}")
        if new:
            many = f"{f[NEW]:,} of {new:,} new inputs in this run ({_often(f[NEW], new)})" if f.get(NEW) else \
                f"none of the {new:,} new inputs in this run"
            lines.append(f"- How often it fails: {many}")
        if stats.get("corpus_files_before") is not None:
            n = stats["corpus_files_before"]
            lines.append("- The fuzzer started " + (f"from {n:,} inputs saved by earlier runs" if n else
                                                    "without inputs from earlier runs"))
    if earlier is None:
        lines.append("- Earlier runs of this test: not recorded")
    elif not earlier.get("runs"):  # a stopped run can save its inputs without reaching the dashboard
        lines.append("- Earlier runs of this test: " + ("not recorded" if stats.get("corpus_files_before") else "none"))
    else:
        lines.append(f"- Earlier runs of this test: {earlier['runs']:,} since {earlier['since'][:10]}, with about "
                     f"{_about(earlier['inputs'])} inputs")
        name = _check_name(finding, stats)
        if name is not None and earlier.get("check_runs"):
            n = earlier["checks"].get(name, 0)
            which = "" if earlier["check_runs"] == earlier["runs"] else \
                f" (recorded for the last {earlier['check_runs']:,} of them)"
            lines.append(f"- The check that failed: {f'ran about {_about(n)} times' if n else 'never ran'} in earlier runs{which}")
        elif earlier.get("version") and stats.get("test_version"):
            same = earlier["version"] == stats["test_version"]
            lines.append(f"- Test code: {'the same as' if same else 'changed since'} the last run")
        if commit and earlier.get("commit"):
            lines.append(f"- Project code: {'the same as' if earlier['commit'] == commit else 'changed since'} the last run")
    lines.append(f"- Bug known when the test was written: {KNOWN.get(finding.get('known_when_written', ''), 'not recorded')}")
    return lines
