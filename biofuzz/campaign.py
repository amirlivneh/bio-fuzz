"""Run one fuzz target for a fixed time, keep going past failures, minimize, measure coverage.

Writes, under ``<out>/<project>/<target>/``:

* ``stats.json``: numbers for the report and the dashboard (execs, corpus, coverage, findings);
* ``coverage.json``: covered and missed lines per file of the project under test;
* ``coverage-html/``: a line-by-line coverage report of what the corpus reaches;
* ``findings/finding-*.json``: one file per unique failure signature;
* ``fuzz-*.log``: libFuzzer output.

A bug never stops the campaign:

* Python exceptions and failed checks are caught inside the harness, recorded once per signature,
  and fuzzing continues (``BIOFUZZ_FINDINGS_DIR``, see :mod:`biofuzz.harness`).
* Hangs, out-of-memory and native crashes (often inside C/C++ extensions, where Python cannot
  catch them) end the libFuzzer process. The input is replayed to find where it hangs or crashes,
  recorded as a finding, removed from the corpus so it cannot crash the next start, and fuzzing
  restarts for the time left.
"""

from __future__ import annotations

import datetime as dt
import base64
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import asserts, bugs, harness, programs, search
from .project import Project

DONE_RE = re.compile(r"#(\d+)\s+(?:DONE|INITED|NEW|REDUCE|pulse)\s+cov: (\d+) ft: (\d+) corp: (\d+)/")
EXECS_RE = re.compile(r"stat::number_of_executed_units: (\d+)")
FRAME_RE = re.compile(r'File "([^"]+)", line (\d+) in (\S+)')
ARTIFACT_KINDS = {"crash-": "native-crash", "timeout-": "hang", "oom-": "out-of-memory"}
RSS_RE = re.compile(r"#(\d+)\s+\S+\s+cov: .*? rss: (\d+)Mb")
MAX_RESTARTS = 100
# Stop a target early when no worker has found new coverage for this long (a saturated target
# then frees its runner in minutes instead of hours). Per target: ``plateau_seconds`` (0 = never).
PLATEAU_SECONDS = 1800
MIN_SECONDS = 300
# Continuous fuzzing sets the limit from the number of targets instead (``idle_limit``), so that the
# fuzzing jobs of a full run take about FULL_RUN_SECONDS. That leaves time in the 6-hour schedule for the
# jobs that follow. A job with an idle limit of L seconds takes about JOB_SECONDS + JOB_IDLE_FACTOR * L
# on average, with its setup (measured on 74 targets, December 2026).
FULL_RUN_SECONDS = 3.6 * 3600
JOB_SECONDS, JOB_IDLE_FACTOR = 420, 1.45
MIN_IDLE_SECONDS = 300
# Caps on the steps after fuzzing, so a stuck step cannot run into the job's time limit and lose
# the run's statistics and coverage. Per target: ``merge_seconds``, ``coverage_seconds``.
MERGE_SECONDS = 3000
COVERAGE_SECONDS = 3000


class HarnessError(RuntimeError):
    """The harness itself is broken (does not start, or imports fail)."""


def _sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def _dir_stats(d: Path) -> tuple[int, int]:
    files = [p for p in d.iterdir() if p.is_file()] if d.exists() else []
    return len(files), sum(p.stat().st_size for p in files)


def _env(project: Project, target: str, findings: Path | None) -> dict:
    env = dict(os.environ, BIOFUZZ_PACKAGES=",".join(project.packages), BIOFUZZ_TARGET=target)
    env["BIOFUZZ_RSS_LIMIT_MB"] = str(project.option(target, "rss_limit_mb", 4096))  # bounds replays (harness)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(project.harness_dir), env.get("PYTHONPATH", "")]))
    if findings is not None:
        env["BIOFUZZ_FINDINGS_DIR"] = str(findings)
    checkout = Path("upstream") / project.name  # where project.yaml's install commands clone the project
    if "BIOFUZZ_UPSTREAM" not in env and checkout.is_dir():
        env["BIOFUZZ_UPSTREAM"] = str(checkout.resolve())
    return env


def _harness_cmd(project: Project, target: str) -> list[str]:
    # libFuzzer re-executes argv[0] for -merge, so run the harness through the interpreter
    # explicitly only where libFuzzer does not need to re-exec it.
    return [sys.executable, str(project.harness(target))]


def _total_memory_mb() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // (1024 * 1024)
    except (ValueError, OSError):
        return 8192


def worker_count(project: Project, target: str) -> int:
    """libFuzzer processes run side by side on one corpus: one per CPU unless the target says less."""
    n = int(project.option(target, "workers", 0)) or int(os.environ.get("BIOFUZZ_WORKERS", "0") or 0) or (os.cpu_count() or 1)
    return max(1, min(n, os.cpu_count() or 1, 8))


_AUTO_DICTS: dict[tuple[str, str], Path] = {}


def prepare(project: Project, target: str, seeds: Path, work: Path) -> int:
    """Ask the harness for its generated seeds and dictionary (``harness.run(seeds=, tokens=)``).

    The seeds join ``seeds``; the dictionary is merged with the target's static one and used by
    every later libFuzzer start of this target. Returns the number of generated seeds.
    """
    source = project.harness(target).read_text(errors="replace")
    if not any(word in source for word in ("seeds=", "tokens=", "stateful.run(")):  # the last one sets both
        return 0
    dest = work / "prepare"
    res = subprocess.run([sys.executable, str(project.harness(target)), "--prepare", str(dest)],
                         env=_env(project, target, None), capture_output=True, text=True, errors="replace")
    if res.returncode != 0:
        raise HarnessError(f"{project.name}/{target} --prepare failed:\n{res.stdout[-2000:]}{res.stderr[-3000:]}")
    n = 0
    max_len = int(project.option(target, "max_len", 4096))
    for p in sorted((dest / "seeds").iterdir()) if (dest / "seeds").exists() else []:
        if p.stat().st_size <= max_len:
            shutil.copy(p, seeds / p.name)
            n += 1
    auto = dest / "auto.dict"
    if auto.exists():
        static = project.dictionary(target)
        merged = work / f"{target}.dict"
        merged.write_text((static.read_text() + "\n" if static else "") + auto.read_text())
        _AUTO_DICTS[(project.name, target)] = merged
    print(f"{project.name}/{target}: {n} generated seeds" + (", generated dictionary" if auto.exists() else ""), flush=True)
    return n


def _libfuzzer_flags(project: Project, target: str, workers: int = 1) -> list[str]:
    rss = int(project.option(target, "rss_limit_mb", 4096))
    if workers > 1:  # the workers share the machine's memory
        rss = max(1024, min(rss, int(_total_memory_mb() * 0.8) // workers))
    flags = [
        f"-timeout={project.option(target, 'timeout', 25)}",
        f"-rss_limit_mb={rss}",
        f"-max_len={project.option(target, 'max_len', 4096)}",
    ]
    d = _AUTO_DICTS.get((project.name, target)) or project.dictionary(target)
    if d is not None:
        flags.append(f"-dict={d}")
    if project.option(target, "value_profile", False):
        # Also keep inputs that get closer to satisfying a comparison (slower, larger corpus).
        flags.append("-use_value_profile=1")
    return flags


def _children(pid: int) -> list[int]:
    try:
        tasks = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return []
    kids: list[int] = []
    for tid in tasks:
        try:
            with open(f"/proc/{pid}/task/{tid}/children") as fh:
                kids += [int(k) for k in fh.read().split()]
        except OSError:
            pass
    return kids


def _cpu_ticks(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/stat") as fh:
            fields = fh.read().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return int(fields[11]) + int(fields[12])  # utime + stime


def _kill_when_idle(proc: subprocess.Popen, idle_seconds: float) -> threading.Event:
    """Kill any process in ``proc``'s tree that has no children and uses no CPU for ``idle_seconds``.

    A heap corruption in a C extension can make glibc abort inside ``free``; libFuzzer's crash
    handler then calls ``malloc`` and waits forever for the lock that the aborted ``free`` holds.
    The process sleeps without end and without output, and a corpus merge that waits for it ran
    until GitHub cancelled the job (biopython align_files and motifs, December 2026). A harness
    process always uses CPU while it works, so one that uses none for this long is deadlocked.
    Killing it lets a merge resume after the input, and a fuzzing worker restart. Returns an event
    that stops the watch; the watch also stops when ``proc`` exits.
    """
    stop = threading.Event()
    if not os.path.isdir("/proc"):
        return stop
    seen: dict[int, tuple[int, float]] = {}

    def watch() -> None:
        while not stop.wait(5) and proc.poll() is None:
            now = time.time()
            tree, todo = [], [proc.pid]
            while todo:
                pid = todo.pop()
                kids = _children(pid)
                tree.append((pid, not kids))
                todo += kids
            for pid, leaf in tree:
                ticks = _cpu_ticks(pid)
                if ticks is None:
                    continue
                last = seen.get(pid)
                if last is None or last[0] != ticks or not leaf:
                    seen[pid] = (ticks, now)
                elif now - last[1] >= idle_seconds:
                    print(f"process {pid} used no CPU for {int(now - last[1])}s (deadlocked): killing it", flush=True)
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
                    seen.pop(pid, None)

    threading.Thread(target=watch, daemon=True).start()
    return stop


def _idle_limit(project: Project, target: str) -> float:
    return max(300.0, 4.0 * float(project.option(target, "timeout", 25)))


def _kill_group(proc: subprocess.Popen) -> None:
    """Kill every process left in the group of ``proc``, which was started with ``start_new_session``."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass


def _kill_leftovers(proc: subprocess.Popen) -> None:
    """Wait for ``proc`` to exit, then kill the processes that it leaves behind.

    A project can start programs of its own, and those can start more (ESM runs DockQ, which starts
    a process pool). When the harness is interrupted, the pool lives on and waits forever. It also
    keeps the output of the harness open, so a reader of that output never reached its end, and the
    job ran until GitHub cancelled it (esm complex, December 2026).
    """
    proc.wait()
    _kill_group(proc)


def _run_captured(cmd: list[str], env: dict, timeout: float) -> subprocess.CompletedProcess:
    """``subprocess.run(capture_output=True, text=True, timeout=timeout)`` that does not wait for processes
    that outlive ``cmd`` (see :func:`_kill_leftovers`)."""
    with tempfile.TemporaryFile("w+", errors="replace") as out, tempfile.TemporaryFile("w+", errors="replace") as err:
        proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=err, start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            rc = None
        finally:
            _kill_group(proc)
            proc.wait()
        out.seek(0)
        err.seek(0)
        if rc is None:
            raise subprocess.TimeoutExpired(cmd, timeout, out.read(), err.read())
        return subprocess.CompletedProcess(cmd, rc, out.read(), err.read())


def _run_bounded(cmd: list[str], env: dict, seconds: float, idle_seconds: float) -> subprocess.CompletedProcess:
    """Run ``cmd`` like ``subprocess.run(capture_output=True, text=True)``, but never for longer than
    ``seconds``: then its whole process group is killed and the return code is -9. Deadlocked
    processes in its tree are killed after ``idle_seconds`` (see :func:`_kill_when_idle`)."""
    with tempfile.TemporaryFile("w+", errors="replace") as out, tempfile.TemporaryFile("w+", errors="replace") as err:
        proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=err, text=True, start_new_session=True)
        idle = _kill_when_idle(proc, idle_seconds)
        try:
            rc = proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            print(f"{Path(cmd[1]).name if len(cmd) > 1 else cmd[0]} ran for {int(seconds)}s: stopping it", flush=True)
            _kill_group(proc)
            rc = proc.wait()
        finally:
            idle.set()
        _kill_group(proc)  # children that outlive the process (libFuzzer's merge runs the harness through sh)
        out.seek(0)
        err.seek(0)
        return subprocess.CompletedProcess(cmd, rc, out.read(), err.read())


def idle_limit(targets: int, runners: int) -> int:
    """Seconds without new coverage after which a target stops, for a run of ``targets`` jobs on ``runners``."""
    per_job = FULL_RUN_SECONDS * runners / max(targets, 1)
    return round(min(max((per_job - JOB_SECONDS) / JOB_IDLE_FACTOR, MIN_IDLE_SECONDS), PLATEAU_SECONDS))


def target_idle_limit(project: Project, target: str, limit: int) -> int:
    """``limit`` for one target: a ``plateau_seconds`` of twice the default doubles it, 0 means never stop."""
    return round(int(project.option(target, "plateau_seconds", PLATEAU_SECONDS)) * limit / PLATEAU_SECONDS)


class _Shared:
    """State the workers of one campaign share: when coverage last grew, and the stop request."""

    def __init__(self) -> None:
        self.last_new = time.time()
        self.loaded: set[int] = set()  # workers that have run the corpus and started to fuzz
        self.stop = threading.Event()
        self.procs: set = set()
        self.lock = threading.Lock()
        self.plateau = False


def _fuzz_once(project, target, corpus, seeds, findings, seconds, log, workers=1, worker=0, shared=None,
               record: search.Campaign | None = None) -> dict:
    cmd = _harness_cmd(project, target) + [
        str(corpus),
        str(seeds),
        f"-max_total_time={seconds}",
        *_libfuzzer_flags(project, target, workers),
        "-print_final_stats=1",
        f"-artifact_prefix={findings}/",
        f"-seed={int.from_bytes(os.urandom(4), 'little') or 1}",
    ]
    env = _env(project, target, findings)
    if record is not None:
        env.update(record.env(worker))
    if workers > 1:  # one thread per process, or the workers fight over the CPUs
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(var, "1")
    print("+", " ".join(cmd), flush=True)
    quiet = worker > 0
    with open(log, "w") as fh:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                errors="replace", start_new_session=True)
        threading.Thread(target=_kill_leftovers, args=(proc,), daemon=True).start()
        if shared is not None:
            with shared.lock:
                shared.procs.add(proc)
            if shared.stop.is_set():
                proc.send_signal(signal.SIGINT)
        # libFuzzer can deadlock in its own crash handler (a deadly signal that arrives inside
        # malloc); a process that outlives its time by this much is killed, and counts as a restart.
        unit = int(project.option(target, "timeout", 25))
        killer = threading.Timer(seconds + 4 * unit + 180, proc.kill)
        killer.daemon = True
        killer.start()
        idle = _kill_when_idle(proc, _idle_limit(project, target))
        assert proc.stdout is not None
        for line in proc.stdout:
            fh.write(line)
            kind = line.split("\t", 2)[1].split(" ", 1)[0] if line.startswith("#") and "\t" in line else ""
            if shared is not None and (kind == "NEW" or (kind == "INITED" and worker not in shared.loaded)):
                shared.last_new = time.time()
                if kind == "INITED":
                    shared.loaded.add(worker)
            if not quiet and kind not in ("NEW", "REDUCE", "RELOAD"):  # keep CI logs readable
                sys.stdout.write(line)
        rc = proc.wait()
        killer.cancel()
        idle.set()
        if shared is not None:
            with shared.lock:
                shared.procs.discard(proc)
    text = log.read_text(errors="replace")
    progress = DONE_RE.findall(text)
    execs = EXECS_RE.findall(text)
    rss = [(int(n), int(mb)) for n, mb in RSS_RE.findall(text)]
    stopped = shared is not None and shared.stop.is_set()
    return {
        "exit_code": 0 if stopped and not _artifact_reported(text) else rc,
        "rss": rss[-1][1] if rss else 0,
        "rss_start": rss[min(len(rss) - 1, 5)][1] if rss else 0,
        "execs": int(execs[-1]) if execs else (int(progress[-1][0]) if progress else 0),
        "edges": int(progress[-1][1]) if progress else 0,
        "features": int(progress[-1][2]) if progress else 0,
        "started": "INITED" in text or bool(progress),
        # libFuzzer read the corpus and began to run its inputs: the harness itself works
        "loading": "seed corpus:" in text,
        "tail": text[-3000:],
    }


def _artifact_reported(log_text: str) -> bool:
    return "Test unit written to" in log_text


def _pick_frame(project: Project, frames: list[tuple[str, str, str]]) -> str | None:
    """The innermost frame of the project (or else of the harness) in frames, most recent first."""
    for fname, line, func in frames:
        norm = fname.replace("\\", "/")
        if "/harnesses/" in norm and "/site-packages/" not in norm:
            norm = "/" + norm.rsplit("/harnesses/", 1)[1]  # our harness dir is not the project's code
        if any(f"/{p}/" in norm for p in project.packages):
            rel = next(p + "/" + norm.rsplit(f"/{p}/", 1)[1] for p in project.packages if f"/{p}/" in norm)
            return f"{rel}:{func}"
    for fname, line, func in frames:
        if "/harnesses/" in fname.replace("\\", "/"):
            return f"harnesses/{fname.replace(chr(92), '/').rsplit('/harnesses/', 1)[1]}:{func}"
    return None


def hang_pick(project: Project, err: str) -> str | None:
    """Where a replay that hung spends its time, from the frames its "Hang sample" stacks share."""
    blocks = re.split(r"^Hang sample \d+ .*$", err, flags=re.M)[1:]
    samples = [[(f, fn) for f, _, fn in reversed(FRAME_RE.findall(b))] for b in blocks]
    if len(samples) < 2:
        return None
    pick = _pick_frame(project, [(f, "", fn) for f, fn in reversed(harness.stable_frames(samples))])
    if pick is None or pick.startswith("harnesses/"):  # the samples share no frame of the project
        pick = _pick_frame(project, [(f, "", fn) for f, fn in reversed(samples[-1])])
    return pick


# What the C library prints when it finds damaged memory. The code that runs then is rarely the code that did the damage.
HEAP_DAMAGE = re.compile(r"^(?:(?:free|malloc|realloc|munmap_chunk|malloc_consolidate)\(\): |double free or corruption|corrupted (?:size|double-linked|unsorted)"
                         r"|Fatal glibc error: malloc)", re.MULTILINE)


def classify_artifact(project: Project, target: str, path: Path) -> dict:
    """Replay a libFuzzer crash/timeout/oom input and turn it into a finding record."""
    kind = next((v for k, v in ARTIFACT_KINDS.items() if path.name.startswith(k)), "native-crash")
    unit = int(project.option(target, "timeout", 25))
    env = _env(project, target, None)
    env["BIOFUZZ_HANG_SECONDS"] = str(unit)
    notes_file = Path(tempfile.mkdtemp()) / "notes.jsonl"
    env["BIOFUZZ_NOTES_FILE"] = str(notes_file)
    data = path.read_bytes()
    cmd = [sys.executable, "-X", "faulthandler", str(project.harness(target)), "--finding", str(path)]
    try:
        res = _run_captured(cmd, env, timeout=unit * 3 + 60)
        out, err, rc = res.stdout, res.stderr, res.returncode
    except subprocess.TimeoutExpired as e:
        out, err, rc = (e.stdout or ""), (e.stderr or ""), None
        out = out.decode(errors="replace") if isinstance(out, bytes) else out
        err = err.decode(errors="replace") if isinstance(err, bytes) else err
    rec = None
    start = out.find("{")
    if rc == 1 and start >= 0:
        try:
            rec = json.loads(out[start:])
        except json.JSONDecodeError:
            rec = None
    if rec:  # the input raises a Python exception when replayed alone: an ordinary finding
        rec["note"] = f"libFuzzer reported this input as {kind}; replayed alone it raises a Python exception."
        return rec
    pick = hang_pick(project, err) or _pick_frame(project, FRAME_RE.findall(err))
    if kind == "native-crash" and HEAP_DAMAGE.search(err):
        pick = ""  # one bug stops at another place for each input, so the place would open an issue each time
    reproduced = rc != 0
    label = {"native-crash": "native crash", "hang": "hang", "out-of-memory": "out of memory"}[kind]
    sig = f"{label} in {pick}" if pick else f"{label}" + ("" if reproduced else " (did not reproduce alone)")
    notes: list = []
    if notes_file.exists():  # written line by line as the harness decodes the input
        notes = [json.loads(line) for line in notes_file.read_text().splitlines() if line.strip()]
        notes_file.unlink()
    return {
        "target": target,
        "kind": kind,
        "signature": sig,
        "exception": "",
        "message": f"libFuzzer reported {path.name.split('-')[0]}",
        "traceback": err[-8000:],
        "input_b64": base64.b64encode(data).decode(),
        "input_len": len(data),
        "notes": notes,
        "reproducer": "",
        "hits": 1,
        "reproduced": reproduced,
    }


def _merge_native(findings: Path, rec: dict) -> None:
    path = findings / f"finding-{hashlib.sha1(bugs.identity(rec).encode()).hexdigest()[:12]}.json"
    if path.exists():
        old = json.loads(path.read_text())
        hits, found = old.get("hits", 1) + rec.get("hits", 1), search.merge(old.get("found"), rec.get("found"))
        old = bugs.combine(old, rec)
        path.write_text(json.dumps({**old, "hits": hits, "found": found}, indent=1))
    else:
        path.write_text(json.dumps(rec, indent=1))


def _quarantine(data_hash: str, dirs: list[Path]) -> None:
    for d in dirs:
        for p in d.iterdir():
            if p.is_file() and _sha1(p.read_bytes()) == data_hash:
                p.unlink()


def minimize(project: Project, target: str, corpus: Path, seeds: Path) -> None:
    harness = project.harness(target)
    if not os.access(harness, os.X_OK):  # libFuzzer re-executes the harness file itself for -merge
        harness.chmod(harness.stat().st_mode | 0o111)
    with tempfile.TemporaryDirectory() as tmp:
        merged = Path(tmp) / "merged"
        merged.mkdir()
        cmd = _harness_cmd(project, target) + ["-merge=1", *_libfuzzer_flags(project, target), f"-artifact_prefix={tmp}/",
                                                str(merged), str(corpus), str(seeds)]
        res = _run_bounded(cmd, _env(project, target, Path(tmp) / "ignored"),
                           float(project.option(target, "merge_seconds", MERGE_SECONDS)), _idle_limit(project, target))
        if res.returncode != 0 or not any(merged.iterdir()):
            print("corpus merge failed; keeping the unminimized corpus\n" + res.stdout[-2000:] + res.stderr[-2000:])
            return
        shutil.rmtree(corpus)
        shutil.copytree(merged, corpus)


REPLAY_RESTARTS = 40  # inputs that may kill the coverage replay before it is given up
REPLAY_STOPS_PER_SAVE = 3  # stops after the same save before every input since that save is left out


def _coverage_run(project: Project, target: str, roots: list[Path], tmp: Path, name: str) -> tuple[Path, Path] | None:
    """Replay ``roots`` under coverage.py; return (data file, rc file), or None when nothing was measured.

    An input that kills the replay (a native crash, the memory limit) does not cost the report:
    the harness saves its coverage data as it goes (see ``_replay`` in :mod:`biofuzz.harness`), and
    the replay starts again after that input. The parts are combined into one data file.
    """
    env = _env(project, target, tmp / "ignored")
    rc = tmp / "coveragerc"
    # Some projects install their own tests with the package. Those lines are no code to fuzz.
    own_tests = ", ".join(f"**/{p}/**/tests/**" for p in project.packages)
    rc.write_text(f"[run]\nsource_pkgs = {', '.join(project.packages)}\nomit = {own_tests}\n")
    data = tmp / f".coverage-{name}"
    state = tmp / f"replay-{name}.json"
    env["BIOFUZZ_REPLAY_STATE"] = str(state)
    deadline = time.time() + float(project.option(target, "coverage_seconds", COVERAGE_SECONDS))
    parts: list[Path] = []
    start, skip, stops = 0, [], 0
    for attempt in range(REPLAY_RESTARTS + 1):
        part = tmp / f".coverage-{name}-part{attempt}"
        state.unlink(missing_ok=True)
        env["BIOFUZZ_REPLAY_FROM"], env["BIOFUZZ_REPLAY_SKIP"] = str(start), ",".join(map(str, skip))
        res = _run_bounded([sys.executable, "-m", "coverage", "run", f"--data-file={part}", f"--rcfile={rc}",
                            str(project.harness(target)), "--replay", *map(str, roots)],
                           env, max(1.0, deadline - time.time()), _idle_limit(project, target))
        if part.exists():
            parts.append(part)
        try:
            progress = json.loads(state.read_text())
        except (OSError, ValueError):
            progress = None
        if res.returncode == 0 or (progress and progress.get("done")):
            break
        print(f"coverage replay ({name}) stopped with code {res.returncode}"
              + (f" at input {progress['current']} of {progress['files']}" if progress else " before the first input")
              + "\n" + res.stdout[-1000:] + res.stderr[-2000:], flush=True)
        if progress is None or time.time() >= deadline:
            break
        saved, current = int(progress["saved"]), int(progress["current"])
        stops = stops + 1 if saved == start else 1
        if stops >= REPLAY_STOPS_PER_SAVE and current not in skip:
            # Corrupted memory often ends the process a few inputs after the input that corrupted
            # it, so leaving out the inputs that were running did not help: leave out every input
            # since the save and go on after them.
            skip, start, stops = skip + list(range(saved, current + 1)), current + 1, 0
        else:
            start, skip = saved, skip + [current]
    if not parts:
        return None
    if skip:
        print(f"coverage replay ({name}): left out {len(skip)} inputs that ended the process", flush=True)
    subprocess.run([sys.executable, "-m", "coverage", "combine", f"--data-file={data}", f"--rcfile={rc}", "-q",
                    *map(str, parts)], check=True)
    return (data, rc) if data.exists() else None


def measure_coverage(project: Project, target: str, corpus: Path, seeds: Path, out: Path) -> dict:
    """Replay the corpus under coverage.py; write coverage.json (per file) and coverage-html/.

    Importing a package runs every ``def``, ``class`` and module-level line, so a harness that does
    nothing still "covers" a third of a typical project. The harness is therefore also run on no
    inputs at all; the lines that run executes are the *import baseline*. ``lines_fuzzed`` counts
    only lines beyond the baseline, out of ``lines_reachable`` (all lines minus the baseline), and
    that ratio (``reach_pct``) is what the dashboard leads with. For released programs, see :mod:`biofuzz.programs`.
    """
    if project.release_command:
        return _measure_programs(project, target, [corpus, seeds], out)
    cov = [sys.executable, "-m", "coverage"]
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        empty = tmp / "empty"
        empty.mkdir()
        full = _coverage_run(project, target, [corpus, seeds], tmp, "corpus")
        if full is None:
            return {"lines_covered": 0, "lines_total": 0, "line_pct": 0.0}
        data, rc = full
        report = tmp / "cov.json"
        subprocess.run(cov + ["json", f"--data-file={data}", f"--rcfile={rc}", "-o", str(report), "-q"], check=True)
        shutil.rmtree(out / "coverage-html", ignore_errors=True)
        subprocess.run(cov + ["html", f"--data-file={data}", f"--rcfile={rc}", "-d", str(out / "coverage-html"), "-q",
                              "--title", f"{project.display_name or project.name} / {target}: lines reached by the fuzzing corpus"],
                       check=True)
        raw = json.loads(report.read_text())
        base_raw = {"files": {}}
        base = _coverage_run(project, target, [empty], tmp, "import")
        if base is not None:
            base_report = tmp / "base.json"
            subprocess.run(cov + ["json", f"--data-file={base[0]}", f"--rcfile={rc}", "-o", str(base_report), "-q"],
                           check=True)
            base_raw = json.loads(base_report.read_text())

    def rel(fname: str) -> str:
        norm = fname.replace("\\", "/")
        return next((p + "/" + norm.rsplit(f"/{p}/", 1)[1] for p in project.packages if f"/{p}/" in norm), norm)

    baseline = {rel(f): set(info["executed_lines"]) for f, info in base_raw["files"].items()}
    return _write_coverage(out, {rel(f): (info["executed_lines"], info["missing_lines"]) for f, info in raw["files"].items()}, baseline)


def _write_coverage(out: Path, lines: dict, baseline: dict[str, set[int]]) -> dict:
    """Write coverage.json from the (executed, missing) lines per file; return the totals for stats.json."""
    files = {name: {"executed": sorted(ran), "missing": sorted(missed), "import": sorted(baseline.get(name, set()) & set(ran))}
             for name, (ran, missed) in lines.items()}
    (out / "coverage.json").write_text(json.dumps({"files": files}))
    covered = sum(len(f["executed"]) for f in files.values())
    total = covered + sum(len(f["missing"]) for f in files.values())
    imported = sum(len(f["import"]) for f in files.values())
    fuzzed, reachable = covered - imported, total - imported
    return {"lines_covered": covered, "lines_total": total, "line_pct": round(100.0 * covered / total, 3) if total else 0.0,
            "lines_import": imported, "lines_fuzzed": fuzzed, "lines_reachable": reachable,
            "reach_pct": round(100.0 * fuzzed / reachable, 3) if reachable else 0.0}


def _measure_programs(project: Project, target: str, roots: list[Path], out: Path) -> dict:
    """Replay the corpus with the programs of the coverage build (:mod:`biofuzz.programs`), one replay per CPU."""
    build = programs.folder(project)
    if build is None:
        print("no coverage build of the programs on this machine: no line coverage", flush=True)
        return {}
    inputs = sorted(p for root in roots for p in root.iterdir() if p.is_file())
    shards = max(1, min(os.cpu_count() or 1, len(inputs)))
    limit = float(project.option(target, "coverage_seconds", COVERAGE_SECONDS))
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        started, searched = tmp / "started", tmp / "searched"
        started.mkdir()
        searched.mkdir()
        programs.start_all(build, started)
        env = {**_env(project, target, tmp / "ignored"), **programs.environment(build, searched)}

        def replay(shard: int) -> None:
            part = tmp / f"inputs-{shard}"
            part.mkdir()
            for i, path in enumerate(inputs[shard::shards]):
                (part / f"{i:06}").symlink_to(path)
            res = _run_bounded([*_harness_cmd(project, target), "--replay", str(part)], env, limit, _idle_limit(project, target))
            if res.returncode != 0:
                print(f"coverage replay {shard + 1} of {shards} stopped with code {res.returncode}: the rest of its inputs is not counted\n"
                      + res.stdout[-1000:] + res.stderr[-2000:], flush=True)

        with ThreadPoolExecutor(shards) as pool:
            list(pool.map(replay, range(shards)))
        try:
            lines, baseline = programs.read_lines(build, searched), programs.read_lines(build, started) or {}
        except (OSError, RuntimeError) as e:  # LLVM tools are missing or of another version: keep the results of the fuzzing
            print(f"no line coverage: {e}", flush=True)
            return {}
        if lines is None:
            print("no line coverage: the coverage replay started no program", flush=True)
            return {}
    programs.write_html(build, lines, out / "coverage-html",
                        f"{project.display_name or project.name} / {target}: lines reached by the fuzzing corpus")
    return _write_coverage(out, lines, {name: ran for name, (ran, _) in baseline.items()})


def _merge_worker_findings(findings: Path) -> None:
    """Fold the workers' finding files into one per signature: shortest input, hits added up, earliest failure."""
    for wdir in sorted(findings.glob(".w*")):
        for path in sorted(wdir.glob("finding-*.json")):
            rec = json.loads(path.read_text())
            dest = findings / path.name
            if dest.exists():
                old = json.loads(dest.read_text())
                hits = old.get("hits", 1) + rec.get("hits", 1)
                found = search.merge(old.get("found"), rec.get("found"))
                rec = bugs.combine(old, rec)
                rec["hits"] = hits
                rec["found"] = found
            dest.write_text(json.dumps(rec, indent=1))
        shutil.rmtree(wdir, ignore_errors=True)


def _replay_finding(project: Project, target: str, rec: dict) -> tuple[dict | None, str, int | None]:
    """Replay the input of a finding alone: what it shows (None when it passes), stderr and the exit code (None: it did not end)."""
    unit = int(project.option(target, "timeout", 25))
    env = _env(project, target, None)
    env["BIOFUZZ_HANG_SECONDS"] = str(unit)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "input.bin"
        src.write_bytes(base64.b64decode(rec["input_b64"]))
        try:
            res = _run_captured([sys.executable, str(project.harness(target)), "--finding", str(src)], env, timeout=unit * 3 + 60)
        except subprocess.TimeoutExpired:
            return None, "", None
    again = None
    if res.returncode == 1 and "{" in res.stdout:
        try:
            again = json.loads(res.stdout[res.stdout.index("{"):])
        except json.JSONDecodeError:
            pass
    return again, res.stderr, res.returncode


def confirm_findings(project: Project, target: str, findings: Path, run: dict) -> None:
    """Keep a finding only if a plain replay of its input alone fails too, and describe it as the replay does.

    A hang can cross the time limit on a busy machine and finish in a second alone. A wrong result
    or a crash can depend on state that earlier inputs left in the same process: issue 95 came from
    ids that one Mauve file left for the next. Such an input is counted as unreproduced instead of
    filed, because the open-issue check, which replays it alone, would close and reopen its issue.

    The same failure can look different while fuzzing: Atheris turns ``x > 0`` into ``0 < x``, which changes the
    message, and Numba code runs as Python. The replay runs the project as users do, and the open-issue check
    sees the same, so its record is the one to file. When it names another bug, a second replay must agree.
    """
    for path in sorted(findings.glob("finding-*.json")):
        rec = json.loads(path.read_text())
        kind = rec.get("kind")
        if kind not in ("hang", "wrong-result", "crash"):
            continue
        again, err, rc = _replay_finding(project, target, rec)
        if rc is None:
            continue  # it did not even end: keep it
        if kind == "hang":
            pick = hang_pick(project, err) if rc == 1 and not again else None
            if again and again.get("kind") == "hang" or pick or rc in harness.OOM_EXITS:
                continue
        if again:
            same = bugs.identity(again) == bugs.identity(rec)
            if not same:
                second = _replay_finding(project, target, rec)[0]
                same = second is not None and bugs.identity(second) == bugs.identity(again)
            if same:
                _describe_as(path, rec, again)
                continue
            print(f"{rec['signature']}: each replay alone fails in another way; not a finding", flush=True)
        else:
            print(f"{rec['signature']}: the input passes when replayed alone; not a finding", flush=True)
        run["unreproduced"][kind] = run["unreproduced"].get(kind, 0) + rec.get("hits", 1)
        path.unlink()


def _describe_as(path: Path, rec: dict, again: dict) -> None:
    """Put the record of the replay in place of the one from fuzzing. A finding that proves to be another known one joins it."""
    new = {**again, **{k: rec[k] for k in ("hits", "found", "note") if k in rec}}
    if bugs.identity(again) == bugs.identity(rec):
        variants = {sig: data for sig, data in (rec.get("variants") or {}).items() if sig != again["signature"]}
        path.write_text(json.dumps({**new, "variants": variants} if variants else new, indent=1))
        return
    print(f"{rec['signature']}: replayed alone, it is {again['signature']}", flush=True)
    path.unlink()
    _merge_native(path.parent, new)


def minimize_findings(project: Project, target: str, findings: Path, total_seconds: int = 600) -> None:
    """Shrink each finding's input (settings back to defaults first), keeping its signature."""
    per = int(project.option(target, "minimize_seconds", 45))
    unit = int(project.option(target, "timeout", 25))
    deadline = time.time() + total_seconds
    paths = sorted(findings.glob("finding-*.json"), key=lambda p: json.loads(p.read_text()).get("hits", 1))
    for path in paths:
        rec = json.loads(path.read_text())
        if rec.get("kind") not in ("wrong-result", "crash") or time.time() + per > deadline:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "input.bin", Path(tmp) / "min.json"
            src.write_bytes(base64.b64decode(rec["input_b64"]))
            env = _env(project, target, None)
            env.update(BIOFUZZ_MINIMIZE_OUT=str(dst), BIOFUZZ_MINIMIZE_SECONDS=str(per), BIOFUZZ_HANG_SECONDS=str(per + unit * 2))
            try:
                _run_captured([sys.executable, str(project.harness(target)), "--minimize", str(src)], env, timeout=per + unit * 2 + 30)
            except subprocess.TimeoutExpired:
                pass
            if not dst.exists():
                continue
            try:
                new = json.loads(dst.read_text())
            except json.JSONDecodeError:
                continue
        if bugs.identity(new) != bugs.identity(rec):
            continue
        new["hits"] = rec.get("hits", 1)
        new["minimized"] = {"from": rec["input_len"], "to": new["input_len"]}
        for k in ("note", "suppressed", "found", "variants"):
            if k in rec:
                new[k] = rec[k]
        path.write_text(json.dumps(new, indent=1))
        print(f"minimized {rec['signature'][:80]}: {rec['input_len']} -> {new['input_len']} bytes", flush=True)


def assert_findings(project: Project, findings: Path, total_seconds: int = 600) -> None:
    """Let the scripts of wrong results fail with an ``assert`` where that is possible, see :mod:`biofuzz.asserts`."""
    deadline = time.time() + total_seconds
    for path in sorted(findings.glob("finding-*.json")):
        rec = json.loads(path.read_text())
        if rec.get("kind") == "wrong-result" and rec.get("reproducer") and time.time() < deadline:
            print(f"[biofuzz] script of {rec['signature']}: {add_assert(project, rec)}", flush=True)
            path.write_text(json.dumps(rec, indent=2))


def _checkout(project: Project) -> Path | None:
    checkout = Path("upstream") / project.name
    return checkout.resolve() if checkout.is_dir() else None


def add_assert(project: Project, finding: dict) -> str:
    return asserts.add(finding, asserts.load(project.harness_dir.parent), _checkout(project))


def check_script(project: Project, finding: dict) -> str:
    return asserts.shows_error(finding, _checkout(project))


def run_target(project: Project, target: str, seconds: int, corpus_root: Path, out_root: Path,
               upstream_commit: str = "", coverage: bool = True, workers: int | None = None,
               plateau: int | None = None) -> dict:
    if target not in project.targets:
        raise SystemExit(f"{project.name} has no target {target!r}; targets: {', '.join(project.targets)}")
    # slow targets (e.g. one that trains models) leave time for minimizing and replaying the corpus
    seconds = min(seconds, int(project.option(target, "max_seconds", seconds)))
    workers = workers or worker_count(project, target)
    plateau = int(project.option(target, "plateau_seconds", PLATEAU_SECONDS)) if plateau is None else plateau
    corpus = (corpus_root / project.name / target).resolve()
    out = (out_root / project.name / target).resolve()
    findings = out / "findings"
    for d in (corpus, findings):
        d.mkdir(parents=True, exist_ok=True)
    files_before, _ = _dir_stats(corpus)

    with tempfile.TemporaryDirectory() as tmp:
        seeds = Path(tmp) / "seeds"
        if project.seeds(target).exists():
            shutil.copytree(project.seeds(target), seeds)
        else:
            seeds.mkdir()
        generated = prepare(project, target, seeds, Path(tmp))
        record = search.Campaign(Path(tmp) / "search", workers, corpus, seeds, int(project.option(target, "max_len", 4096)))
        t0 = time.time()
        run = {"execs": 0, "edges": 0, "features": 0, "restarts": 0, "workers": workers, "rss_growth_mb": 0,
               "unreproduced": {}}
        shared = _Shared()
        lock = threading.Lock()
        errors: list[BaseException] = []

        def work(w: int) -> None:
            mine = findings / f".w{w}"
            mine.mkdir(parents=True, exist_ok=True)
            handled: set[str] = set()
            for attempt in range(MAX_RESTARTS + 1):
                left = int(seconds - (time.time() - t0))
                if attempt and (left < 10 or shared.stop.is_set()):
                    break
                r = _fuzz_once(project, target, corpus, seeds, mine, max(left, 1), out / f"fuzz-{w}-{attempt}.log",
                               workers=workers, worker=w, shared=shared, record=record)
                new_inputs = record.new_inputs()  # the other workers go on while an artifact is replayed
                with lock:
                    run["execs"] += r["execs"]
                    run["edges"], run["features"] = max(run["edges"], r["edges"]), max(run["features"], r["features"])
                    run["restarts"] += 1 if attempt else 0
                    run["rss_growth_mb"] = max(run["rss_growth_mb"], r["rss"] - r["rss_start"])
                if r["exit_code"] == 0:
                    break
                artifacts = [p for p in mine.iterdir()
                             if p.name.startswith(tuple(ARTIFACT_KINDS)) and p.name not in handled]
                if not artifacts:
                    if not r["started"] and r["loading"]:
                        # A native crash while libFuzzer runs the corpus at startup, and a deadlock in
                        # its crash handler that leaves no artifact (biopython motifs, December 2026):
                        # the harness works, so this is a restart, not a broken harness.
                        print(f"libFuzzer exited with {r['exit_code']} while it loaded the corpus, "
                              "without an artifact; restarting", flush=True)
                        continue
                    if not r["started"] or r["execs"] == 0:
                        raise HarnessError(f"{project.name}/{target} did not start:\n{r['tail']}")
                    print(f"libFuzzer exited with {r['exit_code']} without an artifact; restarting", flush=True)
                    continue
                if shared.stop.is_set():
                    # The campaign stopped this process with SIGINT. Code that turns the interrupt
                    # into an exit (Lightning calls sys.exit(1)) leaves a crash artifact that is
                    # not a bug: issue 193 was filed and reopened from such artifacts.
                    for a in artifacts:
                        print(f"libFuzzer wrote {a.name} while the campaign stopped it; not a finding", flush=True)
                        a.unlink()
                    break
                for a in artifacts:
                    handled.add(a.name)
                    rec = classify_artifact(project, target, a)
                    if not rec.get("reproduced", True):
                        # Memory that builds up over millions of inputs, a slow moment on a busy
                        # machine, or a native crash that the input alone does not cause: the input
                        # is not to blame, so this is a restart, not a finding. Filed, it would close
                        # and reopen, because the open-issue check replays the input alone.
                        with lock:
                            run["unreproduced"][rec["kind"]] = run["unreproduced"].get(rec["kind"], 0) + 1
                        print(f"libFuzzer reported {a.name} but the input passes alone "
                              f"(rss grew {r['rss'] - r['rss_start']} MB in this process); restarting", flush=True)
                        a.unlink()
                        continue
                    rec["found"] = record.failure(a.read_bytes(), new_inputs)
                    print(f"*** FINDING {rec['signature']} (libFuzzer {a.name}); "
                          "restarting for the time left", flush=True)
                    with lock:
                        _merge_native(findings, rec)
                        _quarantine(_sha1(a.read_bytes()), [corpus, seeds])
                    a.unlink()

        def guarded(w: int) -> None:
            try:
                work(w)
            except BaseException as e:  # noqa: BLE001 - reported by the main thread
                errors.append(e)
                shared.stop.set()

        def watchdog() -> None:
            floor = min(MIN_SECONDS, max(30, seconds // 2))
            while not done.wait(5):
                idle = time.time() - shared.last_new
                # Loading the corpus of a slow target can take longer than a short limit.
                limit = plateau if shared.loaded else max(plateau, PLATEAU_SECONDS)
                if plateau and time.time() - t0 >= floor and idle >= limit and not shared.stop.is_set():
                    print(f"no new coverage for {int(idle)}s: stopping early (plateau)", flush=True)
                    shared.plateau = True
                    shared.stop.set()
                if shared.stop.is_set():
                    with shared.lock:
                        for proc in list(shared.procs):
                            if proc.poll() is None:
                                proc.send_signal(signal.SIGINT)

        done = threading.Event()
        threads = [threading.Thread(target=guarded, args=(w,), daemon=True) for w in range(workers)]
        dog = threading.Thread(target=watchdog, daemon=True)
        dog.start()
        for t in threads:
            t.start()
        try:
            for t in threads:
                t.join()
        except BaseException:  # Ctrl-C reaches only this process: the workers run in groups of their own
            shared.stop.set()
            with shared.lock:
                for proc in shared.procs:
                    _kill_group(proc)
            raise
        done.set()
        dog.join()
        if errors:
            raise errors[0]
        wall = time.time() - t0
        _merge_worker_findings(findings)
        run.update(new_inputs=record.new_inputs(), checks=record.checks(),
                   test_version=search.version_now(project.harness_dir, target))
        confirm_findings(project, target, findings, run)
        minimize(project, target, corpus, seeds)
        cov = measure_coverage(project, target, corpus, seeds, out) if coverage else {}
        minimize_findings(project, target, findings)
        assert_findings(project, findings)
    for p in findings.iterdir():  # leftover slow-unit-* files are not findings
        if p.is_file() and not p.name.startswith("finding-"):
            p.unlink()

    files, size = _dir_stats(corpus)
    found = [json.loads(p.read_text()) for p in sorted(findings.glob("finding-*.json"))]
    for f in found:
        k = project.suppressed(target, f["signature"])
        if k:
            f["suppressed"] = {"reason": k.reason, "link": k.link}
    stats = {
        "project": project.name,
        "target": target,
        "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "upstream_commit": upstream_commit,
        "seconds": seconds,
        "wall_seconds": round(wall, 1),
        "stopped_on_plateau": shared.plateau,
        **run,
        "generated_seeds": generated,
        "corpus_files_before": files_before,
        "corpus_files": files,
        "corpus_bytes": size,
        **cov,
        "findings": [{k: f.get(k) for k in ("signature", "kind", "hits", "suppressed")} for f in found],
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats
