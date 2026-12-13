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
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .project import Project

DONE_RE = re.compile(r"#(\d+)\s+(?:DONE|INITED|NEW|REDUCE|pulse)\s+cov: (\d+) ft: (\d+) corp: (\d+)/")
EXECS_RE = re.compile(r"stat::number_of_executed_units: (\d+)")
FRAME_RE = re.compile(r'File "([^"]+)", line (\d+) in (\S+)')
ARTIFACT_KINDS = {"crash-": ("native-crash", "mid"), "timeout-": ("hang", "low"), "oom-": ("out-of-memory", "low")}
MAX_RESTARTS = 100


class HarnessError(RuntimeError):
    """The harness itself is broken (does not start, or imports fail)."""


def _sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def _dir_stats(d: Path) -> tuple[int, int]:
    files = [p for p in d.iterdir() if p.is_file()] if d.exists() else []
    return len(files), sum(p.stat().st_size for p in files)


def _env(project: Project, target: str, findings: Path | None) -> dict:
    env = dict(os.environ, BIOFUZZ_PACKAGES=",".join(project.packages), BIOFUZZ_TARGET=target)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(project.harness_dir), env.get("PYTHONPATH", "")]))
    if findings is not None:
        env["BIOFUZZ_FINDINGS_DIR"] = str(findings)
    return env


def _harness_cmd(project: Project, target: str) -> list[str]:
    # libFuzzer re-executes argv[0] for -merge, so run the harness through the interpreter
    # explicitly only where libFuzzer does not need to re-exec it.
    return [sys.executable, str(project.harness(target))]


def _libfuzzer_flags(project: Project, target: str) -> list[str]:
    return [
        f"-timeout={project.option(target, 'timeout', 25)}",
        f"-rss_limit_mb={project.option(target, 'rss_limit_mb', 4096)}",
        f"-max_len={project.option(target, 'max_len', 4096)}",
    ]


def _fuzz_once(project, target, corpus, seeds, findings, seconds, log) -> dict:
    cmd = _harness_cmd(project, target) + [
        str(corpus),
        str(seeds),
        f"-max_total_time={seconds}",
        *_libfuzzer_flags(project, target),
        "-print_final_stats=1",
        f"-artifact_prefix={findings}/",
    ]
    print("+", " ".join(cmd), flush=True)
    with open(log, "w") as fh:
        proc = subprocess.Popen(cmd, env=_env(project, target, findings), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace")
        assert proc.stdout is not None
        for line in proc.stdout:
            fh.write(line)
            if " NEW " not in line and " REDUCE " not in line:  # keep CI logs readable
                sys.stdout.write(line)
        rc = proc.wait()
    text = log.read_text(errors="replace")
    progress = DONE_RE.findall(text)
    execs = EXECS_RE.findall(text)
    return {
        "exit_code": rc,
        "execs": int(execs[-1]) if execs else (int(progress[-1][0]) if progress else 0),
        "edges": int(progress[-1][1]) if progress else 0,
        "features": int(progress[-1][2]) if progress else 0,
        "started": "INITED" in text or bool(progress),
        "tail": text[-3000:],
    }


def classify_artifact(project: Project, target: str, path: Path) -> dict:
    """Replay a libFuzzer crash/timeout/oom input and turn it into a finding record."""
    kind, priority = next((v for k, v in ARTIFACT_KINDS.items() if path.name.startswith(k)), ("native-crash", "mid"))
    unit = int(project.option(target, "timeout", 25))
    env = _env(project, target, None)
    env["BIOFUZZ_HANG_SECONDS"] = str(unit)
    notes_file = Path(tempfile.mkdtemp()) / "notes.jsonl"
    env["BIOFUZZ_NOTES_FILE"] = str(notes_file)
    data = path.read_bytes()
    cmd = [sys.executable, "-X", "faulthandler", str(project.harness(target)), "--finding", str(path)]
    try:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", timeout=unit * 3 + 60)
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
    frames = FRAME_RE.findall(err)  # faulthandler prints the most recent call first
    pick = None
    for fname, line, func in frames:
        norm = fname.replace("\\", "/")
        if "/harnesses/" in norm and "/site-packages/" not in norm:
            norm = "/" + norm.rsplit("/harnesses/", 1)[1]  # our harness dir is not the project's code
        if any(f"/{p}/" in norm for p in project.packages):
            rel = next(p + "/" + norm.rsplit(f"/{p}/", 1)[1] for p in project.packages if f"/{p}/" in norm)
            pick = f"{rel}:{func}"
            break
    if pick is None:
        for fname, line, func in frames:
            if "/harnesses/" in fname.replace("\\", "/"):
                pick = f"harnesses/{fname.replace(chr(92), '/').rsplit('/harnesses/', 1)[1]}:{func}"
                break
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
        "priority": priority,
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
    path = findings / f"finding-{hashlib.sha1(rec['signature'].encode()).hexdigest()[:12]}.json"
    if path.exists():
        old = json.loads(path.read_text())
        old["hits"] = old.get("hits", 1) + 1
        if rec["input_len"] < old["input_len"]:
            rec["hits"] = old["hits"]
            old = rec
        path.write_text(json.dumps(old, indent=1))
    else:
        path.write_text(json.dumps(rec, indent=1))


def _quarantine(data_hash: str, dirs: list[Path]) -> None:
    for d in dirs:
        for p in d.iterdir():
            if p.is_file() and _sha1(p.read_bytes()) == data_hash:
                p.unlink()


def minimize(project: Project, target: str, corpus: Path, seeds: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        merged = Path(tmp) / "merged"
        merged.mkdir()
        cmd = _harness_cmd(project, target) + ["-merge=1", *_libfuzzer_flags(project, target),
                                                str(merged), str(corpus), str(seeds)]
        res = subprocess.run(cmd, env=_env(project, target, Path(tmp) / "ignored"),
                             capture_output=True, text=True, errors="replace")
        if res.returncode != 0 or not any(merged.iterdir()):
            print("corpus merge failed; keeping the unminimized corpus\n" + res.stdout[-2000:] + res.stderr[-2000:])
            return
        shutil.rmtree(corpus)
        shutil.copytree(merged, corpus)


def measure_coverage(project: Project, target: str, corpus: Path, seeds: Path, out: Path) -> dict:
    """Replay the corpus under coverage.py; write coverage.json (per file) and coverage-html/."""
    with tempfile.TemporaryDirectory() as tmp:
        env = _env(project, target, Path(tmp) / "ignored")
        rc = Path(tmp) / "coveragerc"
        rc.write_text("[run]\nsource_pkgs = " + ", ".join(project.packages) + "\n")
        data = Path(tmp) / ".coverage"
        cov = [sys.executable, "-m", "coverage"]
        res = subprocess.run(cov + ["run", f"--data-file={data}", f"--rcfile={rc}", str(project.harness(target)),
                                    "--replay", str(corpus), str(seeds)], env=env, capture_output=True, text=True)
        if res.returncode != 0 or not data.exists():
            print("coverage replay failed\n" + res.stdout[-2000:] + res.stderr[-3000:])
            return {"lines_covered": 0, "lines_total": 0, "line_pct": 0.0}
        report = Path(tmp) / "cov.json"
        subprocess.run(cov + ["json", f"--data-file={data}", f"--rcfile={rc}", "-o", str(report), "-q"], check=True)
        shutil.rmtree(out / "coverage-html", ignore_errors=True)
        subprocess.run(cov + ["html", f"--data-file={data}", f"--rcfile={rc}", "-d", str(out / "coverage-html"), "-q",
                              "--title", f"{project.display_name or project.name} / {target}: lines reached by the fuzzing corpus"],
                       check=True)
        raw = json.loads(report.read_text())
    files = {}
    for fname, info in raw["files"].items():
        norm = fname.replace("\\", "/")
        rel = next((p + "/" + norm.rsplit(f"/{p}/", 1)[1] for p in project.packages if f"/{p}/" in norm), norm)
        files[rel] = {"executed": info["executed_lines"], "missing": info["missing_lines"]}
    (out / "coverage.json").write_text(json.dumps({"files": files}))
    t = raw["totals"]
    return {"lines_covered": t["covered_lines"], "lines_total": t["num_statements"],
            "line_pct": round(t["percent_covered"], 3)}


def run_target(project: Project, target: str, seconds: int, corpus_root: Path, out_root: Path,
               upstream_commit: str = "", coverage: bool = True) -> dict:
    if target not in project.targets:
        raise SystemExit(f"{project.name} has no target {target!r}; targets: {', '.join(project.targets)}")
    # slow targets (e.g. one that trains models) leave time for minimizing and replaying the corpus
    seconds = min(seconds, int(project.option(target, "max_seconds", seconds)))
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
        t0 = time.time()
        run = {"execs": 0, "edges": 0, "features": 0, "restarts": 0}
        handled: set[str] = set()
        for attempt in range(MAX_RESTARTS + 1):
            left = int(seconds - (time.time() - t0))
            if attempt and left < 10:
                break
            r = _fuzz_once(project, target, corpus, seeds, findings, max(left, 1), out / f"fuzz-{attempt}.log")
            run["execs"] += r["execs"]
            run["edges"], run["features"] = max(run["edges"], r["edges"]), max(run["features"], r["features"])
            run["restarts"] = attempt
            if r["exit_code"] == 0:
                break
            artifacts = [p for p in findings.iterdir()
                         if p.name.startswith(tuple(ARTIFACT_KINDS)) and p.name not in handled]
            if not artifacts:
                if not r["started"] or r["execs"] == 0:
                    raise HarnessError(f"{project.name}/{target} did not start:\n{r['tail']}")
                print(f"libFuzzer exited with {r['exit_code']} without an artifact; restarting", flush=True)
                continue
            for a in artifacts:
                handled.add(a.name)
                rec = classify_artifact(project, target, a)
                print(f"*** FINDING [{rec['priority']}] {rec['signature']} (libFuzzer {a.name}); "
                      "restarting for the time left", flush=True)
                _merge_native(findings, rec)
                _quarantine(_sha1(a.read_bytes()), [corpus, seeds])
                a.unlink()
        wall = time.time() - t0
        minimize(project, target, corpus, seeds)
        cov = measure_coverage(project, target, corpus, seeds, out) if coverage else {}
    for p in findings.iterdir():  # leftover slow-unit-* files are not findings
        if not p.name.startswith("finding-"):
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
        **run,
        "corpus_files_before": files_before,
        "corpus_files": files,
        "corpus_bytes": size,
        **cov,
        "findings": [{k: f.get(k) for k in ("signature", "kind", "priority", "hits", "suppressed")} for f in found],
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats
