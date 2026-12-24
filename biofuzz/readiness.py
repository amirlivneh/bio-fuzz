"""Answer what a maintainer asks first, for every open issue, and compare releases.

For one project this module

* builds an isolated environment for the development branch and for each of the latest releases
  (git tags), with the project's own install commands;
* replays the saved input of every open issue in each environment and writes the result into the
  issue's *Upstream status* block: which releases are affected, whether an earlier release gives
  the right answer (a regression), and which upstream issues look related;
* runs each target's corpus on the latest release and on the development branch and reports
  values that changed (the regression oracle). No hand-written reference is needed: the last
  release is the reference.

Nothing here talks to the upstream repository except read-only searches.
"""

from __future__ import annotations

import base64
import collections
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from . import campaign, harness, issues
from .project import Project

_VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)(?:\.(\d+))?$")
_COMPACT_VERSION_RE = re.compile(r"^[a-z]+-(\d)(\d\d)$")  # Biopython tags version 1.89 as "biopython-189"
RTOL, ATOL = 1e-3, 1e-5
CONFIRM_TRIES = 5
PATIENCE = 4  # times the time limit, for a replay of a finding that is not a hang


def release_tags(repo: str, count: int = 3) -> list[str]:
    """The newest patch release of each of the last ``count`` minor versions, oldest first."""
    out = subprocess.run(["git", "ls-remote", "--tags", "--refs", repo], capture_output=True, text=True, timeout=120)
    newest: dict[tuple[int, int], tuple[int, str]] = {}
    for line in out.stdout.splitlines():
        tag = line.split("refs/tags/", 1)[-1].strip()
        m = _VERSION_RE.match(tag) or _COMPACT_VERSION_RE.match(tag)
        if not m:
            continue
        major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0) if m.re is _VERSION_RE else 0
        if (major, minor) not in newest or newest[(major, minor)][0] < patch:
            newest[(major, minor)] = (patch, tag)
    return [newest[k][1] for k in sorted(newest)][-count:]


def child_env(parent: Path, env_dir: Path) -> str:
    """Create a virtual environment that also sees every package of ``parent``. Returns an error, or ""."""
    res = subprocess.run([str(parent), "-m", "venv", "--system-site-packages", str(env_dir)], capture_output=True, text=True)
    if res.returncode != 0:
        return res.stderr[-500:] or "venv failed"
    # When the parent is itself a virtual environment, --system-site-packages skips its packages: pass them on.
    code = "import json, site, sys; print(json.dumps([sys.prefix != sys.base_prefix, site.getsitepackages()]))"
    nested, dirs = json.loads(subprocess.run([str(parent), "-c", code], capture_output=True, text=True, check=True).stdout)
    if nested:
        own = subprocess.run([str(env_dir / "bin" / "python"), "-c", "import site; print(site.getsitepackages()[0])"],
                             capture_output=True, text=True, check=True).stdout.strip()
        Path(own, "zz-biofuzz-parent.pth").write_text("".join(f"import site; site.addsitedir({d!r})\n" for d in dirs))
    return ""


def build_env(project: Project, ref: str, root: Path, log=print) -> Path | None:
    """A virtual environment with the project installed at ``ref``; returns its python, or None.

    The environment sees the packages of the interpreter running bio-fuzz (PyTorch, Atheris,
    bio-fuzz itself), so only the project and what it pins are installed.
    """
    env_dir = (root / re.sub(r"[^A-Za-z0-9_.-]", "_", ref)).resolve()
    python = env_dir / "venv" / "bin" / "python"
    if (env_dir / "ok").exists():
        return python
    env_dir.mkdir(parents=True, exist_ok=True)
    error = child_env(Path(sys.executable), env_dir / "venv")
    if error:
        log(f"could not create an environment for {ref}: {error}")
        return None
    env = dict(os.environ, VIRTUAL_ENV=str(env_dir / "venv"), PIP_DISABLE_PIP_VERSION_CHECK="1")
    env["PATH"] = f"{env_dir / 'venv' / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    env.pop("PYTHONPATH", None)
    for cmd in project.meta(ref)["install"]:
        res = subprocess.run(["bash", "-ec", cmd], cwd=env_dir, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            log(f"{project.name} {ref}: install failed at `{cmd}`\n{(res.stdout + res.stderr)[-1500:]}")
            return None
    (env_dir / "ok").write_text(ref)
    return python


def _extend(env: dict, extra: dict | None) -> None:
    for key, value in (extra or {}).items():
        env[key] = os.pathsep.join(filter(None, [value, env.get(key, "")])) if key == "PYTHONPATH" else value


def replay(python: Path, project: Project, target: str, data: bytes, runner: list[str] | None = None,
           extra_env: dict | None = None, patient: bool = False) -> dict:
    """Run one input in an environment. status: fails (finding in ``finding``), passes, untestable.

    ``runner`` is what python runs before the harness's path, see :mod:`biofuzz.shim`.
    ``patient`` is for a finding that is not about time: the first replay on a new version can spend longer
    than the usual limit on compiling (Numba), and must not be mistaken for a hang."""
    unit = int(project.option(target, "timeout", 25))
    env = campaign._env(project, target, None)
    env["BIOFUZZ_HANG_SECONDS"] = str(unit)
    if patient:
        env["BIOFUZZ_REPLAY_SCALE"] = str(PATIENCE)
    _extend(env, extra_env)
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as fh:
        fh.write(data)
    try:
        res = subprocess.run([str(python), *(runner or []), str(project.harness(target)), "--finding", fh.name], env=env,
                             capture_output=True, text=True, errors="replace", timeout=unit * (PATIENCE if patient else 1) * 3 + 120)
    except subprocess.TimeoutExpired:
        return {"status": "fails", "finding": {"signature": "hang", "kind": "hang"}}
    finally:
        os.unlink(fh.name)
    out = res.stdout
    if res.returncode == 0 and out.strip().endswith("null"):
        return {"status": "passes"}
    if res.returncode == 1:
        try:
            return {"status": "fails", "finding": json.loads(out[out.rindex("\n{\n") + 1:] if "\n{\n" in out else out)}
        except ValueError:
            pass
        if "Hang sample" in res.stderr or "Timeout (" in res.stderr:  # stopped by harness._sample_hang
            return {"status": "fails", "finding": {"signature": "hang", "kind": "hang"}}
    if res.returncode in harness.OOM_EXITS:
        return {"status": "fails", "finding": {"signature": "out of memory", "kind": "out-of-memory"}}
    if res.returncode < 0 or res.returncode > 1 and "Traceback" not in res.stderr:
        return {"status": "fails", "finding": {"signature": "native crash", "kind": "native-crash"}}
    # the harness itself does not run against this version (an API it uses does not exist there)
    return {"status": "untestable", "why": (res.stderr.strip().splitlines() or ["?"])[-1][:200]}


def _same_bug(signature: str, result: dict) -> str:
    """How one environment's result relates to the issue: fails, passes, other, untestable."""
    if result["status"] != "fails":
        return result["status"]
    got = result["finding"].get("signature", "")
    kinds = ("native crash", "hang", "out of memory")
    if got == signature or signature.startswith(got + ":") or got.startswith(signature + ":"):
        return "fails"
    if signature.startswith(kinds) and got.startswith(kinds):
        return "fails"
    return "other"


def status_lines(signature: str, dev: str, results: list[tuple[str, dict]], related: list[dict] | None,
                 dev_result: dict | None = None, never_worked: bool = False) -> tuple[list[str], list[str], bool]:
    """Markdown for the Upstream status block, evidence labels, and whether it is a regression.

    ``results`` is [(release tag, replay result)], oldest release first. ``dev_result`` is the
    replay on the development branch: when the input does not fail there, nothing can be said
    about releases (the bug is fixed, or it never reproduced from this input alone). With
    ``never_worked`` the search for the commit found that older versions refuse the input, so one that
    passes here is no proof of a regression.
    """
    if dev_result is not None and _same_bug(signature, dev_result) != "fails":
        return ([f"- Does not reproduce on the development branch (`{dev[:10]}`) from the saved input, so releases "
                 "were not compared.", *issues._related_lines(related)], [], False)
    states = [(tag, _same_bug(signature, r)) for tag, r in results]
    words = {"fails": "fails the same way", "passes": "passes", "other": "fails differently (inconclusive)",
             "untestable": "could not be tested (the harness does not run on this version)"}
    lines, labels, regression = [], [], False
    if not states:
        lines.append("- Releases affected: no release tags found to test.")
    else:
        latest_tag, latest = states[-1]
        if latest == "fails":
            lines.append(f"- **Affects the latest release, {latest_tag}**, as well as the development branch.")
            labels.append("affects-release")
        elif latest == "passes":
            lines.append(f"- **Not in a release yet:** {latest_tag} passes; the development branch (`{dev[:10]}`) fails.")
        else:
            lines.append(f"- Latest release {latest_tag}: {words[latest]}.")
        last_pass = next((tag for tag, st in reversed(states) if st == "passes"), None)
        if last_pass is not None:
            after = states[[t for t, _ in states].index(last_pass) + 1:]
            first_bad = next((tag for tag, st in after if st == "fails"), None)
            if never_worked:
                lines.append(f"- Not a regression: {last_pass} does not fail, but it cannot run this input (see *Introduced by*).")
            elif all(st != "passes" for _, st in after):
                regression = True
                labels.append("regression")
                lines.append(f"- **Regression:** {last_pass} passes; it fails "
                             + (f"since {first_bad}." if first_bad else "on the development branch only."))
        elif all(st == "fails" for _, st in states):
            lines.append(f"- Not a recent regression: fails in every release tested, back to {states[0][0]}.")
        lines.append("- Releases tested: " + "; ".join(f"{tag}: {words[st]}" for tag, st in states) + ".")
    lines += issues._related_lines(related)
    return lines, labels, regression


def check_issues(project: Project, api, envs: dict[str, Path], dev_commit: str, tags: list[str],
                 dry_run: bool = False, log=print, run_url: str = "") -> int:
    """Replay every open issue of the project on each release and update its Upstream status."""
    where = f"{project.name} commit {dev_commit[:10]}" + (f" ([run]({run_url}))" if run_url else "")
    done = 0
    for issue, data in issues.open_issue_inputs(api, project.name):
        marker = issues._MARKER_RE.search(issue["body"]).group(1).split("|", 2)
        target, signature = marker[1], marker[2]
        if target not in project.targets:
            continue
        if signature.startswith(issues.BEHAVIOR_CHANGE):
            # Such an input passes on every version: the finding is the difference between two of them.
            differs = still_differs(project, envs, target, signature, data, tags[-1] if tags else "", dev_commit)
            if differs is None:
                log(f"#{issue['number']}: the saved input could not be compared with the latest release")
                continue
            line = (f"- {tags[-1]} and the development branch (`{dev_commit[:10]}`) give "
                    f"{'different values' if differs else 'the same value'} for the saved input.")
            issues.update_readiness(api, issue, issues.readiness_block([line]), [], [], False, dry_run=dry_run, log=log)
            issues.mark_reproduction(api, issue, differs, where, dry_run=dry_run, log=log)
            done += 1
            continue
        patient = not signature.startswith("hang")
        results = [(tag, replay(envs[tag], project, target, data, patient=patient)) for tag in tags if tag in envs]
        finding = {"signature": signature, "message": issue.get("title", "").split("] ", 1)[-1],
                   "exception": (re.match(r"(\w+) in ", signature) or [None, ""])[1]}
        related = issues.related_upstream(api, project.repo, finding)
        dev_result = replay(envs[dev_commit], project, target, data, patient=patient) if dev_commit in envs else None
        lines, labels, regression = status_lines(signature, dev_commit, results, related, dev_result,
                                                  issues.never_worked(issue["body"]))
        drop = [lbl for lbl in ("affects-release", "regression") if lbl not in labels]
        issues.update_readiness(api, issue, issues.readiness_block(lines), labels, drop, regression,
                                dry_run=dry_run, log=log)
        done += 1
    return done


# --------------------------------------------------------------------------- regression oracle


def digest(python: Path, project: Project, target: str, corpus: Path, seconds: int,
           extra_env: dict | None = None) -> dict[str, dict] | None:
    """Run the corpus in one environment; {input sha1: record}. None when the harness cannot run."""
    env = campaign._env(project, target, None)
    _extend(env, extra_env)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "digest.jsonl"
        env["BIOFUZZ_DIGEST_FILE"] = str(out)
        try:
            res = subprocess.run([str(python), str(project.harness(target)), "--digest", str(corpus)], env=env,
                                 capture_output=True, text=True, errors="replace", timeout=seconds)
            if res.returncode != 0 and not out.exists():
                return None
        except subprocess.TimeoutExpired:
            pass  # keep what was written
        if not out.exists():
            return None
        records = {}
        for line in out.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            records[rec["input"]] = rec
        return records


def _close(a: float, b: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= ATOL + RTOL * max(abs(a), abs(b))


def _first_difference(a: dict, b: dict) -> tuple[str, object, object] | None:
    """The first recorded value that differs between two runs of one input: (check id, a, b)."""
    if a["outcome"] != b["outcome"]:
        return ("(outcome)", a["outcome"] or "passes", b["outcome"] or "passes")
    for x, y in zip(a["outputs"], b["outputs"]):
        if x["id"] != y["id"]:
            return None  # the harness took a different path; values are not comparable
        if "values" in x and "values" in y:
            if x["shape"] != y["shape"]:
                return (x["id"], f"shape {x['shape']}", f"shape {y['shape']}")
            if len(x["values"]) != len(y["values"]) or not all(_close(p, q) for p, q in zip(x["values"], y["values"])) \
                    or not _close(x["sum"], y["sum"]):
                return (x["id"], x["values"], y["values"])
        elif x.get("repr") != y.get("repr"):
            return (x["id"], x.get("repr"), y.get("repr"))
    return None


def behavior_changes(base: dict, base_again: dict, head: dict, target: str, base_name: str, head_name: str) -> list[dict]:
    """Findings for values that differ between the release and the development branch.

    An input counts only if the release gives the same answer twice (so the value is deterministic)
    and both versions end the same way: an input that newly fails is an ordinary finding, filed by
    the fuzzing run, and one that stopped failing is a fix.
    """
    found: dict[str, dict] = {}
    for sha, b in base.items():
        h, b2 = head.get(sha), base_again.get(sha)
        if h is None or b2 is None or _first_difference(b, b2) is not None:
            continue
        if b["outcome"] != h["outcome"]:
            continue
        diff = _first_difference(b, h)
        if diff is None:
            continue
        check, old, new = diff
        sig = f"{issues.BEHAVIOR_CHANGE}{check}"
        rec = found.get(sig)
        size = len(base64.b64decode(b["input_b64"]))
        if rec is not None:
            rec["hits"] += 1
            if size >= rec["input_len"]:
                continue
        hits = rec["hits"] if rec else 1
        found[sig] = {
            "target": target, "kind": "behavior-change", "signature": sig, "priority": "mid", "exception": "",
            "summary": f"The value checked by \"{check}\" differs between {base_name} and the development branch",
            "message": "", "traceback": "", "input_b64": b["input_b64"], "input_len": size,
            "notes": h.get("notes") or [], "reproducer": h.get("reproducer") or "", "hits": hits,
            "expected": issues_short(old), "got": issues_short(new), "value_names": [base_name, f"Development branch ({head_name[:10]})"],
            "why": issues.WHY["behavior-change"],
        }
    return list(found.values())


def still_differs(project: Project, envs: dict[str, Path], target: str, signature: str, data: bytes,
                  base_tag: str, dev: str) -> bool | None:
    """Whether a behavior-change issue's saved input still gives different values on the two versions.

    None when that cannot be told: a version is missing, the harness does not run on it, or the
    release does not give the same answer twice.
    """
    if base_tag not in envs or dev not in envs:
        return None
    seconds = int(project.option(target, "timeout", 25)) * 3 + 120
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "input.bin").write_bytes(data)
        runs = [digest(envs[ref], project, target, Path(tmp), seconds) for ref in (base_tag, base_tag, dev)]
    if not all(runs):
        return None
    base, again, head = runs
    if any(sha not in again or _first_difference(rec, again[sha]) is not None for sha, rec in base.items()):
        return None
    return any(f["signature"] == signature for f in behavior_changes(base, again, head, target, base_tag, dev))


def confirmed_changes(project: Project, envs: dict[str, Path], target: str, base: dict, again: dict, head: dict,
                      base_tag: str, dev: str, log=print) -> list[dict]:
    """:func:`behavior_changes` that remain when the input runs alone in a new process on each version.

    A value can depend on the inputs that ran before it, for example through memory that was never set.
    Such a difference says nothing about the versions. Another input may still show a real change of the
    same value, so the next one is tried, up to CONFIRM_TRIES inputs per value.
    """
    head, confirmed, tries = dict(head), {}, collections.Counter()
    while True:
        left = [f for f in behavior_changes(base, again, head, target, base_tag, dev)
                if f["signature"] not in confirmed and tries[f["signature"]] < CONFIRM_TRIES]
        if not left:
            return list(confirmed.values())
        for f in left:
            data = base64.b64decode(f["input_b64"])
            if still_differs(project, envs, target, f["signature"], data, base_tag, dev):
                confirmed[f["signature"]] = f
                continue
            tries[f["signature"]] += 1
            head.pop(hashlib.sha1(data).hexdigest(), None)
            log(f"{project.name}/{target}: {f['signature']}: not confirmed, the input alone gives no stable difference")


def issues_short(value: object) -> str:
    text = json.dumps(value) if isinstance(value, list) else str(value)
    return text if len(text) <= 600 else text[:600] + " ..."


def regression_report(project: Project, envs: dict[str, Path], dev: str, base_tag: str, corpora: Path,
                      seconds: int = 600, log=print) -> dict:
    """Compare the latest release with the development branch on every target's corpus."""
    targets = []
    for target in project.targets:
        if project.option(target, "regression", True) is False:
            continue
        corpus = corpora / project.name / target
        if not corpus.exists() or not any(corpus.iterdir()):
            continue
        base = digest(envs[base_tag], project, target, corpus, seconds)
        if base is None:
            log(f"{project.name}/{target}: the harness does not run on {base_tag}; skipped")
            continue
        again = digest(envs[base_tag], project, target, corpus, seconds) or {}
        head = digest(envs[dev], project, target, corpus, seconds) or {}
        found = confirmed_changes(project, envs, target, base, again, head, base_tag, dev, log=log)
        log(f"{project.name}/{target}: {len(base)} inputs compared between {base_tag} and {dev[:10]}, "
            f"{len(found)} values changed")
        targets.append({"target": target, "stats": {"compared": len(base)}, "findings": found})
    return {"project": project.name, "display_name": project.display_name or project.name, "repo": project.repo,
            "upstream_commit": dev, "environment": {"Compared with": base_tag}, "targets": targets}
