"""Answer what a maintainer asks first, for every open issue.

For one project this module

* builds an isolated environment for the development branch and for each of the latest releases
  (git tags), with the project's own install commands;
* replays the saved input of every open issue in each environment and writes the result into the
  issue's *Upstream status* block: which releases are affected, and whether an earlier release
  gives the right answer (a regression).

Nothing here writes to the upstream repository.
"""

from __future__ import annotations

import json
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


def status_lines(signature: str, dev: str, results: list[tuple[str, dict]],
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
                 "were not compared."], [], False)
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
    return lines, labels, regression


def check_issues(project: Project, api, envs: dict[str, Path], dev_commit: str, tags: list[str],
                 dry_run: bool = False, log=print) -> int:
    """Replay every open issue of the project on each release and update its Upstream status."""
    done = 0
    for issue, data in issues.open_issue_inputs(api, project.name):
        marker = issues._MARKER_RE.search(issue["body"]).group(1).split("|", 2)
        target, signature = marker[1], marker[2]
        if target not in project.targets:
            continue
        patient = not signature.startswith("hang")
        results = [(tag, replay(envs[tag], project, target, data, patient=patient)) for tag in tags if tag in envs]
        dev_result = replay(envs[dev_commit], project, target, data, patient=patient) if dev_commit in envs else None
        lines, labels, regression = status_lines(signature, dev_commit, results, dev_result,
                                                  issues.never_worked(issue["body"]))
        drop = [] if regression else ["regression"]
        issues.update_upstream_status(api, issue, issues.upstream_status_block(lines), labels, drop, regression,
                                      dry_run=dry_run, log=log)
        done += 1
    return done
