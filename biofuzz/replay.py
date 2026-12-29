"""Replay one saved input in a process of its own, also with another version of the project (:mod:`biofuzz.bisect`)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

from . import campaign, harness
from .project import Project

PATIENCE = 4  # times the time limit, for a replay of a finding that is not a hang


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
