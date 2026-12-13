"""End to end on a toy project: findings are recorded, a native crash is survived, fuzzing goes on."""

import json

from biofuzz import campaign
from biofuzz.project import load_project
from conftest import FIXTURES


def test_campaign_keeps_going_past_bugs_and_native_crash(tmp_path):
    project = load_project(FIXTURES / "projects" / "toy")
    assert project.targets == ["ratio"]
    stats = campaign.run_target(project, "ratio", seconds=20, corpus_root=tmp_path / "corpus",
                                out_root=tmp_path / "out", upstream_commit="c0ffee")
    sigs = {f["signature"]: f for f in stats["findings"]}
    assert "wrong result: double" in sigs
    assert any(s.startswith("ZeroDivisionError in toylib/__init__.py:ratio") for s in sigs)
    # the seed that aborts the process is recorded, quarantined, and fuzzing restarts
    native = [s for s in sigs if s.startswith("native crash")]
    assert native and "toylib/__init__.py:crash" in native[0]
    assert stats["restarts"] >= 1 and stats["wall_seconds"] >= 10
    assert stats["execs"] > 100 and stats["lines_total"] > 0
    rec = json.loads(next((tmp_path / "out" / "toy" / "ratio" / "findings").glob("finding-*.json")).read_text())
    assert rec["input_b64"] is not None and rec["target"] == "ratio"
    assert (tmp_path / "out" / "toy" / "ratio" / "coverage-html" / "index.html").exists()


def test_every_harness_is_executable():
    """libFuzzer re-executes the harness file for -merge; without the x bit the corpus is never minimized."""
    import os
    from conftest import ROOT

    harnesses = sorted((ROOT / "projects").glob("*/harnesses/fuzz_*.py"))
    assert harnesses and all(os.access(h, os.X_OK) and h.read_text().startswith("#!/usr/bin/env python3") for h in harnesses)
