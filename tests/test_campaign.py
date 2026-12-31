"""End to end on a toy project: findings are recorded, a native crash is survived, fuzzing goes on."""

import hashlib
import json
from types import SimpleNamespace
from unittest import mock

import pytest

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
    # an error in a comparison is found, and described as users see it, not as Atheris rewrites it
    assert "TypeError in toylib/__init__.py:positive: '>' not supported between instances of 'NoneType' and 'int'" in sigs
    # the seed that aborts the process is recorded, quarantined, and fuzzing restarts
    native = [s for s in sigs if s.startswith("native crash")]
    assert native and "toylib/__init__.py:crash" in native[0]
    assert stats["restarts"] >= 1 and stats["wall_seconds"] >= 10
    assert stats["execs"] > 100 and stats["lines_total"] > 0
    # where the failing inputs came from, counted over all workers
    found = {json.loads(p.read_text())["signature"]: json.loads(p.read_text())["found"]
             for p in (tmp_path / "out" / "toy" / "ratio" / "findings").glob("finding-*.json")}
    assert found[native[0]]["seed"] >= 1  # the seed "abort"
    assert 0 < found["wrong result: double"]["new"] <= stats["new_inputs"] <= stats["execs"]
    assert stats["checks"]["double"] > 100 and stats["test_version"]
    rec = json.loads(next((tmp_path / "out" / "toy" / "ratio" / "findings").glob("finding-*.json")).read_text())
    assert rec["input_b64"] is not None and rec["target"] == "ratio"
    assert (tmp_path / "out" / "toy" / "ratio" / "coverage-html" / "index.html").exists()


def test_coverage_survives_an_input_that_kills_the_replay(tmp_path):
    """One aborting input in the corpus must not cost the coverage report (it once cost a target all of it)."""
    project = load_project(FIXTURES / "projects" / "toy")
    corpus, seeds = tmp_path / "corpus", tmp_path / "seeds"
    corpus.mkdir()
    seeds.mkdir()
    (corpus / "a-zero").write_bytes(bytes([0, 1, 5]))  # read from the end: ratio("1/0"): reaches the division
    (corpus / "b-abort").write_bytes(b"ABORT")
    (corpus / "c-seven").write_bytes(bytes([1, 1, 7]))  # double(7): reaches the wrong branch
    stats = campaign.measure_coverage(project, "ratio", corpus, seeds, tmp_path)
    assert stats["lines_total"] > 0 and stats["lines_fuzzed"] > 0
    files = json.loads((tmp_path / "coverage.json").read_text())["files"]
    executed = set(next(v for k, v in files.items() if k.endswith("toylib/__init__.py"))["executed"])
    source = (FIXTURES / "projects" / "toy" / "harnesses" / "toylib" / "__init__.py").read_text().splitlines()
    line = lambda text: next(i for i, s in enumerate(source, 1) if text in s)  # noqa: E731
    assert line("return int(a) / int(b)") in executed  # the input before the abort
    assert line("return 15") in executed  # the input after the abort


def test_coverage_survives_repeated_stops_after_the_same_save(tmp_path):
    """When the replay keeps stopping after one save, the inputs since that save are left out and the rest is measured."""
    project = load_project(FIXTURES / "projects" / "toy")
    corpus, seeds = tmp_path / "corpus", tmp_path / "seeds"
    corpus.mkdir()
    seeds.mkdir()
    for name in ("a-abort", "b-abort", "c-abort", "d-abort"):
        (corpus / name).write_bytes(b"ABORT" + name.encode())
    (corpus / "e-seven").write_bytes(bytes([1, 1, 7]))  # double(7): reaches the wrong branch
    stats = campaign.measure_coverage(project, "ratio", corpus, seeds, tmp_path)
    assert stats["lines_fuzzed"] > 0
    files = json.loads((tmp_path / "coverage.json").read_text())["files"]
    executed = set(next(v for k, v in files.items() if k.endswith("toylib/__init__.py"))["executed"])
    source = (FIXTURES / "projects" / "toy" / "harnesses" / "toylib" / "__init__.py").read_text().splitlines()
    assert next(i for i, s in enumerate(source, 1) if "return 15" in s) in executed  # the input after the stops


def _confirm(tmp_path, monkeypatch, found: list[dict], replays: dict[str, list]) -> tuple[dict, dict]:
    """Confirm findings whose replays show ``replays``, by signature. Returns the findings left, by signature, and the unreproduced ones."""
    findings = tmp_path / "findings"
    findings.mkdir()
    for rec in found:
        name = hashlib.sha1(rec["bug"].encode()).hexdigest()[:12]
        (findings / f"finding-{name}.json").write_text(json.dumps({"kind": "crash", "input_len": 1, "input_b64": "YQ==", **rec}))

    def replay(_project, _target, rec):
        again = replays[rec["signature"]].pop(0)
        return again and {"kind": "crash", "input_len": 1, "input_b64": "YQ==", **again}, "", 1 if again else 0

    monkeypatch.setattr(campaign, "_replay_finding", replay)
    run = {"unreproduced": {}}
    campaign.confirm_findings(None, "t", findings, run)
    left = [json.loads(p.read_text()) for p in findings.glob("finding-*.json")]
    return {f["signature"]: f for f in left}, run["unreproduced"]


def test_a_finding_is_described_as_its_replay_shows_it(tmp_path, monkeypatch):
    left, dropped = _confirm(tmp_path, monkeypatch, [{"signature": "0 < x", "bug": "k", "hits": 5, "variants": {"x > 0": "Yg==", "v": "Yw=="}}],
                             {"0 < x": [{"signature": "x > 0", "bug": "k"}]})
    assert not dropped and left["x > 0"]["hits"] == 5 and left["x > 0"]["variants"] == {"v": "Yw=="}


def test_a_finding_that_replays_as_another_bug_needs_two_equal_replays(tmp_path, monkeypatch):
    a, b = {"signature": "a", "bug": "a"}, {"signature": "b", "bug": "b"}
    left, dropped = _confirm(tmp_path, monkeypatch, [{**a, "hits": 2}, {**b, "hits": 3}], {"a": [b, b], "b": [b, b]})
    assert not dropped and list(left) == ["b"] and left["b"]["hits"] == 5  # one bug, one finding


def test_a_finding_is_dropped_when_it_passes_or_changes_with_each_replay(tmp_path, monkeypatch):
    a, b, c, d = ({"signature": s, "bug": s} for s in "abcd")
    left, dropped = _confirm(tmp_path, monkeypatch, [{**a, "hits": 2}, {**b, "hits": 1}], {"a": [None], "b": [c, d]})
    assert not left and dropped == {"crash": 3}


def test_every_harness_is_executable():
    """libFuzzer re-executes the harness file for -merge; without the x bit the corpus is never minimized."""
    import os
    from conftest import ROOT

    harnesses = sorted((ROOT / "projects").glob("*/harnesses/fuzz_*.py"))
    assert harnesses and all(os.access(h, os.X_OK) and h.read_text().startswith("#!/usr/bin/env python3") for h in harnesses)


def test_bounded_run_kills_a_deadlocked_child_and_stops_at_its_limit():
    import sys
    import time

    # A parent that waits for a child that sleeps (uses no CPU), like libFuzzer's merge waiting
    # for a harness process deadlocked in its crash handler.
    sleeper = [sys.executable, "-c", "import subprocess, sys; "
               "sys.exit(subprocess.call([sys.executable, '-c', 'import time; time.sleep(600)']))"]
    t0 = time.time()
    res = campaign._run_bounded(sleeper, {}, seconds=120, idle_seconds=6)
    assert res.returncode != 0 and time.time() - t0 < 60  # the child was killed long before the limit

    t0 = time.time()
    busy = [sys.executable, "-c", "while True: pass"]
    res = campaign._run_bounded(busy, {}, seconds=8, idle_seconds=300)
    assert res.returncode == -9 and time.time() - t0 < 30


def test_processes_left_by_a_harness_do_not_block_the_campaign(tmp_path):
    import subprocess
    import sys
    import time

    # A harness that exits while a program it started still runs and holds its output open.
    leaves = [sys.executable, "-c", "import subprocess, sys; print('done', flush=True); "
              "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])"]
    project = load_project(FIXTURES / "projects" / "toy")
    t0 = time.time()
    with mock.patch.object(campaign, "_harness_cmd", return_value=leaves):
        run = campaign._fuzz_once(project, "ratio", tmp_path, tmp_path, tmp_path, 60, tmp_path / "log")
    assert "done" in run["tail"]
    assert campaign._run_captured(leaves, None, timeout=50).stdout == "done\n"
    hangs = [sys.executable, "-c", leaves[2] + ".wait()"]
    with pytest.raises(subprocess.TimeoutExpired):
        campaign._run_captured(hangs, None, timeout=2)
    assert time.time() - t0 < 30


def test_batches_fit_in_a_github_matrix(capsys):
    """A matrix with more than 256 jobs makes GitHub skip all fuzzing jobs of the run."""
    from biofuzz.cli import MATRIX_JOBS, batches, main

    assert [len(b) for b in batches([{}] * 600)] == [256, 256, 88]
    assert main(["matrix"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert [job for batch in plan["batches"] for job in batch] == plan["include"]
    assert max(map(len, plan["batches"])) <= MATRIX_JOBS


def test_shard_splits_targets_without_overlap():
    from biofuzz.cli import shard
    targets = ["a", "b", "c", "d", "e"]
    assert shard(targets, "") == targets
    assert shard(targets, "1/2") + shard(targets, "2/2") == ["a", "c", "e", "b", "d"]


def test_idle_limit_follows_the_number_of_targets():
    limits = [campaign.idle_limit(n, 16) for n in (20, 80, 160, 200, 1000)]
    assert limits == sorted(limits, reverse=True)
    assert limits[0] == campaign.PLATEAU_SECONDS and limits[-1] == campaign.MIN_IDLE_SECONDS
    assert 570 <= limits[2] <= 630
    assert campaign.idle_limit(160, 32) > limits[2]


def test_a_target_scales_the_idle_limit():
    project = SimpleNamespace(option=lambda target, key, default: {"slow": 3600, "never": 0}.get(target, default))
    assert [campaign.target_idle_limit(project, t, 600) for t in ("plain", "slow", "never")] == [600, 1200, 0]


def test_damaged_memory_has_one_signature_wherever_the_process_stops(tmp_path):
    project = load_project(FIXTURES / "projects" / "toy")
    err = 'Fatal Python error: Aborted\n\n  File "/x/toylib/__init__.py", line 3 in crash\n'
    path = tmp_path / "crash-1"
    path.write_bytes(b"x")
    signatures = []
    for text in ("free(): invalid size\n" + err, err):
        done = SimpleNamespace(stdout="", stderr=text, returncode=-6)
        with mock.patch.object(campaign, "_run_captured", return_value=done):
            signatures.append(campaign.classify_artifact(project, "ratio", path)["signature"])
    assert signatures == ["native crash", "native crash in toylib/__init__.py:crash"]


def test_focus_limits_runs_until_its_time(tmp_path):
    from datetime import datetime

    from biofuzz.cli import focus

    path = tmp_path / "focus.yaml"
    assert focus(path) == []
    path.write_text('projects: [blast]\nuntil: "2026-12-30T15:00:00+00:00"\n')
    assert focus(path, datetime.fromisoformat("2026-12-30T14:59:00+00:00")) == ["blast"]
    assert focus(path, datetime.fromisoformat("2026-12-30T15:00:00+00:00")) == []
