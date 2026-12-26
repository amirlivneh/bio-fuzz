"""Upstream status wording and the regression oracle's comparison."""

import base64
import hashlib

from biofuzz import readiness

SIG = "ValueError in monai/x.py:f: bad"
FAIL = {"status": "fails", "finding": {"signature": SIG}}
PASS = {"status": "passes"}


class _Demo:
    name = "demo"


def test_release_tags_reads_dotted_and_biopython_tags(monkeypatch):
    def tags(*names):
        out = "".join(f"abc\trefs/tags/{n}\n" for n in names)
        monkeypatch.setattr(readiness.subprocess, "run", lambda *a, **k: type("Result", (), {"stdout": out}))
        return readiness.release_tags("repo", 2)

    assert tags("v1.9.1", "v1.10.0", "v1.10.2", "v1.11.0rc1", "v_1.0.0") == ["v1.9.1", "v1.10.2"]
    assert tags("biopython-155", "biopython-155b", "biopython-189", "biopython-188", "start") == ["biopython-188", "biopython-189"]


def test_regression_range_is_stated():
    lines, labels, regression = readiness.status_lines(SIG, "abcdef123456", [("1.3.2", PASS), ("1.4.0", FAIL), ("1.5.1", FAIL)])
    text = "\n".join(lines)
    assert regression and labels == ["regression"]
    assert "Affects the latest release, 1.5.1" in text and "1.3.2 passes; it fails since 1.4.0" in text


def test_not_released_yet_and_old_bug():
    lines, labels, regression = readiness.status_lines(SIG, "abcdef123456", [("1.4.0", PASS), ("1.5.1", PASS)])
    assert regression and labels == ["regression"] and "Not in a release yet" in lines[0]
    lines, labels, regression = readiness.status_lines(SIG, "abc", [("1.4.0", FAIL), ("1.5.1", FAIL)])
    assert not regression and not labels and "back to 1.4.0" in "\n".join(lines)
    other = {"status": "fails", "finding": {"signature": "ImportError in harness"}}
    lines, labels, regression = readiness.status_lines(SIG, "abc", [("1.4.0", other), ("1.5.1", FAIL)])
    assert not regression and "fails differently" in "\n".join(lines)


def _rec(sha, values, outcome="", check="dice"):
    return {"input": sha, "input_b64": "AAE=", "outcome": outcome, "notes": [], "reproducer": "",
            "outputs": [{"id": check, "shape": [len(values)], "values": values, "sum": sum(values)}]}


def test_behavior_changes_reports_only_stable_real_differences():
    base = {"a": _rec("a", [0.5, 0.25]), "b": _rec("b", [1.0]), "c": _rec("c", [2.0]), "d": _rec("d", [3.0])}
    again = {"a": _rec("a", [0.5, 0.25]), "b": _rec("b", [1.0]), "c": _rec("c", [9.0]), "d": _rec("d", [3.0])}
    head = {"a": _rec("a", [0.5, 0.75]),          # changed
            "b": _rec("b", [1.0000001]),          # within tolerance
            "c": _rec("c", [5.0]),                # the release itself is not deterministic here
            "d": _rec("d", [3.0], outcome="ValueError in x")}  # newly fails: an ordinary finding
    found = readiness.behavior_changes(base, again, head, "metrics", "1.5.1", "abcdef1234567")
    assert [f["signature"] for f in found] == ["behavior change: dice"]
    assert found[0]["kind"] == "behavior-change" and found[0]["value_names"][0] == "1.5.1"


def test_the_order_of_a_set_is_no_behavior_change(tmp_path, monkeypatch):
    import os
    import sys

    script = tmp_path / "fuzz_demo.py"
    script.write_text("import json, os\n"
                      "keys = list({'atom_ffn_hidden_dim', 'bond_ffn_hidden_dim', 'depth', 'dropout'})\n"
                      "rec = {'input': 's', 'input_b64': 'AAE=', 'outcome': '', 'outputs': [{'id': 'keys', 'repr': repr(keys)}]}\n"
                      "open(os.environ['BIOFUZZ_DIGEST_FILE'], 'w').write(json.dumps(rec))\n")

    class Demo(_Demo):
        def harness(self, target):
            return script

        def option(self, target, key, default=None):
            return default

    monkeypatch.setattr(readiness.campaign, "_env", lambda *a: dict(os.environ))
    envs = {"1.0.0": sys.executable, "new": sys.executable}
    runs = [readiness.digest(sys.executable, Demo(), "metrics", tmp_path, 60, s)
            for s in (readiness.HASH_SEED, readiness.OTHER_HASH_SEED, readiness.HASH_SEED)]
    assert runs[0] == runs[2] != runs[1]
    assert not readiness.still_differs(Demo(), envs, "metrics", "behavior change: keys", b"x", "1.0.0", "new")


def test_behavior_change_must_remain_when_the_input_runs_alone(monkeypatch):
    def rec(data, values):
        r = _rec(hashlib.sha1(data).hexdigest(), values)
        return r["input"], {**r, "input_b64": base64.b64encode(data).decode()}

    short, long = b"a", b"bbb"
    base = dict([rec(short, [1.0]), rec(long, [1.0])])
    head = dict([rec(short, [2.0]), rec(long, [3.0])])
    monkeypatch.setattr(readiness, "still_differs", lambda *a: a[4] == long)  # the short input only differed after others
    found = readiness.confirmed_changes(_Demo, {}, "metrics", base, base, head, "1.5.1", "abcdef1234567", log=lambda *a: None)
    assert [base64.b64decode(f["input_b64"]) for f in found] == [long]
    monkeypatch.setattr(readiness, "still_differs", lambda *a: False)
    assert readiness.confirmed_changes(_Demo, {}, "metrics", base, base, head, "1.5.1", "abcdef1234567", log=lambda *a: None) == []


def test_input_that_passes_on_the_development_branch_is_not_called_a_regression():
    lines, labels, regression = readiness.status_lines(SIG, "abcdef123456", [("1.4.0", PASS), ("1.5.1", PASS)], PASS)
    assert not regression and labels == [] and "Does not reproduce on the development branch" in lines[0]


def _behavior_issue(monkeypatch, head_values, again_values=(1.0,)):
    """Run the open-issue check on one behavior-change issue; returns (the issue, the API calls)."""
    from biofuzz import issues

    body = ("<!-- biofuzz-signature: demo|metrics|behavior change: dice -->\n<!-- biofuzz-input: AAE= -->\n"
            "### What goes wrong\n\n### Reproduce\n")
    issue = {"number": 7, "title": "[demo/metrics] x", "body": body, "state": "open",
             "labels": [{"name": issues.STALE_LABEL}]}
    calls = []

    def api(method, path, payload=None):
        calls.append((method, path, payload))
        return [issue] if method == "GET" and "page=1" in path else []

    class Demo:
        name, repo, targets = "demo", "", ["metrics"]

        def option(self, target, key, default=None):
            return default

    runs = {"new": [list(head_values)], "1.0.0": [[1.0], list(again_values)]}
    monkeypatch.setattr(readiness, "digest", lambda python, *a: {"s": _rec("s", runs[python].pop(0))})
    monkeypatch.setattr(readiness, "replay", lambda *a: PASS)
    readiness.check_issues(Demo(), api, {"1.0.0": "1.0.0", "new": "new"}, "new", ["1.0.0"], log=lambda *a: None)
    return issue, calls


def test_behavior_change_issue_stays_open_while_the_versions_differ(monkeypatch):
    from biofuzz import issues

    issue, calls = _behavior_issue(monkeypatch, [2.0])
    assert "give different values" in issue["body"] and "biofuzz-passes" not in issue["body"]
    assert ("DELETE", f"issues/7/labels/{issues.STALE_LABEL}", None) in calls


def test_behavior_change_issue_counts_as_passing_once_the_versions_agree(monkeypatch):
    issue, _ = _behavior_issue(monkeypatch, [1.0])
    assert "give the same value" in issue["body"] and "<!-- biofuzz-passes: 1 -->" in issue["body"]


def test_behavior_change_issue_is_left_alone_when_the_release_is_not_deterministic(monkeypatch):
    _, calls = _behavior_issue(monkeypatch, [2.0], again_values=[5.0])
    assert all(method == "GET" for method, _, _ in calls)


def test_a_replay_stopped_by_the_time_limit_is_a_hang_and_a_patient_one_waits_longer(tmp_path):
    import sys
    from pathlib import Path

    from biofuzz.project import Project

    (tmp_path / "harnesses").mkdir()
    (tmp_path / "harnesses" / "fuzz_slow.py").write_text(
        "import time\nfrom biofuzz import harness\n\ndef test_one_input(data):\n    time.sleep(2)\n\nharness.run(test_one_input)\n")
    project = Project(name="demo", path=tmp_path, packages=["demo"], target_options={"slow": {"timeout": 1}})
    assert readiness.replay(Path(sys.executable), project, "slow", b"x")["finding"]["signature"] == "hang"
    assert readiness.replay(Path(sys.executable), project, "slow", b"x", patient=True) == {"status": "passes"}
