"""Upstream status wording."""

from biofuzz import releases

SIG = "ValueError in monai/x.py:f: bad"
FAIL = {"status": "fails", "finding": {"signature": SIG}}
PASS = {"status": "passes"}


def test_release_tags_reads_dotted_and_biopython_tags(monkeypatch):
    def tags(*names):
        out = "".join(f"abc\trefs/tags/{n}\n" for n in names)
        monkeypatch.setattr(releases.subprocess, "run", lambda *a, **k: type("Result", (), {"stdout": out}))
        return releases.release_tags("repo", 2)

    assert tags("v1.9.1", "v1.10.0", "v1.10.2", "v1.11.0rc1", "v_1.0.0") == ["v1.9.1", "v1.10.2"]
    assert tags("biopython-155", "biopython-155b", "biopython-189", "biopython-188", "start") == ["biopython-188", "biopython-189"]


def test_regression_range_is_stated():
    lines, labels, regression = releases.status_lines(SIG, "abcdef123456", [("1.3.2", PASS), ("1.4.0", FAIL), ("1.5.1", FAIL)])
    text = "\n".join(lines)
    assert regression and labels == ["regression"]
    assert "Affects the latest release, 1.5.1" in text and "1.3.2 passes; it fails since 1.4.0" in text


def test_not_released_yet_and_old_bug():
    lines, labels, regression = releases.status_lines(SIG, "abcdef123456", [("1.4.0", PASS), ("1.5.1", PASS)])
    assert regression and labels == ["regression"] and "Not in a release yet" in lines[0]
    lines, labels, regression = releases.status_lines(SIG, "abc", [("1.4.0", FAIL), ("1.5.1", FAIL)])
    assert not regression and not labels and "back to 1.4.0" in "\n".join(lines)
    other = {"status": "fails", "finding": {"signature": "ImportError in harness"}}
    lines, labels, regression = releases.status_lines(SIG, "abc", [("1.4.0", other), ("1.5.1", FAIL)])
    assert not regression and "fails differently" in "\n".join(lines)


def test_input_that_passes_on_the_development_branch_is_not_called_a_regression():
    lines, labels, regression = releases.status_lines(SIG, "abcdef123456", [("1.4.0", PASS), ("1.5.1", PASS)], PASS)
    assert not regression and labels == [] and "Does not reproduce on the development branch" in lines[0]


def test_a_replay_stopped_by_the_time_limit_is_a_hang_and_a_patient_one_waits_longer(tmp_path):
    import sys
    from pathlib import Path

    from biofuzz.project import Project

    (tmp_path / "harnesses").mkdir()
    (tmp_path / "harnesses" / "fuzz_slow.py").write_text(
        "import time\nfrom biofuzz import harness\n\ndef test_one_input(data):\n    time.sleep(2)\n\nharness.run(test_one_input)\n")
    project = Project(name="demo", path=tmp_path, packages=["demo"], target_options={"slow": {"timeout": 1}})
    assert releases.replay(Path(sys.executable), project, "slow", b"x")["finding"]["signature"] == "hang"
    assert releases.replay(Path(sys.executable), project, "slow", b"x", patient=True) == {"status": "passes"}
