"""Replays of one input in a process of its own."""

from biofuzz import replay


def test_a_replay_stopped_by_the_time_limit_is_a_hang_and_a_patient_one_waits_longer(tmp_path):
    import sys
    from pathlib import Path

    from biofuzz.project import Project

    (tmp_path / "harnesses").mkdir()
    (tmp_path / "harnesses" / "fuzz_slow.py").write_text(
        "import time\nfrom biofuzz import harness\n\ndef test_one_input(data):\n    time.sleep(2)\n\nharness.run(test_one_input)\n")
    project = Project(name="demo", path=tmp_path, packages=["demo"], target_options={"slow": {"timeout": 1}})
    assert replay.replay(Path(sys.executable), project, "slow", b"x")["finding"]["signature"] == "hang"
    assert replay.replay(Path(sys.executable), project, "slow", b"x", patient=True) == {"status": "passes"}
