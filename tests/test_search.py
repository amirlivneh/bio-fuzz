"""How a bug was found: the counts over several workers, and what an issue says about them."""

import json

import pytest

from biofuzz import harness, search
from biofuzz.issues import file_issues
from biofuzz.project import KnownWhenWritten, all_projects, load_project
from conftest import FIXTURES, ROOT
from test_issues import FakeGitHub, _finding, _report, quiet


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """A corpus with one saved input, one starting input, and two workers."""
    corpus, seeds = tmp_path / "corpus", tmp_path / "seeds"
    corpus.mkdir()
    seeds.mkdir()
    (corpus / "a").write_bytes(b"saved")
    (corpus / "b").write_bytes(b"start")  # an earlier run saved the starting input too
    (seeds / "b").write_bytes(b"start")
    campaign = search.Campaign(tmp_path / "search", 2, corpus, seeds, 100)
    monkeypatch.setattr(search, "CHECKS", None)

    def worker(n):
        for k, v in campaign.env(n).items():
            monkeypatch.setenv(k, v)
        monkeypatch.setattr("sys.argv", ["fuzz_x.py", str(corpus), str(seeds), "-max_len=100"])

        def test(data):
            harness.check(not data.startswith((b"s", b"bad")), "It is bad", check="bad")

        return harness.keep_going(test, str(tmp_path / "findings" / f".w{n}"))

    return campaign, worker, corpus, tmp_path / "findings"


def _found(folder):
    return json.loads(next(folder.glob("finding-*.json")).read_text())["found"]


def test_new_inputs_are_counted_over_all_workers(folders):
    from biofuzz.campaign import _merge_worker_findings

    campaign, worker, corpus, findings = folders
    one, two = worker(0), worker(1)
    for i in range(10):
        one(b"ok %d" % i)
    two(b"bad 1")  # new input 11 of the campaign, although it is the first one of this worker
    one(b"bad 2")
    one(b"bad 3")
    assert campaign.new_inputs() == 13
    _merge_worker_findings(findings)
    assert _found(findings) == {"seed": 0, "saved": 0, "new": 3, "first_new": 11}


def test_inputs_from_before_are_not_new(folders):
    campaign, worker, corpus, findings = folders
    run = worker(0)
    run(b"")
    run(b"saved")
    run(b"start")
    assert campaign.new_inputs() == 0
    assert _found(findings / ".w0") == {"seed": 1, "saved": 1, "new": 0}
    assert campaign.failure(b"saved", 5) == {"seed": 0, "saved": 1, "new": 0}
    assert campaign.failure(b"other", 5) == {"seed": 0, "saved": 0, "new": 1, "first_new": 5}


def test_a_restarted_worker_does_not_count_the_corpus_again(folders):
    campaign, worker, corpus, findings = folders
    worker(0)(b"bad 1")
    (corpus / "c").write_bytes(b"bad 1")  # libFuzzer saved it
    again = worker(0)
    again(b"bad 1")
    again(b"bad 2")
    assert campaign.new_inputs() == 2
    assert _found(findings / ".w0") == {"seed": 0, "saved": 0, "new": 2, "first_new": 1}


def test_checks_are_counted_over_restarts(folders):
    campaign, worker, corpus, findings = folders
    worker(0)(b"ok")
    search.CHECKS and harness.check(True, "It is bad", check="bad")
    worker(1)(b"bad")
    assert campaign.checks() == {"bad": 1}  # worker 0 has not written its count yet
    worker(1)(b"bad again")
    assert campaign.checks() == {"bad": 2}


STATS = {"new_inputs": 90_000, "corpus_files_before": 0, "checks": {"lazy voxels": 5}, "test_version": "v2"}


def _verdict(found, earlier=None, stats=STATS, commit="c1", **kw):
    return search.verdict(_finding(found=found, **kw), stats, earlier, commit)[0]


def test_verdict_follows_the_first_failure_and_the_earlier_runs():
    crash = {"kind": "crash", "signature": "ValueError in f"}
    past = {"runs": 3, "inputs": 9_000_000, "since": "2026-12-01", "commit": "c1", "version": "v2", "version_inputs": 6_000_000}
    assert _verdict({"new": 1, "first_new": 12}, {}) == "at-once"
    assert _verdict({"new": 1, "first_new": 5_000}, {}) == "some"
    assert _verdict({"new": 1, "first_new": 500_000}) == "many"
    assert _verdict({"seed": 1, "new": 4, "first_new": 3}, {}) == "at-once"
    assert _verdict({"saved": 1, "new": 4, "first_new": 3}, {}) == "unclear"
    assert _verdict({}, {}) == "unclear"
    assert _verdict({"new": 1, "first_new": 12}) == "unclear"  # earlier runs are not known
    assert _verdict({"new": 1, "first_new": 12}, {}, STATS | {"corpus_files_before": 9}) == "unclear"  # a run left inputs
    # Quick in this run, but the same test had run for millions of inputs before.
    assert _verdict({"new": 1, "first_new": 12}, past, **crash) == "many"
    assert _verdict({"new": 1, "first_new": 12}, past, commit="c2", **crash) == "unclear"  # or the bug is new
    assert _verdict({"new": 1, "first_new": 12}, {**past, "version": "v1"}, **crash) == "at-once"
    # The check itself is what counts, when its runs were recorded.
    assert _verdict({"new": 1, "first_new": 12}, {**past, "check_runs": 2, "checks": {"other": 9}}) == "at-once"
    assert _verdict({"new": 1, "first_new": 12}, {**past, "check_runs": 2, "checks": {"lazy voxels": 800_000}}) == "many"


def test_a_new_issue_says_how_the_bug_was_found_and_keeps_it():
    gh = FakeGitHub()
    report = _report(found={"seed": 0, "saved": 0, "new": 45, "first_new": 12}, known_when_written="read")
    report["targets"][0]["stats"] = STATS
    file_issues(report, gh, log=quiet, earlier=lambda: {})
    issue = gh.issues[0]
    assert "found: at once" in issue["labels"]
    for text in ("### How it was found", "**Found almost at once.**", "new input number 12 of this run",
                 "45 of 90,000 new inputs in this run (about 1 in 2,000)", "Earlier runs of this test: none",
                 "Bug known when the test was written: yes, from reading the project's code"):
        assert text in issue["body"]
    section = issue["body"].split("### How it was found")[1].split("<!-- biofuzz-readiness:start")[0]
    issue.update(state="closed", state_reason="completed")
    report["targets"][0]["findings"][0]["found"] = {"saved": 1}
    file_issues(report, gh, log=quiet)
    assert issue["state"] == "open" and issue["body"].count("### How it was found") == 1
    assert issue["body"].count("biofuzz-readiness:start") == 1
    assert issue["body"].split("### How it was found")[1].split("<!-- biofuzz-readiness:start")[0] == section


def test_an_issue_claims_nothing_that_was_not_recorded():
    gh = FakeGitHub()
    file_issues(_report(), gh, log=quiet)
    body = gh.issues[0]["body"]
    assert "**Not recorded:**" in body and "Earlier runs of this test: not recorded" in body
    assert "Bug known when the test was written: not recorded" in body


def test_earlier_runs_add_up_and_a_changed_test_starts_again():
    tests = {}
    run = {"project": "p", "target": "t", "execs": 10, "upstream_commit": "c"}
    search.remember(tests, run, "2026-12-01")
    search.remember(tests, run | {"test_version": "a", "checks": {"x": 1}}, "2026-12-02")
    search.remember(tests, run | {"test_version": "a", "checks": {"x": 2, "y": 1}}, "2026-12-03")
    assert tests["p/t"] == {"since": "2026-12-01", "runs": 3, "inputs": 30, "commit": "c", "version": "a",
                            "version_inputs": 20, "check_runs": 2, "checks": {"x": 3, "y": 1}}
    search.remember(tests, run | {"test_version": "b"}, "2026-12-04")
    assert tests["p/t"]["version_inputs"] == 10 and tests["p/t"]["inputs"] == 40


def test_known_when_written():
    with pytest.raises(ValueError):
        KnownWhenWritten("x", how="guess")
    assert all_projects(ROOT / "projects")  # every declaration loads
    toy = load_project(FIXTURES / "projects" / "toy")
    toy.known_when_written = [KnownWhenWritten("double", how="read", targets=["ratio"])]
    assert toy.known("ratio", "wrong result: double") == "read"
    assert toy.known("ratio", "other") == toy.known("else", "wrong result: double") == ""
