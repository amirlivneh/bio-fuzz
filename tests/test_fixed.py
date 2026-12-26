"""A closed issue names what fixed its bug."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from biofuzz import bisect, fixed, issues
from biofuzz.bisect import DIFFERS, FAILS, PASSES, REFUSES, UNKNOWN, Answer, Result
from biofuzz.project import Project, load_project

SAYS = {"bug": Answer(FAILS), "fine": Answer(PASSES), "refuses": Answer(REFUSES, "ValueError: no", "rejected"),
        "old": Answer(REFUSES, "`f` does not exist", "absent"), "broken": Answer(UNKNOWN, "ImportError: x"), "other": Answer(DIFFERS, "KeyError")}


@pytest.fixture
def make(tmp_path, monkeypatch):
    """A project whose commits behave as told, and the judge of an issue about it."""

    def build(*states):
        work = tmp_path / "work"
        (work / "demo").mkdir(parents=True)

        def git(*a):
            return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=work, check=True, capture_output=True, text=True).stdout.strip()

        git("init", "-qb", "main")
        ids = []
        for n, state in enumerate(states):
            (work / "demo" / "__init__.py").write_text(f"{state} {n}")
            git("add", "-A")
            git("commit", "-qm", f"Change {n} (#{n + 10})")
            ids.append(git("rev-parse", "HEAD"))
        history = bisect.History(Project(name="demo", path=tmp_path, repo=str(work), packages=["demo"]), tmp_path / "h", "python")
        monkeypatch.setattr(bisect.Judge, "replay", lambda self, commit, python=None: SAYS[
            (self.history.source(commit) / "demo" / "__init__.py").read_text().split()[0]])
        return history, ids, fixed.FixJudge(history, "python", "t", "x", b"")

    return build


def _find(built, seen=0):
    history, ids, judge = built
    fix = fixed.find(history, None, judge, ids[-1], ids[seen], "")
    return fix, "\n".join(fixed.lines_for(history.project, history, fix, ids[-1])) if fix.cause != "none" else "", ids


def test_the_commit_that_fixed_it_is_named(make):
    fix, text, ids = _find(make("fine", "bug", "bug", "fine", "fine", "fine", "fine", "fine", "fine"), seen=1)
    assert (fix.cause, fix.result.status, fix.result.commit, fix.result.before) == ("commit", "found", ids[3], ids[2])
    assert "**Fixed by** [" in text and "Change 3" in text and "#13" not in text


def test_refusing_the_input_is_a_fix_but_a_missing_function_is_not(make):
    fix, _, ids = _find(make("bug", "refuses", "fine"))
    assert fix.result.commit == ids[1]


def test_commits_that_cannot_run_the_input_leave_a_range(make):
    fix, text, ids = _find(make("bug", "old", "broken", "fine"))
    assert (fix.result.status, fix.result.candidates) == ("range", ids[1:]) and "**Fixed by one of 3 commits**" in text


def test_another_failure_before_the_fix_is_said(make):
    fix, text, ids = _find(make("bug", "other", "fine"))
    assert (fix.result.status, fix.result.commit) == ("masked", ids[2]) and "KeyError" in text


def test_no_commit_is_named_without_a_change_of_the_project(make):
    fix, text, ids = _find(make("fine", "fine"))
    assert fix.cause == "unstable" and "No commit is named" in text and ids[1][:10] not in text


def test_nothing_is_written_while_the_input_fails(make):
    assert _find(make("bug", "bug"))[0].cause == "none"


def test_a_commit_outside_of_the_branch_is_not_searched(make):
    history, ids, judge = make("bug", "fine")
    assert fixed.find(history, None, judge, ids[-1], "0" * 40, "").cause == "elsewhere"


def test_a_dependency_is_named(make):
    history, ids, judge = make("fine", "fine")

    class Deps:
        names = ["numpy"]

        def blame(self, judge, commit, cutoff, names):
            assert (commit, cutoff) == (ids[-1], "2026-01-06")
            return Result("dependency", commit, package="numpy", good_version="2.4.0", bad_version="2.4.1")

    fix = fixed.find(history, Deps, judge, ids[-1], ids[0], "2026-01-05")
    assert "**numpy 2.4.1**" in fixed.lines_for(history.project, history, fix, ids[-1])[0]


def test_the_section_is_written_only_into_a_closed_issue():
    body = f"{issues.FIND_FIX}\n<!-- biofuzz-signature: demo|t|x -->\n\n### What goes wrong\n\ntext"
    issue = {"number": 1, "state": "closed", "body": body}
    issues.update_fixed(None, issue, ["- **Fixed by** x"], dry_run=True, log=lambda *_: None)
    assert issues.FIND_FIX not in issue["body"] and re.search(r"### Fixed by\n\n- \*\*Fixed by\*\* x\n(?s:.)*### What goes wrong", issue["body"])
    issue = {"number": 1, "state": "open", "body": body}
    issues.update_fixed(None, issue, ["- x"], dry_run=True, log=lambda *_: None)
    assert issue["body"] == body


def test_a_changed_check_of_bio_fuzz_is_named(tmp_path, monkeypatch):
    def git(cwd, *a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    def commit(cwd):
        git(cwd, "add", "-A")
        git(cwd, "commit", "-qm", "x")
        return git(cwd, "rev-parse", "HEAD")

    work, own = tmp_path / "work", tmp_path / "own"
    (work / "demo").mkdir(parents=True)
    (work / "demo" / "__init__.py").write_text("x = 2")
    git(work, "init", "-qb", "main")
    dev = commit(work)
    shutil.copytree(Path(fixed.__file__).parent, own / "biofuzz", ignore=shutil.ignore_patterns("__pycache__"))
    (own / "projects" / "demo" / "harnesses").mkdir(parents=True)
    (own / "projects" / "demo" / "project.yaml").write_text(f"name: demo\nrepo: {work}\npackages: [demo]\n")
    git(own, "init", "-qb", "main")
    ids = []
    for note, want in (("a", 1), ("b", 1), ("c", 2), ("d", 2)):
        (own / "projects" / "demo" / "harnesses" / "fuzz_t.py").write_text(
            f"# {note}\nfrom biofuzz import harness\nimport demo\n\ndef one(data):\n    harness.check(demo.x == {want}, 'x is wrong', check='x')\n\nharness.run(one)\n")
        ids.append(commit(own))
    monkeypatch.setattr(fixed, "HERE", own)
    history = bisect.History(load_project(own / "projects" / "demo"), tmp_path / "h", Path(sys.executable))
    judge = fixed.FixJudge(history, Path(sys.executable), "t", "wrong result: x", b"")
    fix = fixed.find(history, None, judge, dev, dev, "", ids[0])
    assert (fix.cause, fix.own) == ("check", ids[2])


def _add_target(project):
    project.harness_dir.mkdir(parents=True)
    (project.harness_dir / "fuzz_t.py").touch()


def test_the_harness_of_the_last_failure_finds_a_fix_that_todays_harness_hides(make, monkeypatch):
    history, ids, judge = make("bug", "bug", "fine")
    old = Project(name="demo", path=history.project.path / "old", repo="", packages=["demo"])
    _add_target(old)
    monkeypatch.setattr(fixed, "own_project", lambda history, own: old)
    real = bisect.Judge.replay
    monkeypatch.setattr(bisect.Judge, "replay", lambda self, commit, python=None: real(self, commit) if self.project is old else Answer(PASSES))
    fix = fixed.find(history, None, judge, ids[-1], ids[0], "", "a" * 40)
    assert (fix.cause, fix.result.commit) == ("commit", ids[2])


def _closed(number, seen, body="File demo/__init__.py", marker="biofuzz-signature: demo|t|x", labels=()):
    text = f"<!-- {marker} -->\n<!-- biofuzz-input: eA== -->\n\n### What goes wrong\n\n{body}\n- Last seen: x/commit/{seen}\n"
    return {"number": number, "state": "closed", "state_reason": "not_planned", "body": text, "labels": [{"name": n} for n in labels]}


@pytest.mark.parametrize("last,reason", [("fine", "completed"), ("bug", "not_planned")])
def test_an_issue_closed_as_not_planned_is_completed_when_a_commit_fixed_it(make, tmp_path, monkeypatch, last, reason):
    history, ids, _ = make("bug", last)
    _add_target(history.project)
    monkeypatch.setattr(fixed, "History", lambda *a, **kw: history)
    listed = [_closed(1, ids[0]), _closed(2, ids[0], marker="biofuzz-duplicate-of: #1 demo|t|x"), _closed(3, ids[0], body="no file"),
              _closed(4, ids[0], labels=["harness-fixed"]), _closed(5, ids[1])]

    def api(method, path, body=None):
        if path.startswith("issues?"):
            return listed
        if method == "PATCH":
            next(i for i in listed if path == f"issues/{i['number']}").update(body)
        return None

    def search():
        return sorted(fixed.run(history.project, api, ids[-1], tmp_path, Path("python"), log=lambda *_: None))

    assert search() == [1, 2]
    assert [i["state_reason"] for i in listed] == [reason, reason] + ["not_planned"] * 3
    assert ("### Fixed by" in listed[1]["body"]) == (last == "fine")
    assert search() == []  # not again before upstream changes


def test_a_stopped_input_is_searched_from_the_first_failure():
    issue = _closed(1, "b" * 40)
    issue["body"] += f"- First seen: x/commit/{'a' * 40}\n"
    assert fixed.failed_at(issue) == "b" * 40
    issue["labels"] = [{"name": issues.STALE_LABEL}]
    assert fixed.failed_at(issue) == "a" * 40


def test_a_duplicate_that_a_person_completed_gets_its_fix_named(make, tmp_path, monkeypatch):
    history, ids, _ = make("bug", "fine")
    _add_target(history.project)
    monkeypatch.setattr(fixed, "History", lambda *a, **kw: history)
    issue = {**_closed(2, ids[0], marker="biofuzz-duplicate-of: #1 demo|t|x"), "state_reason": "completed"}
    api = lambda method, path, body=None: [issue] if path.startswith("issues?") else issue.update(body or {})
    for searched in ([2], []):
        assert sorted(fixed.run(history.project, api, ids[-1], tmp_path, Path("python"), log=lambda *_: None)) == searched
    assert "### Fixed by" in issue["body"]
