"""The search for the commit that introduced a bug."""

import subprocess
from pathlib import Path

import pytest

from biofuzz import bisect, issues
from biofuzz.bisect import DIFFERS, FAILS, PASSES, REFUSES, UNKNOWN, Answer, Result, edge, judge, same_bug, search
from biofuzz.project import Project

CRASH = "ValueError in demo/x.py:f: bad size N"
LETTERS = {"F": FAILS, "p": PASSES, "r": REFUSES, "d": DIFFERS, "?": UNKNOWN}


def _edge(states):
    asked = []

    def answer(i):
        asked.append(i)
        return Answer(LETTERS[states[i]])

    return edge(answer, list(range(len(states)))), len(set(asked))


@pytest.mark.parametrize("states, want", [
    ("pppFF", (2, 2, 3)),
    ("F", (-1, -1, 0)),
    ("FFFFFF", (-1, -1, 0)),
    ("rrrrFFF", (3, 3, 4)),
    ("???FFFF", (-1, 2, 3)),
    ("ppp???FFFF", (2, 5, 6)),       # three commits cannot answer: a range
    ("ppFFpppFFF", (6, 6, 7)),       # broken, fixed and broken again: the last time counts
    ("ppp" + "?" * 40 + "F" * 20, (2, 42, 43)),
    ("p" * 500 + "F" * 300, (499, 499, 500)),
    ("ppdF", (1, 2, 3)),
])
def test_edge_finds_the_last_change_to_failing(states, want):
    assert _edge(states)[0] == want


def test_edge_needs_few_replays():
    assert _edge("p" * 5000 + "F" * 3000)[1] <= 25


def _fails(signature, **kw):
    return {"status": "fails", "finding": {"signature": signature, **kw}}


def test_the_same_bug_is_recognized_after_its_function_moved():
    assert same_bug(CRASH, "ValueError in demo/old.py:g: bad size N")
    assert not same_bug(CRASH, "ValueError in demo/x.py:f: other") and not same_bug(CRASH, "")
    assert not same_bug(CRASH, "ValueError in harnesses/fuzz_x.py:t: bad size N")
    assert same_bug("hang in demo/x.py:f", "hang")


def test_a_version_that_refuses_the_input_does_not_pass():
    ok = {"status": "passes"}
    refused = {"rejected": [{"error": "ValueError", "class": "unknown mode", "message": "unknown mode", "in_harness": False}]}
    assert judge(CRASH, ok, {}, {}).state == PASSES
    assert (judge(CRASH, ok, refused, {}).state, judge(CRASH, ok, refused, {}).kind) == (REFUSES, "rejected")
    assert judge(CRASH, ok, refused, refused).state == PASSES  # the development branch refuses that part too
    no_kw = _fails("TypeError in harnesses/fuzz_x.py:t: f() got ...", exception="TypeError",
                   message="f() got an unexpected keyword argument 'mode'")
    assert (judge(CRASH, no_kw, {}, {}).state, judge(CRASH, no_kw, {}, {}).kind) == (REFUSES, "parameter")
    absent = {"absent": [{"name": "demo.g", "why": "does not exist", "defined": []}]}
    assert judge(CRASH, {"status": "untestable"}, absent, {}).state == REFUSES
    moved = {"absent": [{"name": "demo.g", "why": "does not exist", "defined": ["demo.old"]}]}
    assert judge(CRASH, {"status": "untestable"}, moved, {}).state == UNKNOWN
    assert judge(CRASH, _fails("KeyError in demo/x.py:f: 'a'"), {}, {}).state == DIFFERS
    python_2 = {"rejected": [{"error": "NameError", "class": "", "message": "name 'basestring' is not defined", "in_harness": False}]}
    assert judge(CRASH, ok, python_2, {}).state == UNKNOWN  # the version does not run at all
    option = {"rejected": [{"error": "SystemExit", "class": "", "message": "unrecognized arguments: --new", "in_harness": True}]}
    assert (judge(CRASH, ok, option, {}).state, judge(CRASH, ok, option, {}).kind) == (REFUSES, "call")


def test_a_replay_that_stops_before_the_check_does_not_pass():
    reference = {"checks": ["shape", "sum is one"]}
    ok = {"status": "passes"}
    assert judge("wrong result: sum is one", ok, {"checks": ["shape"]}, reference).state == PASSES
    assert judge("wrong result: sum is one", ok, {"checks": []}, reference).state == UNKNOWN


@pytest.fixture
def repo(tmp_path):
    """main: good, good, merge of a branch (good, bad), other work. The package moves to src/ at the end."""
    work = tmp_path / "work"
    work.mkdir()

    def git(*a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=work, check=True,
                              capture_output=True, text=True).stdout.strip()

    def commit(text, name):
        (work / "demo").mkdir(exist_ok=True)
        (work / "demo" / "__init__.py").write_text(text)
        git("add", "-A")
        git("commit", "-qm", name)
        return git("rev-parse", "HEAD")

    git("init", "-qb", "main")
    ids = {"first": commit("x = 1", "first")}
    git("checkout", "-qb", "topic")
    ids["fine"] = commit("x = 1  # tidy", "fine")
    ids["bad"] = commit("x = 2", "Change x (#12)")
    git("checkout", "-q", "main")
    (work / "README").write_text("docs only")
    git("add", "-A")
    git("commit", "-qm", "docs")
    git("merge", "-q", "--no-ff", "-m", "Merge topic", "topic")
    ids["merge"] = git("rev-parse", "HEAD")
    git("tag", "v1.0rc1")
    git("tag", "v1.0")
    (work / "src").mkdir()
    git("mv", "demo", "src/demo")
    git("commit", "-qm", "move")
    ids["tip"] = git("rev-parse", "HEAD")
    history = bisect.History(Project(name="demo", path=tmp_path, repo=str(work), packages=["demo"]), tmp_path / "h", "python")
    return history, ids


class FakeJudge:
    def __init__(self, history):
        self.history = history

    def replay(self, commit, python=None):
        text = (self.history.source(commit) / "demo" / "__init__.py").read_text()
        return Answer(FAILS if text.startswith("x = 2") else PASSES)

    __call__ = replay


def test_search_goes_into_the_merged_branch(repo):
    history, ids = repo
    r = search(history, FakeJudge(history), ids["tip"])
    assert (r.status, r.commit, r.before, r.merge) == ("found", ids["bad"], ids["fine"], ids["merge"])
    text = "\n".join(bisect.lines_for(history.project, history, r, ids["tip"]))
    assert "**Introduced by**" in text and "First release with it: v1.0." in text and "Merge topic" in text
    assert search(history, FakeJudge(history), ids["first"]).status == "no-failure"


def test_native_code_outside_of_the_package_is_built_and_part_of_the_source(repo, tmp_path):
    import sys

    history, ids = repo
    work = tmp_path / "work"

    def git(*a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=work, check=True, capture_output=True, text=True).stdout.strip()

    (work / "src" / "rust").mkdir()
    for n in ("1", "2"):
        (work / "src" / "rust" / "lib.rs").write_text(n)
        git("add", "-A")
        git("commit", "-qm", f"Rust {n}")
        ids[n] = git("rev-parse", "HEAD")
    project = Project(name="demo", path=tmp_path, repo=str(work), packages=["demo"], native_sources=["src/rust"],
                      build_native="cp src/rust/lib.rs src/demo/rust.so")
    history = bisect.History(project, tmp_path / "h2", Path(sys.executable))
    assert history.commits(ids["2"])[-2:] == [ids["1"], ids["2"]]
    assert [(history.source(ids[n]) / "demo" / "rust.so").read_text() for n in "12"] == ["1", "2"]


def test_a_missing_module_is_installed_and_the_commit_replayed(tmp_path):
    class Demo:
        def tree(self, commit):
            return commit

    j = bisect.Judge.__new__(bisect.Judge)
    j.history, j.seen, added = Demo(), {}, []
    j.replay = lambda commit: Answer(FAILS) if added else Answer(UNKNOWN, "ModuleNotFoundError: No module named 'old_dep.x'")
    j.install = lambda commit, module: not added and not added.append(module)
    assert j("c1").state == FAILS and added == ["old_dep.x"]


def test_only_a_listed_requirement_is_installed():
    history = bisect.History.__new__(bisect.History)
    files = {"ls-tree": "setup.py\nrequirements-dev.txt\nREADME.md", "c:setup.py": "install_requires=['old-dep>=1']",
             "c:requirements-dev.txt": "", "c:README.md": "evil"}
    history.git = lambda *a, check=True: files[a[0] if a[0] == "ls-tree" else a[1]]
    assert history.asks_for("c", "old_dep") and not history.asks_for("c", "old") and not history.asks_for("c", "evil")


def test_labels_follow_from_the_answer(repo):
    history, ids = repo
    project = history.project

    def labels(upstream_status="", signature="demo|t|x", **kw):
        text = issues.bisect_block(bisect.lines_for(project, history, Result(**{"commit": ids["bad"], "before": ids["fine"], **kw}), ids["tip"]), "k")
        return issues.origin_labels(f"<!-- biofuzz-signature: {signature} -->\n{text}\n<!-- biofuzz-readiness:start -->\n{upstream_status}\n<!-- biofuzz-readiness:end -->")

    both, culprit, regression = {"culprit-found", "regression"}, {"culprit-found"}, {"regression"}
    recent = "- **Regression:** 1.0 passes; it fails since 1.1."
    new_parameter = "f() got an unexpected keyword argument 'mode'"
    assert labels(status="found") == both
    assert labels(status="found", signature="demo|t|behavior change: x") == culprit
    assert labels(status="origin", kind="absent", why="`demo.f` does not exist") == culprit
    assert labels(status="oldest", kind="root", commit=ids["first"]) == culprit
    assert labels(status="oldest", kind="root") == set()  # the package had another name before
    assert labels(status="masked", why="KeyError", candidates=[ids["first"]]) == regression
    assert labels(status="range", kind=PASSES, candidates=[ids["bad"]]) == regression
    for kw in ({"kind": "absent", "why": "`demo.f` does not exist", "proven": False}, {"kind": "parameter", "why": new_parameter},
               {"kind": "call", "why": "no attribute 'g'"}, {"kind": "rejected", "why": "ValueError: no"}):
        assert labels(status="origin", **kw) == set() == labels(recent, status="origin", **kw), kw
    for kw in ({"status": "oldest", "why": "x"}, {"status": "dependency", "package": "p"}, {"status": "unstable"}, {"status": "masked", "why": "KeyError"},
               {"status": "range", "kind": REFUSES, "candidates": [ids["bad"]]}):
        assert labels(**kw) == set() and labels(recent, **kw) == regression, kw


def test_a_new_function_is_at_fault_only_if_the_faulty_code_came_with_it():
    body = "def solve(a):\n    total = compute(a)\n    return total / count(a)\n"
    new_class = "class New:\n    def fit(self, x):\n        self.scale = x.std() + offset\n        return self.scale\n"
    old_class = "class Old:\n    def fit(self, x):\n        self.center = x.mean()\n        return self.center\n"

    class Versions:
        def python_files(self, commit):
            return {"old": {"demo/a.py": body + old_class}, "new": {"demo/b.py": body + "\ndef entry(a):\n    return solve(a) + 1000\n",
                                                                    "demo/a.py": old_class + new_class}}[commit]

    def proven(name, signature, title=""):
        return bisect.added_the_bug(Versions(), Result("origin", "new", "old", why=f"`demo.{name}` does not exist"), signature, title)

    assert not proven("entry", "ZeroDivisionError in demo/b.py:solve: division by zero")  # moved with the commit
    assert proven("New", "ValueError in demo/a.py:fit: bad")
    assert proven("New", "wrong result: scale", "New.fit returns another scale")
    assert not proven("entry", "wrong result: solve", "solve is negative")


def test_an_unstable_failure_names_no_commit(repo):
    history, ids = repo

    class Flaky(FakeJudge):
        def replay(self, commit, python=None):
            return Answer(PASSES)

    r = search(history, Flaky(history), ids["tip"])
    assert r.status == "unstable" and "No commit named" in bisect.lines_for(history.project, history, r, "abc")[0]


def test_a_dependency_is_named_when_no_commit_is_at_fault(repo):
    history, _ = repo
    r = Result("dependency", "abcdef", package="numpy", good_version="2.0.0", bad_version="2.1.0")
    text = "\n".join(bisect.lines_for(history.project, history, r, "abcdef"))
    assert "Caused by a dependency, not by a commit of demo:** **numpy 2.1.0**" in text


def test_the_dependency_release_is_found(monkeypatch):
    """a and b both change over time; b 4, of 2026-03-10, breaks it. On some days nothing installs."""
    deps = bisect.Dependencies.__new__(bisect.Dependencies)
    deps.dev, deps.today = "dev", {"a": "9", "b": "5"}

    def resolve(day, names=None):
        if day[-2:] == "01":
            return None
        return {"a": "9" if day >= "2026-03-10" else "1", "b": "1" if day < "2026-03-02" else "3" if day < "2026-03-10" else "4"}

    monkeypatch.setattr(deps, "_own", lambda: {"demo"}, raising=False)
    monkeypatch.setattr(deps, "_resolve", resolve, raising=False)
    monkeypatch.setattr(deps, "layer", lambda pins: dict(pins), raising=False)
    monkeypatch.setattr(deps, "old", lambda judge: (Answer(PASSES), resolve("2026-01-02"), "2026-01-02"), raising=False)

    class ByVersion:
        def replay(self, commit, python):
            return Answer(FAILS if int(python["b"]) >= 4 else PASSES)

    r = deps.blame(ByVersion())
    assert (r.status, r.package, r.good_version, r.bad_version) == ("dependency", "b", "3", "4")


def test_mentions_and_issue_numbers_in_a_commit_title_notify_nobody():
    project = Project(name="demo", path=None, repo="https://github.com/org/demo")
    text = bisect.link(project, {"commit": "a" * 40, "date": "2026-01-01", "subject": "Fix #3 for @someone (#12)"})
    assert "[#12](https://redirect.github.com/org/demo/pull/12)" in text and "@someone" not in text and " #3" not in text


def test_the_section_is_replaced_and_marks_the_input_as_done():
    issue = {"number": 1, "body": "<!-- biofuzz-signature: demo|t|x -->\n<!-- biofuzz-input: AAE= -->\ntext\n### Reproduce\n"}
    calls = []

    def api(method, path, payload=None):
        calls.append(method)
        return {"number": 1, "body": issue["body"]}

    key = bisect.fingerprint(issue)
    issues.update_bisect(api, issue, issues.bisect_block(["- first"], key), log=lambda *_: None)
    issues.update_bisect(api, issue, issues.bisect_block(["- second"], key), log=lambda *_: None)
    assert issue["body"].count("### Introduced by") == 1 and "- second" in issue["body"] and "- first" not in issue["body"]
    assert issues.bisect_fingerprint(issue) == key == bisect.fingerprint(issue)
    issue["body"] = issue["body"].replace("AAE=", "AAI=")
    assert issues.bisect_fingerprint(issue) != bisect.fingerprint(issue)
