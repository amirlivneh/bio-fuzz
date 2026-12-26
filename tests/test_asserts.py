from biofuzz import asserts
from biofuzz.issues import NO_ASSERT, body, update_script
from tests.test_issues import _report


def wrong(script, expected, got, **kw):
    return {"kind": "wrong-result", "reproducer": script, "expected": repr(expected), "got": repr(got),
            "signature": "wrong result: f", "values": asserts.values(expected, got), **kw}


def test_print_becomes_an_assert_of_the_expected_value():
    f = wrong("def half(x):\n    return x / 2 + 1\nprint(half(3))\n", 1.5, 2.5)
    assert asserts.add(f) == "assert added" and f["asserts"]
    assert "print" not in f["reproducer"] and "assert abs(" in f["reproducer"] and "expected 1.5, got {" in f["reproducer"]
    assert asserts.outcome(f["reproducer"]) == "AssertionError"
    assert asserts.outcome(f["reproducer"].replace("+ 1", "")) == "passed"  # the bug is fixed


def test_a_script_without_a_sure_value_keeps_its_print():
    script = "a, b = 0, 0\nprint(a, b)\n"  # which of the two is wrong?
    f = wrong(script, 5, 0)
    assert asserts.add(f).startswith("kept") and f["reproducer"] == script and f["asserts"] is False


def test_a_check_without_an_expected_value_gives_no_assert():
    assert asserts.values(None, [1]) is None


def test_a_script_that_ends_with_the_reported_error_stays():
    f = wrong("import math\nmath.sqrt(-1)\n", "a number", "ValueError: math domain error")
    assert asserts.add(f) == "the script fails by itself with ValueError" and f["asserts"]


def test_a_proof_must_fail_with_the_expected_value_and_pass_with_the_actual_one():
    script = "x = [3, 1, 2]\n"
    good, bad = wrong(script, [1, 2, 3], [3, 1, 2]), wrong(script, [1, 2, 3], [3, 1, 2])
    assert asserts.add(good, {"f": ("order", "list(x)")}) == "assert added" and "assert order == [1, 2, 3]" in good["reproducer"]
    assert asserts.add(bad, {"f": ("order", "x[::-1]")}).startswith("kept") and bad["reproducer"] == script


def test_every_project_registry_loads():
    from tests.conftest import ROOT
    for path in sorted(ROOT.glob("projects/*/asserts.py")):
        assert asserts.load(path.parent), path


def test_an_open_issue_gets_the_new_script_and_nothing_else_changes():
    report = _report(reproducer="print(f(1))")
    text = body(report, report["targets"][0]["findings"][0], "")
    issue, sent = {"number": 7, "body": text}, []

    def api(method, path, payload=None):
        if method == "GET":
            return dict(issue)
        sent.append(payload["body"])
        issue["body"] = payload["body"]

    kept = {"reproducer": "print(f(1))", "asserts": False}
    assert update_script(api, issue, kept, log=lambda *_: None) == "updated" and issue["body"].count(NO_ASSERT) == 1
    assert update_script(api, issue, kept, log=lambda *_: None) == "unchanged"
    new = {"reproducer": "assert f(1) == 2\n", "asserts": True}
    assert update_script(api, issue, new, log=lambda *_: None) == "updated"
    assert issue["body"] == text.replace("print(f(1))", "assert f(1) == 2") and len(sent) == 2


def test_a_bug_that_shows_in_some_runs_gets_several_tries(monkeypatch):
    ends = iter(["passed", "passed", "AssertionError"])
    monkeypatch.setattr(asserts, "outcome", lambda *_: next(ends))
    f = wrong("f()\n", [1], [2])
    assert asserts.add(f, {"f": {"script": "f()\n", "then": "assert f() == 1", "tries": 5}}) == "assert added"


def test_the_script_of_a_crash_counts_only_when_it_shows_that_crash():
    crash = {"kind": "crash", "signature": "ValueError in demo/io.py:read: no number", "reproducer": "int('x')\n"}
    assert asserts.shows_error(crash) == "the script ends with ValueError" and crash["asserts"] is True
    passes = {**crash, "reproducer": "# read a file without a number\n"}
    del passes["asserts"]
    assert "passed" in asserts.shows_error(passes) and "asserts" not in passes
