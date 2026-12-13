"""Upstream status wording and the regression oracle's comparison."""

from biofuzz import readiness

SIG = "ValueError in monai/x.py:f: bad"
FAIL = {"status": "fails", "finding": {"signature": SIG}}
PASS = {"status": "passes"}


def test_regression_range_is_stated():
    lines, labels, regression = readiness.status_lines(SIG, "abcdef123456", [("1.3.2", PASS), ("1.4.0", FAIL), ("1.5.1", FAIL)], [])
    text = "\n".join(lines)
    assert regression and labels == ["affects-release", "regression"]
    assert "Affects the latest release, 1.5.1" in text and "1.3.2 passes; it fails since 1.4.0" in text


def test_not_released_yet_and_old_bug():
    lines, labels, regression = readiness.status_lines(SIG, "abcdef123456", [("1.4.0", PASS), ("1.5.1", PASS)], None)
    assert regression and labels == ["regression"] and "Not in a release yet" in lines[0]
    lines, labels, regression = readiness.status_lines(SIG, "abc", [("1.4.0", FAIL), ("1.5.1", FAIL)], [])
    assert not regression and labels == ["affects-release"] and "back to 1.4.0" in "\n".join(lines)
    other = {"status": "fails", "finding": {"signature": "ImportError in harness"}}
    lines, labels, regression = readiness.status_lines(SIG, "abc", [("1.4.0", other), ("1.5.1", FAIL)], [])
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


def test_input_that_passes_on_the_development_branch_is_not_called_a_regression():
    lines, labels, regression = readiness.status_lines(SIG, "abcdef123456", [("1.4.0", PASS), ("1.5.1", PASS)], [], PASS)
    assert not regression and labels == [] and "Does not reproduce on the development branch" in lines[0]
