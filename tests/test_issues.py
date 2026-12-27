"""Issue filing: one readable issue per signature, priority labels, never duplicated."""

import copy

import pytest

from biofuzz.issues import LABEL, STALE_LABEL, file_issues, mark_reproduction, open_issue_inputs, title


def _finding(**kw):
    f = {"target": "spatial", "kind": "wrong-result", "signature": "wrong result: lazy voxels", "priority": "high",
         "summary": "Lazy resampling gives different voxels than eager execution",
         "why": "Lazy mode should not change results.", "expected": "[1, 2]", "got": "[1, 3]",
         "input_b64": "AAEC", "input_len": 3, "notes": [["transforms", "Flip(spatial_axis=0)"]],
         "reproducer": "print('repro')\n", "traceback": "Traceback ...", "hits": 4, "exception": "WrongResult",
         "message": "Lazy resampling gives different voxels than eager execution"}
    f.update(kw)
    return f


def _report(commit="abc123", **kw):
    return {"project": "monai", "display_name": "MONAI", "repo": "https://github.com/Project-MONAI/MONAI",
            "upstream_commit": commit, "environment": {"Python": "3.12"},
            "targets": [{"target": "spatial", "findings": [_finding(**kw)]}]}


class FakeGitHub:
    def __init__(self):
        self.issues, self.calls, self.labels = [], [], set()

    def __call__(self, method, path, body=None):
        self.calls.append((method, path, body))
        if method == "GET" and path.startswith("issues?"):
            state = "open" if "state=open" in path else None
            items = [i for i in self.issues if state is None or i["state"] == state]
            return copy.deepcopy(items) if "page=1" in path else []
        if method == "GET" and path.startswith("labels?"):
            return [{"name": n} for n in sorted(self.labels)] if "page=1" in path else []
        if method == "POST" and path == "labels":
            self.labels.add(body["name"])
            return {}
        if method == "POST" and path == "issues":
            issue = {"number": len(self.issues) + 1, "state": "open", "state_reason": None,
                     "html_url": f"https://gh/{len(self.issues) + 1}", **body}
            self.issues.append(issue)
            return issue
        num = int(path.split("/")[1])
        issue = self.issues[num - 1]
        if method == "PATCH":
            issue.update(body)
        if method == "POST" and path.endswith("/labels"):
            issue["labels"] = list(issue["labels"]) + body["labels"]
        if method == "DELETE" and "/labels/" in path:
            issue["labels"] = [x for x in issue["labels"] if x != STALE_LABEL]
        return {}


def quiet(*_):
    pass


def test_opens_one_readable_issue_with_priority_then_only_updates():
    gh = FakeGitHub()
    done = file_issues(_report(), gh, run_url="https://ci/1", log=quiet)
    assert len(done["new"]) == 1 and len(gh.issues) == 1
    issue = gh.issues[0]
    assert issue["labels"] == [LABEL, "project: monai", "priority: high", "triage: unverified", "found: cannot tell"]
    assert {"priority: high", "priority: mid", "priority: low"} <= gh.labels
    assert issue["title"] == "[monai/spatial] Lazy resampling gives different voxels than eager execution"
    body = issue["body"]
    for text in ("### What goes wrong", "**Why it matters:**", "### Input", "Flip(spatial_axis=0)",
                 "### Reproduce", "print('repro')", "biofuzz reproduce projects/monai spatial input.bin", "- Hits: 4"):
        assert text in body

    gh.calls.clear()
    again = file_issues(_report("def456"), gh, run_url="https://ci/2", log=quiet)
    assert len(again["known"]) == 1 and len(gh.issues) == 1
    assert ("POST", "labels") not in [(m, p) for m, p, _ in gh.calls]  # labels exist: none created again
    body = gh.issues[0]["body"]
    assert "Last seen: [run](https://ci/2)" in body and "First seen: [run](https://ci/1)" in body
    assert "- Hits: 8" in body
    assert gh.issues[0]["labels"] == [LABEL, "project: monai", "priority: high", "triage: unverified", "found: cannot tell"]


def test_reopens_completed_and_skips_not_planned():
    gh = FakeGitHub()
    file_issues(_report(), gh, log=quiet)
    gh.issues[0].update(state="closed", state_reason="completed")
    gh.issues[0]["labels"].append(STALE_LABEL)
    done = file_issues(_report(), gh, log=quiet)
    assert len(done["regressed"]) == 1 and gh.issues[0]["state"] == "open"
    assert STALE_LABEL not in gh.issues[0]["labels"]
    assert any(p.endswith("/comments") for _, p, _ in gh.calls)
    gh.issues[0].update(state="closed", state_reason="not_planned")
    done = file_issues(_report(), gh, log=quiet)
    assert len(done["ignored"]) == 1 and gh.issues[0]["state"] == "closed" and len(gh.issues) == 1


def test_suppressed_findings_are_not_filed():
    gh = FakeGitHub()
    done = file_issues(_report(suppressed={"reason": "RDKit bug", "link": ""}), gh, log=quiet)
    assert len(done["suppressed"]) == 1 and not gh.issues


def test_no_longer_reproduces_label_round_trip():
    gh = FakeGitHub()
    file_issues(_report(), gh, log=quiet)
    [(issue, data)] = open_issue_inputs(gh, "monai", "spatial")
    assert data == b"\x00\x01\x02"
    assert mark_reproduction(gh, issue, reproduces=False, where="commit x", log=quiet) == "fixed?"
    assert STALE_LABEL in gh.issues[0]["labels"]
    [(issue, _)] = open_issue_inputs(gh, "monai")
    assert mark_reproduction(gh, issue, reproduces=True, where="commit y", log=quiet) == "reproduces again"
    assert STALE_LABEL not in gh.issues[0]["labels"]


def test_titles_for_each_kind():
    f = _finding(kind="crash", signature="IndexError in monai/inferers/utils.py:sliding_window_inference",
                 exception="IndexError", message="index 3 is out of bounds\nmore")
    assert title("monai", f) == "[monai/spatial] `sliding_window_inference` raises IndexError: index 3 is out of bounds"
    f = _finding(kind="hang", signature="hang in chemprop/utils/utils.py:make_mol")
    assert title("chemprop", f) == "[chemprop/spatial] `make_mol` hangs on a small input"


def test_resign_moves_an_issue_to_a_finer_signature_only():
    from biofuzz.issues import resign

    gh = FakeGitHub()
    coarse = "RuntimeError in monai/inferers/utils.py:sliding_window_inference"
    file_issues(_report(kind="crash", signature=coarse, exception="RuntimeError", message="boom 1"), gh)
    issue = gh.issues[0]
    fine = _finding(kind="crash", signature=coarse + ": boom N")
    assert resign(gh, issue, "monai", fine)
    assert f"monai|spatial|{coarse}: boom N" in gh.issues[0]["body"]
    assert f"- Signature: `{coarse}: boom N`" in gh.issues[0]["body"]
    # a known issue is now recognized under the fine signature, not filed again
    done = file_issues(_report(kind="crash", signature=coarse + ": boom N", exception="RuntimeError", message="boom 2"), gh)
    assert done["known"] and len(gh.issues) == 1
    # an input that now hits a different bug does not move the issue
    other = _finding(kind="crash", signature="ValueError in monai/x.py:f: other")
    assert not resign(gh, gh.issues[0], "monai", other)


def test_title_finds_function_in_fine_crash_signature():
    f = _finding(kind="crash", signature="IndexError in monai/inferers/utils.py:sliding_window_inference: index N",
                 exception="IndexError", message="index 3 is out of bounds")
    assert title("monai", f) == "[monai/spatial] `sliding_window_inference` raises IndexError: index 3 is out of bounds"


def test_priority_follows_the_evidence():
    from biofuzz.issues import evidence_labels, priority

    crash = {"kind": "crash", "priority": "mid"}
    assert priority(crash) == "mid"
    assert priority(crash | {"validation": True}) == "low"
    assert priority(crash | {"settings": [["mode", "'a'", "'a'"]], "non_default": []}) == "high"
    assert priority(crash | {"settings": [["mode", "'b'", "'a'"]], "non_default": ["mode"]}) == "mid"
    assert evidence_labels(crash | {"validation": True}) == ["validation-error"]
    assert title("monai", crash | {"target": "spatial", "validation": True, "exception": "ValueError",
                                   "signature": "ValueError in monai/x.py:f: bad", "message": "bad"}) == \
        "[monai/spatial] `f` rejects the input with ValueError: bad"


def test_new_issue_has_upstream_status_and_settings():
    gh = FakeGitHub()
    file_issues(_report(settings=[["lazy", "True", "False"], ["mode", "'x'", "'x'"]], non_default=["lazy"],
                        files={"data.csv": "smiles,y\nC,1\n"}), gh, log=quiet)
    body = gh.issues[0]["body"]
    assert "### Upstream status" in body and "Releases affected: not checked yet" in body
    assert "`lazy=True` (default `False`)" in body and "The other 1 are at their defaults" in body
    assert "Save as `data.csv`" in body


def test_upstream_status_block_is_replaced_and_regression_raises_priority_once():
    from biofuzz.issues import update_upstream_status, upstream_status_block

    gh = FakeGitHub()
    file_issues(_report(kind="crash", priority="mid", signature="ValueError in monai/x.py:f: bad"), gh, log=quiet)
    issue = gh.issues[0]
    update_upstream_status(gh, issue, upstream_status_block(["- **Regression:** 1.4.0 passes; it fails since 1.5.0."]),
                     ["regression", "some-evidence"], [], True, log=quiet)
    assert "fails since 1.5.0" in issue["body"] and "not checked yet" not in issue["body"]
    assert {"regression", "some-evidence", "priority: high"} <= set(issue["labels"]) and "priority: mid" not in issue["labels"]
    update_upstream_status(gh, issue, upstream_status_block(["- again"]), ["regression"], ["some-evidence"], True, log=quiet)
    assert "priority: high" in issue["labels"] and "some-evidence" not in issue["labels"]
    assert issue["body"].count("### Upstream status") == 1
    # a known finding keeps the block when its hit count is updated
    file_issues(_report(kind="crash", priority="mid", signature="ValueError in monai/x.py:f: bad"), gh, log=quiet)
    assert "- again" in gh.issues[0]["body"]


def test_a_crash_inside_the_harness_itself_is_not_filed():
    gh = FakeGitHub()
    done = file_issues(_report(kind="crash", priority="mid", signature="TypeError in harnesses/fuzz_x.py:_check: bad"),
                       gh, log=quiet)
    assert not gh.issues and len(done["harness"]) == 1


def test_an_error_the_project_raises_on_purpose_is_not_filed():
    gh = FakeGitHub()
    done = file_issues(_report(kind="crash", priority="low", validation=True,
                               signature="ValueError in proj/x.py:f: size should be positive"), gh, log=quiet)
    assert not gh.issues and len(done["rejected"]) == 1


def test_an_issue_is_closed_after_its_input_passes_three_runs_in_a_row():
    gh = FakeGitHub()
    file_issues(_report(), gh, log=quiet)

    def recheck(reproduces):
        [(issue, _)] = open_issue_inputs(gh, "monai")
        return mark_reproduction(gh, issue, reproduces=reproduces, where="commit x", log=quiet)

    assert [recheck(False), recheck(False)] == ["fixed?", "still fixed?"]
    assert recheck(True) == "reproduces again" and "biofuzz-passes" not in gh.issues[0]["body"]
    assert [recheck(False), recheck(False), recheck(False)] == ["fixed?", "still fixed?", "closed as fixed"]
    assert gh.issues[0]["state"] == "closed" and gh.issues[0]["state_reason"] == "completed"
    done = file_issues(_report(), gh, log=quiet)  # fuzzing hits it again: reopened
    assert len(done["regressed"]) == 1 and gh.issues[0]["state"] == "open"


def test_hang_moves_to_its_stable_frame_and_duplicates_close():
    from biofuzz.issues import Tracker, close_duplicate, issue_signature, resign

    gh = FakeGitHub()
    for func in ("_find_gap_open", "_recover_alignments"):
        file_issues(_report(kind="hang", signature=f"hang in Bio/pairwise2.py:{func}", priority="low"), gh, log=quiet)
    first, second = gh.issues
    stable = _finding(kind="hang", signature="hang in Bio/pairwise2.py:_recover_alignments")
    assert resign(gh, first, "monai", stable, log=quiet)
    assert first["title"] == "[monai/spatial] `_recover_alignments` hangs on a small input"
    assert issue_signature(first) == issue_signature(second)
    close_duplicate(gh, second, first, log=quiet)
    assert second["state"] == "closed" and second["state_reason"] == "not_planned"
    assert Tracker(gh.issues).find("monai", stable)["number"] == first["number"]


def test_the_introducing_commit_is_kept_by_later_hits_and_searched_again_after_a_reopen():
    from biofuzz.issues import bisect_block, bisect_fingerprint, update_bisect

    gh = FakeGitHub()
    file_issues(_report(), gh, log=quiet)
    issue = gh.issues[0]
    update_bisect(lambda m, p, b=None: gh(m, p, b) if m != "GET" else issue, issue, bisect_block(["- found"], "abc"), log=quiet)
    file_issues(_report(), gh, log=quiet)
    assert "- found" in gh.issues[0]["body"] and bisect_fingerprint(gh.issues[0]) == "abc"
    gh.issues[0]["body"] = gh.issues[0]["body"].replace("biofuzz-format: 2", "biofuzz-format: 1")
    file_issues(_report(), gh, log=quiet)  # an older layout is rewritten
    assert "biofuzz-format: 2" in gh.issues[0]["body"] and bisect_fingerprint(gh.issues[0]) == "abc"
    gh.issues[0].update(state="closed", state_reason="completed")
    file_issues(_report(), gh, log=quiet)
    assert gh.issues[0]["state"] == "open" and not bisect_fingerprint(gh.issues[0])


def test_check_releases_and_bisect_keep_each_others_labels():
    from biofuzz.issues import bisect_block, sync_origin_labels, update_bisect, update_upstream_status, upstream_status_block

    gh = FakeGitHub()
    file_issues(_report(), gh, log=quiet)
    issue = gh.issues[0]
    calls = []

    def api(method, path, body=None):
        calls.append((method, path, body))
        return gh(method, path, body) if method == "PATCH" else issue if method == "GET" else None

    update_bisect(api, issue, bisect_block(["- **Introduced by** [`abc`](url)"], "k"), log=quiet)
    assert calls[-1][0] == "POST" and calls[-1][2] == {"labels": ["culprit-found", "regression"]}
    issue["labels"] = [*issue["labels"], "culprit-found", "regression"]
    stale = {**issue, "labels": []}  # read before the search wrote its labels
    update_upstream_status(api, stale, upstream_status_block(["- Not a recent regression."]), [], ["some-evidence", "regression"], False, log=quiet)
    assert {"culprit-found", "regression"} <= set(gh.issues[0]["labels"])
    issue["body"] = issue["body"].replace("**Introduced by** [", "**First commit that can run this input:** [")
    sync_origin_labels(api, issue, log=quiet)
    assert [c[1].rsplit("/", 1)[-1] for c in calls[-2:]] == ["culprit-found", "regression"] and calls[-1][0] == "DELETE"


def test_a_new_hit_replaces_a_saved_input_that_stopped_failing():
    gh = FakeGitHub()
    file_issues(_report(input_b64="AAAA"), gh, log=quiet)
    issue = gh.issues[0]
    for _ in range(2):
        mark_reproduction(gh, issue, False, "c1", log=quiet)
    file_issues(_report(commit="def456", input_b64="BBBB"), gh, log=quiet)
    assert "biofuzz-input: BBBB" in issue["body"] and "biofuzz-passes" not in issue["body"]
    assert "[`abc123`]" in issue["body"].split("First seen")[1].split("\n")[0]
    assert STALE_LABEL not in issue["labels"]
    assert mark_reproduction(gh, issue, False, "c2", log=quiet) != "closed as fixed"


@pytest.mark.parametrize("label", ["triage: llm-verified", "triage: human-verified"])
def test_a_verified_issue_stays_open_when_its_saved_input_passes(label):
    gh = FakeGitHub()
    file_issues(_report(), gh, log=quiet)
    gh.issues[0]["labels"] = [label]
    for expected in ("fixed?", "still fixed?", "still fixed?", "still fixed?"):
        [(issue, _)] = open_issue_inputs(gh, "monai")
        assert mark_reproduction(gh, issue, reproduces=False, where="commit x", log=quiet) == expected
    assert gh.issues[0]["state"] == "open" and STALE_LABEL in gh.issues[0]["labels"]


def test_a_behavior_change_is_not_filed():
    gh = FakeGitHub()
    done = file_issues(_report(kind="behavior-change"), gh, log=quiet)
    assert len(done["changed"]) == 1 and not gh.issues


def test_a_closed_issue_with_a_fixed_harness_does_not_hide_the_next_bug():
    gh = FakeGitHub()
    file_issues(_report(), gh, log=quiet)
    gh.issues[0].update(state="closed", state_reason="not_planned", labels=["fuzz-finding", "harness-fixed"])
    done = file_issues(_report(), gh, log=quiet)
    assert len(done["new"]) == 1 and [i["state"] for i in gh.issues] == ["closed", "open"]


def test_the_duplicate_cleanup_leaves_an_issue_that_looks_fixed():
    from biofuzz.issues import close_duplicates

    gh = FakeGitHub()
    for func in ("_find_gap_open", "_recover_alignments"):
        file_issues(_report(kind="hang", signature=f"hang in Bio/pairwise2.py:{func}", priority="low"), gh, log=quiet)
    gh.issues[1]["body"] = gh.issues[1]["body"].replace("_recover_alignments", "_find_gap_open")
    gh.issues[1]["labels"].append(STALE_LABEL)
    assert close_duplicates(gh, log=quiet) == []
    gh.issues[1]["labels"].remove(STALE_LABEL)
    assert close_duplicates(gh, log=quiet) == [(2, 1)]
