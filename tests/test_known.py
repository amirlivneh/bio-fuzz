"""Issues whose bug has an open report upstream get a label and a link."""

import pytest

from biofuzz import issues, known

TOP = "> Found by [bio-fuzz](https://github.com/amirlivneh/bio-fuzz) while fuzzing Demo's `io` target. Kind: **crash**."
TEXT = f"<!-- biofuzz-format: 2 -->\n{TOP} Not filed upstream.\n\n### What goes wrong\n\nx\n"
WEB = "https://redirect.github.com"


def test_pairs_are_read():
    assert known.parse("12:34,56 #13:other/repo#7 14:none") == {12: [("", 34), ("", 56)], 13: [("other/repo", 7)], 14: []}
    with pytest.raises(ValueError):
        known.parse("12")


def test_the_line_is_written_once_kept_and_taken_away():
    line = known.block([("org/demo", 5, False, False), ("org/other", 6, True, False)], "org/demo")
    text = known.write(TEXT, line)
    assert text == (f"<!-- biofuzz-format: 2 -->\n{TOP}\n\n<!-- biofuzz-known:start -->\n**Known upstream:** [issue #5]({WEB}/org/demo/issues/5), "
                    f"[other pull request #6]({WEB}/org/other/pull/6).\n<!-- biofuzz-known:end -->\n\n### What goes wrong\n\nx\n")
    assert known.write(text, line) == text
    assert known.keep(text, TEXT) == text and known.keep(TEXT, TEXT) == TEXT
    assert known.write(text, "") == TEXT and known.write(TEXT, "") == TEXT


def test_only_open_reports_are_linked():
    tracker = {n: {"number": n, "body": TEXT, "labels": [{"name": "project: demo"}]} for n in (1, 2, 3)}
    tracker[3]["body"], tracker[3]["labels"] = known.write(TEXT, known.block([("org/demo", 5, False, False)], "org/demo")), [
        {"name": "project: demo"}, {"name": known.LABEL}]
    sent = []

    def api(method, path, body):
        if method == "GET":
            return tracker[int(path.split("/")[1])]
        sent.append((method, path, body))

    def upstream(repo):
        assert repo == "org/demo"
        return lambda method, path, body: {"issues/5": {"state": "open", "pull_request": {}}, "issues/6": {"state": "closed"}}[path]

    pairs = known.parse("1:5 2:5,6 3:none")
    assert known.mark(api, upstream, {"demo": "org/demo"}.get, pairs, "Me", pause=0, dry_run=True) == [2] and not sent
    assert known.mark(api, upstream, {"demo": "org/demo"}.get, pairs, "Me", pause=0) == [2]
    assert [(m, p) for m, p, _ in sent] == [("POST", "labels"), ("POST", "labels"), ("PATCH", "issues/1"), ("POST", "issues/1/labels"),
                                            ("PATCH", "issues/3"), ("DELETE", "issues/3/labels/known-upstream")]
    assert f"[pull request #5]({WEB}/org/demo/pull/5)" in sent[2][2]["body"] and sent[4][2]["body"] == TEXT


def test_our_own_reports_get_their_own_label():
    issue = {"number": 1, "body": known.write(TEXT, known.block([("org/demo", 5, False, False)], "org/demo")),
             "labels": [{"name": "project: demo"}, {"name": known.LABEL}]}
    reports = {"issues/5": {"state": "open", "user": {"login": "me"}},
               "issues/6": {"state": "open", "user": {"login": "other"}, "pull_request": {}}}
    for pairs, labels, lines in (
            ("1:5", [("POST", "issues/1/labels", {"labels": [known.SUBMITTED]}), ("DELETE", "issues/1/labels/known-upstream", None)],
             f"**Submitted upstream:** [issue #5]({WEB}/org/demo/issues/5).\n<!--"),
            ("1:5,6", [("POST", "issues/1/labels", {"labels": [known.SUBMITTED]})],
             f"**Submitted upstream:** [issue #5]({WEB}/org/demo/issues/5).\n\n**Known upstream:** [pull request #6]({WEB}/org/demo/pull/6).\n<!--")):
        sent = []
        known.mark(lambda m, p, b: issue if m == "GET" else sent.append((m, p, b)), lambda repo: lambda m, p, b: reports[p],
                   {"demo": "org/demo"}.get, known.parse(pairs), "Me", pause=0)
        assert lines in sent[2][2]["body"] and sent[3:] == labels


def test_a_renewed_text_keeps_the_link():
    line = known.block([("org/demo", 5, False, False)], "org/demo")
    finding = {"target": "io", "kind": "crash", "signature": "KeyError in demo/a.py:f", "exception": "KeyError", "message": "k",
               "input_b64": "AA==", "hits": 1}
    report = {"project": "demo", "repo": "https://github.com/org/demo", "upstream_commit": "a" * 40,
              "targets": [{"target": "io", "findings": [finding]}]}
    old = known.write(issues.body(report, finding, ""), line)
    for issue in ({"state": "open", "body": old.replace("biofuzz-format: 2", "biofuzz-format: 1")},
                  {"state": "closed", "state_reason": "completed", "body": old}):
        issue = {"number": 1, "title": "t", "labels": [{"name": "fuzz-finding"}], "html_url": "", **issue}
        bodies = []

        def api(method, path, body):
            if method == "GET":
                return [issue] if path.startswith("issues?") else []
            if body and "body" in body and method == "PATCH":
                bodies.append(body["body"])

        issues.file_issues(report, api)
        assert bodies and line in bodies[-1] and "Not filed upstream" not in bodies[-1]
