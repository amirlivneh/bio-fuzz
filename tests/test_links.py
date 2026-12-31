"""No text that bio-fuzz writes on GitHub adds an entry to an upstream page."""

import json
import re

from biofuzz import issues, links

OWN = "amirlivneh/bio-fuzz"
SHA = "a" * 40


def test_upstream_references_go_through_the_redirect_and_own_ones_stay():
    text = links.quiet("https://github.com/org/demo/pull/5#issuecomment-1, [`aaaa`](https://github.com/org/demo/commit/" + SHA + "), "
                       "[org/demo#6](https://github.com/org/demo/issues/6), org/demo#7, org/demo@" + SHA + ", #8, "
                       "https://github.com/amirlivneh/bio-fuzz/issues/9, https://github.com/org/demo", OWN)
    r = "https://redirect.github.com/org/demo"
    assert text == (f"{r}/pull/5#issuecomment-1, [`aaaa`]({r}/commit/{SHA}), [org/demo#\u200b6]({r}/issues/6), "
                    f"[org/demo#\u200b7]({r}/issues/7), [org/demo@\u200b{SHA[:10]}]({r}/commit/{SHA}), #8, "
                    "https://github.com/amirlivneh/bio-fuzz/issues/9, https://github.com/org/demo")
    assert links.quiet(text, OWN) == text


def test_markers_and_code_stay_as_they_are():
    text = ("<!-- biofuzz-signature: demo|t|see https://github.com/org/demo/issues/1 -->\n`org/demo#2`\n"
            "```python\n# https://github.com/org/demo/issues/3\n```\n")
    assert links.quiet(text, OWN) == text
    cut = "- Title with `one backtick\n- [#4](https://github.com/org/demo/pull/4) `x`"  # no code across lines
    assert "redirect.github.com/org/demo/pull/4" in links.quiet(cut, OWN)


def test_the_pull_request_an_issue_was_found_on_is_removed():
    text = ("> Found by [bio-fuzz](https://github.com/amirlivneh/bio-fuzz) while fuzzing upstream pull request "
            "[#5](https://github.com/org/demo/pull/5) with Demo's `io` target; it has not been seen on the development branch. Kind: x")
    assert links.clean(text, OWN) == "> Found by [bio-fuzz](https://github.com/amirlivneh/bio-fuzz) while fuzzing Demo's `io` target. Kind: x"


def test_the_list_of_possibly_related_upstream_issues_is_removed():
    text = ("- Releases tested: 1.0: passes.\n- Possibly related upstream (found by search, not checked by a person):\n"
            "  - [#4](https://redirect.github.com/org/demo/issues/4) (open) A title\n  - [#5](https://redirect.github.com/org/demo/pull/5) (closed) B\n"
            "\n<!-- biofuzz-readiness:end -->\n")
    assert links.clean(text, OWN) == "- Releases tested: 1.0: passes.\n\n<!-- biofuzz-readiness:end -->\n"


def test_the_priority_of_the_fuzzer_is_removed_from_open_issues_only():
    line = "> Found by [bio-fuzz](https://github.com/amirlivneh/bio-fuzz) while fuzzing Demo's `io` target. Kind: **crash**{}. Not filed upstream.\n\nx, priority: **low**."
    tracker = [{"number": n, "state": state, "body": line.format(", priority: **high**")} for n, state in ((1, "open"), (2, "closed"))]
    sent = {}

    def api(method, path, body):
        if method == "GET":
            return tracker if path.startswith("issues?") else []
        sent[path] = body["body"]

    assert links.clean_all(api, OWN, pause=0, log=lambda *_: None) == 1
    assert sent == {"issues/1": line.format("")}


def test_the_api_sends_no_plain_upstream_link(monkeypatch):
    sent = []

    class Answer:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def read(self): return b"{}"

    monkeypatch.setattr(issues.urllib.request, "urlopen", lambda req, timeout: sent.append(json.loads(req.data)) or Answer())
    report = {"project": "demo", "repo": "https://github.com/org/demo", "upstream_commit": SHA}
    finding = {"target": "io", "kind": "wrong-result", "signature": "s", "summary": "Wrong, see https://github.com/org/demo/issues/1"}
    issues.github_api(OWN, "")("POST", "issues", {"title": "t", "body": issues.body(report, finding, "https://ci/1")})
    text = sent[0]["body"]
    assert text.count("https://redirect.github.com/org/demo/") == 4
    assert not re.search(r"//github\.com/org/demo/|org/demo#\d", text)


def test_a_copy_keeps_labels_state_markers_and_human_comments_and_is_filed_once():
    old = {"number": 1, "title": "t", "state": "closed", "state_reason": "not_planned", "labels": [{"name": "a"}],
           "body": "<!-- biofuzz-signature: demo|io|s -->\nhttps://github.com/org/demo/pull/5"}
    tracker = [old, {"number": 2, "state": "open", "title": "u", "labels": [], "body": "<!-- biofuzz-duplicate-of: #1 demo|io|s -->\nelement #1"}]
    said = [{"issue_url": "x/issues/1", "user": {"login": who}, "created_at": "2026-01-02T", "body": "See org/demo#5"} for who in ("me", "github-actions[bot]")]
    posted = []

    def api(method, path, body):
        if method == "GET":
            return said if path.startswith("issues/comments") else [dict(i) for i in tracker]
        if path.endswith("/comments"):
            posted.append((path, body["body"]))
        elif method == "POST":
            tracker.append({"number": len(tracker) + 1, "state": "open", **body})
        else:
            tracker[int(path.split("/")[1]) - 1].update(body)
        return tracker[-1]

    def refile():
        return links.refile(api, OWN, [1], pause=0, log=lambda *_: None)

    assert refile() == {1: 3} == refile()
    assert len(tracker) == 3 and tracker[0] == old
    new = tracker[2]
    assert (new["title"], new["labels"], new["state"], new["state_reason"]) == ("t", ["a"], "closed", "not_planned")
    assert new["body"].startswith("<!-- biofuzz-signature: demo|io|s -->\nhttps://redirect.github.com/org/demo/pull/5")
    assert tracker[1]["body"] == "<!-- biofuzz-duplicate-of: #3 demo|io|s -->\nelement #1"
    assert posted == [("issues/3/comments", "me wrote on 2026-01-02:\n\nSee [org/demo#\u200b5](https://redirect.github.com/org/demo/issues/5)")]
