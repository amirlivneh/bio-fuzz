"""Which findings share an issue, and what happens to the inputs of the ones that do."""

import json

import pytest
from test_issues import FakeGitHub, _report, quiet

from biofuzz import bugs, harness, issues

LINE = "chain_ids = chain_to_ids[chain]"


def _crash(target="spatial", message="'AB'", line=LINE, func="clean", data="AAEC", **kw):
    where = f"KeyError in monai/x.py:{func}"
    report = _report(kind="crash", priority="mid", exception="KeyError", message=message, signature=f"{where}: {message}",
                     bug=bugs.crash_key(where, line, "", message), input_b64=data, **kw)
    report["targets"][0]["target"] = report["targets"][0]["findings"][0]["target"] = target
    return report


@pytest.mark.parametrize("a, b", [
    ("could not convert string to float: '0.r041'", "could not convert string to float: \"0.'41\""),
    ("mat1 and mat2 shapes cannot be multiplied (30x86 and 72x8)", "mat1 and mat2 shapes cannot be multiplied (0x86 and 7x8)"),
    ("metric `mol/r2` which is not available. Pass", "metric `bond_val/accuracy` which is not available. Pass"),
    ("Bin edges must be unique: Index([-inf, 0.5,", "Bin edges must be unique: Index([1.0, 2.0, 3.0,"),
])
def test_text_from_the_input_does_not_make_a_new_bug(a, b):
    assert bugs.message_key(a) == bugs.message_key(b)


@pytest.mark.parametrize("a, b", [
    ("output with shape [1, 2] doesn't match the broadcast shape [2, 2]", "The size of tensor a (3) must match the size of tensor b (2)"),
    ("can't read x, it's closed", "can't write y, it's closed"),  # apostrophes are no quotes
    ("expected int, got str", "expected float, got str"),
])
def test_other_words_do(a, b):
    assert bugs.message_key(a) != bugs.message_key(b)


def test_the_key_is_the_same_from_the_exception_and_from_the_traceback_of_an_issue(tmp_path, monkeypatch):
    package = tmp_path / "pkgx"
    package.mkdir()
    (package / "__init__.py").write_text("import json\n\ndef look(d, k):\n    return d[k]\n\ndef parse(t):\n    try:\n"
                                         "        return json.loads(t)\n    except ValueError as e:\n        raise RuntimeError(t) from e\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(harness, "_PACKAGES", ("pkgx",))
    import pkgx

    keys = []
    for call in (lambda: pkgx.look({}, "a"), lambda: pkgx.look({}, "b"), lambda: pkgx.parse("{")):
        with pytest.raises(Exception) as e:
            call()
        rec = harness.finding_record(e.value, b"x")
        assert rec["bug"] and bugs.from_traceback(rec["signature"], rec["traceback"]) == rec["bug"]
        keys.append(json.loads(rec["bug"]))
    assert keys[0] == keys[1] == ["KeyError in pkgx/__init__.py:look", "return d[k]", "", "'...'"]
    assert keys[2][1:3] == ["return json.loads(t)", "decoder.py:raw_decode"]


def test_fuzzing_keeps_one_finding_per_bug_and_an_input_per_message(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "bug_key", lambda e: "bug" if isinstance(e, KeyError) else "")

    def one(data):
        raise KeyError(data.decode())

    run = harness.keep_going(one, str(tmp_path))
    for data in (b"ccc", b"dd", b"ccc", b"e"):
        run(data)
    [path] = tmp_path.glob("finding-*.json")
    rec = json.loads(path.read_text())
    assert rec["hits"] == 4 and rec["input_len"] == 1 and len(rec["variants"]) == 2


def test_one_issue_for_a_crash_from_two_targets_with_two_messages():
    gh = FakeGitHub()
    issues.file_issues(_crash(), gh, log=quiet)
    done = issues.file_issues(_crash("other", "'CD'", data="BBBB"), gh, log=quiet)
    assert len(gh.issues) == 1 and done["known"]
    issues.file_issues(_crash("other", "'CD'", data="BBBB"), gh, log=quiet)
    text = gh.issues[0]["body"]
    assert text.count("biofuzz-variant") == 1 and "Other inputs with this failure: 1 (from `other`)" in text
    assert issues.kept_inputs(gh, gh.issues[0]) == [("other", b"\x04\x10A")]
    issues.file_issues(_crash(line="other[line]"), gh, log=quiet)  # the same message on another line
    assert len(gh.issues) == 2


def test_a_line_that_reads_whole_and_decimal_numbers_gives_one_issue():
    gh = FakeGitHub()
    line = "value = np.array(value, dtype)"
    issues.file_issues(_crash(message="invalid literal for int() with base 10: ''", line=line), gh, log=quiet)
    assert issues.file_issues(_crash(message="could not convert string to float: ''", line=line), gh, log=quiet)["known"]
    issues.file_issues(_crash(message="could not convert string to float: ''", line="float(value)"), gh, log=quiet)
    assert len(gh.issues) == 2


def test_an_issue_without_a_key_is_found_by_its_traceback():
    gh = FakeGitHub()
    report = _crash(traceback=f'Traceback (most recent call last):\n  File "/w/monai/x.py", line 3, in clean\n    {LINE}\n    ~~~^^^\nKeyError: \'AB\'')
    key = report["targets"][0]["findings"][0].pop("bug")
    issues.file_issues(report, gh, log=quiet)
    assert "biofuzz-bug" not in gh.issues[0]["body"] and issues.issue_bug(gh.issues[0]) == key
    assert issues.file_issues(_crash("other", "'CD'"), gh, log=quiet)["known"] and len(gh.issues) == 1


def test_a_closed_bug_is_reopened_with_its_other_inputs_and_a_retest_leaves_it_closed():
    gh = FakeGitHub()
    issues.file_issues(_crash(), gh, log=quiet)
    issues.file_issues(_crash("other", "'CD'", data="BBBB"), gh, log=quiet)
    gh.issues[0].update(state="closed", state_reason="completed")
    issues.file_issues(_crash("other", "'CD'", data="BBBB"), gh, log=quiet, only_open=True)
    assert [i["state"] for i in gh.issues] == ["closed", "open"]
    gh.issues.pop()
    assert issues.file_issues(_crash("third", "'EF'"), gh, log=quiet)["regressed"]
    assert gh.issues[0]["state"] == "open" and "biofuzz-variant: other" in gh.issues[0]["body"]
    gh.issues[0].update(state="closed", state_reason="not_planned")
    assert issues.file_issues(_crash("third", "'EF'", line="an edited line"), gh, log=quiet)["ignored"]


def test_a_function_gets_only_a_few_new_issues_per_run():
    gh = FakeGitHub()
    report = _crash()
    report["targets"][0]["findings"] = [_crash(line=f"line {c}", hits=n)["targets"][0]["findings"][0] for n, c in enumerate("abcde")]
    done = issues.file_issues(report, gh, log=quiet)
    assert len(done["new"]) == issues.NEW_PER_FUNCTION and len(done["held"]) == 2
    done = issues.file_issues(report, gh, log=quiet)
    assert len(done["new"]) == 2 and "held" not in done


def test_a_wrong_result_names_open_issues_with_nearly_the_same_check():
    gh = FakeGitHub()
    for check in ("merge='same' on varm", "merge='same' on obsm", "shape of the result"):
        issues.file_issues(_report(signature=f"wrong result: {check}"), gh, log=quiet)
    assert len(gh.issues) == 3
    assert ["Possible duplicate of #1." in i["body"] for i in gh.issues] == [False, True, False]


def _introduced(gh, n, line):
    gh.issues[n]["body"] = gh.issues[n]["body"].replace("\n### Reproduce", "\n" + issues.bisect_block([line], "x") + "\n\n### Reproduce", 1)


def test_open_duplicates_close_but_not_when_the_commits_prove_two_bugs():
    gh = FakeGitHub()
    for n, target in enumerate(("a", "b", "c")):
        one = FakeGitHub()
        issues.file_issues(_crash(target, f"'{n}'"), one, log=quiet)
        gh.issues.append({**one.issues[0], "number": n + 1})
    url = "https://redirect.github.com/o/r/commit/"
    _introduced(gh, 0, f"- **First commit that can run this input:** [`aaaaaaaaaa`]({url}aaaaaaaaaa) (2025-05-29): v2.2")
    _introduced(gh, 1, f"- **Introduced by** [`bbbbbbbbbb`]({url}bbbbbbbbbb) (2025-10-13): change")
    assert issues.close_duplicates(gh, "monai", dry_run=True, log=quiet) == [(3, 1)]
    assert issues.close_duplicates(gh, "esm", log=quiet) == []
    issues.close_duplicates(gh, "monai", log=quiet)
    assert [i["state"] for i in gh.issues] == ["open", "open", "closed"]
    assert gh.issues[2]["body"].startswith("> **Duplicate of #1.**")
    assert issues.kept_inputs(gh, gh.issues[0]) == [("c", b"\x00\x01\x02")]
    gh.issues.append({**gh.issues[2], "number": 4, "body": gh.issues[2]["body"].replace("#1 monai|c|", "#3 monai|d|")})
    assert [t for t, _ in issues.kept_inputs(gh, gh.issues[0])] == ["c", "d"]  # a duplicate of a duplicate


def test_an_edited_line_moves_the_key_of_its_issue():
    gh = FakeGitHub()
    issues.file_issues(_crash(), gh, log=quiet)
    edited = _crash(line="chain_ids = table[chain]")["targets"][0]["findings"][0]
    issues.update_bug(gh, gh.issues[0], edited, log=quiet)
    assert issues.issue_bug(gh.issues[0]) == edited["bug"]


def test_inputs_of_duplicates_are_replayed_when_the_bug_looks_fixed(monkeypatch):
    import base64
    from types import SimpleNamespace

    from conftest import FIXTURES

    from biofuzz import cli
    from biofuzz.project import load_project

    toy = FIXTURES / "projects" / "toy"
    fails, passes = bytes(3), b"\x01" * 12
    outcome = {d: cli._replay_alone(load_project(str(toy)), "ratio", d)[1] for d in (fails, passes)}
    assert outcome[fails] and not outcome[passes]
    finding = {**outcome[fails], "target": "ratio"}
    report = _report()
    report.update(project="toy", targets=[{"target": "ratio", "findings": [finding]}])
    gh = FakeGitHub()
    issues.file_issues(report, gh, log=quiet)
    copy = FakeGitHub()
    issues.file_issues(report, copy, log=quiet)
    gh.issues.append({**copy.issues[0], "number": 2})
    issues.close_duplicates(gh, "toy", log=quiet)
    old, new = (base64.b64encode(d).decode() for d in (fails, passes))
    gh.issues[0]["body"] = "<!-- biofuzz-passes: 2 -->\n" + gh.issues[0]["body"].replace(old, new)  # its own input is fixed
    monkeypatch.setattr(cli, "_api", lambda a: gh)
    cli.cmd_verify_issues(SimpleNamespace(project=str(toy), target="ratio", upstream_commit="abc", run_url="", dry_run=False))
    assert [i["state"] for i in gh.issues] == ["closed", "closed", "open"]
    assert gh.issues[0]["state_reason"] == "completed" and issues.issue_bug(gh.issues[2]) == finding["bug"]


def _keys(*crashes):
    """The number of bugs in (exception, function, line, message)."""
    return len({bugs.key("p", "t", f"{e} in a/b.py:{f}: {m}", bugs.crash_key(f"{e} in a/b.py:{f}", line, "", m)) for e, f, line, m in crashes})


def test_functions_of_a_file_that_fail_alike_are_one_bug():
    empty = 'assert self._characters.strip() == ""'
    assert _keys(("AssertionError", "_start_a", empty, ""), ("AssertionError", "_end_b", empty, "")) == 1
    number = "invalid literal for int() with base 10: "
    assert _keys(("ValueError", "a", "self._hsp.gaps = int(self._text)", number + "'x'"), ("ValueError", "b", "self._stat[\"n\"] = int(self._text)", number + "''")) == 1
    many = "too many values to unpack (expected 2)"
    assert _keys(("ValueError", "a", 'hit, place = text.split(":")', many), ("ValueError", "a", 'query, start = text.split(":")', many)) == 1
    gone = "'Handler' object has no attribute '{}'"
    assert _keys(("AttributeError", "a", "self._hsp.gaps = 1", gone.format("_hsp")), ("AttributeError", "b", "x = self._hsp", gone.format("_hsp"))) == 1
    assert _keys(("AttributeError", "a", "self._hsp.gaps = 1", gone.format("_hsp")), ("AttributeError", "a", "self._stat.n = 1", gone.format("_stat"))) == 2
    none = "'NoneType' object has no attribute 'seq'"
    assert _keys(("AttributeError", "a", "x = query.seq", none), ("AttributeError", "b", "y = target.seq", none)) == 2
    assert _keys(("IndexError", "a", "x == y[0]", "list index out of range"), ("IndexError", "b", "z == y[0]", "list index out of range")) == 2


def test_a_hint_that_python_only_prints_does_not_make_a_new_bug():
    said = "'DataFrame' object has no attribute 'dtype'"
    assert bugs.message_key(said) == bugs.message_key(said + ". Did you mean: 'dtypes'?")


def test_a_file_gets_only_a_few_new_issues_per_run():
    gh, report = FakeGitHub(), _crash()
    report["targets"][0]["findings"] = [_crash(func=f"f{n}", line=f"line {n}")["targets"][0]["findings"][0] for n in range(9)]
    done = issues.file_issues(report, gh, log=quiet)
    assert len(done["new"]) == issues.NEW_PER_FILE and len(done["held"]) == 9 - issues.NEW_PER_FILE
