"""Mark issues whose bug has an open issue or pull request upstream.

An issue gets the label ``known-upstream`` when somebody else opened the upstream report, ``submitted-upstream`` when the
owner of the bio-fuzz repository did, and both labels when both did. Lines near the top link to the reports. The review
decides what is the same bug (docs/issue-review.md). This module reads each report and writes the lines. ``refresh``
reads the reports of all open issues again, so that the lines and labels follow a merge or a closed report.

The links go through ``redirect.github.com``, so the upstream page shows no trace of them.
"""

from __future__ import annotations

import re
import time
import urllib.error
import urllib.parse
from dataclasses import dataclass

from . import links

LABEL = "known-upstream"
SUBMITTED = "submitted-upstream"
LOOKS = {LABEL: ("5319e7", "Somebody else has an open issue or pull request upstream for this bug (link in the text)"),
         SUBMITTED: ("0e8a16", "We have an open issue or pull request upstream for this bug (link in the text)")}
_BLOCK = re.compile(r"\n*<!-- biofuzz-known:start -->.*?<!-- biofuzz-known:end -->", re.DOTALL)
_LINK = re.compile(re.escape(links.WEB) + r"/([\w.-]+/[\w.-]+)/(?:pull|issues)/(\d+)")
_LAST_SEEN = re.compile(r"^- Last seen: .*?/commit/([0-9a-f]{40})", re.MULTILINE)
_NOT_FILED = ". Not filed upstream."
_FOUND_BY = re.compile(r"^> Found by \[bio-fuzz\][^\n]*$", re.MULTILINE)
_PAIR = re.compile(r"#?(\d+):(none|(?:[\w.-]+/[\w.-]+)?#?\d+(?:,(?:[\w.-]+/[\w.-]+)?#?\d+)*)")


def parse(text: str) -> dict[int, list[tuple[str, int]]]:
    """``"12:34,56 13:other/repo#7 14:none"`` as {issue: [(repository or "", number)]}. ``none`` takes the mark away."""
    out: dict[int, list[tuple[str, int]]] = {}
    for word in text.split():
        m = _PAIR.fullmatch(word)
        if not m:
            raise ValueError(f"cannot read {word!r}; write ISSUE:NUMBER[,NUMBER...], ISSUE:owner/repo#NUMBER or ISSUE:none")
        refs = [] if m.group(2) == "none" else m.group(2).split(",")
        out.setdefault(int(m.group(1)), []).extend((r, int(n)) for r, n in (re.fullmatch(r"(.*?)#?(\d+)", x).groups() for x in refs))
    return out


@dataclass
class Report:
    repo: str
    number: int
    pull: bool = False
    ours: bool = False
    state: str = "open"  # or "merged" or "closed"
    note: str = ""  # shown behind the link: the day of the merge, or how the report closed
    failed_after: bool = False  # merged, and fuzzing saw the bug on code that has the change


def block(reports: list[Report], repo: str, confirmed: bool = False) -> str:
    """The lines about the reports. ``repo`` is the project's own repository, ``confirmed`` says that the saved input passes."""
    fixed = [r for r in reports if r.state == "merged" and not r.failed_after]
    groups = (("Fixed upstream by", fixed),
              ("Merged upstream, but the bug still occurred afterwards", [r for r in reports if r.state == "merged" and r.failed_after]),
              ("Submitted upstream", [r for r in reports if r.state == "open" and r.ours]),
              ("Known upstream", [r for r in reports if r.state == "open" and not r.ours]),
              ("Closed upstream", [r for r in reports if r.state == "closed"]))
    lines = []
    for title, group in groups:
        texts = [f"[{'' if r.repo.lower() == repo.lower() else r.repo.split('/')[1] + ' '}{'pull request' if r.pull else 'issue'} #{r.number}]"
                 f"({links.WEB}/{r.repo}/{'pull' if r.pull else 'issues'}/{r.number})" + (f" ({r.note})" if r.note else "") for r in group]
        if texts:
            lines.append(f"**{title}:** {', '.join(texts)}.")
    if fixed:
        lines[0] += " The saved input no longer fails." if confirmed else " bio-fuzz has not confirmed the fix yet."
    return "<!-- biofuzz-known:start -->\n" + "\n\n".join(lines) + "\n<!-- biofuzz-known:end -->"


def marked(text: str) -> list[tuple[str, int]]:
    """The reports that an issue's text links to already."""
    found = _BLOCK.search(text)
    return [(repo, int(n)) for repo, n in _LINK.findall(found.group(0))] if found else []


def write(text: str, new: str) -> str:
    """``text`` with the line ``new``, or without such a line when ``new`` is empty."""
    text = _BLOCK.sub("", text)
    line = _FOUND_BY.search(text)
    if not new:
        return text if not line or "Not filed upstream" in line.group(0) else (
            text[:line.end()].rstrip(".") + _NOT_FILED + text[line.end():])
    if not line:  # another layout
        return new + "\n\n" + text
    return text[:line.end()].replace(_NOT_FILED, ".") + "\n\n" + new + text[line.end():]


def keep(old: str, new: str) -> str:
    """``new``, a renewed text of an issue, with the line that the text ``old`` has."""
    found = _BLOCK.search(old)
    return write(new, found.group(0).strip()) if found else new


def _ensure_labels(api) -> None:
    for name, (color, text) in LOOKS.items():
        try:
            api("POST", "labels", {"name": name, "color": color, "description": text})
        except urllib.error.HTTPError as e:
            if e.code != 422:  # 422: it exists
                raise
            api("PATCH", f"labels/{name}", {"color": color, "description": text})


def _has(api, commit: str, head: str) -> bool:
    """Does ``head``, a commit or a branch, contain ``commit``?"""
    return api("GET", f"compare/{commit}...{urllib.parse.quote(head, safe='')}?per_page=1", None)["status"] in ("ahead", "identical")


def _report(api, repo: str, number: int, data: dict, owner: str, last_seen: str) -> Report:
    """``data`` is the answer for the issue or pull request, ``last_seen`` the upstream commit of the last failure."""
    out = Report(repo, number, "pull_request" in data, ((data.get("user") or {}).get("login") or "").lower() == owner.lower())
    if data["state"] == "open":
        return out
    day = ((data.get("pull_request") or {}).get("merged_at") or "")[:10]
    if not day:
        out.state = "closed"
        out.note = "not merged" if out.pull else (data.get("state_reason") or "closed").replace("_", " ")
        return out
    pull = api("GET", f"pulls/{number}", None)
    commit, base = pull["merge_commit_sha"], pull["base"]
    if base["ref"] != base["repo"]["default_branch"] and not _has(api, commit, base["repo"]["default_branch"]):
        out.note = f"merged into `{base['ref']}` only"  # not in the code that users get, so the report counts as open
        return out
    out.state, out.note = "merged", f"merged {day}"
    out.failed_after = bool(last_seen) and _has(api, commit, last_seen)
    return out


def mark(api, upstream_api, repo_of, pairs: dict[int, list[tuple[str, int]]], owner: str, pause: float = 5.0,
         dry_run: bool = False, log=print) -> list[int]:
    """Mark the issues, and return the ones that were refused.

    A report must be open or merged. A closed one is accepted only when the issue links to it already.
    ``upstream_api(repository)`` reads that repository and ``repo_of(project)`` names a project's repository. Reports that
    ``owner`` opened are ours."""
    from . import issues  # it imports this module

    if not dry_run:
        _ensure_labels(api)
    refused, seen = [], {}
    for num, wanted in pairs.items():
        issue = api("GET", f"issues/{num}", None)
        names = {lbl["name"] for lbl in issue.get("labels", [])}
        project = next((n.removeprefix("project: ") for n in names if n.startswith("project: ")), "")
        if not project:
            log(f"#{num}: refused, it is not a finding")
            refused.append(num)
            continue
        repo, reports, bad = repo_of(project), [], []
        old = issue.get("body") or ""
        last_seen = _LAST_SEEN.search(old)
        linked = {(r.lower(), n) for r, n in marked(old)}
        for other, n in wanted:
            key = (other or repo, n)
            try:
                if key not in seen:
                    seen[key] = upstream_api(key[0])("GET", f"issues/{n}", None)
                report = _report(upstream_api(key[0]), *key, seen[key], owner, last_seen.group(1) if last_seen else "")
            except OSError as e:  # HTTPError is one
                bad.append(f"{key[0]} {n} is not readable ({e})")
                continue
            if report.state == "closed" and (key[0].lower(), n) not in linked:
                bad.append(f"{key[0]} {n} is closed")
            reports.append(report)
        if bad:
            log(f"#{num}: refused, {'; '.join(bad)}")
            refused.append(num)
            continue
        new = write(old, block(reports, repo, issues.STALE_LABEL in names) if reports else "")
        want = {SUBMITTED if r.ours else LABEL for r in reports if r.state == "open"}
        has = names & LOOKS.keys()
        if new == old and has == want:
            log(f"#{num}: " + ("no change" if reports else "not marked"))
            continue
        log(f"#{num}: " + (", ".join(f"{'our ' if r.ours else ''}{'pull request' if r.pull else 'issue'} {r.repo} {r.number} {r.state}"
                                     + (", failed afterwards" if r.failed_after else "") for r in reports) or "mark taken away"))
        if dry_run:
            continue
        if new != old:
            links._patient(api, "PATCH", f"issues/{num}", {"body": new}, log)
        if want - has:
            links._patient(api, "POST", f"issues/{num}/labels", {"labels": sorted(want - has)}, log)
        for name in sorted(has - want):
            links._patient(api, "DELETE", f"issues/{num}/labels/{urllib.parse.quote(name)}", None, log)
        time.sleep(pause)
    return refused


def refresh(api, upstream_api, repo_of, owner: str, **kw) -> list[int]:
    """``mark`` every open issue that links to reports again, with the same reports."""
    from . import issues

    found = {i["number"]: marked(i.get("body") or "") for i in issues._list_issues(api, state="open")}
    return mark(api, upstream_api, repo_of, {n: refs for n, refs in sorted(found.items()) if refs}, owner, **kw)
