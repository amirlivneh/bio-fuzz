"""Mark issues whose bug has an open issue or pull request upstream.

Such an issue gets the label ``known-upstream`` and, near the top, a line that links to the upstream report. The
review decides what is the same bug (docs/issue-review.md). This module checks that each reference exists and is open,
and writes the line. The links go through ``redirect.github.com``, so the upstream page shows no trace of them.
"""

from __future__ import annotations

import re
import time
import urllib.error
import urllib.parse

from . import links

LABEL = "known-upstream"
LOOK = ("5319e7", "An open issue or pull request upstream covers this bug (link in the text)")
_BLOCK = re.compile(r"\n*<!-- biofuzz-known:start -->.*?<!-- biofuzz-known:end -->", re.DOTALL)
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


def block(refs: list[tuple[str, int, bool]], repo: str) -> str:
    """The line for [(repository, number, is a pull request)]. ``repo`` is the project's own repository."""
    texts = [f"[{'' if r.lower() == repo.lower() else r.split('/')[1] + ' '}{'pull request' if pull else 'issue'} #{n}]"
             f"({links.WEB}/{r}/{'pull' if pull else 'issues'}/{n})" for r, n, pull in refs]
    return f"<!-- biofuzz-known:start -->\n**Known upstream:** {', '.join(texts)}.\n<!-- biofuzz-known:end -->"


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


def _ensure_label(api) -> None:
    try:
        api("POST", "labels", {"name": LABEL, "color": LOOK[0], "description": LOOK[1]})
    except urllib.error.HTTPError as e:
        if e.code != 422:  # 422: it exists
            raise


def mark(api, upstream_api, repo_of, pairs: dict[int, list[tuple[str, int]]], pause: float = 5.0,
         dry_run: bool = False, log=print) -> list[int]:
    """Mark the issues, and return the ones that were refused because a reference is missing or closed.

    ``upstream_api(repository)`` reads that repository and ``repo_of(project)`` names a project's repository."""
    if not dry_run:
        _ensure_label(api)
    refused, seen = [], {}
    for num, wanted in pairs.items():
        issue = api("GET", f"issues/{num}", None)
        names = {lbl["name"] for lbl in issue.get("labels", [])}
        project = next((n.removeprefix("project: ") for n in names if n.startswith("project: ")), "")
        if not project:
            log(f"#{num}: refused, it is not a finding")
            refused.append(num)
            continue
        repo, refs, bad = repo_of(project), [], []
        for other, n in wanted:
            key = (other or repo, n)
            if key not in seen:
                try:
                    seen[key] = upstream_api(key[0])("GET", f"issues/{n}", None) or {}
                except OSError as e:  # HTTPError is one
                    seen[key] = {"state": f"not readable ({e})"}
            if seen[key].get("state") != "open":
                bad.append(f"{key[0]} {n} is {seen[key].get('state')}")
            refs.append((*key, "pull_request" in seen[key]))
        if bad:
            log(f"#{num}: refused, {'; '.join(bad)}")
            refused.append(num)
            continue
        old = issue.get("body") or ""
        new = write(old, block(refs, repo) if refs else "")
        has = LABEL in names
        if new == old and has == bool(refs):
            log(f"#{num}: marked already" if refs else f"#{num}: not marked")
            continue
        log(f"#{num}: " + (", ".join(f"{'pull request' if p else 'issue'} {r} {n}" for r, n, p in refs) or "mark taken away"))
        if dry_run:
            continue
        if new != old:
            links._patient(api, "PATCH", f"issues/{num}", {"body": new}, log)
        if refs and not has:
            links._patient(api, "POST", f"issues/{num}/labels", {"labels": [LABEL]}, log)
        elif has and not refs:
            links._patient(api, "DELETE", f"issues/{num}/labels/{urllib.parse.quote(LABEL)}", None, log)
        time.sleep(pause)
    return refused
