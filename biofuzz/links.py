"""Links to upstream pull requests, issues and commits that leave no trace upstream.

GitHub adds a "mentioned this" entry to a pull request, issue or commit when an issue anywhere links to it.
Hundreds of such entries bother the maintainers. A link to ``redirect.github.com`` opens the same page and
adds no entry. Every text that bio-fuzz writes on GitHub passes through :func:`quiet` (see
:func:`biofuzz.issues.github_api`), so a new message cannot forget it.
"""

from __future__ import annotations

import re
import time
import urllib.error

WEB = "https://redirect.github.com"
_ZWSP = "\u200b"  # between "#" and the number, so that GitHub does not make a reference of the text
_NAME = r"[A-Za-z0-9][\w.-]*/[\w.-]+"
_URL = re.compile(rf"https?://(?:www\.)?github\.com/({_NAME})/((?:pull|pulls|issues|commit|commits|discussions)/\w)", re.IGNORECASE)
_NUMBER = re.compile(rf"(?<![\w/.@-])({_NAME})#(\d+)\b")
_COMMIT = re.compile(rf"(?<![\w/.@-])({_NAME})@([0-9a-f]{{7,40}})\b")
# GitHub makes no references inside comments and code, and bio-fuzz reads its comments back: both stay as they are.
_PARTS = re.compile(r"(?P<keep><!--.*?-->|^[ \t]*(?P<fence>`{3,}).*?^[ \t]*(?P=fence)[ \t]*$|(?P<tick>`+)(?!`)[^\n]+?(?<!`)(?P=tick)(?!`))"
                    r"|\[(?P<text>(?:\\.|[^\[\]\\])*)\]\((?P<url>[^)\s]*)\)", re.DOTALL | re.MULTILINE)


def upstream(repo_url: str) -> str:
    """The address of a project's repository to use in links to its commits, issues and pull requests."""
    return re.sub(r"^https?://(?:www\.)?github\.com/", WEB + "/", repo_url.removesuffix(".git").rstrip("/"))


def quiet(text: str, own: str = "") -> str:
    """``text`` with every reference to another repository than ``own`` made through ``redirect.github.com``."""
    mine = own.lower()

    def url(s: str) -> str:
        return _URL.sub(lambda m: m.group(0) if m.group(1).lower() == mine else f"{WEB}/{m.group(1)}/{m.group(2)}", s)

    def label(s: str) -> str:  # text that is a link already
        return _COMMIT.sub(rf"\1@{_ZWSP}\2", _NUMBER.sub(rf"\1#{_ZWSP}\2", s))

    def plain(s: str) -> str:
        s = _NUMBER.sub(lambda m: m.group(0) if m.group(1).lower() == mine else
                        f"[{m.group(1)}#{_ZWSP}{m.group(2)}]({WEB}/{m.group(1)}/issues/{m.group(2)})", url(s))
        return _COMMIT.sub(lambda m: m.group(0) if m.group(1).lower() == mine else
                           f"[{m.group(1)}@{_ZWSP}{m.group(2)[:10]}]({WEB}/{m.group(1)}/commit/{m.group(2)})", s)

    out, end = [], 0
    for m in _PARTS.finditer(text):
        out.append(plain(text[end:m.start()]))
        out.append(m.group(0) if m.group("keep") else f"[{label(m.group('text'))}]({url(m.group('url'))})")
        end = m.end()
    return "".join(out) + plain(text[end:])


# How issues named the upstream pull request that bio-fuzz was testing, before it stopped testing them.
_WHILE_FUZZING_PR = re.compile(r"while fuzzing upstream pull request \[#\d+\]\([^)]*\) with (.+? target); "
                               r"it has not been seen on the development branch")


def clean(text: str, own: str) -> str:
    """``quiet``, and without the pull request that an old issue was found on."""
    return quiet(_WHILE_FUZZING_PR.sub(r"while fuzzing \1", text), own)


def clean_all(api, own: str, pause: float = 5.0, dry_run: bool = False, log=print) -> int:
    """Rewrite every issue and comment of the tracker that still has such references. Returns how many.

    Small pages are read just before they are edited, because other jobs edit the same issues. GitHub allows
    a workflow about 1,000 requests an hour, hence the pause."""
    changed = 0
    for kind in ("issues", "issues/comments"):
        page = 1
        while True:
            batch = api("GET", f"{kind}?state=all&sort=created&direction=desc&per_page=20&page={page}", None) or []
            for item in batch:
                old = item.get("body") or ""
                new = clean(old, own)
                if new == old:
                    continue
                changed += 1
                log(f"{item.get('html_url')}: cleaned")
                if not dry_run:
                    _patient(api, "PATCH", f"{kind}/{item['id' if kind.endswith('comments') else 'number']}", {"body": new}, log)
                    time.sleep(pause)
            if len(batch) < 20:
                break
            page += 1
    return changed


def refile(api, own: str, numbers: list[int], log=print) -> dict[int, int]:
    """File a copy of each issue with quiet links. Returns {old number: new number}.

    An entry on an upstream page stays when the link is edited out of the issue, so only deleting the issue can
    remove it. The copy keeps the text, the hidden markers, the labels and the state; comments are not copied.
    Delete the original soon after: two open issues with one signature are duplicates."""
    copies = {}
    for page in range(1, 1000):
        batch = api("GET", f"issues?state=all&per_page=100&page={page}", None) or []
        for i in batch:
            m = _REFILED.search(i.get("body") or "")
            if m:
                copies[int(m.group(1))] = i["number"]
        if len(batch) < 100:
            break
    done = {}
    for n in numbers:
        if n not in copies:
            old = api("GET", f"issues/{n}", None)
            new = api("POST", "issues", {"title": old["title"], "labels": [lbl["name"] for lbl in old["labels"]],
                                         "body": clean(old["body"] or "", own) + f"\n\n<!-- biofuzz-refiled-from: {n} -->"})
            if old["state"] == "closed":
                api("PATCH", f"issues/{new['number']}", {"state": "closed", "state_reason": old.get("state_reason") or "completed"})
            copies[n] = new["number"]
            time.sleep(1)
        done[n] = copies[n]
        log(f"{n} -> {copies[n]}")
    return done


_REFILED = re.compile(r"<!-- biofuzz-refiled-from: (\d+) -->")


def _patient(api, method: str, path: str, body: dict, log) -> None:
    for wait in (60, 300, 900, 1800, 1800):
        try:
            api(method, path, body)
            return
        except urllib.error.HTTPError as e:
            if e.code not in (403, 429, 502, 503):
                raise
            log(f"GitHub answered {e.code}; trying again in {wait} s")
            time.sleep(wait)
    api(method, path, body)
