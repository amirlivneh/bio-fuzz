"""GitHub issues for findings: one readable issue per finding signature, never duplicated.

The signature is kept as a hidden marker in the issue body, so later runs find the issue again:

* open issue with the signature: the finding is *known*. Only its "Last seen" line and hit count
  are updated (an edit, which notifies nobody). Fuzzing is never blocked by it.
* closed as completed: the bug is back, so the issue is reopened with a comment (*regressed*).
* closed as not planned: left alone (*ignored*).
* no issue: one is opened (*new*), labelled ``fuzz-finding``, ``project: <name>`` and
  ``priority: high|mid|low``. The priority label is only set when the issue is opened, so a
  priority changed by hand is kept.

Issues are only filed in the repository given with ``--repo`` (this one), never upstream.
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Optional

LABEL = "fuzz-finding"
STALE_LABEL = "no-longer-reproduces"
PRIORITY_LABELS = {"high": "b60205", "mid": "fbca04", "low": "c2e0c6"}
MARKER = "biofuzz-signature"
FORMAT_VERSION = 1
_MARKER_RE = re.compile(r"<!-- " + MARKER + r": (.+?) -->")
_INPUT_RE = re.compile(r"<!-- biofuzz-input: ([A-Za-z0-9+/=]*) -->")
_FORMAT_RE = re.compile(r"<!-- biofuzz-format: (\d+) -->")
_LAST_SEEN_RE = re.compile(r"^- Last seen: .*$", re.MULTILINE)
_HITS_RE = re.compile(r"^- Hits: (\d+).*$", re.MULTILINE)
_FIRST_SEEN_RE = re.compile(r"^- First seen: (.*)$", re.MULTILINE)
FUZZER_URL = "https://github.com/amirlivneh/bio-fuzz"

Api = Callable[[str, str, Optional[dict]], object]

WHY = {
    "wrong-result": "The call returns normally, so nothing tells the user the answer is wrong.",
    "crash": ("A valid input raises an exception instead of returning a result. A training or inference "
              "pipeline that meets such an input stops, or, if it catches errors, silently drops the sample."),
    "native-crash": ("The process dies inside native code (a segmentation fault or abort), which Python cannot "
                     "catch, so the whole job is lost, not just this input."),
    "hang": ("One input keeps the call busy for longer than the fuzzer's time limit. In a batch job this looks "
             "like a stalled worker."),
    "out-of-memory": "One small input makes the process use more than the fuzzer's memory limit.",
}

KIND_TEXT = {
    "wrong-result": "wrong result",
    "crash": "crash (uncaught exception)",
    "native-crash": "native crash",
    "hang": "hang",
    "out-of-memory": "out of memory",
}


def github_api(repo: str, token: str, base: str = "https://api.github.com") -> Api:
    def call(method: str, path: str, body: Optional[dict] = None):
        url = path if path.startswith("http") else f"{base}/repos/{repo}/{path}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read().decode()
            return json.loads(text) if text else None

    return call


def signature(project: str, finding: dict) -> str:
    return f"{project}|{finding['target']}|{finding['signature']}"


def _first_line(text: str, limit: int = 90) -> str:
    line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    return line if len(line) <= limit else line[: limit - 3] + "..."


def _where(finding: dict) -> str:
    sig = finding["signature"]
    m = re.search(r" in ([^\s:]+:[^\s:]+)", sig)
    return m.group(1) if m else ""


def title(project: str, finding: dict) -> str:
    kind, target = finding["kind"], finding["target"]
    where = _where(finding)
    func = where.rsplit(":", 1)[-1] if where else ""
    if kind == "wrong-result":
        text = finding.get("summary") or _first_line(finding.get("message", "")) or "wrong result"
    elif kind == "crash":
        msg = _first_line(finding.get("message", ""), 70)
        text = f"`{func}` raises {finding.get('exception') or 'an exception'}" + (f": {msg}" if msg else "")
    elif kind == "native-crash":
        text = f"native crash in `{func}`" if func else "native crash"
    elif kind == "hang":
        text = f"`{func}` hangs on a small input" if func else "hang on a small input"
    elif kind == "out-of-memory":
        text = f"`{func}` runs out of memory on a small input" if func else "out of memory on a small input"
    else:
        text = finding["signature"]
    return f"[{project}/{target}] {text}"


def _commit_link(repo: str, commit: str) -> str:
    if not commit:
        return "unknown commit"
    if repo.startswith("https://github.com/"):
        return f"[`{commit[:10]}`]({repo.removesuffix('.git').rstrip('/')}/commit/{commit})"
    return f"`{commit[:10]}`"


def _seen(report: dict, run_url: str) -> str:
    run = f"[run]({run_url})" if run_url else "local run"
    return f"{run} at {report.get('project', '')} commit {_commit_link(report.get('repo', ''), report.get('upstream_commit', ''))}"


def body(report: dict, finding: dict, run_url: str, first_seen: str = "", hits: int | None = None) -> str:
    project, target, kind = report["project"], finding["target"], finding["kind"]
    priority = finding.get("priority", "mid")
    display = report.get("display_name") or project
    lines = [
        f"<!-- {MARKER}: {signature(project, finding)} -->",
        f"<!-- biofuzz-format: {FORMAT_VERSION} -->",
        f"<!-- biofuzz-input: {finding.get('input_b64', '')} -->",
        f"> Found by [bio-fuzz]({FUZZER_URL}) while fuzzing {display}'s `{target}` target. "
        f"Kind: **{KIND_TEXT.get(kind, kind)}**, priority: **{priority}**. Not filed upstream.",
        "",
        "### What goes wrong",
        "",
    ]
    where = _where(finding)
    if kind == "wrong-result":
        lines.append(finding.get("summary") or _first_line(finding.get("message", "")) or "A result check failed.")
    elif kind == "crash":
        lines.append(f"`{where}` raises `{finding.get('exception')}: {_first_line(finding.get('message', ''), 300)}` "
                     "on the input below, which the API accepts as valid.")
    elif kind in ("native-crash", "hang", "out-of-memory"):
        what = {"native-crash": "crashes the Python process", "hang": "does not return within the time limit",
                "out-of-memory": "exhausts the memory limit"}[kind]
        lines.append(f"The input below {what}" + (f"; the last Python frame of {display} on the stack is `{where}`." if where else "."))
        if finding.get("reproduced") is False:
            lines.append("")
            lines.append("It did not reproduce when replayed on its own, so it may depend on state left by earlier inputs.")
    if finding.get("difference"):
        lines += ["", finding["difference"]]
    lines += ["", "**Why it matters:** " + (finding.get("why") or WHY.get(kind, ""))]
    if finding.get("note"):
        lines += ["", finding["note"]]
    exp, got = finding.get("expected"), finding.get("got")
    if exp is not None or got is not None:
        short = all(v is None or (len(str(v)) <= 120 and "\n" not in str(v)) for v in (exp, got))
        if short:
            lines += ["", f"- Expected: `{exp}`", f"- Got: `{got}`"]
        else:
            lines += ["", "<details><summary>Expected and actual values</summary>", "", "Expected:", "", "```", str(exp),
                      "```", "", "Got:", "", "```", str(got), "```", "", "</details>"]

    notes = finding.get("notes") or []
    if notes:
        lines += ["", "### Input", ""]
        lines += [f"- **{k}**: `{v}`" if "\n" not in v and "`" not in v else f"- **{k}**:\n  ```\n  {v}\n  ```"
                  for k, v in notes]

    lines += ["", "### Reproduce", ""]
    if finding.get("reproducer"):
        lines += [f"Standalone script (needs only {display} and its dependencies):", "", "```python",
                  finding["reproducer"].rstrip(), "```", ""]
        lines += ["Or replay the fuzzer input:"]
    lines += [
        "",
        "```sh",
        "pip install -e .  # in a clone of bio-fuzz, with the project installed",
        f"echo '{finding.get('input_b64', '')}' | base64 -d > input.bin",
        f"biofuzz reproduce projects/{project} {target} input.bin",
        "```",
        "",
        "### Environment",
        "",
        f"- {display}: commit {_commit_link(report.get('repo', ''), report.get('upstream_commit', ''))}",
    ]
    for k, v in (report.get("environment") or {}).items():
        lines.append(f"- {k}: {v}")

    if finding.get("traceback"):
        tb = finding["traceback"].strip()
        lines += ["", "<details><summary>Traceback</summary>", "", "```", tb, "```", "", "</details>"]
    first = first_seen or _seen(report, run_url)
    total = hits if hits is not None else finding.get("hits", 1)
    lines += [
        "",
        "<details><summary>Fuzzer details</summary>",
        "",
        f"- Signature: `{finding['signature']}`",
        f"- First seen: {first}",
        f"- Last seen: {_seen(report, run_url)}",
        f"- Hits: {total} (inputs that failed this way, over all runs)",
        "",
        "Opened automatically by bio-fuzz's continuous fuzzing. Fuzzing keeps running while this issue is open; "
        "later hits only update the lines above. Close it as *completed* once fixed (it is reopened if the bug "
        "comes back) or as *not planned* to stop tracking it.",
        "",
        "</details>",
    ]
    return "\n".join(lines)


def _list_issues(api: Api, state: str = "all") -> list[dict]:
    out, page = [], 1
    while True:
        batch = api("GET", f"issues?labels={LABEL}&state={state}&per_page=100&page={page}", None) or []
        out += [i for i in batch if "pull_request" not in i]
        if len(batch) < 100:
            return out
        page += 1


def existing_issues(api: Api) -> dict[str, dict]:
    """Map signature -> issue over every issue with the label; an open issue wins."""
    found: dict[str, dict] = {}
    for issue in _list_issues(api):
        m = _MARKER_RE.search(issue.get("body") or "")
        if not m:
            continue
        sig, prev = m.group(1), found.get(m.group(1))
        if prev is None or (issue["state"] == "open" and prev["state"] != "open"):
            found[sig] = issue
    return found


def ensure_labels(api: Api, project: str) -> None:
    wanted = {LABEL: ("d93f0b", "Opened by bio-fuzz"), f"project: {project}": ("1d76db", f"Finding in {project}"),
              STALE_LABEL: ("cccccc", "The saved input no longer fails at the latest upstream commit")}
    wanted.update({f"priority: {p}": (c, f"{p.capitalize()} priority") for p, c in PRIORITY_LABELS.items()})
    for name, (color, desc) in wanted.items():
        try:
            api("POST", "labels", {"name": name, "color": color, "description": desc})
        except urllib.error.HTTPError as e:
            if e.code != 422:  # 422: already exists
                raise


def file_issues(report: dict, api: Api, run_url: str = "", dry_run: bool = False, log=print) -> dict[str, list]:
    """Open, reopen or update one issue per finding. Returns {status: [(signature, issue url)]}."""
    project = report["project"]
    done: dict[str, list] = {"new": [], "known": [], "regressed": [], "ignored": [], "suppressed": []}
    findings = [f for t in report.get("targets", []) for f in t.get("findings", [])]
    if not findings:
        return done
    if not dry_run:
        ensure_labels(api, project)
    existing = existing_issues(api)
    for f in findings:
        sig = signature(project, f)
        if f.get("suppressed"):
            done["suppressed"].append((sig, f["suppressed"].get("link", "")))
            log(f"suppressed: {sig} ({f['suppressed'].get('reason', '')})")
            continue
        issue = existing.get(sig)
        if issue is None:
            log(f"open [{f.get('priority')}]: {title(project, f)}")
            url = ""
            if not dry_run:
                labels = [LABEL, f"project: {project}", f"priority: {f.get('priority', 'mid')}"]
                new = api("POST", "issues", {"title": title(project, f), "body": body(report, f, run_url), "labels": labels})
                existing[sig] = new
                url = new.get("html_url", "")
                log(f"  {url}")
            done["new"].append((sig, url))
            continue
        num, url = issue["number"], issue.get("html_url", "")
        if issue["state"] == "closed" and issue.get("state_reason") == "not_planned":
            done["ignored"].append((sig, url))
            log(f"ignored: #{num} was closed as not planned ({sig})")
            continue
        old = issue.get("body") or ""
        m = _HITS_RE.search(old)
        hits = (int(m.group(1)) if m else 0) + int(f.get("hits", 1))
        fmt = _FORMAT_RE.search(old)
        if not fmt or int(fmt.group(1)) < FORMAT_VERSION:  # older layout: rewrite, keeping first seen
            fs = _FIRST_SEEN_RE.search(old)
            new_body = body(report, f, run_url, first_seen=fs.group(1) if fs else "", hits=hits)
        else:
            new_body = _LAST_SEEN_RE.sub(lambda _: f"- Last seen: {_seen(report, run_url)}", old, count=1)
            new_body = _HITS_RE.sub(lambda _: f"- Hits: {hits} (inputs that failed this way, over all runs)", new_body, count=1)
        if issue["state"] == "closed":
            done["regressed"].append((sig, url))
            log(f"reopen: #{num} ({sig})")
            if not dry_run:
                api("PATCH", f"issues/{num}", {"state": "open", "body": body(report, f, run_url, hits=hits)})
                api("POST", f"issues/{num}/comments", {"body": f"bio-fuzz hit this again after it was closed, at "
                                                       f"{_seen(report, run_url)}. The description now has the latest input."})
            issue["state"] = "open"
        else:
            done["known"].append((sig, url))
            log(f"known: #{num} ({sig}); updating last seen")
            if not dry_run and new_body != old:
                api("PATCH", f"issues/{num}", {"body": new_body})
        issue["body"] = new_body
    return done


def open_issue_inputs(api: Api, project: str, target: str | None = None) -> list[tuple[dict, bytes]]:
    """Open issues of a project (optionally one target) with their saved fuzzer input."""
    out = []
    for issue in _list_issues(api, state="open"):
        b = issue.get("body") or ""
        m, inp = _MARKER_RE.search(b), _INPUT_RE.search(b)
        if not m or not inp:
            continue
        parts = m.group(1).split("|", 2)
        if parts[0] != project or (target and parts[1] != target):
            continue
        out.append((issue, base64.b64decode(inp.group(1))))
    return out


def mark_reproduction(api: Api, issue: dict, reproduces: bool, where: str, dry_run: bool = False, log=print) -> str:
    """Label (and comment once) an open issue whose input stopped failing; unlabel if it fails again."""
    labels = {lbl["name"] if isinstance(lbl, dict) else lbl for lbl in issue.get("labels", [])}
    num = issue["number"]
    if not reproduces and STALE_LABEL not in labels:
        log(f"#{num} no longer reproduces at {where}")
        if not dry_run:
            api("POST", f"issues/{num}/labels", {"labels": [STALE_LABEL]})
            api("POST", f"issues/{num}/comments", {"body": f"The saved input no longer fails at {where}. "
                                                   "If a fix landed, close this issue as *completed*; bio-fuzz reopens it "
                                                   "if the bug comes back."})
        return "fixed?"
    if reproduces and STALE_LABEL in labels:
        log(f"#{num} reproduces again at {where}")
        if not dry_run:
            api("DELETE", f"issues/{num}/labels/{urllib.parse.quote(STALE_LABEL)}", None)
        return "reproduces again"
    return "reproduces" if reproduces else "still fixed?"


def resign(api: Api, issue: dict, project: str, finding: dict, dry_run: bool = False, log=print) -> bool:
    """Move an open issue to a finer signature when its saved input now reports one.

    When the signature format gains detail (e.g. crash signatures gained the message class), the
    saved input of an existing issue is replayed and the issue's marker is rewritten, so the next
    fuzzing run recognizes the bug instead of filing a duplicate. Only refinements are applied: the
    new signature must extend the old one, so an input that now hits a different bug is left alone.
    """
    b = issue.get("body") or ""
    m = _MARKER_RE.search(b)
    if not m:
        return False
    old = m.group(1)
    new = signature(project, finding)
    if new == old or not new.startswith(old + ":"):
        return False
    old_short, new_short = old.split("|", 2)[2], finding["signature"]
    body = b.replace(m.group(0), f"<!-- {MARKER}: {new} -->", 1)
    body = body.replace(f"- Signature: `{old_short}`", f"- Signature: `{new_short}`", 1)
    log(f"#{issue['number']}: signature {old_short!r} -> {new_short!r}")
    if not dry_run:
        api("PATCH", f"issues/{issue['number']}", {"body": body})
    issue["body"] = body
    return True


def token_from_env() -> str:
    return os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
