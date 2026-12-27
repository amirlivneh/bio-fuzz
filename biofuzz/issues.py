"""GitHub issues for findings: one readable issue per bug, never duplicated.

:mod:`biofuzz.bugs` says which findings are one bug, whichever targets found them. The signature and the bug
key are kept as hidden markers in the issue body, so later runs find the issue again:

* open issue for the bug: the finding is *known*. Only its "Last seen" line and hit count
  are updated (an edit, which notifies nobody). Fuzzing is never blocked by it.
* closed as completed: the bug is back, so the issue is reopened with a comment (*regressed*).
* closed as not planned: left alone (*ignored*).
* no issue: one is opened (*new*), labelled ``fuzz-finding``, ``project: <name>``,
  ``priority: high|mid|low`` and ``triage: unverified``. Priority follows the evidence (kind of
  failure, whether the project rejected the input on purpose, whether default settings suffice,
  later whether a release is affected and whether it is a regression). A priority changed by
  hand is kept: bio-fuzz only moves a priority label it set itself.

Every issue carries an *Upstream status* block that answers what a maintainer asks first: which
releases are affected, since when, and whether default settings are enough. ``biofuzz check-releases`` (see
:mod:`biofuzz.releases`) keeps that block current.
Triage moves through the ``triage:`` labels: unverified, then llm-verified (set by the daily review) or
human-verified (set by a person only), upstream-candidate, reported-upstream, fixed-upstream.

Issues are only filed in the repository given with ``--repo`` (this one), never upstream.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Optional

from . import bugs, links, search

LABEL = "fuzz-finding"
STALE_LABEL = "no-longer-reproduces"
UNVERIFIED_LABEL = "triage: unverified"
LLM_VERIFIED_LABEL = "triage: llm-verified"
HUMAN_VERIFIED_LABEL = "triage: human-verified"
VERIFIED_LABELS = {LLM_VERIFIED_LABEL, HUMAN_VERIFIED_LABEL}
HARNESS_FIXED_LABEL = "harness-fixed"
PRIORITY_LABELS = {"high": "b60205", "mid": "fbca04", "low": "c2e0c6"}
TRIAGE_LABELS = {
    "unverified": "Not checked by an LLM or a person yet",
    "llm-verified": "An LLM judged it a real defect; no person has confirmed it",
    "human-verified": "A person confirmed it is a real defect",
    "upstream-candidate": "Worth reporting upstream",
    "reported-upstream": "Reported upstream (link in a comment)",
    "fixed-upstream": "Fixed upstream",
}
EVIDENCE_LABELS = {
    "regression": ("d93f0b", "It used to work: an earlier version gives the right answer"),
    "culprit-found": ("1d76db", "The one upstream commit that the bug comes from is named"),
    "validation-error": ("bfdadc", "The project rejects the input on purpose; a defect only if the input is documented as valid"),
    "behavior-change": ("f9d0c4", "A result differs between the latest release and the development branch"),
}
NO_ASSERT = "This script has no `assert`. The correct result is described above."
_PRIO_RE = re.compile(r"<!-- biofuzz-priority: (\w+) -->")
# The markers keep the old name of the check-releases job: open issues contain them, and the block is found by them.
_UPSTREAM_STATUS_RE = re.compile(r"<!-- biofuzz-readiness:start -->.*?<!-- biofuzz-readiness:end -->", re.DOTALL)
_BISECT_RE = re.compile(r"<!-- biofuzz-bisect:start (\w*) -->.*?<!-- biofuzz-bisect:end -->", re.DOTALL)
_ORDER = ["low", "mid", "high"]
BEHAVIOR_CHANGE = "behavior change: "  # how the signature of such a finding starts
CLOSE_AFTER_PASSES = 3  # passing runs in a row before an issue is closed as fixed
_PASSES_RE = re.compile(r"<!-- biofuzz-passes: (\d+) -->")
NOT_FIXED_RE = re.compile(r"<!-- biofuzz-not-fixed: ([0-9a-f]{40}) -->\n?")  # biofuzz.fixed looked at this commit in vain
FIND_FIX = "<!-- biofuzz-find-fix -->"  # closed as fixed; biofuzz.fixed replaces it by what fixed it
_FOUND_RE = re.compile(r"^### How it was found\n.*?(?=^(?:### |<!-- ))", re.DOTALL | re.MULTILINE)
_FIXED_RE = re.compile(r"<!-- biofuzz-fixed:start -->.*?<!-- biofuzz-fixed:end -->", re.DOTALL)
NEW_PER_FUNCTION = 3  # new issues for one function of the project from one target's run; the rest wait
NEW_PER_FILE = 6  # and per source file
MAX_VARIANTS = 20  # other inputs kept in one issue
MAX_BODY = 60_000  # GitHub refuses a body above 65,536 characters
_BUG_RE = re.compile(r"<!-- biofuzz-bug: (.+?) -->")
_VARIANT_RE = re.compile(r"<!-- biofuzz-variant: (\S+) (\S+) ([A-Za-z0-9+/=]+) -->\n?")
_VARIANTS_LINE_RE = re.compile(r"^- Other inputs with this failure: .*\n", re.MULTILINE)
_DUPLICATE_RE = re.compile(r"<!-- biofuzz-duplicate-of: #(\d+) (.+?) -->")
_SCRIPT_RE = re.compile(r"(^### Reproduce\n(?:(?!^### ).)*?^```python\n)(.*?)\n```\n(?:\n" + re.escape(NO_ASSERT) + r"\n)?", re.DOTALL | re.MULTILINE)
_TRACEBACK_RE = re.compile(r"<summary>Traceback</summary>\s*```\n(.*?)\n```", re.DOTALL)
MARKER = "biofuzz-signature"
FORMAT_VERSION = 2
_MARKER_RE = re.compile(r"<!-- " + MARKER + r": (.+?) -->")
_INPUT_RE = re.compile(r"<!-- biofuzz-input: ([A-Za-z0-9+/=]*) -->")
_FORMAT_RE = re.compile(r"<!-- biofuzz-format: (\d+) -->")
_LAST_SEEN_RE = re.compile(r"^- Last seen: .*$", re.MULTILINE)
_HITS_RE = re.compile(r"^- Hits: (\d+).*$", re.MULTILINE)
_FIRST_SEEN_RE = re.compile(r"^- First seen: (.*)$", re.MULTILINE)
FUZZER_URL = "https://github.com/amirlivneh/bio-fuzz"

Api = Callable[[str, str, Optional[dict]], object]

def priority(finding: dict) -> str:
    """Priority from the evidence available when the finding is filed.

    A wrong result is high (the harness may say otherwise). A crash is mid; low when the project
    raised the error on purpose (input validation); high when no setting had to leave its default,
    because then ordinary use hits it. Hangs and memory are low, native crashes mid.
    """
    kind, base = finding.get("kind"), finding.get("priority", "mid")
    if kind != "crash":
        return base
    if finding.get("validation"):
        return "low"
    if finding.get("settings") and not finding.get("non_default"):
        return "high"
    return base


def evidence_labels(finding: dict) -> list[str]:
    out = []
    if finding.get("validation"):
        out.append("validation-error")
    if finding.get("kind") == "behavior-change":
        out.append("behavior-change")
    return out


def _settings_lines(finding: dict) -> list[str]:
    settings = finding.get("settings") or []
    if not settings:
        return []
    changed = [(k, v, d) for k, v, d in settings if v != d]
    if not changed:
        return ["", f"**Settings:** fails with every setting at its default ({len(settings)} settings checked)."]
    shown = ", ".join(f"`{k}={v}` (default `{d}`)" for k, v, d in changed[:8])
    return ["", f"**Settings away from their defaults:** {shown}" + (" ..." if len(changed) > 8 else "") +
            f". The other {len(settings) - len(changed)} are at their defaults."]


def upstream_status_block(lines: list[str]) -> str:
    return "\n".join(["<!-- biofuzz-readiness:start -->", "### Upstream status", "", *lines, "",
                      "<!-- biofuzz-readiness:end -->"])


WHY = {
    "wrong-result": "The call returns normally, so nothing tells the user the answer is wrong.",
    "crash": ("A valid input raises an exception instead of returning a result. A training or inference "
              "pipeline that meets such an input stops, or, if it catches errors, silently drops the sample."),
    "native-crash": ("The process dies inside native code (a segmentation fault or abort), which Python cannot "
                     "catch, so the whole job is lost, not just this input."),
    "hang": ("One input keeps the call busy for longer than the fuzzer's time limit. In a batch job this looks "
             "like a stalled worker."),
    "out-of-memory": "One small input makes the process use more than the fuzzer's memory limit.",
    "behavior-change": ("The same call returns a different value on the development branch than on the latest "
                        "release. If the change was not intended, users get different numbers after upgrading."),
}

KIND_TEXT = {
    "wrong-result": "wrong result",
    "crash": "crash (uncaught exception)",
    "native-crash": "native crash",
    "hang": "hang",
    "out-of-memory": "out of memory",
    "behavior-change": "behavior change since the latest release",
}


def github_api(repo: str, token: str, base: str = "https://api.github.com") -> Api:
    """Calls to GitHub's REST API. Text for an issue or a comment is sent with quiet links (:mod:`biofuzz.links`)."""
    def call(method: str, path: str, body: Optional[dict] = None):
        url = path if path.startswith("http") else f"{base}/repos/{repo}/{path}"
        if body and isinstance(body.get("body"), str):
            body = {**body, "body": links.quiet(body["body"], repo)}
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
    elif kind == "behavior-change":
        text = finding.get("summary") or finding["signature"]
    elif kind == "crash":
        msg = _first_line(finding.get("message", ""), 70)
        verb = "rejects the input with" if finding.get("validation") else "raises"
        text = f"`{func}` {verb} {finding.get('exception') or 'an exception'}" + (f": {msg}" if msg else "")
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
        return f"[`{commit[:10]}`]({links.upstream(repo)}/commit/{commit})"
    return f"`{commit[:10]}`"


def _seen(report: dict, run_url: str) -> str:
    run = f"[run]({run_url})" if run_url else "local run"
    return f"{run} at {report.get('project', '')} commit {_commit_link(report.get('repo', ''), report.get('upstream_commit', ''))}"


def body(report: dict, finding: dict, run_url: str, first_seen: str = "", hits: int | None = None,
         upstream_status: str = "", how_found: str = "",
         lookalikes: list[int] | None = None) -> str:
    project, target, kind = report["project"], finding["target"], finding["kind"]
    prio = priority(finding)
    display = report.get("display_name") or project
    lines = [
        f"<!-- {MARKER}: {signature(project, finding)} -->",
        *([f"<!-- biofuzz-bug: {finding['bug']} -->"] if finding.get("bug") else []),
        f"<!-- biofuzz-format: {FORMAT_VERSION} -->",
        f"<!-- biofuzz-priority: {prio} -->",
        f"<!-- biofuzz-input: {finding.get('input_b64', '')} -->",
        f"> Found by [bio-fuzz]({FUZZER_URL}) while fuzzing {display}'s `{target}` target. "
        f"Kind: **{KIND_TEXT.get(kind, kind)}**, priority: **{prio}**. Not filed upstream.",
        "",
        "### What goes wrong",
        "",
    ]
    if lookalikes:
        lines[-3:-3] = ["", "**Possible duplicate of " + ", ".join(f"#{n}" for n in lookalikes) + ".** The checks have nearly the "
                        "same name. No person has compared the issues."]
    where = _where(finding)
    if kind in ("wrong-result", "behavior-change"):
        lines.append(finding.get("summary") or _first_line(finding.get("message", "")) or "A result check failed.")
    elif kind == "crash" and finding.get("validation"):
        lines.append(f"`{where}` rejects the input below with `{finding.get('exception')}: "
                     f"{_first_line(finding.get('message', ''), 300)}`. The project raises this error on purpose, so "
                     "it is a defect only if the documentation allows this input; otherwise it is working as designed "
                     "and this issue can be closed as *not planned*.")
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
    lines += _settings_lines(finding)
    exp, got = finding.get("expected"), finding.get("got")
    if exp is not None or got is not None:
        short = all(v is None or (len(str(v)) <= 120 and "\n" not in str(v)) for v in (exp, got))
        names = finding.get("value_names") or ("Expected", "Got")
        if short:
            lines += ["", f"- {names[0]}: `{exp}`", f"- {names[1]}: `{got}`"]
        else:
            lines += ["", "<details><summary>Expected and actual values</summary>", "", "Expected:", "", "```", str(exp),
                      "```", "", "Got:", "", "```", str(got), "```", "", "</details>"]

    notes = finding.get("notes") or []
    if notes:
        lines += ["", "### Input", ""]
        lines += [f"- **{k}**: `{v}`" if "\n" not in v and "`" not in v else f"- **{k}**:\n  ```\n  {v}\n  ```"
                  for k, v in notes]

    if how_found:
        lines += ["", how_found.rstrip()]
    lines += ["", upstream_status or upstream_status_block([
        "- Releases affected: not checked yet (the next `check-releases` run replays this input on the latest releases)."])]

    lines += ["", "### Reproduce", ""]
    for name, text in (finding.get("files") or {}).items():
        lines += [f"Save as `{name}`:", "", "```", text.rstrip(), "```", ""]
    if finding.get("reproducer"):
        lines += [f"Standalone script (needs only {display} and its dependencies):", "", "```python",
                  finding["reproducer"].rstrip(), "```", ""]
        if kind == "wrong-result" and finding.get("asserts") is False:
            lines += [NO_ASSERT, ""]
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
        *([f"- Input minimized from {finding['minimized']['from']} to {finding['minimized']['to']} bytes while "
           "keeping this signature."] if finding.get("minimized") else []),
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


def issue_bug(issue: dict) -> str:
    """The bug key of an issue's crash. An issue from before the keys gets one from its traceback."""
    text = issue.get("body") or ""
    m = _BUG_RE.search(text)
    if m:
        return m.group(1)
    tb = _TRACEBACK_RE.search(text)
    return bugs.from_traceback(issue_signature(issue).split("|", 2)[-1], tb.group(1)) if tb else ""


def issue_key(issue: dict) -> str:
    """The same for a finding and for its issue, see :func:`biofuzz.bugs.key`. "" without a signature."""
    parts = issue_signature(issue).split("|", 2)
    return bugs.key(*parts, issue_bug(issue)) if len(parts) == 3 else ""


class Tracker:
    """The issues of the repository, looked up by finding."""

    def __init__(self, listed: list[dict]):
        self.issues = [i for i in listed if issue_signature(i)]
        self.by_signature: dict[str, list[dict]] = {}
        self.by_key: dict[str, list[dict]] = {}
        for i in self.issues:
            self._index(i)

    def _index(self, issue: dict) -> None:
        if issue["state"] == "closed" and HARNESS_FIXED_LABEL in _label_names(issue):
            return  # its cause cannot come back, so the next failure of this check is another bug
        self.by_signature.setdefault(issue_signature(issue), []).append(issue)
        self.by_key.setdefault(issue_key(issue), []).append(issue)

    def add(self, issue: dict) -> None:
        self.issues.append(issue)
        self._index(issue)

    def find(self, project: str, finding: dict, only_open: bool = False) -> dict | None:
        """The issue of this bug. An open one wins, then the one with the closest signature.

        A closed issue also counts when only its signature is the same: upstream may have edited the line
        since. An open one does not, because one function can fail alike on two lines."""
        key, sig = bugs.of_finding(project, finding), signature(project, finding)
        same = self.by_key.get(key, [])
        found = same + [i for i in self.by_signature.get(sig, []) if i["state"] != "open" or not issue_bug(i) or not finding.get("bug")]
        found = [i for i in found if i["state"] == "open" or not only_open]
        return min(found, key=lambda i: (i["state"] != "open", -bugs.likeness(issue_signature(i), sig)), default=None)

    def lookalikes(self, project: str, finding: dict) -> list[int]:
        """Open issues of the same target for a check with nearly the same name."""
        if finding.get("kind") != "wrong-result":
            return []
        head = f"{project}|{finding['target']}|wrong result: "
        return bugs.lookalikes(finding["signature"], [(i["number"], issue_signature(i).split("|", 2)[2]) for i in self.issues
                                                      if i["state"] == "open" and issue_signature(i).startswith(head)])


def add_variants(text: str, target: str, variants: dict[str, str]) -> str:
    """Keep other inputs that show the bug in its issue: {signature: input}. They are replayed once its own input passes."""
    own = _MARKER_RE.search(text)
    kept = {(m.group(1), m.group(2)): m.group(3) for m in _VARIANT_RE.finditer(text)}
    for sig, data in variants.items():
        name = (target, hashlib.sha1(sig.encode()).hexdigest()[:10])
        if not data or own and own.group(1).split("|", 1)[1] == f"{target}|{sig}" or name in kept or len(kept) >= MAX_VARIANTS:
            continue
        marker = f"\n<!-- biofuzz-variant: {name[0]} {name[1]} {data} -->"
        if len(text) + len(marker) + 300 < MAX_BODY:
            kept[name] = data
            text += marker
    if not kept:
        return text
    targets = ", ".join(f"`{t}`" for t in sorted({t for t, _ in kept}))
    line = (f"- Other inputs with this failure: {len(kept)} (from {targets}), kept in this text. They are replayed when the input "
            "above passes, and get a new issue if they still fail.\n")
    text = _VARIANTS_LINE_RE.sub("", text, count=1)
    return re.sub(r"^- Hits: .*\n", lambda m: m.group(0) + line, text, count=1, flags=re.MULTILINE)


def kept_inputs(api: Api, issue: dict) -> list[tuple[str, bytes]]:
    """(target, input) of the other inputs of an issue: those in its text, and those of the duplicates closed for it."""
    out = [(m.group(1), base64.b64decode(m.group(3))) for m in _VARIANT_RE.finditer(issue.get("body") or "")]
    copies: dict[int, list[dict]] = {}
    for other in _list_issues(api, state="closed"):
        m = _DUPLICATE_RE.search(other.get("body") or "")
        if m:
            copies.setdefault(int(m.group(1)), []).append(other)
    todo, seen = [issue["number"]], set()
    while todo:  # a duplicate can have duplicates of its own
        number = todo.pop()
        if number in seen:
            continue
        seen.add(number)
        for other in copies.get(number, []):
            todo.append(other["number"])
            saved = _INPUT_RE.search(other["body"])
            if saved:
                out.append((_DUPLICATE_RE.search(other["body"]).group(2).split("|", 2)[1], base64.b64decode(saved.group(1))))
    return list(dict.fromkeys(out))


def ensure_labels(api: Api, project: str) -> None:
    wanted = {LABEL: ("d93f0b", "Opened by bio-fuzz"), f"project: {project}": ("1d76db", f"Finding in {project}"),
              STALE_LABEL: ("cccccc", "The saved input no longer fails at the latest upstream commit"),
              HARNESS_FIXED_LABEL: ("cccccc", "Closed because the harness was fixed; the same check may open a new issue")}
    wanted.update({f"priority: {p}": (c, f"{p.capitalize()} priority") for p, c in PRIORITY_LABELS.items()})
    wanted.update({f"triage: {t}": ("ededed", d) for t, d in TRIAGE_LABELS.items()})
    wanted.update(EVIDENCE_LABELS)
    wanted.update({name: (color, desc) for name, color, desc in search.LABELS.values()})
    # Creating labels counts against GitHub's secondary rate limit, which answers 403. So read the
    # existing labels first and create only the missing ones.
    have, page = set(), 1
    while True:
        batch = api("GET", f"labels?per_page=100&page={page}", None) or []
        have |= {lbl["name"] for lbl in batch}
        if len(batch) < 100:
            break
        page += 1
    for name, (color, desc) in wanted.items():
        if name in have:
            continue
        try:
            api("POST", "labels", {"name": name, "color": color, "description": desc})
        except urllib.error.HTTPError as e:
            if e.code != 422:  # 422: already exists
                raise


def file_issues(report: dict, api: Api, run_url: str = "", dry_run: bool = False, log=print,
                earlier: Callable[[], Optional[dict]] = lambda: None, only_open: bool = False) -> dict[str, list]:
    """Open, reopen or update one issue per bug. Returns {status: [(signature, issue url)]}.

    A function that fails in many new ways gets ``NEW_PER_FUNCTION`` issues, and a source file ``NEW_PER_FILE``;
    the others are *held* for a later run, which files them if they still look new. ``only_open`` leaves closed
    issues alone and has no such limit.

    ``earlier`` loads what earlier runs did (:func:`biofuzz.search.load`). It is called for a new issue only."""
    project = report["project"]
    done: dict[str, list] = {"new": [], "known": [], "regressed": [], "ignored": [], "suppressed": []}
    findings = [f for t in report.get("targets", []) for f in t.get("findings", [])]
    stats = {t.get("target"): t.get("stats") or {} for t in report.get("targets", [])}
    tests: list[dict | None] = []
    if not findings:
        return done
    if not dry_run:
        ensure_labels(api, project)
    tracker, opened = Tracker(_list_issues(api)), {}
    for f in sorted(findings, key=lambda f: (-_ORDER.index(priority(f)), -int(f.get("hits", 1)))):
        sig = signature(project, f)
        if f.get("suppressed"):
            done["suppressed"].append((sig, f["suppressed"].get("link", "")))
            log(f"suppressed: {sig} ({f['suppressed'].get('reason', '')})")
            continue
        if f.get("kind") == "crash" and re.match(r"\w+ in harnesses/", f.get("signature", "")):
            # No frame of the project is on the stack: the harness itself tripped. That is a
            # problem to fix in bio-fuzz, shown in the job summary, not an issue about the project.
            done.setdefault("harness", []).append((sig, ""))
            log(f"harness problem, not filed: {sig}")
            continue
        issue = tracker.find(project, f, only_open)
        if issue is None and f.get("validation"):
            # The project raised this error itself, with a message: most likely it rejects the
            # input on purpose. Not a finding to file; it is listed in the job log only.
            done.setdefault("rejected", []).append((sig, ""))
            log(f"rejected on purpose, not filed: {sig}")
            continue
        if issue is None and f.get("kind") == "behavior-change":
            # Two versions give two answers, and nothing tells which one is right. Upstream meant all the
            # changes that were ever filed. The job summary lists them.
            done.setdefault("changed", []).append((sig, ""))
            log(f"differs between versions, not filed: {sig}")
            continue
        func = bugs.function(f)
        file = func.rsplit(":", 1)[0]
        full = [(p, n) for p, n in ((func, NEW_PER_FUNCTION), (file, NEW_PER_FILE)) if opened.get(p, 0) >= n]
        if issue is None and func and not only_open and full:
            done.setdefault("held", []).append((sig, ""))
            log(f"held for a later run, {full[0][1]} new issues for {full[0][0]} are enough: {sig}")
            continue
        if issue is None:
            for place in (func, file):
                opened[place] = opened.get(place, 0) + 1
            log(f"open [{f.get('priority')}]: {title(project, f)}")
            url, how, found_label = "", "", []
            if not tests:
                tests.append(earlier())
            before = None if tests[0] is None else tests[0].get(f"{project}/{f['target']}", {})
            about = (f, stats.get(f["target"], {}), before, report.get("upstream_commit", ""))
            how, found_label = "\n".join(search.section(*about)), [search.LABELS[search.verdict(*about)[0]][0]]
            log(f"  {search.verdict(*about)[1]}")
            if not dry_run:
                labels = [LABEL, f"project: {project}", f"priority: {priority(f)}", UNVERIFIED_LABEL,
                          *evidence_labels(f), *found_label]
                text = body(report, f, run_url, how_found=how, lookalikes=tracker.lookalikes(project, f))
                new = api("POST", "issues", {"title": title(project, f), "body": add_variants(text, f["target"], f.get("variants") or {}),
                                             "labels": labels})
                tracker.add(new)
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
        variants = {**(f.get("variants") or {}), f["signature"]: f.get("input_b64", "")}
        m = _HITS_RE.search(old)
        hits = (int(m.group(1)) if m else 0) + int(f.get("hits", 1))
        fmt = _FORMAT_RE.search(old)
        ready = _UPSTREAM_STATUS_RE.search(old)
        how_match = _FOUND_RE.search(old)  # about the first time; a later run cannot tell it again
        how = how_match.group(0) if how_match else ""
        # The bug is still there but the saved input stopped failing, often because the harness now reads its
        # bytes differently. Without the new input, verify-issues would close the issue as fixed.
        stale = issue["state"] == "open" and bool(_PASSES_RE.search(old))
        # Older layout or stale input: rewrite, keeping first seen.
        if stale or (not fmt or int(fmt.group(1)) < FORMAT_VERSION) and issue_signature(issue) == sig:
            fs = _FIRST_SEEN_RE.search(old)
            new_body = body(report, f, run_url, first_seen=fs.group(1) if fs else "", hits=hits,
                            upstream_status=ready.group(0) if ready else "", how_found=how)
            introduced = _BISECT_RE.search(old)  # still true; a reopened issue below is searched again
            if introduced:
                new_body = new_body.replace("\n### Reproduce", "\n" + introduced.group(0) + "\n\n### Reproduce", 1)
            new_body += "".join("\n" + m.group(0).strip() for m in _VARIANT_RE.finditer(old))
            if stale and STALE_LABEL in _label_names(issue) and not dry_run:
                api("DELETE", f"issues/{num}/labels/{urllib.parse.quote(STALE_LABEL)}", None)
            if not dry_run:  # the title follows the layout (readable summaries, "rejects the input")
                api("PATCH", f"issues/{num}", {"title": title(project, f)})
        else:
            new_body = _LAST_SEEN_RE.sub(lambda _: f"- Last seen: {_seen(report, run_url)}", old, count=1)
            new_body = _HITS_RE.sub(lambda _: f"- Hits: {hits} (inputs that failed this way, over all runs)", new_body, count=1)
        new_body = add_variants(new_body, f["target"], variants)
        if issue["state"] == "closed":
            done["regressed"].append((sig, url))
            log(f"reopen: #{num} ({sig})")
            if not dry_run:
                new_body = body(report, f, run_url, hits=hits, upstream_status=ready.group(0) if ready else "", how_found=how)
                new_body += "".join("\n" + m.group(0).strip() for m in _VARIANT_RE.finditer(old))
                new_body = add_variants(new_body, f["target"], f.get("variants") or {})
                api("PATCH", f"issues/{num}", {"state": "open", "title": title(project, f), "body": new_body})
                if STALE_LABEL in _label_names(issue):  # the new input fails
                    api("DELETE", f"issues/{num}/labels/{urllib.parse.quote(STALE_LABEL)}", None)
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


def open_issue_inputs(api: Api, project: str, target: str | None = None, state: str = "open") -> list[tuple[dict, bytes]]:
    """Open (or closed) issues of a project, optionally of one target, with their saved fuzzer input."""
    out = []
    for issue in _list_issues(api, state=state):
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
    """Track an open issue whose saved input stopped failing, and close it once that has held.

    The first passing run labels the issue and comments once. Each further passing run is counted
    in a hidden marker; after ``CLOSE_AFTER_PASSES`` passing runs in a row the issue is closed as
    completed (``file_issues`` reopens it if fuzzing hits the bug again). One failing run removes
    the label and resets the count.

    An issue that an LLM or a person verified stays open: a harness change can turn its saved input into another
    scenario, which passes although the bug is still there. The daily review runs its script instead.
    """
    labels = {lbl["name"] if isinstance(lbl, dict) else lbl for lbl in issue.get("labels", [])}
    num = issue["number"]
    old = issue.get("body") or ""
    m = _PASSES_RE.search(old)
    passes = int(m.group(1)) if m else 0

    def set_passes(n: int) -> None:
        marker = f"<!-- biofuzz-passes: {n} -->"
        new = _PASSES_RE.sub(marker, old, count=1) if m else marker + "\n" + old
        if n == 0:
            new = _PASSES_RE.sub("", old, count=1).lstrip("\n") if m else old
        if new != old and not dry_run:
            api("PATCH", f"issues/{num}", {"body": new})
        issue["body"] = new

    if reproduces:
        if passes:
            set_passes(0)
        if STALE_LABEL in labels:
            log(f"#{num} reproduces again at {where}")
            if not dry_run:
                api("DELETE", f"issues/{num}/labels/{urllib.parse.quote(STALE_LABEL)}", None)
            return "reproduces again"
        return "reproduces"
    verified = bool(VERIFIED_LABELS & labels)
    if verified and STALE_LABEL in labels:
        return "still fixed?"
    passes += 1
    if passes >= CLOSE_AFTER_PASSES and not verified:
        log(f"#{num} passed {passes} runs in a row; closing as fixed (last at {where})")
        if not dry_run:
            api("POST", f"issues/{num}/comments", {"body": f"The saved input has not failed for {passes} fuzzing runs in a "
                                                   f"row, most recently at {where}, so bio-fuzz is closing this as fixed. "
                                                   "The description will name the commit that fixed it, once bio-fuzz has "
                                                   "searched for it. The issue is reopened automatically if fuzzing hits the "
                                                   "bug again."})
            api("PATCH", f"issues/{num}", {"state": "closed", "state_reason": "completed", "body": FIND_FIX + "\n" + old})
        issue["state"], issue["body"] = "closed", FIND_FIX + "\n" + old
        return "closed as fixed"
    set_passes(passes)
    if STALE_LABEL not in labels:
        log(f"#{num} no longer reproduces at {where}")
        if not dry_run:
            api("POST", f"issues/{num}/labels", {"labels": [STALE_LABEL]})
            then = ("This issue is verified, so it stays open until its script has been run again." if verified else
                    f"bio-fuzz closes this issue as fixed if that holds for {CLOSE_AFTER_PASSES} fuzzing runs in a row, "
                    "and reopens it if the bug comes back.")
            api("POST", f"issues/{num}/comments", {"body": f"The saved input no longer fails at {where}. {then}"})
        return "fixed?"
    return "still fixed?"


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
    old_short, new_short = old.split("|", 2)[2], finding["signature"]
    # A hang signature names where the time goes, which bio-fuzz now finds from several stack samples
    # instead of one; so a hang may move to another frame of the same input, not only refine.
    rehang = old_short.startswith("hang in ") and new_short.startswith("hang in ")
    if new == old or not (new.startswith(old + ":") or rehang):
        return False
    body = b.replace(m.group(0), f"<!-- {MARKER}: {new} -->", 1)
    body = body.replace(f"- Signature: `{old_short}`", f"- Signature: `{new_short}`", 1)
    log(f"#{issue['number']}: signature {old_short!r} -> {new_short!r}")
    patch = {"body": body}
    if rehang:  # the title names the function
        patch["title"] = title(project, {**finding, "kind": "hang"})
        issue["title"] = patch["title"]
    if not dry_run:
        api("PATCH", f"issues/{issue['number']}", patch)
    issue["body"] = body
    return True


def issue_signature(issue: dict) -> str:
    m = _MARKER_RE.search(issue.get("body") or "")
    return m.group(1) if m else ""


def update_bug(api: Api, issue: dict, finding: dict, dry_run: bool = False, log=print) -> None:
    """Follow an open issue's bug after upstream edited the failing line, so that it is not filed again."""
    old, new = issue_bug(issue), finding.get("bug") or ""
    if not old or not new or not bugs.moved(old, new):
        return
    marker, text = f"<!-- biofuzz-bug: {new} -->", issue["body"]
    text = _BUG_RE.sub(lambda _: marker, text, count=1) if _BUG_RE.search(text) else _MARKER_RE.sub(
        lambda m: m.group(0) + "\n" + marker, text, count=1)
    log(f"#{issue['number']}: the failing line is now {new}")
    if not dry_run:
        api("PATCH", f"issues/{issue['number']}", {"body": text})
    issue["body"] = text


def update_script(api: Api, issue: dict, finding: dict, dry_run: bool = False, log=print) -> str:
    """Put the finding's script (:mod:`biofuzz.asserts`) into an open issue. The rest of the issue stays."""
    script = (finding.get("reproducer") or "").rstrip()

    def renew(text: str) -> str:
        found = _SCRIPT_RE.search(text)
        if not found:
            return text
        new = script if finding.get("asserts") else found.group(2)
        return text[: found.start()] + f"{found.group(1)}{new}\n```\n" + ("" if finding.get("asserts") else f"\n{NO_ASSERT}\n") + text[found.end():]

    if not script or finding.get("asserts") is None or not _SCRIPT_RE.search(issue["body"]):
        return "no script"
    if not dry_run:
        issue = api("GET", f"issues/{issue['number']}")  # another job may have changed it since the listing
    text = renew(issue["body"])
    if text == issue["body"]:
        return "unchanged"
    log(f"#{issue['number']}: {'script with an assert' if finding['asserts'] else 'note that the script has no assert'}")
    if not dry_run:
        api("PATCH", f"issues/{issue['number']}", {"body": text})
    return "updated"


def _first_failure(issue: dict) -> tuple[bool, str, str]:
    """What *Introduced by* says: (one commit is proven, the commit, its day)."""
    found = _BISECT_RE.search(issue.get("body") or "")
    m = re.search(r"^- .*?/commit/(\w+)\)[^(\n]*\((\d{4}-\d\d-\d\d)\)", found.group(0), re.MULTILINE) if found else None
    return ("- **Introduced by** [" in found.group(0), m.group(1), m.group(2)) if m else (False, "", "")


def different_bugs(a: dict, b: dict) -> bool:
    """True when the search for the commits proves that two issues with one key are two bugs.

    That is: one bug came with a known commit, and the other input failed before that commit."""
    for x, y in ((a, b), (b, a)):
        (proven, commit, day), (_, other, earlier) = _first_failure(x), _first_failure(y)
        if proven and other and other != commit and earlier < day:
            return True
    return False


def close_duplicates(api: Api, project: str = "", pause: float = 0, limit: int = 0, dry_run: bool = False,
                     log=print) -> list[tuple[int, int]]:
    """Close every open issue whose bug has another open issue. Returns [(closed, kept)].

    Jobs that fuzz two targets at once can both file a bug, and issues from before the bug keys were filed per
    message. An issue that a person verified is kept before others, then one that is not unverified, then the oldest.

    An issue whose input stopped failing is left out: verify-issues closes it as fixed when that holds, and closing it
    here would lose what fixed it."""
    groups: dict[str, list[dict]] = {}
    for issue in _list_issues(api, state="open"):
        if STALE_LABEL in _label_names(issue) and not VERIFIED_LABELS & set(_label_names(issue)):
            continue
        key = issue_key(issue)
        if key and (not project or key.split("|", 1)[0] == project):
            groups.setdefault(key, []).append(issue)
    done = []
    for group in groups.values():
        kept: list[dict] = []
        for issue in sorted(group, key=lambda i: (HUMAN_VERIFIED_LABEL not in _label_names(i),
                                                    UNVERIFIED_LABEL in _label_names(i), i["number"])):
            same = [k for k in kept if not different_bugs(k, issue)]
            original = max(same, key=lambda k: bugs.likeness(issue_signature(k), issue_signature(issue)), default=None)
            if original is None:
                kept.append(issue)
                continue
            if limit and len(done) >= limit:
                return done
            close_duplicate(api, issue, original, dry_run=dry_run, log=log)
            done.append((issue["number"], original["number"]))
            if pause and not dry_run:
                time.sleep(pause)
    return done


def close_duplicate(api: Api, issue: dict, original: dict, dry_run: bool = False, log=print) -> None:
    """Close an issue whose bug an older open issue has, and take its marker away.

    Without the marker, fuzzing never matches the closed copy, so later hits go to the original. The text
    keeps the input, which :func:`kept_inputs` finds when the original looks fixed. The note stands in the
    text, not in a comment, so that one edit does it all.
    """
    num, b = issue["number"], issue.get("body") or ""
    body = _MARKER_RE.sub(lambda m: f"<!-- biofuzz-duplicate-of: #{original['number']} {m.group(1)} -->", b, count=1)
    note = (f"> **Duplicate of #{original['number']}.** Both fail in the same way at the same statement or for the same missing state, so bio-fuzz tracks the bug "
            "there. If this input still fails after that issue is fixed, it gets a new issue.\n\n")
    body = note + body
    log(f"#{num} is a duplicate of #{original['number']}; closing")
    if not dry_run:
        links._patient(api, "PATCH", f"issues/{num}", {"state": "closed", "state_reason": "not_planned", "body": body}, log)
    issue["body"], issue["state"] = body, "closed"


def token_from_env() -> str:
    return os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""


def bisect_block(lines: list[str], fingerprint: str) -> str:
    """The *Introduced by* section. ``fingerprint`` says which input and method it is about, see :mod:`biofuzz.bisect`."""
    return "\n".join([f"<!-- biofuzz-bisect:start {fingerprint} -->", "### Introduced by", "", *lines, "",
                      "<!-- biofuzz-bisect:end -->"])


def update_fixed(api: Api, issue: dict, lines: list[str], dry_run: bool = False, log=print, complete: bool = False) -> None:
    """Write the *Fixed by* section into a closed issue. One that was reopened meanwhile is left alone.

    ``complete`` also changes the reason of the closing from *not planned* to *completed*."""
    num = issue["number"]
    now = issue if dry_run else api("GET", f"issues/{num}", None) or issue
    if now["state"] != "closed":
        return
    block = "\n".join(["<!-- biofuzz-fixed:start -->", "### Fixed by", "", *lines, "", "<!-- biofuzz-fixed:end -->"])
    old = (now.get("body") or "").replace(FIND_FIX + "\n", "").replace(FIND_FIX, "")
    new = _FIXED_RE.sub(lambda _: block, old, count=1) if _FIXED_RE.search(old) else old.replace(
        "\n### What goes wrong", "\n" + block + "\n\n### What goes wrong", 1)
    if new == old:  # another layout
        new = block + "\n\n" + old if not _FIXED_RE.search(old) else old
    new = NOT_FIXED_RE.sub("", new)
    log(f"#{num}: \"Fixed by\" written" + (", closed as completed" if complete else ""))
    reason = {"state": "closed", "state_reason": "completed"} if complete else {}
    if not dry_run:
        api("PATCH", f"issues/{num}", {"body": new, **reason})
    issue.update({"body": new, **reason})


def mark_not_fixed(api: Api, issue: dict, commit: str, dry_run: bool = False) -> None:
    """Remember in an issue closed as not planned that ``commit`` does not fix it, so that only later changes are searched."""
    if dry_run:
        return
    body = f"<!-- biofuzz-not-fixed: {commit} -->\n" + NOT_FIXED_RE.sub("", issue.get("body") or "")
    api("PATCH", f"issues/{issue['number']}", {"body": body})
    issue["body"] = body


def bisect_fingerprint(issue: dict) -> str:
    m = _BISECT_RE.search(issue.get("body") or "")
    return m.group(1) if m else ""


def origin_labels(text: str) -> set[str]:
    """Which of ``culprit-found`` and ``regression`` an issue's text supports.

    Both the check-releases and the bisect job call this with the whole text, so neither undoes the other's
    label. ``culprit-found``: one commit broke working code, or added the code with the bug in it.
    ``regression``: an older commit or release gives the right answer. The search decides that when it
    can, because a release that refuses the input looks like one that passes in *Upstream status*."""
    found, ready, marker = _BISECT_RE.search(text), _UPSTREAM_STATUS_RE.search(text), _MARKER_RE.search(text)
    section = found.group(0) if found else ""
    out = set()
    broke = "- **Introduced by** [" in section
    if broke or "- **Present since the " in section:
        out.add("culprit-found")
    if marker and marker.group(1).split("|", 2)[-1].startswith(BEHAVIOR_CHANGE):
        return out  # the value changed, but nobody knows which one is right
    passed = broke or "The newest older commit that passes:" in section or re.search(r"^- `\w+` passes and ", section, re.MULTILINE)
    if passed or not never_worked(text) and ready and "- **Regression:**" in ready.group(0):
        out.add("regression")
    return out


def never_worked(text: str) -> bool:
    """True when the search says that the version before the bug could not run the input at all."""
    found = _BISECT_RE.search(text)
    section = found.group(0) if found else ""
    return any(s in section for s in ("- **Present since the ", "- **As old as the ", "- **First commit that can run this input:**",
                                      "stops with an error on this input:"))


ORIGIN_LABELS = {"culprit-found", "regression"}


def _label_names(issue: dict) -> set[str]:
    return {lbl["name"] if isinstance(lbl, dict) else lbl for lbl in issue.get("labels", [])}


def sync_origin_labels(api: Api, issue: dict, dry_run: bool = False, log=print) -> None:
    """Set ``culprit-found`` and ``regression`` as the issue's text says; other labels stay as they are."""
    num, have, want = issue["number"], _label_names(issue) & ORIGIN_LABELS, origin_labels(issue.get("body") or "")
    if have == want:
        return
    log(f"#{num}: labels {sorted(want - have)} added, {sorted(have - want)} removed")
    if dry_run:
        return
    if want - have:
        api("POST", f"issues/{num}/labels", {"labels": sorted(want - have)})
    for name in sorted(have - want):
        api("DELETE", f"issues/{num}/labels/{urllib.parse.quote(name)}", None)


def update_bisect(api: Api, issue: dict, block: str, dry_run: bool = False, log=print) -> None:
    """Write the *Introduced by* section and its labels. The issue is read again first, because a search takes long."""
    num = issue["number"]
    now = issue if dry_run else api("GET", f"issues/{num}", None) or issue
    old = now.get("body") or ""
    if _BISECT_RE.search(old):
        new = _BISECT_RE.sub(lambda _: block, old, count=1)
    else:
        new = old.replace("\n### Reproduce", "\n" + block + "\n\n### Reproduce", 1)
    if new != old:
        log(f"#{num}: \"Introduced by\" updated")
        if not dry_run:
            api("PATCH", f"issues/{num}", {"body": new})
    issue["body"] = new
    sync_origin_labels(api, {**now, "number": num, "body": new}, dry_run=dry_run, log=log)


def update_upstream_status(api: Api, issue: dict, block: str, add_labels: list[str], drop_labels: list[str],
                           raise_priority: bool, dry_run: bool = False, log=print) -> None:
    """Write the Upstream status block, set the evidence labels, and raise priority on a regression.

    Priority is raised one step only when the label still equals the one bio-fuzz recorded in the
    body, i.e. nobody changed it by hand.
    """
    num = issue["number"]
    # The replays took a while: read the issue again, so that nothing written meanwhile is lost.
    now = issue if dry_run else api("GET", f"issues/{num}", None) or issue
    old = now.get("body") or ""
    new = _UPSTREAM_STATUS_RE.sub(lambda _: block, old, count=1) if _UPSTREAM_STATUS_RE.search(old) else old.replace(
        "\n### Reproduce", "\n" + block + "\n\n### Reproduce", 1)
    labels = _label_names(now)
    wanted = (labels | set(add_labels)) - set(drop_labels) - ORIGIN_LABELS | origin_labels(new)
    recorded = _PRIO_RE.search(new)
    current = next((lbl.split(": ", 1)[1] for lbl in labels if lbl.startswith("priority: ")), "")
    if raise_priority and recorded and current == recorded.group(1) and current in _ORDER[:-1] \
            and "biofuzz-priority-raised" not in new:
        higher = _ORDER[_ORDER.index(current) + 1]
        wanted = (wanted - {f"priority: {current}"}) | {f"priority: {higher}"}
        new = new.replace(recorded.group(0), f"<!-- biofuzz-priority: {higher} --><!-- biofuzz-priority-raised -->", 1)
        log(f"#{num}: priority {current} -> {higher} (regression)")
    if new != old or wanted != labels:
        log(f"#{num}: upstream status updated; labels {sorted(wanted - labels)} added, {sorted(labels - wanted)} removed")
        if not dry_run:
            api("PATCH", f"issues/{num}", {"body": new, "labels": sorted(wanted)})
    issue["body"] = new
