"""Name what fixed a bug, once its issue is closed because the saved input stopped failing.

``biofuzz verify-issues`` closes such an issue and leaves :data:`issues.FIND_FIX` in it. The search here
starts at the commit where fuzzing last saw the failure ("Last seen" in the issue) and looks for the first
upstream commit after it on which the input does not fail. It is the search of :mod:`biofuzz.bisect`, with
"fails" and "passes" swapped.

An input can also stop failing although the project is the same. So when the old commit does not fail
today either, these are tried one after the other, and the issue says which one it was:

* the dependencies of the day of the last failure: a new release of one of them fixed it;
* bio-fuzz itself as it was in that run: a check changed, so the project was not at fault or is not checked;
* neither brings the failure back: it does not depend on the saved input alone, and no commit is named.

Today's harness can refuse an input that the harness of that run still tested. So before a dependency or a check
is named, the project's commits are also searched with the harness of that run.

An issue closed as *not planned*, as a duplicate or by the review, can be fixed upstream too. Such an issue is
searched when upstream changed a file that it names, and becomes *completed* only when a commit fixed it.
"""

from __future__ import annotations

import base64
import datetime
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import bisect, issues, readiness
from .bisect import DIFFERS, FAILS, PASSES, REFUSES, UNKNOWN, Answer, Dependencies, History, Judge, Result
from .project import Project, load_project

HERE = Path(__file__).resolve().parent.parent  # bio-fuzz's own repository
CLOSED_SHARE = 4  # at most 1/4 of the time goes to issues closed as not planned
TRIES = 3  # replays before "it does not fail" is believed of the commit that did fail


class FixJudge(Judge):
    """Answers FAILS for a commit without the bug and PASSES for one with it, so that the search finds the fix."""

    def replay(self, commit: str, python: Path | None = None) -> Answer:
        a = super().replay(commit, python)
        if a.state == FAILS:
            return Answer(PASSES)
        if a.state == PASSES or a.state == REFUSES and a.kind == "rejected":  # refusing the input is a fix too
            return Answer(FAILS, a.why, a.kind)
        return Answer(UNKNOWN, a.why) if a.state == REFUSES else a  # this version lacks something the input needs


@dataclass
class Fix:
    """``cause``: commit, dependency, check, unstable, elsewhere, versions, or none (the input fails again)."""

    cause: str
    result: Result | None = None
    seen: str = ""  # the commit of the last failure
    date: str = ""  # and its day
    own: str = ""  # bio-fuzz's commit, for "check"
    also: list[str] = field(default_factory=list)  # what of that day was tried without success


def last_seen(body: str) -> tuple[str, str]:
    """(upstream commit, run id) of the last failure."""
    m = issues._LAST_SEEN_RE.search(body)
    line = m.group(0) if m else ""
    commit, run = re.search(r"/commit/([0-9a-f]{40})", line), re.search(r"/actions/runs/(\d+)", line)
    return commit.group(1) if commit else "", run.group(1) if run else ""


def still_fails(judge: Judge, commit: str, python: Path | None = None) -> bool:
    return any(judge.replay(commit, python).state == PASSES for _ in range(TRIES))


def find(history: History, make_deps, judge: FixJudge, dev: str, seen: str, date: str, own: str = "", only_commits: bool = False) -> Fix:
    """``make_deps`` returns the Dependencies; ``own`` is the bio-fuzz commit that saw the last failure.

    ``only_commits``: do not look for a dependency or a changed check when no commit of the project fixed it."""
    first = judge(dev)  # first, because the first replay sets what later ones are compared with
    if first.state != FAILS:
        return Fix("none", Result("no-failure", why=first.why, kind=first.state))
    if not seen or subprocess.run(["git", "--git-dir", str(history.git_dir), "merge-base", "--is-ancestor", seen, dev],
                                  capture_output=True).returncode != 0:
        return Fix("elsewhere", seen=seen)
    if history.tree(seen) != history.tree(dev) and still_fails(judge, seen):
        return Fix("commit", bisect.search(history, judge, dev, base=seen), seen, date)
    project = own_project(history, own) if own and history.tree(seen) != history.tree(dev) else None
    if project and judge.target in project.targets:
        then = FixJudge(history, judge.python, judge.target, judge.signature, judge.data, judge.upstream, judge.deadline)
        then.project, then.constants = project, then.constants.with_suffix(".own.json")
        passes = then(dev).state == FAILS and still_fails(then, seen)
        result = bisect.search(history, then, dev, base=seen) if passes else None
        judge.replays += then.replays
        if result:
            return Fix("commit", replace(result, setting=f"the checks of bio-fuzz of the last failure (`{own[:10]}`)"), seen, date)
    if only_commits:
        return Fix("unstable", seen=seen, date=date)
    also = []
    if date:
        deps = make_deps()
        cutoff = str(datetime.date.fromisoformat(date) + datetime.timedelta(days=1))
        if cutoff < str(datetime.date.today()):
            blamed = deps.blame(judge, dev, cutoff, deps.names)
            if blamed is not None and blamed.status == "dependency":
                return Fix("dependency", blamed, seen, date)
            pins = deps._resolve(cutoff, deps.known(deps.names, cutoff))
            python = deps.layer(pins) if pins else None
            also += ["dependencies"] if python else []
            if python and history.tree(seen) != history.tree(dev) and still_fails(judge, seen, python):
                then = FixJudge(history, python, judge.target, judge.signature, judge.data, judge.upstream, judge.deadline)
                then.reference, then.defaults = judge.reference, judge.defaults
                return Fix("commit", replace(bisect.search(history, then, dev, base=seen), setting=f"the dependencies of {date}"), seen, date)
    if own:
        changed = own_change(history, judge, seen, own)
        if changed:
            return Fix("check", seen=seen, date=date, own=changed)
        also += ["bio-fuzz version"] if changed is not None else []
    return Fix("unstable", seen=seen, date=date, also=also)


def _own_git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(HERE), *args], capture_output=True, text=True).stdout.strip()


def own_project(history: History, own: str) -> Project | None:
    """The project with the harnesses of the bio-fuzz commit ``own``."""
    inside, root = history.project.path.relative_to(HERE), history.root / "own" / own
    if not root.exists():
        root.mkdir(parents=True)
        subprocess.run(["bash", "-o", "pipefail", "-c", 'git -C "$1" archive "$2" -- "$3" | tar -x -C "$4"', "_",
                        str(HERE), own, str(inside), str(root)], capture_output=True)
    return load_project(root / inside) if (root / inside / "project.yaml").exists() else None


def own_change(history: History, judge: Judge, seen: str, own: str) -> str | None:
    """The bio-fuzz commit after ``own`` with which the input stopped failing at ``seen``; "" if none did, None if ``own`` does not run."""
    project = history.project
    inside = project.path.relative_to(HERE)
    commits = [own, *_own_git("rev-list", "--first-parent", "--reverse", f"{own}..HEAD", "--", "biofuzz", str(inside)).split()]

    def state(commit: str) -> str:
        with tempfile.TemporaryDirectory(prefix="biofuzz-own-") as tmp:
            root = Path(tmp).resolve()
            res = subprocess.run(["bash", "-o", "pipefail", "-c", 'git -C "$1" archive "$2" -- biofuzz "$3" | tar -x -C "$4"', "_",
                                  str(HERE), commit, str(inside), str(root)], capture_output=True)
            source = history.source(seen)
            if res.returncode != 0 or source is None:
                return UNKNOWN
            old = load_project(root / inside)
            if judge.target not in old.targets:
                return UNKNOWN
            judge.replays += 1
            env = {"PYTHONPATH": f"{source}:{root}", "BIOFUZZ_UPSTREAM": judge.upstream}
            result = readiness.replay(judge.python, old, judge.target, judge.data, extra_env=env,
                                      patient=not judge.signature.startswith("hang"))
            return bisect.judge(judge.signature, result, {}, None).state

    def fails(commit: str) -> bool:
        return state(commit) == FAILS

    then = [state(own) for _ in range(TRIES)]
    if FAILS not in then:
        return None if UNKNOWN in then else ""
    if len(commits) < 2 or fails(commits[-1]):
        return ""
    lo, hi = 0, len(commits) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if fails(commits[mid]) else (lo, mid)
    # An input that fails only sometimes ends anywhere: both neighbours must give the same answer again.
    steady = all(fails(commits[lo]) and not fails(commits[hi]) for _ in range(bisect.CONFIRM))
    return commits[hi] if steady else ""


def _link(project: Project, info: dict) -> str:
    """A link to an upstream commit, without the number of its pull request."""
    subject = re.sub(r"\s*\(#\d+\)$", "", info["subject"])
    subject = re.sub(r"^Merge pull request #\d+ from [^/\s]+/(\S+)", r"Merge \1", subject)
    return bisect.link(project, {**info, "subject": subject})


def lines_for(project: Project, history: History, fix: Fix, dev: str) -> list[str]:
    """The *Fixed by* text of an issue."""
    name = project.display_name or project.name
    seen, r = f"`{fix.seen[:10]}`", fix.result
    last = f"The last failure was at commit {seen}" + (f" on {fix.date}" if fix.date else "")
    if fix.cause == "versions":
        return [f"- **No commit is named.** The issue was about a difference between the latest release of {name} and its "
                "development branch. The two now give the same result."]
    if fix.cause == "elsewhere":
        return [f"- **No commit is named.** The failure was never seen on a commit of the `{project.branch}` branch of {name}."]
    if fix.cause == "check":
        return [f"- **Not fixed by {name}: a check of bio-fuzz changed,** in [`{fix.own[:10]}`]({issues.FUZZER_URL}/commit/{fix.own}).",
                f"- The same {name} commit ({seen}) fails with the bio-fuzz version before that and passes with it."]
    if fix.cause == "unstable" or r is None or r.status in ("unstable", "oldest"):
        tried = f", also not with the {' and the '.join(fix.also)} of that day" if fix.also else ""
        now = "The input does not fail there any more" if fix.cause == "unstable" else "The input does not give the same result there every time"
        why = ("the failure does not depend on the saved input alone. It can depend on timing or on inputs that ran before it."
               if "bio-fuzz version" in fix.also or fix.cause != "unstable" else "bio-fuzz could not find out what changed.")
        return [f"- **No commit is named:** {why}", f"- {last}. {now}{tried}."]
    if fix.cause == "dependency":
        if r.package:
            return [f"- **Fixed by a dependency, not by a commit of {name}:** **{r.package} {r.bad_version}**.",
                    f"- {name} commit `{dev[:10]}` fails with {r.package} {r.good_version} and passes with {r.package} {r.bad_version}. "
                    "Only that package changed between the two replays."]
        return [f"- **Fixed by a dependency, not by a commit of {name}.** Commit `{dev[:10]}` fails with the releases up to {r.why} "
                f"and passes with those up to {r.before}. Between the two, these changed: {', '.join(r.candidates[:15])}"
                f"{' and more' if len(r.candidates) > 15 else ''}."]
    first = _link(project, history.info(r.commit))
    held = f"Every replay used {r.setting or 'the same Python and dependencies'} and the same input. Only the source of {name} changed."
    tag = history.first_release(r.merge or r.commit)
    where = f"First release with the fix: {tag}." if tag else "The fix is not in a release yet."
    if r.status == "found":
        out = [f"- **Fixed by** {first}",
               f"- The input fails on the commit before it (`{r.before[:10]}`) and does not fail on that commit, in "
               f"{1 + bisect.CONFIRM} of {1 + bisect.CONFIRM} replays each. {where}", f"- {held}"]
        if r.merge:
            out.append(f"- It reached the `{project.branch}` branch with {_link(project, history.info(r.merge))}")
        return out
    if r.status == "range":
        return [f"- **Fixed by one of {len(r.candidates)} commits**, the last of which is {first}",
                f"- `{r.before[:10]}` fails and `{r.commit[:10]}` does not. The commits between them cannot be tested: {bisect._plain(r.why)}. {where}",
                *([f"  - {_link(project, history.info(c))}" for c in r.candidates] if len(r.candidates) <= 10 else []), f"- {held}"]
    return [f"- **First commit without the failure:** {first}",
            f"- The commit before it (`{r.before[:10]}`) has a different result on the same input: {bisect._plain(r.why)}. "
            f"So an earlier commit may have fixed part of it. {last}. {where}", f"- {held}"]


def closed_issues(api, project: Project, only: list[int] | None) -> list[tuple[dict, bytes]]:
    """Issues that bio-fuzz closed as fixed and that wait for this search; those in ``only`` in any case."""
    return [(i, data) for i, data in issues.open_issue_inputs(api, project.name, state="closed")
            if i.get("state_reason") == "completed"
            and (i["number"] in only if only else issues.FIND_FIX in i["body"])]


def _signature(issue: dict) -> str:
    """project|target|signature, also of a duplicate, whose marker was taken away."""
    m = issues._DUPLICATE_RE.search(issue.get("body") or "")
    return issues.issue_signature(issue) or (m.group(2) if m else "")


def not_planned_issues(api, project: Project, history: History, dev: str, only: list[int] | None) -> list[tuple[dict, bytes]]:
    """Issues closed as not planned, or as completed by a person, that a later upstream commit may have fixed.

    That is: upstream changed a file that the issue names, or the issue is a duplicate of one that is fixed. A wrong
    result without a traceback names no file, so it is searched only by hand (``only``)."""
    listed = issues._list_issues(api, state="closed")
    fixed = {i["number"] for i in listed if i.get("state_reason") == "completed"}
    changed: dict[str, list[str]] = {}
    out = []
    for issue in listed:
        text = issue.get("body") or ""
        parts, saved = _signature(issue).split("|", 2), issues._INPUT_RE.search(text)
        if issue.get("state_reason") == "completed" and (issues._FIXED_RE.search(text) or issues.FIND_FIX in text):
            continue
        if (only and issue["number"] not in only or not saved
                or len(parts) < 3 or parts[0] != project.name or parts[2].startswith(issues.BEHAVIOR_CHANGE)
                or issues.HARNESS_FIXED_LABEL in issues._label_names(issue)):  # the check was wrong, not the project
            continue
        base = failed_at(issue)
        if base not in changed:
            names = history.git("diff", "--name-only", base, dev, "--", *history.paths, check=False).split() if base else []
            changed[base] = [n.removeprefix("src/") for n in names]
        original = issues._DUPLICATE_RE.search(text)
        if changed[base] and (only or original and int(original.group(1)) in fixed or any(n in text for n in changed[base])):
            out.append((issue, base64.b64decode(saved.group(1))))
    return out


def failed_at(issue: dict) -> str:
    """The latest upstream commit on which the saved input is known to fail.

    With the label ``no-longer-reproduces``, *Last seen* can be about another input, so *First seen* counts."""
    text = issue.get("body") or ""
    m = issues.NOT_FIXED_RE.search(text)
    first = re.search(r"/commit/([0-9a-f]{40})", (issues._FIRST_SEEN_RE.search(text) or [""])[0])
    if m or first and issues.STALE_LABEL in issues._label_names(issue):
        return (m or first).group(1)
    return last_seen(text)[0]


def run(project: Project, api, dev: str, root: Path, python: Path, seconds: float = 5400, only: list[int] | None = None,
        shard: str = "", dry_run: bool = False, log=print) -> dict[int, Fix]:
    """Write *Fixed by* into every issue that waits for it, until the time is up."""
    deadline, done = time.time() + seconds, {}
    history = History(project, root / project.name, python, log=log)
    todo = closed_issues(api, project, only)
    waiting = {i["number"] for i, _ in todo}
    rest = [x for x in not_planned_issues(api, project, history, dev, only) if x[0]["number"] not in waiting]
    not_planned = {i["number"] for i, _ in rest}
    todo += rest
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        todo = [x for x in todo if x[0]["number"] % n == i % n]
    if not todo:
        return done
    log(f"{project.name}: {len(todo)} closed issues to search, {len(todo) - sum(i['number'] in not_planned for i, _ in todo)} of them closed as fixed")
    upstream = history.upstream(dev)
    deps: list[Dependencies] = []

    def make_deps() -> Dependencies:
        if not deps:
            deps.append(Dependencies(history, python, dev, history.root / "deps", log=log))
        return deps[0]

    started_all = time.time()
    for issue, data in todo:
        _, target, signature = _signature(issue).split("|", 2)
        number, started = issue["number"], time.time()
        rejected = number in not_planned
        try:
            if signature.startswith(issues.BEHAVIOR_CHANGE):
                fix, replays = Fix("versions"), 0
            elif target not in project.targets:
                log(f"#{number}: the target {target} is gone")
                continue
            else:
                seen, run_id = last_seen(issue["body"])
                info = _run_info(api, run_id, log)
                until = started_all + seconds / CLOSED_SHARE if rejected and not only else deadline
                judge = FixJudge(history, python, target, signature, data, str(upstream), min(until, deadline))
                fix = find(history, make_deps, judge, dev, failed_at(issue) if rejected else seen,
                           (info.get("created_at") or "")[:10], info.get("head_sha") or "", only_commits=rejected)
                replays = judge.replays
        except bisect.OutOfTime:
            log(f"#{number}: no time left; the next run searches it")
            break
        except Exception as e:  # noqa: BLE001 - one issue must not stop the others
            log(f"#{number}: the search failed: {type(e).__name__}: {e}")
            continue
        done[number] = fix
        if rejected and (fix.cause != "commit" or fix.result.status in ("unstable", "oldest")):
            log(f"#{number}: not closed by the check for fixed issues, and no commit up to {dev[:10]} fixed it")
            issues.mark_not_fixed(api, issue, dev, dry_run=dry_run)
            continue
        if fix.cause == "none":  # fuzzing reopens the issue if it finds the bug again
            log(f"#{number}: the input does not pass at {dev[:10]}: {fix.result.kind} {fix.result.why}")
            continue
        lines = lines_for(project, history, fix, dev)
        log(f"#{number}: {fix.cause} ({replays} replays, {time.time() - started:.0f} s)\n  " + "\n  ".join(lines))
        issues.update_fixed(api, issue, lines, dry_run=dry_run, log=log, complete=rejected)
    return done


def _run_info(api, run_id: str, log) -> dict:
    """The workflow run of the last failure: its day, and bio-fuzz's commit."""
    if not run_id:
        return {}
    try:
        return api("GET", f"actions/runs/{run_id}", None) or {}
    except OSError as e:  # GitHub deletes old runs
        log(f"run {run_id}: {e}")
        return {}
