"""biofuzz command line. Run ``biofuzz -h``."""

from __future__ import annotations

import argparse
import base64
import collections
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import bisect, campaign, issues, readiness
from .project import all_projects, load_project


def _environment(project) -> dict:
    env = {"Python": platform.python_version(), "OS": f"{platform.system()} {platform.machine()}"}
    for dist in [project.packages[0], "torch", "numpy", "rdkit"]:
        try:
            env[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            pass
    return env


def _resolve(repo: str, branch: str) -> str:
    out = subprocess.run(["git", "ls-remote", repo, f"refs/heads/{branch}"], capture_output=True, text=True, check=True)
    return out.stdout.split()[0] if out.stdout.strip() else ""


def cmd_list(a) -> int:
    for p in all_projects(a.root):
        print(f"{p.name}: {', '.join(p.targets)}")
    return 0


def cmd_show(a) -> int:
    print(json.dumps(load_project(a.project).meta(a.commit), indent=2))
    return 0


def cmd_matrix(a) -> int:
    include = []
    for p in all_projects(a.root):
        if a.project and p.name not in a.project:
            continue
        commit = _resolve(p.repo, p.branch) if a.resolve else ""
        include += [(p, {"project": p.name, "target": t, "commit": commit, "python": p.python}) for t in p.targets]
    limit = campaign.idle_limit(len(include), a.runners)
    print(f"{len(include)} targets on {a.runners} runners: a target stops after {limit} s without new coverage",
          file=sys.stderr)
    if limit == campaign.MIN_IDLE_SECONDS:
        print("::warning::The idle limit is at its minimum. With more targets, a full run takes longer than planned.",
              file=sys.stderr)
    include = [{**job, "idle_seconds": campaign.target_idle_limit(p, job["target"], limit)} for p, job in include]
    print(json.dumps({"include": include}))
    return 0


def shard(targets: list[str], spec: str) -> list[str]:
    """Targets of shard "I/N": every Nth target, starting at the Ith (1-based)."""
    if not spec:
        return list(targets)
    i, n = (int(x) for x in spec.split("/"))
    if not 1 <= i <= n:
        raise SystemExit(f"bad --shard {spec!r}: expected I/N with 1 <= I <= N")
    return list(targets)[i - 1::n]


def cmd_run(a) -> int:
    project = load_project(a.project)
    every = a.target or project.targets
    targets = shard(every, a.shard)
    seconds = a.seconds
    if a.total_seconds:  # over all shards together, so that more shards do not mean more fuzzing time
        seconds = max(30, a.total_seconds // len(every))
    worst = 0
    for t in targets:
        print(f"=== {project.name}/{t}: fuzzing for {seconds}s", flush=True)
        try:
            stats = campaign.run_target(project, t, seconds, Path(a.corpus), Path(a.out), a.upstream_commit,
                                        coverage=not a.no_coverage, workers=a.workers or None,
                                        plateau=a.plateau if a.plateau >= 0 else None)
        except campaign.HarnessError as e:
            print(f"::error title=Harness error ({project.name}/{t})::{str(e).splitlines()[0]}")
            print(e)
            worst = 2
            continue
        out = Path(a.out) / project.name / t
        found = [json.loads(p.read_text()) for p in sorted((out / "findings").glob("finding-*.json"))]
        for f in found:
            k = project.suppressed(t, f["signature"])
            if k:
                f["suppressed"] = {"reason": k.reason, "link": k.link}
        report = {
            "project": project.name,
            "display_name": project.display_name or project.name,
            "repo": project.repo,
            "upstream_commit": a.upstream_commit,
            "environment": _environment(project),
            "targets": [{"target": t, "stats": stats, "findings": found}],
        }
        (out / "report.json").write_text(json.dumps(report, indent=1))
        print(json.dumps({k: v for k, v in stats.items() if k != "findings"}, indent=1))
        for f in found:
            tag = "suppressed" if f.get("suppressed") else f["priority"]
            print(f"  finding [{tag}] {f['signature']} ({f.get('hits', 1)} hits)")
    return worst


def cmd_reproduce(a) -> int:
    project = load_project(a.project)
    env = campaign._env(project, a.target, None)
    if a.hang_seconds:
        env["BIOFUZZ_HANG_SECONDS"] = str(a.hang_seconds)
    cmd = [sys.executable, "-X", "faulthandler", str(project.harness(a.target)), "--reproduce", a.input]
    return subprocess.run(cmd, env=env).returncode


def _api(a):
    token = issues.token_from_env()
    if not token and not a.dry_run:
        raise SystemExit("set GITHUB_TOKEN (or GH_TOKEN), or pass --dry-run")
    return issues.github_api(a.repo, token, os.environ.get("GITHUB_API_URL", "https://api.github.com"))


def cmd_file_issues(a) -> int:
    api = _api(a)
    summary = {}
    for path in a.reports:
        report = json.loads(Path(path).read_text())
        if a.pr_number:
            for t in report.get("targets", []):
                for f in t.get("findings", []):
                    f["pr"] = {"number": a.pr_number, "url": a.pr_url}
        done = issues.file_issues(report, api, run_url=a.run_url, dry_run=a.dry_run, only_new=a.only_new)
        for status, items in done.items():
            summary.setdefault(status, []).extend(items)
        Path(path).with_name("issues.json").write_text(json.dumps(done, indent=1))
    print(json.dumps({k: len(v) for k, v in summary.items()}))
    return 0


def cmd_verify_issues(a) -> int:
    """Replay the saved input of every open issue at the current upstream commit."""
    project = load_project(a.project)
    api = _api(a)
    where = f"{project.name} commit {a.upstream_commit[:10] or '(unknown)'}" + (f" ([run]({a.run_url}))" if a.run_url else "")
    seen: dict[str, dict] = {}  # signature -> the oldest open issue that has it
    for issue, data in sorted(issues.open_issue_inputs(api, project.name, a.target), key=lambda x: x[0]["number"]):
        target = issues._MARKER_RE.search(issue["body"]).group(1).split("|")[1]
        if target not in project.targets:
            continue
        if issues.issue_signature(issue).split("|", 2)[-1].startswith(issues.BEHAVIOR_CHANGE):
            # One version alone cannot show a difference between two: readiness.check_issues compares them.
            print(f"#{issue['number']} {issue['title']}: left to the readiness job")
            continue
        unit = int(project.option(target, "timeout", 25))
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as fh:
            fh.write(data)
        env = campaign._env(project, target, None)
        env["BIOFUZZ_HANG_SECONDS"] = str(unit)
        env["BIOFUZZ_REPLAY_SCALE"] = "0.25"  # below the filing line (0.5), see harness.replay_scale
        finding = None
        try:
            res = subprocess.run([sys.executable, str(project.harness(target)), "--finding", fh.name], env=env,
                                 capture_output=True, text=True, errors="replace", timeout=unit * 3 + 60)
            rc = res.returncode
            if rc == 1:
                try:  # the JSON record is the last thing printed; the project may print before it
                    finding = json.loads(res.stdout[res.stdout.rindex("\n{\n") + 1:] if "\n{\n" in res.stdout
                                         else res.stdout)
                except ValueError:
                    finding = None
                if not finding:  # a hang stopped by the wall-clock watchdog prints stack samples instead
                    pick = campaign.hang_pick(project, res.stderr)
                    if pick:
                        finding = {"kind": "hang", "signature": f"hang in {pick}"}
        except subprocess.TimeoutExpired:
            rc = -1
        os.unlink(fh.name)
        if finding:
            finding["target"] = target
            issues.resign(api, issue, project.name, finding, dry_run=a.dry_run)
        sig = issues.issue_signature(issue)
        if rc != 0 and sig in seen:  # two issues now name the same bug: keep the older one
            issues.close_duplicate(api, issue, seen[sig], dry_run=a.dry_run)
            print(f"#{issue['number']} {issue['title']}: duplicate of #{seen[sig]['number']}")
            continue
        seen.setdefault(sig, issue)
        state = issues.mark_reproduction(api, issue, rc != 0, where, dry_run=a.dry_run)
        print(f"#{issue['number']} {issue['title']}: {state}")
    return 0


def cmd_summary(a) -> int:
    """Markdown summary of one or more report.json files (for the job summary)."""
    rows, details = [], []
    for path in a.reports:
        p = Path(path)
        report = json.loads(p.read_text())
        statuses = {}
        ij = p.with_name("issues.json")
        if ij.exists():
            for status, items in json.loads(ij.read_text()).items():
                for sig, url in items:
                    statuses[sig] = (status, url)
        for t in report["targets"]:
            s = t["stats"]
            how = f"{s.get('wall_seconds', 0) / 60:.0f} min x {s.get('workers', 1)}" + (
                ", stopped: no new coverage" if s.get("stopped_on_plateau") else "")
            noise = ", ".join(f"{n} {k} (passes alone)" for k, n in (s.get("unreproduced") or {}).items())
            rows.append(f"| {report['project']} | {t['target']} | {s.get('execs', 0):,} | {how} | {s.get('corpus_files', 0)} | "
                        f"{s.get('reach_pct', 0):.1f}% ({s.get('lines_fuzzed', 0)}/{s.get('lines_reachable', 0)}) | "
                        f"{s.get('line_pct', 0):.1f}% | {len(t['findings'])} | {noise} |")
            for f in t["findings"]:
                sig = issues.signature(report["project"], f)
                status, url = statuses.get(sig, ("suppressed" if f.get("suppressed") else "not filed", ""))
                link = f" [issue]({url})" if url else ""
                details.append(f"- **{status}** [{f['priority']}] {issues.title(report['project'], f)}{link}")
    print("| Project | Target | Execs | Fuzzed for | Corpus | Reached by fuzzing | With import lines | Findings | Not findings |"
          "\n|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))
    if details:
        print("\n**Findings** (known findings never stop fuzzing; only new ones open issues)\n")
        print("\n".join(details))
    return 0


def _unpack_corpora(artifacts: Path, dest: Path) -> None:
    """Corpora travel in the fuzz artifacts as ``<artifact>/corpus.tar.gz`` (never committed)."""
    import tarfile

    for tar in sorted(artifacts.glob("*/corpus.tar.gz")):
        stats = tar.with_name("stats.json")
        if not stats.exists():
            continue
        s = json.loads(stats.read_text())
        out = dest / s["project"] / s["target"]
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar) as fh:
            fh.extractall(out, filter="data")


def cmd_readiness(a) -> int:
    """Releases affected, regression range and related upstream issues for every open issue; then
    the regression oracle (latest release against the development branch on each corpus)."""
    project = load_project(a.project)
    dev = a.upstream_commit or _resolve(project.repo, project.branch)
    tags = readiness.release_tags(project.repo, a.releases)
    print(f"{project.name}: development branch {dev[:10]}, releases {tags or 'none found'}", flush=True)
    envs = {}
    for ref in [*tags, dev]:
        python = readiness.build_env(project, ref, Path(a.envs) / project.name)
        if python is not None:
            envs[ref] = python
    tags = [t for t in tags if t in envs]
    if not a.no_issues:
        api = _api(a)
        n = readiness.check_issues(project, api, envs, dev, tags, dry_run=a.dry_run,
                                   run_url=os.environ.get("RUN_URL", ""))
        print(f"{n} open issues checked against {len(tags)} releases")
    corpora = Path(a.corpora)
    if a.artifacts:
        _unpack_corpora(Path(a.artifacts), corpora)
    if tags and dev in envs:
        report = readiness.regression_report(project, envs, dev, tags[-1], corpora, seconds=a.seconds)
        out = Path(a.out) / project.name / "regression"
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(report, indent=1))
        print(f"wrote {out / 'report.json'}")
    return 0


def cmd_bisect(a) -> int:
    """The upstream commit that introduced each open issue's bug, written into the issue."""
    project = load_project(a.project)
    dev = a.upstream_commit or _resolve(project.repo, project.branch)
    print(f"{project.name}: development branch {dev[:10]}", flush=True)
    done = bisect.run(project, _api(a), dev, Path(a.work), Path(sys.executable), seconds=a.seconds, jobs=a.jobs,
                      only=a.issue, shard=a.shard, again=a.again, dry_run=a.dry_run)
    counts = collections.Counter(r.status for r in done.values())
    print(f"{project.name}: {len(done)} issues searched: {dict(counts)}")
    return 0


def _merge_commit(api, number: int, tries: int = 5, wait: float = 3.0) -> str | None:
    """GitHub's test merge of a pull request into its base branch, or None if there is none.

    GitHub computes the merge in the background after the first request; until then ``mergeable``
    is null."""
    for attempt in range(tries):
        if attempt:
            time.sleep(wait)
        pr = api("GET", f"pulls/{number}", None) or {}
        if pr.get("mergeable") is not None:
            return pr.get("merge_commit_sha") if pr["mergeable"] else None
    return None


def pick_pulls(project, api, count: int, wait: float = 3.0) -> list[dict]:
    """Open upstream pull requests worth fuzzing: recently updated, not drafts, changing Python files
    of the packages under test, and merging cleanly into the development branch.

    The merged code is fuzzed, not the head of the pull request. The harnesses use the API of the
    development branch, which a branch that started years ago does not have."""
    pulls = api("GET", f"pulls?state=open&base={project.branch}&sort=updated&direction=desc&per_page=30", None) or []
    picked = []
    for pr in pulls:
        if len(picked) >= count:
            break
        if pr.get("draft"):
            continue
        try:
            files = api("GET", f"pulls/{pr['number']}/files?per_page=100", None) or []
            if not any(f["filename"].endswith(".py") and f["filename"].split("/")[0] in project.packages for f in files):
                continue
            commit = _merge_commit(api, pr["number"], wait=wait)
        except Exception as e:  # noqa: BLE001
            print(f"{project.name}: skipped pull request {pr['number']}: {e}", file=sys.stderr)
            continue
        if not commit:
            print(f"{project.name}: skipped pull request {pr['number']}: GitHub has no clean merge into "
                  f"{project.branch}", file=sys.stderr)
            continue
        picked.append({"project": project.name, "pr": pr["number"], "commit": commit, "url": pr["html_url"],
                       "python": project.python})
    return picked


# One job of the pull-request workflow fuzzes at most this many targets. Each target costs two to four
# minutes besides its fuzzing time (start, corpus, merge), and the job limit is two hours.
PR_JOB_TARGETS = 15


def split_jobs(job: dict, targets: int, per_job: int = PR_JOB_TARGETS) -> list[dict]:
    """``job`` once per shard, so that no job has more than ``per_job`` targets.

    ``shard`` is for ``biofuzz run --shard``; ``part`` is its number, for artifact names."""
    n = max(1, -(-targets // per_job))
    return [{**job, "shard": f"{i}/{n}", "part": i} for i in range(1, n + 1)]


def cmd_prs(a) -> int:
    """GitHub Actions matrix of open upstream pull requests worth fuzzing (see ``pick_pulls``)."""
    include = []
    token = issues.token_from_env()
    for p in all_projects(a.root):
        if a.project and p.name not in a.project:
            continue
        m = __import__("re").match(r"https://github\.com/([^/]+/[^/.]+)", p.repo)
        if not m:
            continue
        api = issues.github_api(m.group(1), token, os.environ.get("GITHUB_API_URL", "https://api.github.com"))
        try:
            for job in pick_pulls(p, api, a.max):
                include += split_jobs(job, len(p.targets))
        except Exception as e:  # noqa: BLE001
            print(f"{p.name}: could not list pull requests: {e}", file=sys.stderr)
    print(json.dumps({"include": include}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="biofuzz", description="Continuous fuzzing for life-science software")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("list", help="list projects and targets")
    s.add_argument("--root", default="projects")
    s.set_defaults(fn=cmd_list)

    s = sub.add_parser("show", help="print a project's metadata as JSON (install commands with --commit filled in)")
    s.add_argument("project")
    s.add_argument("--commit", default="")
    s.set_defaults(fn=cmd_show)

    s = sub.add_parser("matrix", help="GitHub Actions matrix of (project, target)")
    s.add_argument("--root", default="projects")
    s.add_argument("--project", action="append")
    s.add_argument("--resolve", action="store_true", help="resolve each project's branch to a commit")
    s.add_argument("--runners", type=int, default=16, help="jobs that run at once; sets idle_seconds with the number of targets")
    s.set_defaults(fn=cmd_matrix)

    s = sub.add_parser("run", help="fuzz targets of a project")
    s.add_argument("project")
    s.add_argument("--target", action="append")
    s.add_argument("--seconds", type=int, default=60, help="per target")
    s.add_argument("--total-seconds", type=int, default=0, help="split over the targets of all shards (overrides --seconds)")
    s.add_argument("--shard", default="", help="I/N: run only every Nth target, starting at the Ith")
    s.add_argument("--corpus", default="corpus")
    s.add_argument("--out", default="out")
    s.add_argument("--upstream-commit", default="")
    s.add_argument("--no-coverage", action="store_true")
    s.add_argument("--workers", type=int, default=0, help="libFuzzer processes per target (default: one per CPU)")
    s.add_argument("--plateau", type=int, default=-1,
                   help="stop a target after this many seconds without new coverage (0 = never; default: project setting)")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("reproduce", help="run one input and explain the failure")
    s.add_argument("project")
    s.add_argument("target")
    s.add_argument("input")
    s.add_argument("--hang-seconds", type=int, default=0)
    s.set_defaults(fn=cmd_reproduce)

    s = sub.add_parser("file-issues", help="open/update GitHub issues for findings")
    s.add_argument("reports", nargs="+", help="report.json files written by `biofuzz run`")
    s.add_argument("--repo", required=True)
    s.add_argument("--run-url", default="")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--only-new", action="store_true", help="do not touch issues that already exist")
    s.add_argument("--pr-number", type=int, default=0, help="the findings come from fuzzing this upstream pull request")
    s.add_argument("--pr-url", default="")
    s.set_defaults(fn=cmd_file_issues)

    s = sub.add_parser("readiness", help="releases affected, regression range, related upstream issues; regression oracle")
    s.add_argument("project")
    s.add_argument("--repo", required=True)
    s.add_argument("--upstream-commit", default="")
    s.add_argument("--releases", type=int, default=3, help="how many recent minor releases to test")
    s.add_argument("--envs", default="envs", help="where the per-version environments are built")
    s.add_argument("--corpora", default="corpus")
    s.add_argument("--artifacts", default="", help="fuzz artifacts holding corpus.tar.gz files")
    s.add_argument("--out", default="out")
    s.add_argument("--seconds", type=int, default=600, help="time limit per target and version for the regression oracle")
    s.add_argument("--no-issues", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_readiness)

    s = sub.add_parser("bisect", help="find the upstream commit that introduced each open issue's bug")
    s.add_argument("project")
    s.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""), help="OWNER/NAME of the issue tracker")
    s.add_argument("--upstream-commit", default="", help="development-branch commit (default: the newest)")
    s.add_argument("--issue", type=int, action="append", help="only this issue (repeatable; default: all without a result)")
    s.add_argument("--shard", default="", help="I/N: only every Nth issue, for a search split over N jobs")
    s.add_argument("--again", action="store_true", help="search again for issues that have a result")
    s.add_argument("--seconds", type=float, default=5400, help="stop after this long; the next run continues")
    s.add_argument("--jobs", type=int, default=2, help="issues searched at the same time")
    s.add_argument("--work", default="out/bisect", help="where the project's history and environments are kept")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_bisect)

    s = sub.add_parser("prs", help="GitHub Actions matrix of open upstream pull requests to fuzz")
    s.add_argument("--root", default="projects")
    s.add_argument("--project", action="append")
    s.add_argument("--max", type=int, default=2, help="pull requests per project")
    s.set_defaults(fn=cmd_prs)

    s = sub.add_parser("verify-issues", help="replay open issues' inputs; flag the ones that stopped failing")
    s.add_argument("project")
    s.add_argument("--target")
    s.add_argument("--repo", required=True)
    s.add_argument("--upstream-commit", default="")
    s.add_argument("--run-url", default="")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_verify_issues)

    s = sub.add_parser("summary", help="markdown summary of report.json files")
    s.add_argument("reports", nargs="+")
    s.set_defaults(fn=cmd_summary)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
