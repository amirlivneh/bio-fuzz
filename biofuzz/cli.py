"""biofuzz command line. Run ``biofuzz -h``."""

from __future__ import annotations

import argparse
import base64
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from . import campaign, issues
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
        include += [{"project": p.name, "target": t, "commit": commit} for t in p.targets]
    print(json.dumps({"include": include}))
    return 0


def cmd_run(a) -> int:
    project = load_project(a.project)
    targets = a.target or project.targets
    seconds = a.seconds
    if a.total_seconds:
        seconds = max(30, a.total_seconds // len(targets))
    worst = 0
    for t in targets:
        print(f"=== {project.name}/{t}: fuzzing for {seconds}s", flush=True)
        try:
            stats = campaign.run_target(project, t, seconds, Path(a.corpus), Path(a.out), a.upstream_commit,
                                        coverage=not a.no_coverage)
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
        done = issues.file_issues(report, api, run_url=a.run_url, dry_run=a.dry_run)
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
    for issue, data in issues.open_issue_inputs(api, project.name, a.target):
        target = issues._MARKER_RE.search(issue["body"]).group(1).split("|")[1]
        if target not in project.targets:
            continue
        unit = int(project.option(target, "timeout", 25))
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as fh:
            fh.write(data)
        env = campaign._env(project, target, None)
        env["BIOFUZZ_HANG_SECONDS"] = str(unit)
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
        except subprocess.TimeoutExpired:
            rc = -1
        os.unlink(fh.name)
        if finding:
            finding["target"] = target
            issues.resign(api, issue, project.name, finding, dry_run=a.dry_run)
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
            rows.append(f"| {report['project']} | {t['target']} | {s.get('execs', 0):,} | {s.get('corpus_files', 0)} | "
                        f"{s.get('line_pct', 0):.1f}% ({s.get('lines_covered', 0)}/{s.get('lines_total', 0)}) | "
                        f"{len(t['findings'])} |")
            for f in t["findings"]:
                sig = issues.signature(report["project"], f)
                status, url = statuses.get(sig, ("suppressed" if f.get("suppressed") else "not filed", ""))
                link = f" [issue]({url})" if url else ""
                details.append(f"- **{status}** [{f['priority']}] {issues.title(report['project'], f)}{link}")
    print("| Project | Target | Execs | Corpus | Line coverage | Findings |\n|---|---|---|---|---|---|")
    print("\n".join(rows))
    if details:
        print("\n**Findings** (known findings never stop fuzzing; only new ones open issues)\n")
        print("\n".join(details))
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
    s.set_defaults(fn=cmd_matrix)

    s = sub.add_parser("run", help="fuzz targets of a project")
    s.add_argument("project")
    s.add_argument("--target", action="append")
    s.add_argument("--seconds", type=int, default=60, help="per target")
    s.add_argument("--total-seconds", type=int, default=0, help="split over the targets (overrides --seconds)")
    s.add_argument("--corpus", default="corpus")
    s.add_argument("--out", default="out")
    s.add_argument("--upstream-commit", default="")
    s.add_argument("--no-coverage", action="store_true")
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
    s.set_defaults(fn=cmd_file_issues)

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
