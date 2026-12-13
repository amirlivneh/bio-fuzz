#!/usr/bin/env python3
"""Append a fuzzing run to the dashboard history and rebuild the site (one page, every project).

    python dashboard/build.py --artifacts artifacts --site site [--repo OWNER/NAME]

``--artifacts`` holds the ``fuzz-<project>-<target>`` artifacts of the fuzz workflow, each with
``stats.json``, ``coverage.json`` and ``coverage-html/``. ``--site`` is the previous site (restored from the Actions cache);
``history.json`` there is the dashboard's only state. With ``--repo`` (and ``GITHUB_TOKEN``), the
open fuzz-finding issues are listed on the page with their priority.

Combined line coverage per project is the union of the lines each target's corpus reaches,
computed from ``coverage.json`` (covered and missed lines per file), so the project's sources are
not needed here.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

MAX_RUNS = 3000
STAT_KEYS = ("execs", "edges", "features", "corpus_files", "corpus_bytes", "lines_covered", "lines_total",
             "line_pct", "restarts", "wall_seconds", "upstream_commit")


def load_projects_meta(root: Path) -> dict:
    import yaml

    meta = {}
    for p in sorted(root.glob("*/project.yaml")):
        m = yaml.safe_load(p.read_text()) or {}
        meta[m.get("name", p.parent.name)] = {"display_name": m.get("display_name", p.parent.name),
                                             "repo": m.get("repo", ""), "description": m.get("description", "")}
    return meta


def collect(artifacts: Path, site: Path) -> dict:
    projects: dict[str, dict] = {}
    union: dict[str, dict[str, tuple[set, set]]] = {}
    for stats_path in sorted(artifacts.glob("*/stats.json")):
        d = stats_path.parent
        s = json.loads(stats_path.read_text())
        proj, target = s["project"], s["target"]
        p = projects.setdefault(proj, {"targets": {}, "commit": s.get("upstream_commit", "")})
        p["targets"][target] = {k: s.get(k) for k in STAT_KEYS} | {
            "findings": [{k: f.get(k) for k in ("signature", "kind", "priority", "hits", "suppressed")}
                         for f in s.get("findings", [])]}
        cov = d / "coverage.json"
        if cov.exists():
            files = union.setdefault(proj, {})
            for fname, info in json.loads(cov.read_text())["files"].items():
                ex, miss = files.setdefault(fname, (set(), set()))
                ex.update(info["executed"])
                miss.update(info["missing"])
        html = d / "coverage-html"
        if html.exists():
            dest = site / "coverage" / proj / target
            shutil.rmtree(dest, ignore_errors=True)
            shutil.copytree(html, dest)
            p["targets"][target]["coverage_report"] = f"coverage/{proj}/{target}/index.html"
    for proj, files in union.items():
        covered = sum(len(ex) for ex, _ in files.values())
        total = sum(len(ex | miss) for ex, miss in files.values())
        projects[proj]["overall"] = {"lines_covered": covered, "lines_total": total,
                                     "line_pct": round(100.0 * covered / total, 3) if total else 0.0}
    return projects


def open_issues(repo: str) -> list[dict]:
    from biofuzz import issues as iss

    token = iss.token_from_env()
    if not repo or not token:
        return []
    api = iss.github_api(repo, token, os.environ.get("GITHUB_API_URL", "https://api.github.com"))
    out = []
    for i in iss._list_issues(api, state="open"):
        labels = [lbl["name"] if isinstance(lbl, dict) else lbl for lbl in i.get("labels", [])]
        prio = next((lbl.split(": ", 1)[1] for lbl in labels if lbl.startswith("priority: ")), "")
        proj = next((lbl.split(": ", 1)[1] for lbl in labels if lbl.startswith("project: ")), "")
        if not proj:
            m = re.match(r"\[([^/\]]+)", i.get("title", ""))
            proj = m.group(1) if m else ""
        out.append({"number": i["number"], "title": i["title"], "url": i["html_url"], "priority": prio,
                    "project": proj, "created": i.get("created_at", ""),
                    "stale": iss.STALE_LABEL in labels})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, required=True)
    ap.add_argument("--site", type=Path, required=True)
    ap.add_argument("--repo", default="")
    ap.add_argument("--projects", type=Path, default=HERE.parent / "projects")
    args = ap.parse_args()
    site = args.site
    site.mkdir(parents=True, exist_ok=True)

    projects = collect(args.artifacts, site)
    issues = open_issues(args.repo)
    meta = load_projects_meta(args.projects)
    for name, p in projects.items():
        p.update(meta.get(name, {}))
        mine = [i for i in issues if i["project"] == name]
        p["open_issues"] = {pr: sum(1 for i in mine if i["priority"] == pr) for pr in ("high", "mid", "low")}
        p["open_issues"]["total"] = len(mine)
    server, repo, run_id = (os.environ.get(k) for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"))
    if projects:
        record = {
            "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "run_url": f"{server}/{repo}/actions/runs/{run_id}" if run_id else None,
            "fuzz_commit": os.environ.get("GITHUB_SHA", ""),
            "projects": projects,
        }
        hist_path = site / "history.json"
        history = json.loads(hist_path.read_text()) if hist_path.exists() else []
        history.append(record)
        hist_path.write_text(json.dumps(history[-MAX_RUNS:], separators=(",", ":")))
    (site / "meta.json").write_text(json.dumps({"projects": meta, "issues": issues, "repo": args.repo,
                                                "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
                                               indent=1))
    shutil.copy(HERE / "index.html", site / "index.html")
    (site / ".nojekyll").touch()
    summary = ["| Project | Line coverage | Open issues (high / mid / low) |", "|---|---|---|"]
    for name, p in sorted(projects.items()):
        o, oi = p.get("overall", {}), p["open_issues"]
        summary.append(f"| {p.get('display_name', name)} | {o.get('line_pct', 0):.1f}% ({o.get('lines_covered', 0)}/"
                       f"{o.get('lines_total', 0)}) | {oi['high']} / {oi['mid']} / {oi['low']} |")
    Path("dashboard-summary.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
