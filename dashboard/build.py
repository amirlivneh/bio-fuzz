#!/usr/bin/env python3
"""Append a fuzzing run to the dashboard history and rebuild the site (one page, every project).

    python dashboard/build.py --artifacts artifacts --site site [--repo OWNER/NAME]

``--artifacts`` holds the ``fuzz-<project>-<target>`` artifacts of the fuzz workflow, each with
``stats.json``, ``coverage.json`` and ``coverage-html/``. ``--site`` is the previous site (restored from the Actions cache);
``history.json`` there is the dashboard's only state. With ``--repo`` (and ``GITHUB_TOKEN``), the
open fuzz-finding issues are counted per project on the page, by priority.

Combined line coverage per project is the union of the lines each target's corpus reaches,
computed from ``coverage.json`` (covered and missed lines per file), so the project's sources are
not needed here. Lines that run merely because the package is imported (``import`` in
``coverage.json``) are counted apart: "reached by fuzzing" is the share of the remaining lines
that some target's corpus executes. ``gaps.json`` lists each project's files with the most lines
no target reaches, which is where the next harness should go.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

MAX_RUNS = 3000
STAT_KEYS = ("execs", "edges", "features", "corpus_files", "corpus_bytes", "lines_covered", "lines_total",
             "line_pct", "lines_import", "lines_fuzzed", "lines_reachable", "reach_pct", "restarts", "wall_seconds",
             "seconds", "workers", "stopped_on_plateau", "unreproduced", "rss_growth_mb", "upstream_commit")
GAP_FILES = 25
COMPACTED = "compacted"  # empty file in a report whose pages are compact already
MAX_SITE_BYTES = 10 * 10**9  # GitHub Pages refuses to deploy a larger site (size before compression)


def load_projects_meta(root: Path) -> dict:
    import yaml

    meta = {}
    for p in sorted(root.glob("*/project.yaml")):
        m = yaml.safe_load(p.read_text()) or {}
        meta[m.get("name", p.parent.name)] = {"display_name": m.get("display_name", p.parent.name),
                                             "repo": m.get("repo", ""), "description": m.get("description", "")}
    return meta


def remember_tests(artifacts: Path, site: Path) -> None:
    """Add this run to ``tests.json``: what all runs of each target did, for "How it was found" in issues."""
    from biofuzz import search

    path, history = site / "tests.json", site / "history.json"
    if path.exists():
        tests = json.loads(path.read_text())
    else:
        tests = search.from_history(json.loads(history.read_text()) if history.exists() else [])
    for stats_path in sorted(artifacts.glob("*/stats.json")):
        stats = json.loads(stats_path.read_text())
        search.remember(tests, stats, stats.get("time", ""))
    path.write_text(json.dumps(tests, separators=(",", ":")))


def compact_page(html: str) -> str:
    """The same coverage.py page without the markup that changes nothing on the screen (about a third of it)."""
    html = re.sub(r'<span class="(?:nam|op|num)">([^<]*)</span>', r"\1", html)  # classes without a style
    html = html.replace('<span class="r"></span></p>', "</p>")  # the empty right column
    html = re.sub(r"(?<=[^>])&nbsp;</span></p>|(?<=</span>)&nbsp;</span></p>", "</span></p>", html)
    return re.sub(r"\n {4,}(?=<p )", "\n", html)


def compact_report(report: Path) -> None:
    for page in report.glob("*.html"):
        how = {"encoding": "utf-8", "errors": "surrogateescape"}  # C++ sources can hold other bytes
        page.write_text(compact_page(page.read_text(**how)), **how)
    (report / COMPACTED).touch()


def compact_reports(site: Path) -> None:
    """Compact the reports of this run, and those of earlier runs that are not compact yet."""
    reports = [d for d in sorted(site.glob("coverage/*/*")) if d.is_dir() and not (d / COMPACTED).exists()]
    with ProcessPoolExecutor() as pool:
        list(pool.map(compact_report, reports))
    size = sum(f.stat().st_size for f in site.rglob("*") if f.is_file())
    print(f"site: {size / 1e9:.1f} GB, {len(reports)} reports compacted", file=sys.stderr)
    if size > 0.85 * MAX_SITE_BYTES:
        print(f"::warning::The dashboard has {size / 1e9:.1f} GB. GitHub Pages refuses more than 10 GB.", file=sys.stderr)


def collect(artifacts: Path, site: Path) -> dict:
    projects: dict[str, dict] = {}
    union: dict[str, dict[str, tuple[set, set, set]]] = {}
    gaps: dict[str, list] = {}
    for stats_path in sorted(artifacts.glob("*/stats.json")):
        d = stats_path.parent
        s = json.loads(stats_path.read_text())
        proj, target = s["project"], s["target"]
        p = projects.setdefault(proj, {"targets": {}, "commit": s.get("upstream_commit", "")})
        p["targets"][target] = {k: s.get(k) for k in STAT_KEYS} | {
            "findings": [{k: f.get(k) for k in ("signature", "kind", "hits", "suppressed")}
                         for f in s.get("findings", [])]}
        cov = d / "coverage.json"
        if cov.exists():
            files = union.setdefault(proj, {})
            for fname, info in json.loads(cov.read_text())["files"].items():
                ex, miss, fz = files.setdefault(fname, (set(), set(), set()))
                ex.update(info["executed"])
                miss.update(info["missing"])
                # without a baseline (older artifacts) nothing can be told apart from import lines
                fz.update(set(info["executed"]) - set(info["import"]) if "import" in info else ())
        html = d / "coverage-html"
        if html.exists():
            dest = site / "coverage" / proj / target
            shutil.rmtree(dest, ignore_errors=True)
            shutil.copytree(html, dest)
            p["targets"][target]["coverage_report"] = f"coverage/{proj}/{target}/index.html"
    for proj, files in union.items():
        covered = sum(len(ex) for ex, _, _ in files.values())
        total = sum(len(ex | miss) for ex, miss, _ in files.values())
        fuzzed = sum(len(fz) for _, _, fz in files.values())
        reachable = total - (covered - fuzzed)
        projects[proj]["overall"] = {"lines_covered": covered, "lines_total": total,
                                     "line_pct": round(100.0 * covered / total, 3) if total else 0.0}
        if fuzzed:
            projects[proj]["overall"] |= {"lines_fuzzed": fuzzed, "lines_reachable": reachable,
                                          "reach_pct": round(100.0 * fuzzed / reachable, 3) if reachable else 0.0}
        rows = [{"file": f, "unreached": len(miss - ex), "reached": len(fz), "total": len(ex | miss)}
                for f, (ex, miss, fz) in files.items()]
        gaps[proj] = sorted(rows, key=lambda r: -r["unreached"])[:GAP_FILES]
    if gaps:
        old = json.loads((site / "gaps.json").read_text()) if (site / "gaps.json").exists() else {}
        (site / "gaps.json").write_text(json.dumps(old | gaps, separators=(",", ":")))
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
                    "stale": iss.STALE_LABEL in labels,
                    "triage": next((lbl.split(": ", 1)[1] for lbl in labels if lbl.startswith("triage: ")), ""),
                    "tags": [lbl for lbl in labels if lbl in iss.EVIDENCE_LABELS]})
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

    remember_tests(args.artifacts, site)  # before this run joins history.json
    projects = collect(args.artifacts, site)
    compact_reports(site)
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
    hist_path = site / "history.json"
    if hist_path.exists():  # a project removed from projects/ leaves the page, including its past runs
        history = json.loads(hist_path.read_text())
        kept = [r | {"projects": {k: v for k, v in r["projects"].items() if k in meta}} for r in history]
        kept = [r for r in kept if r["projects"]]
        if kept != history:
            hist_path.write_text(json.dumps(kept, separators=(",", ":")))
    (site / "meta.json").write_text(json.dumps({"projects": meta, "issues": issues, "repo": args.repo,
                                                "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
                                               indent=1))
    shutil.copy(HERE / "index.html", site / "index.html")
    (site / ".nojekyll").touch()
    summary = ["| Project | Reached by fuzzing | Including import-time lines | Open issues (high / mid / low) |",
               "|---|---|---|---|"]
    for name, p in sorted(projects.items()):
        o, oi = p.get("overall", {}), p["open_issues"]
        summary.append(f"| {p.get('display_name', name)} | {o.get('reach_pct', 0):.1f}% ({o.get('lines_fuzzed', 0)}/"
                       f"{o.get('lines_reachable', 0)}) | {o.get('line_pct', 0):.1f}% ({o.get('lines_covered', 0)}/"
                       f"{o.get('lines_total', 0)}) | {oi['high']} / {oi['mid']} / {oi['low']} |")
    Path("dashboard-summary.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
