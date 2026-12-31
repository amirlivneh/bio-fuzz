"""How long each fuzzing job took last time, so that a run can start the slowest targets first.

A few targets take hours and most take ten minutes. A slow target that starts late runs on after all
others have ended, and the next batch of targets waits for it.
"""

from __future__ import annotations

import datetime as dt
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from .issues import Api

JOB_NAME = re.compile(r"(?:^|/ )fuzz ([^\s/]+/[^\s/]+)$")  # "Batch 0 / fuzz monai/parts"
MAX_RUNS = 40  # runs to read at most, so that a target without any job does not cost the whole history
AT_ONCE = 8  # runs read at the same time: one page of jobs can take GitHub a few seconds
PAGE = 100


def _seconds(job: dict) -> float:
    started, completed = (dt.datetime.fromisoformat(job[k].replace("Z", "+00:00")) for k in ("started_at", "completed_at"))
    return (completed - started).total_seconds()


def _jobs(api: Api, run: int) -> list[dict]:
    jobs: list[dict] = []
    while True:
        page = api("GET", f"actions/runs/{run}/jobs?per_page={PAGE}&page={len(jobs) // PAGE + 1}")["jobs"]
        jobs += page
        if len(page) < PAGE:
            return jobs


def latest(api: Api, targets: set[str], workflow: str = "fuzz.yml") -> dict[str, float]:
    """Seconds of the newest finished job of each target ("project/target").

    Runs of one project and runs that were cancelled know only some targets, so older runs fill in the rest.
    When GitHub does not answer, the times read so far are returned: the order only saves time.
    """
    times: dict[str, float] = {}
    try:
        runs = api("GET", f"actions/workflows/{workflow}/runs?status=completed&per_page={MAX_RUNS}")["workflow_runs"]
        with ThreadPoolExecutor(AT_ONCE) as pool:
            for i in range(0, len(runs), AT_ONCE):
                if targets <= times.keys():
                    break
                for jobs in pool.map(lambda run: _jobs(api, run["id"]), runs[i:i + AT_ONCE]):  # newest run first
                    for job in jobs:
                        name = JOB_NAME.search(job["name"])
                        if name and job["conclusion"] in ("success", "failure"):
                            times.setdefault(name[1], _seconds(job))
    except Exception as e:  # noqa: BLE001 - a run must start without these times too
        print(f"::warning::Could not read all job times of earlier runs: {e}", file=sys.stderr)
    return times


def slowest_first(jobs: list[dict], times: dict[str, float]) -> list[dict]:
    """Jobs by the time they took last. New targets come first: they often find new coverage for a long time."""
    return sorted(jobs, key=lambda job: -times.get(f"{job['project']}/{job['target']}", float("inf")))
