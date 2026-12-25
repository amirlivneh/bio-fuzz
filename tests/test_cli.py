"""Choosing which upstream pull requests to fuzz."""

from types import SimpleNamespace

from biofuzz.cli import pick_pulls, split_jobs


def test_pull_requests_are_fuzzed_as_merged_and_conflicting_ones_are_skipped():
    project = SimpleNamespace(name="demo", branch="dev", packages=["demo"], python="3.12")
    answers = {1: [{"mergeable": False, "merge_commit_sha": "stale"}],
               2: [{"mergeable": None}, {"mergeable": True, "merge_commit_sha": "merged2"}],
               3: [{"mergeable": True, "merge_commit_sha": "merged3"}],
               4: [{"mergeable": True, "merge_commit_sha": "merged4"}]}
    changed = {1: "demo/a.py", 2: "demo/b.py", 3: "docs/conf.py", 4: "demo/c.py"}

    def api(method, path, body):
        if path.startswith("pulls?"):
            assert "base=dev" in path
            return [{"number": n, "html_url": f"https://gh/{n}"} for n in answers]
        number = int(path.split("/")[1])
        return [{"filename": changed[number]}] if "/files" in path else answers[number].pop(0)

    picked = pick_pulls(project, api, 2, wait=0)
    assert [(p["pr"], p["commit"]) for p in picked] == [(2, "merged2"), (4, "merged4")]


def test_a_project_with_many_targets_gets_several_jobs_per_pull_request():
    job = {"project": "demo", "pr": 2}
    assert split_jobs(job, 15) == [{**job, "shard": "1/1", "part": 1}]
    assert [j["shard"] for j in split_jobs(job, 40)] == ["1/3", "2/3", "3/3"]
