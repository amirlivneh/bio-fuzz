from biofuzz import job_times


def _job(name, minutes, conclusion="success"):
    return {"name": name, "conclusion": conclusion, "started_at": "2026-12-31T04:00:00Z",
            "completed_at": f"2026-12-31T{4 + minutes // 60:02}:{minutes % 60:02}:00Z"}


def _api(runs):
    def call(method, path, body=None):
        if "/workflows/" in path:
            return {"workflow_runs": [{"id": i} for i in range(len(runs))]}
        run, page = int(path.split("/")[2]), int(path.rsplit("=", 1)[1])
        return {"jobs": runs[run][(page - 1) * job_times.PAGE:page * job_times.PAGE]}
    return call


def test_the_slowest_targets_start_first():
    newest = [_job("plan", 1), _job("Batch 0 / fuzz a/slow", 120), _job("Batch 0 / fuzz a/stopped", 1, "cancelled")]
    older = [_job("Batch 0 / fuzz a/slow", 5)] + [_job("Bisect / bisect a 1/1", 3)] * job_times.PAGE + [
        _job("Batch 1 / fuzz b/quick", 10), _job("Batch 1 / fuzz a/stopped", 60, "failure")]
    jobs = [{"project": p, "target": t} for p, t in [("a", "slow"), ("a", "stopped"), ("b", "new"), ("b", "quick")]]
    times = job_times.latest(_api([newest, older]), {f"{j['project']}/{j['target']}" for j in jobs})
    assert times == {"a/slow": 7200, "a/stopped": 3600, "b/quick": 600}
    assert [j["target"] for j in job_times.slowest_first(jobs, times)] == ["new", "slow", "stopped", "quick"]


def test_the_order_stays_when_github_does_not_answer():
    def fails(method, path, body=None):
        raise OSError("no connection")
    jobs = [{"project": "a", "target": t} for t in "xyz"]
    assert job_times.slowest_first(jobs, job_times.latest(fails, {"a/x"})) == jobs
