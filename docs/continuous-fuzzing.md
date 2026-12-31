# Continuous fuzzing

[`.github/workflows/fuzz.yml`](../.github/workflows/fuzz.yml) runs every 6 hours on GitHub-hosted
runners (free for public repositories), one job per (project, target), each fuzzing for at most 2 hours
by default. At most 16 jobs run at once. GitHub allows at most 256 jobs in one matrix, so the targets run in
batches ([fuzz-targets.yml](../.github/workflows/fuzz-targets.yml)), one batch after the other. The targets whose jobs took longest in earlier runs start first ([job_times.py](../biofuzz/job_times.py)), so that a slow target does not hold up the end of a batch. A target stops early when it finds no new coverage, and that limit
follows the number of targets, so that the fuzzing jobs of a full run take about 3.6 hours. Runs never overlap, and the last job of each run starts the next one, so fuzzing is back to back; the schedule only restarts it if the chain breaks. To stop, cancel the run in progress or disable the workflow. Each job installs the project at
the latest commit of its default branch, restores the target's corpus from the **Actions cache**
(the corpus is never committed), re-checks open issues, fuzzes, minimizes the corpus and the failing inputs, files issues,
saves the corpus under a new cache key and prunes older ones. A manual run can pick a project and
the fuzzing time.

For released programs (`coverage_build:` in project.yaml), the `coverage-programs` job ([coverage-programs.yml](../.github/workflows/coverage-programs.yml)) first builds the same release with programs
that record their lines. It does this once per release and keeps the result in the Actions cache.

The `bisect` job ([bisect.yml](../.github/workflows/bisect.yml)) then looks for the upstream commit that
introduced each open issue's bug, for up to 2 hours per project. It skips issues that have an answer. Run
the `bisect` workflow by hand to search now, with more shards for a large backlog.

The `dashboard` job ([dashboard.yml](../.github/workflows/dashboard.yml)) then appends the run to
`history.json` and rebuilds the [dashboard](https://amirlivneh.github.io/bio-fuzz/), including
line-by-line coverage reports per target, and deploys it with GitHub Pages (Settings → Pages →
Source: GitHub Actions). The dashboard's state is kept in the Actions cache, never committed. Run
the `dashboard` workflow by hand to republish without fuzzing.

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs the unit tests and a 30-second smoke
fuzz of every target on each pull request. A project with many targets is split over several smoke jobs
(`shard: I/N` in the matrix), so that each job ends within its 60-minute limit.

## Fuzzing one project for a while

`focus.yaml` in the root of the repository limits all runs, scheduled and back to back, to some projects until a time:

```yaml
projects: [blast]
until: "2026-12-30T15:00:00+00:00"
```

After that time the next run fuzzes every project again, and the file has no effect. A run that is already in progress is not changed.
