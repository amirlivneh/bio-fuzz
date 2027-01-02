# Failed workflow runs

A scheduled Claude session checks the GitHub Actions runs of bio-fuzz every few hours. When a run
failed, it finds the cause and fixes bio-fuzz on `main`, so that the next run passes. This page is
its playbook, and it is also useful by hand. Reopened issues have their own playbook:
[flaky-issues.md](flaky-issues.md).

## What counts as a failure

Look at runs from the last 4 days on `main`
(`gh api "repos/amirlivneh/bio-fuzz/actions/runs?branch=main&per_page=100"`).

* **Failure:** a run with conclusion `failure` or `timed_out`, and each of its jobs with that conclusion.
* **Also a failure:** a job with conclusion `cancelled` whose annotations say it exceeded the
  maximum execution time (`gh api repos/amirlivneh/bio-fuzz/check-runs/<job id>/annotations`).
* **Not a failure:** a `continuous-fuzzing` run that is `cancelled` with no jobs. A newer scheduled
  or manual run replaced it while it waited in the concurrency group.
* **Not a failure:** a `ci` run that is `cancelled` because a newer push started (`cancel-in-progress`).

A failure needs no work when one of these is true:

* A later run of the same workflow, on a newer commit, passed the same job.
* The project memory file `biofuzz-ci-notes.md` already names the run id.
* The run used a commit older than a fix for the same cause (compare `head_sha` with `git log`).
  Note it in memory and wait for a run on the fixed commit.

## How to investigate

* Read the failed job log: `gh api repos/amirlivneh/bio-fuzz/actions/runs/<id>/jobs`,
  then `gh api repos/amirlivneh/bio-fuzz/actions/jobs/<job id>/logs`.
* Find the first real error, not the last line. Fuzz job logs are long; search for `Traceback`,
  `##[error]`, `exit code` and `shutdown signal`.
* Reproduce locally with the commit the run used: `pip install -e .`, then
  `biofuzz show projects/<project> --commit <sha>` and the failing command from the log.
  Cap memory (for example `ulimit -v`), because some saved inputs use more than 8 GB.
* Check whether an upstream project or a dependency released something new since the last green run.
  `pip index versions <package>` and the upstream commit printed in the log help here.

## What to do

* **bio-fuzz bug:** fix it, run `python -m pytest tests`, and commit directly to `main`.
* **Upstream or dependency breakage** (for example, a new PyTorch release breaks a project's import):
  pin or adjust the install in `projects/<project>/project.yaml`. Note in memory when to remove the pin.
  Never open an issue or a pull request upstream.
* **Transient infrastructure error** (network timeout during install, runner lost once, GitHub API 5xx):
  re-run the failed jobs once for `ci` and `upstream-pull-requests`
  (`gh api -X POST repos/amirlivneh/bio-fuzz/actions/runs/<id>/rerun-failed-jobs`).
  Do not re-run `continuous-fuzzing`; the next scheduled run is the retry.
  If the same error comes back, treat it as a bio-fuzz bug and make the step robust.
* **Not sure:** change nothing, and describe what was checked.

In every case, add a line to `biofuzz-ci-notes.md` with the run id, the cause and the commit,
so that the next check skips the run.

## Causes found so far

| Symptom | Cause | Fix (commit) |
| --- | --- | --- |
| HTTP 403 when the upstream pass creates labels | GitHub secondary rate limit; every report created all labels | Create only missing labels (82c9177) |
| MONAI fails on import | PyTorch 2.16 removed `torch.jit.interface` | Pin `torch<2.16`; build MONAI without build isolation (8508f2e, 3c57dea) |
| Fuzz job runs until GitHub cancels it after 6 hours | Heap corruption deadlocks libFuzzer during the end-of-run merge | Kill idle leaf processes; cap merge and coverage time (5c194c7) |
| "The runner has received a shutdown signal" | A saved input uses all memory when replayed | Memory watchdog in replays; out of memory is counted, not filed (b686907) |
| Fuzz job runs for hours after its time limit, without output | A program that the project started (DockQ in ESM) outlives the harness and holds its output open, so the campaign waits forever | Each harness runs in its own process group, which is killed when the harness exits (`_kill_leftovers`) |
| "did not start" (harness error) after "seed corpus:" and a deadlock kill | A native crash while libFuzzer loads the corpus leaves no artifact | Restart the worker instead of failing the job (4fbd73d) |
| A `ci` smoke job "exceeded the maximum execution time of 1h0m0s" | New targets made one project's smoke fuzz longer than the job limit | Split the project's targets over two jobs with `--shard` |
| "The runner has received a shutdown signal" in `check-releases` (a job that no longer exists), again | One C call allocates all memory and holds the interpreter lock, so the watchdog thread cannot run | A second process also watches the memory of a replay (`_MEMORY_GUARD`) |
| "No space left on device" in chemprop `hpopt` | Each input left Lightning's logs and a checkpoint in the current folder | Run each command in a temporary folder that the next input deletes |
| ESM target: "did not start" after "out-of-memory", or hundreds of restarts | The Chemical Component Dictionary takes about 3 GB in each of four processes | Two processes with a higher limit (`workers`, `rss_limit_mb` in `project.yaml`) |
| Scanpy target: "did not start" after "timeout after 26 seconds" on the empty input | A library compiles its Numba functions in the first input, for longer than one input may take, so every worker is stopped before it finishes one input | The harness runs one input before the fuzzer starts (`warm_up` in `harness.run`) |
| Many "out-of-memory" restarts in a target that compares arrays | Atheris 3.1.0 never frees the result of a comparison in instrumented code | The harness drops the extra reference (`_free_comparisons`) |
| Many "out-of-memory" restarts in a target with saliency maps | A circle through PyTorch's C++ code keeps every network in memory | Break the circle after each input (`projects/monai/harnesses/saliency.py`) |
| Many "out-of-memory" restarts on inputs of a few bytes | A damaged file gives a huge number of atoms, and the project makes room for them | The harness skips such a file (`promises_too_much`) |
| `deploy` fails with "Artifact could not be deployed ... total size is less than 10GB" | GitHub Pages counts the size before compression. The coverage pages of all projects had 11.2 GB | `dashboard/build.py` removes unneeded markup from the pages and warns above 8.5 GB |
| `bisect pharmcat` fails with HTTP 429 from Maven Central | The job installed a project that is tested as a release and has no commits to search | `bisect.yml` starts no job for a project with `release_command` |
| `file-issues` fails with `RemoteDisconnected` or `IncompleteRead` while it lists the issues | GitHub closed the connection during one of many large reads | Reads are tried up to three times, writes are not (`READ_WAITS` in `biofuzz/issues.py`) |
| A PharmCAT job fails while it installs, with HTTP 429 from Maven Central in every try | Maven Central refuses GitHub's shared runners for longer than the retries take | Gradle and the coverage build read Google's copy of Maven Central (`projects/pharmcat/mirror.gradle`) |

Add a row for each new cause.

## Rules for fixes

* Fix the cause. Never skip, disable or weaken a test or a check to get a green run, and never hide
  a real upstream bug.
* Keep existing saved inputs replaying the same way: add new harness draws at the end ("tail draws").
* Never rewrite the history of `main`.
* Commit messages state the user-visible impact first, in plain English, with sentences of 25 words
  or fewer.
