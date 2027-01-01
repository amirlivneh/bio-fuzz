# Reopened issues and flakiness

bio-fuzz closes an issue as *completed* after its saved input passes several fuzzing runs in a row,
and reopens it when fuzzing hits the same signature again (`biofuzz/issues.py`). A reopen by
`github-actions[bot]` therefore means one of two things:

* **Flaky finding.** The failure depends on something other than the input: machine load, timing,
  earlier inputs in the same process, float32 rounding, or how the fuzzer stopped. bio-fuzz itself
  must change so that the finding is either stable or not filed.
* **Real regression.** Upstream fixed the bug and then broke it again. The issue must stay open.

A scheduled Claude session checks for new reopens every few hours, works out which case applies and,
for a flaky finding, fixes bio-fuzz on `main`. This page is its playbook, and it is also useful by hand.

## How the scheduled check works

1. List issues with a `reopened` event by `github-actions[bot]` (`gh api repos/amirlivneh/bio-fuzz/issues/<n>/events`).
2. Skip a reopen that already has an investigation comment. Each investigation comment ends with
   `<!-- flake-investigation: <reopened event id> -->`, so one reopen is investigated once.
3. Investigate (below). Then do one of these:
   * **Flaky, fixed:** push the fix to `main`, comment with the cause and the commit, and close the issue as
     *not planned* (fuzzing never reopens a not-planned issue).
   * **Real regression:** comment with the evidence (the upstream commit range, the input that fails
     alone every time) and leave the issue open.
   * **Not sure:** comment with what was checked and leave the issue open for a person.

## How to investigate

* Read the issue timeline: when it was filed, when the saved input stopped failing, the closing
  comment, and the reopen comment. The reopen comment links the fuzzing run.
* Read that run's job log (`gh api repos/amirlivneh/bio-fuzz/actions/runs/<id>/jobs`, then
  `.../actions/jobs/<job id>/logs`). Compare the input and signature with the saved input in the issue.
* Replay the saved input alone, several times, with the commit the run used:
  `pip install -e .`, install the project with `biofuzz show projects/<project> --commit <sha>`,
  then `biofuzz reproduce projects/<project> <target> <input file>`. Cap memory for the
  replay (for example `ulimit -v`), because some inputs use more than 8 GB.
* If it fails every time alone, also check whether the fuzzed upstream commit changed since the issue
  closed. A stable failure on a newer commit is a regression, not a flake.

## Causes found so far

| Symptom | Cause | Fix (commit) |
| --- | --- | --- |
| Hang issues close and reopen | Input runs near the time limit; a busy runner hangs, a quiet replay passes | Replays use a fraction of the limit; hang signatures use frames shared by many stack samples (87dbd97, 709f8d9) |
| "Native crash (did not reproduce alone)" reopens | The plateau stop interrupts libFuzzer, and the target turns that into an exit, which writes a crash artifact | Artifacts written after the stop are deleted; unreproduced native crashes are counted, not filed (d484b8f) |
| Wrong-result issue reopens with different output | State leaks between inputs in one process (a shared class-level list) | Clear the state per input; confirm findings alone before filing (7e04618) |
| A crash that fails every time alone gets no issue, and the log says "passes when replayed alone" | The wrapper that frees the results of comparisons while fuzzing (9cd8f92) added a frame to the traceback, so `None > 0` in the project had another bug key than its replay, or passed for a refusal | `harness.frames_of` leaves the frame out, and `confirm_findings` files what the replay shows |
| Batch-invariance check fails only sometimes | float32 rounding that depends on CPU and thread count | Repeat a failed check in float64 and file only if float64 also differs (1dcd5bb) |
| "Matches formula" issue reopens with a tiny difference on large values | float32 rounding of a percentile when `a_min == a_max`; the tolerance only covered `a_max > a_min` | Allow the rounding of `a_min` in that case too (this row's commit) |
| An issue closes as fixed after three passing runs and reopens in the next long run, with another input | A harness change made the old saved input another scenario, so it passed although the bug was still there | A new hit replaces the stale input and resets the count (6331e0e); verified issues are no longer closed by passing runs |
| One slow input opens or reopens two hang issues with different functions | The timer stops the input at two places; one of them is a function that only goes through items that its caller makes | Such a hang is named after the caller (`ITEM_READERS` in `biofuzz/harness.py`) |
| One slow input opens two hang issues in the same run, for two functions of one file reader | The reader runs several loops, one after the other, over the same number from the file, and the timer stops in any of them | Such a hang is named after the reader (`READER_STEPS` in `biofuzz/harness.py`) |
| The script or saved input of an issue passes in some runs | The code under test seeds its transforms at random, so a fixed seed in the test has no effect (MONAI's `Compose.inverse`) | Seed the generator that the code really reads, and stop before the random seeding (one batch in `fuzz_batched_tta.py`) |
| Job ends with "runner has received a shutdown signal" | Replay uses all memory | Memory watchdog in replays; out of memory is counted, not filed (b686907) |

Add a row for each new cause.

## Rules for fixes

* Fix the cause in bio-fuzz (harness, oracle, replay or filing logic). Never hide a real upstream bug,
  and never skip or weaken a test to make it pass.
* Keep existing saved inputs replaying the same way: add new harness draws at the end ("tail draws").
* Run `python -m pytest tests` before pushing, and commit directly to `main`.
* Commit messages state the user-visible impact first, in plain English, with sentences of 25 words
  or fewer.
