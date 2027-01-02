# How it works

Each harness is an [Atheris](https://github.com/google/atheris) (libFuzzer for Python) target. The
project under test is instrumented, so libFuzzer's coverage feedback guides the search. Harnesses
decode **everything** from the fuzzer input with `biofuzz.harness.Params`: which API, its mode
and flags, sizes, numeric parameters, and the data. That way coverage steers the settings as well
as the data, which reaches code that fixed-setting fuzzing never touches.

Failures come in two kinds:

* **wrong result** (a failed check: the code ran but returned the wrong answer);
* **crash** (an uncaught exception on a valid input), **native crash**, **hang** or **out of
  memory**.

An exception that the project raises on purpose with a message (a *validation error*) is not filed.

A new issue has no priority. The review that verifies the issue also sets its priority
([how](issue-review.md#set-the-priority)).

A function that the project marks as deprecated (`warnings.deprecated`) is not tested: an input that
calls it ends without a result. Projects remove these functions instead of fixing them.

## Getting more out of each hour

* Each job runs one libFuzzer worker per CPU on a shared corpus (`--workers`, or `workers:` per
  target) and stops early once no input has reached new code for a while.
  Continuous fuzzing sets this limit in each run from the number of targets, so that a full run keeps
  about the same length when targets are added or removed: 10 minutes with 160 targets, at least 5 and
  at most 30. Elsewhere it is 30 minutes. `plateau_seconds:` changes it per target: 3600 (twice the default
  of 1800) doubles it, and 0 means never.
* A process that uses no CPU for 5 minutes (or 4 libFuzzer timeouts, if longer) is deadlocked
  (a C extension that corrupts the heap can freeze libFuzzer's crash handler) and is killed, so
  the worker restarts or the corpus merge goes on after that input. The corpus merge and each
  coverage replay also stop after 50 minutes (`merge_seconds:`, `coverage_seconds:`), so the job
  always gets to write its statistics.
* The harness's own branches are instrumented too, and `harness.feature(...)` and
  `harness.profile(name, values)` turn decisions that coverage cannot see (which memory layout,
  whether a value was NaN, zero, tiny or huge) into coverage, so libFuzzer keeps such inputs.
* A target can have a libFuzzer dictionary in `dicts/<target>.dict` (SMILES atoms and bonds,
  reaction arrows).
* A harness can generate its own starting inputs and dictionary: `harness.run(test, seeds=...,
  tokens=...)`. File-parser targets seed the corpus from the project's own test files
  (`harness.upstream(...)`), and "zoo" targets add one seed per class they can build, so the first
  minute already reaches every format and every class.
* Zoo targets go wide: one table maps each class (network, transform, loss, metric) to a settings
  builder, and generic checks (same call gives the same result, batch order does not matter) apply
  to all of them. `harness.rejects()` skips input the project refuses; `rejects(strict=True)` skips
  only errors the project raises on purpose, so an error on any other project line stays a crash.
* An endless loop is reported from inside the process (`time_limit=` of `harness.run`, CPU time),
  with the function that was looping, and fuzzing continues without a restart.
* Coverage is reported two ways: all lines executed, and **lines reached by fuzzing**, which leaves
  out the lines that run just by importing the package. The dashboard lists the files with the most
  unreached lines, which is where the next harness should go.
* Before an issue is filed, the failing input is shrunk (`--minimize`), preferring inputs with
  every setting at its default (`harness.setting(name, value, default)`).

## Sequences of operations

Some bugs need several calls on one object or file: a second append, a backed file that was closed and
reopened, an object that an error left half changed. A harness finds them with
[`biofuzz/stateful.py`](../biofuzz/stateful.py). It describes the object as a *machine*: an initial state,
operations, and a check that compares the object with an independent model after every operation.

* One fuzzer input holds the whole sequence. State starts anew for each input, not for each operation, so
  replay, bisect and issue filing work as for every other target.
* An input is the data of the initial state, then one part per operation. The operations are dictionary
  words, so libFuzzer inserts whole operations. Pairs of consecutive operations count as coverage.
* Before an issue is filed, the minimizer drops whole operations first, then shrinks the data of the rest.
* The signature names the operation that broke the state. The reproducer in the issue lists the operations
  in order, as numbered steps.

The first such targets are `lifecycle` and `sparse_lifecycle` (anndata) and `workflow` (Scanpy).

## Known bugs never block fuzzing

* Python exceptions and failed checks are caught inside the harness, recorded once per bug (see
  [One issue per bug](#one-issue-per-bug)), and fuzzing continues. Each finding has a **signature**: the
  check, or the exception type, the innermost function in the project and the message.
* Hangs, out-of-memory and native crashes end the libFuzzer process. The runner replays the input
  to find where it hangs or crashes (Python stack via `faulthandler`), records it, removes it from
  the corpus so it cannot crash the next start, and restarts fuzzing for the time left.
* A hang is named after the frames that ten stack samples, 0.1 s apart, all share. One sample
  lands at a random point of the slow loop, which filed one bug under many names.
* A hang is filed only if the input still hangs when replayed alone, without instrumentation, at
  half the time limit. The open-issue check replays at a quarter of the limit. An input near the
  line then keeps its issue open, instead of closing and reopening as the runner's load changes.
* A wrong result or a crash is filed as its replay alone shows it, because fuzzing can change a message
  (Atheris runs `x > 0` as `0 < x`). When the replay shows another bug, a second replay must agree.
* A finding that already has an open issue only updates that issue. Jobs fail only when a harness
  itself is broken, never because of findings.
* A known bug that hides deeper code can be switched off in its harness (for example, chemprop's
  `FUZZ_FAIL_ON_*` variables), and a bug tracked elsewhere (such as a dependency's) can be listed
  under `known_issues` in `project.yaml`: it is still reported in the run, but no issue is filed.

## Issues

Each new finding opens one issue in this repository (never upstream), labelled `fuzz-finding`
and `project: <name>`. Issues are written to be read by a person:

* a title that says what is wrong in plain words;
* **What goes wrong**, and **Why it matters**;
* expected vs got;
* **How it was found**: at once by the test, or after many inputs (see below);
* the input, described (for example the transforms, image shape and affine, or the SMILES and flags);
* a **standalone reproducer** script that needs only the project, plus a one-line replay of the raw
  fuzzer input. For a wrong result the script ends with an `assert` of the correct value: it fails while the
  bug exists and passes after the fix (see below);
* environment, traceback and fuzzer details in collapsed sections.

The `assert` comes from the values that the failed check compared, with a tolerance for decimals. bio-fuzz runs the
new script before it files the issue: the script must fail with the expected value and pass with the actual value in
its place ([`biofuzz/asserts.py`](../biofuzz/asserts.py)). A script that already ends with an error stays as it is. When
no assert passes this test, the script keeps its `print` and the issue says so. The `refresh-scripts` workflow, started
by hand, does the same for the open issues.

Later runs keep each issue current: a known finding updates "Last seen" and the hit count; an issue
closed as *completed* is reopened if the bug comes back; *not planned* stops tracking, unless the issue also has the label `harness-fixed`. Before
fuzzing, every run also replays the saved input of each open issue at the new upstream commit, and
labels issues whose input stopped failing `no-longer-reproduces` (with one comment). After three
such runs in a row the issue is closed as fixed; one failing run resets the count. An issue labelled
`triage: llm-verified` or `triage: human-verified` stays open until a person or the daily review has run its script. So does fuzzing that hits the bug with another input, which then replaces the saved one: a
changed harness can read the old bytes differently. The same replay moves an issue to a finer signature when the signature format gains
detail (e.g. the message class) or a hang moves to a steadier frame, so the bug is not filed twice. bio-fuzz never sets or changes the priority label.

### One issue per bug

[`biofuzz/bugs.py`](../biofuzz/bugs.py) decides whether a finding is new before an issue is opened:

* **Crashes** are one bug when the exception type, the function, the text of the failing line and the message are
  the same. Quoted text and numbers in the message do not count, because they come from the input. The target
  does not count either.
  The function does not count when functions of one file repeat the same statement, as a parser with a method per
  XML tag does, or when they miss the same private attribute of the same class. The names that a statement assigns
  to do not count either.
* **Hangs and native crashes** are one bug when they stop in the same function. A function that only reads
  the next line does not count (`LINE_READERS` in [`harness.py`](../biofuzz/harness.py)): its caller does. The steps of one reader that each
  loop over the same number from the file (`READER_STEPS`) do not count either.
  Damaged memory (`free(): invalid size` and similar messages) is one bug per target, because each input stops at
  another place.
* **Wrong results** have no failing line, so each check keeps its own issue. A new issue names open issues of the
  same target whose check has nearly the same name as a *possible duplicate*.

One key can still hide a second bug. So an issue keeps the other inputs that led to it, up to 20, and an issue
closed as a duplicate keeps its own. When an issue is closed as fixed, all these inputs are replayed. Those that
still fail get a new issue.

One function gets at most three new issues from one target's run, and one source file at most six. The others are *held* (listed in the job log)
and filed by a later run if they still look new.

Two jobs can hit a new bug at the same time and both file it. The `close-duplicates` job then closes the newer issue. It
leaves both open when their *Introduced by* sections prove two bugs: one names a commit, and the other input
failed before that commit. The `close-duplicates` workflow does the same for all projects by hand.

What is **not** filed: a finding of any kind that does not reproduce when its input is replayed
alone (counted in the job summary; a wrong result or crash that needs earlier inputs comes from state
that the project keeps between calls, which a harness should reset and check on its own), an artifact libFuzzer writes while the campaign stops it, an error that the project raises itself with a message
(it most likely rejects the input on purpose; listed in the job log), and a crash with no frame of the project on the stack (a
problem in the harness, also listed in the summary).

### How was the bug found?

Some bugs show up as soon as a test calls the right function and checks the answer. Others need a search
through many inputs. The section **How it was found** of a new issue, and one label, say which it was:

| Label | What it means |
| --- | --- |
| `found: at once` | A starting input of the test fails, or one of the first 1,000 new inputs. |
| `found: after some inputs` | The first failure came after 1,000 to 100,000 new inputs. |
| `found: after many inputs` | The first failure came after more than 100,000 new inputs. |
| `found: cannot tell` | What was recorded does not answer the question. The section says why. |

* A *new input* is one that the fuzzer made in this run. The starting inputs that come with the test and the
  inputs saved by earlier runs are counted apart. All workers of a target share one count.
* Inputs of earlier runs count too. For a failed check, that is how often the check ran before. For a crash, or
  a check whose runs are not counted, it is the number of inputs since the test code last changed.
* An input that an earlier run saved can fail in a new run. That says nothing about the search, so the
  label is `found: cannot tell`. The same is true when the project changed after many earlier inputs: the
  bug can be new.
* "How often it fails" is not a rate for random inputs. The fuzzer makes more inputs like the ones that reached
  new code, and those can include failing ones.
* The section also says whether the author of the test already knew the bug. Authors declare that in
  `project.yaml` (see [Adding a project](adding-a-project.md#bugs-you-already-know)). Without a declaration it
  says "not recorded".

The section describes the first run that found the bug, and later runs do not change it. The totals of earlier
runs are in `tests.json` on the dashboard. The code is in [`biofuzz/search.py`](../biofuzz/search.py).

## Does the bug still exist?

Before a target is fuzzed, `biofuzz verify-issues` replays the saved input of each of its open issues on the
latest commit of the development branch. An issue whose input passes in three runs in a row is closed as fixed, unless its
`triage:` label says that it is verified.

Releases are not checked. Issues from before 2026-12-29 can have an **Upstream status** section, which names the
releases that failed at that time.

## Which commit introduced the bug?

The `bisect` job replays the saved input of each open issue on older upstream commits, down to one commit
that fails and the commit before it that passes. The issue's **Introduced by** section names that commit.
Only the project's source changes between the replays. Python, all dependencies, the harness and the input
stay the same, so the difference comes from that commit. Both commits are replayed three times.

The section says so when there is no single commit to blame:

| The issue says | What it means |
| --- | --- |
| **Introduced by** a commit | It fails and the commit before it passes. A merge is followed into its branch. |
| **Present since the code was added** | The commit adds the code at fault, with the bug in it. |
| **As old as the parameter** | The input sets a parameter that the commit before it does not have. |
| **First commit that can run this input** | The commit before it lacks some other API that the input uses. |
| **First commit with this failure** | The commit before it stops earlier on this input, with another error. |
| **Caused by a dependency** | The development branch passes with an older release of the named package. |
| **Introduced by one of N commits** | The commits in between do not run, so bio-fuzz lists them and does not guess. |
| **No introducing commit found** | Every commit that runs fails. The oldest one is named. |
| **No commit named** | The input does not fail every time. |

Two labels follow from the section:

* `culprit-found`: one commit is named as the origin. It broke working code (**Introduced by** a commit), or it
  added the code with the bug in it (**Present since the code was added**).
* `regression`: it used to work, however long ago it broke. An older commit gives the right answer.

The other answers get no `culprit-found`. Their commit is only the first one on which the bug can be seen, so
the bug can be older. The same is true when a commit moves or renames the code at fault.

Harnesses are written for the development branch. On an older commit, `biofuzz/shim.py` finds functions that
have moved, and a missing function stops the replay only if the input uses it. A version that rejects the input
does not count as one that passes. Lists that a harness makes from the project, such as its file formats, keep
their current order, so the input means the same on every commit. Keep such lists in constants. When old commits do not run with today's packages, the search goes on with
the Python and the packages of that time. A package that is missing there is added if the project lists it as a
requirement at that commit.

Each issue is searched once, and again when its saved input changes or it is reopened. To search by hand:

```sh
pip install uv
biofuzz bisect projects/monai --repo OWNER/NAME --issue 82 --dry-run
```

### Which commit fixed the bug?

bio-fuzz closes an issue when its saved input has stopped failing for several runs. The `bisect` job then
searches from the commit of the last failure for the first upstream commit on which the input does not fail.
The issue's **Fixed by** section names it. Not every bug is fixed by a commit of the project, so the section
can also say that:

* a new release of a dependency fixed it: the project fails with the dependencies of the last failure and
  passes with today's;
* a check of bio-fuzz changed: the same project commit fails with the bio-fuzz version of the last failure and
  passes with today's;
* no commit is named: the input does not fail every time on the commit of the last failure either.

Today's harness can refuse an input that an older harness tested. The search then uses the harness of the last failure.

An issue closed as *not planned*, as a duplicate or by the review, can be fixed upstream too. When upstream changes a
file that such an issue names, or fixes the issue that it duplicates, the same job searches it. If a commit fixed it, the
issue changes to *completed* and names the commit. Otherwise nothing visible changes. An issue with the label
`harness-fixed` is not searched, and a wrong result, which names no file, only by hand.

`biofuzz bisect --issue` accepts the number of a closed issue too.

A new issue has no priority label, which means that nobody has reviewed it yet. When fuzzing reopens an issue that
nobody verified, bio-fuzz removes its priority, so that the review looks at it again. Two labels say who found that the bug is real:

* `triage: llm-verified`: the [daily review](issue-review.md), which an LLM does, judged it a real defect.
* `triage: human-verified`: a person confirmed it. Only a person sets this label.

An issue with either label never closes by itself. The issue links in the README show only these issues. By hand,
an issue can also move to `upstream-candidate`, `reported-upstream` or `fixed-upstream`; keep the verified label then. Another label is
`validation-error`.

`known-upstream` says that somebody else has an open upstream issue or pull request for the same bug.
`submitted-upstream` says that the owner of this repository has one. The text of the issue links to it. The review sets
the labels and the link with the `known-upstream` workflow ([how](issue-review.md#look-for-an-upstream-report)), which also follows merges.

## No traces on upstream pages

GitHub adds a "mentioned this" entry to an upstream pull request, issue or commit when an issue here links to
it. bio-fuzz therefore links to `redirect.github.com`, which opens the same page and adds no entry.
`biofuzz/links.py` applies this to every text that bio-fuzz sends to GitHub. Use such links in comments that
you write by hand too. The `clean-links` workflow (Actions -> clean-links -> Run workflow) rewrites the issues
and comments that exist already. It also removes the "Possibly related upstream" list that older issues have. An entry that is on an upstream page stays there
when the link is edited. To remove it, file a copy of the issue with the `refile-issues` workflow, then delete
the original by hand. bio-fuzz does not fuzz open upstream pull requests.
