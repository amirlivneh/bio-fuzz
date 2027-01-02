# Reviewing new issues

An open issue should describe a bug that a user can meet with ordinary input, and no other open issue should describe
the same bug. Fuzzing also produces findings that are not bugs, real bugs that nobody will meet, and one bug in several
forms. A scheduled Claude session reviews every new issue once a day, closes those three kinds, and changes bio-fuzz so
that the same kind is not filed again. This page is its playbook.

## Which issues to review

Review every open issue with the label `fuzz-finding` and without a `priority:` label, in every project. An issue with
a priority has been reviewed. When a day brings more issues than one session can check with care, take wrong results
first, then crashes, and leave the others without a priority.

## Verdicts

| Verdict | Meaning | What to do |
| --- | --- | --- |
| Valid | Ordinary input gives a wrong result, a crash, a hang or a misleading failure | Add `triage: llm-verified`, [set the priority](#set-the-priority), [look for an upstream report](#look-for-an-upstream-report) and leave the issue open |
| Valid but minor | The code is wrong, but only rare, tiny, empty or contrived input shows it | Fix the harness, [say why in a comment](#say-why-in-a-comment), then close the issue as *not planned* |
| Not valid | The project is right, or bio-fuzz made a mistake | Fix the harness, [say why in a comment](#say-why-in-a-comment), then close the issue as *not planned* |
| Duplicate | One upstream fix would solve this issue and another open issue | Fix the cause of the second issue, then close the newer one as *not planned* with the comment "Duplicate of #N" |

bio-fuzz never opens or reopens an issue for a bug whose issue was closed as *not planned*. So closing keeps this bug
away, and the harness fix keeps its relatives away. Close as *not planned* only, never as *completed*: a completed
issue opens again at the next hit. The exception is a bug that an upstream commit fixed: name the commit in a comment
and close it as *completed*. The `bisect` job corrects most issues where this was missed ([how](how-it-works.md#which-commit-fixed-the-bug)).

The name of a wrong result often covers more than one bug, for example "indexing equals NumPy indexing". When the
harness fix makes the saved input pass, add the label `harness-fixed` to the closed issue. The next failure of that
check then opens a new issue. Do not add it for a crash, or when the saved input still fails.

Never set or remove `triage: human-verified`: it says that a person confirmed the bug. When an issue has it, do
not review the issue again; only [set a priority](#set-the-priority) if it has none. When later evidence shows that an issue with
`triage: llm-verified` is minor or not valid, remove that label and the priority, and handle the issue as the table says.

## Say why in a comment

Every issue that the review closes gets a comment first, so that the reason stands on the issue itself. A report in a
chat or a note is not enough. Write two to four plain sentences:

* the verdict: not a bug, too rare to matter, fixed upstream, or "Duplicate of #N";
* the cause, and the evidence, for example "0 of 480 damaged copies of Biopython's own test files hang";
* the bio-fuzz commit that stops this kind of report, when there is one.

State only what the review checked, and say so when a cause is a guess. Link upstream issues, pull requests and commits
through `redirect.github.com`. When the same cause closes several issues, each one gets its own comment. Post the comment
before you close the issue: if the comment fails, leave the issue open.

## How to decide

1. Replay the saved input alone on the development branch: `biofuzz reproduce projects/<project> <target> <input file>`.
   An input that passes proves nothing by itself, because a harness change can give the saved bytes another meaning.
   Run the script in the issue too.
2. Read the upstream function and its documentation. Is the input allowed? Is the result documented?
3. Try the same call with **ordinary input**: the project's own test files and examples, typical sizes, default
   settings, real sequences or structures. For a file parser, cut a real file short or remove a field.
   Count how often it fails (for example "6 of 50 runs"), not only whether it can fail.
4. For a wrong number, compute the reference in a second way: another library, float64, or by hand.
5. Decide. When you are not sure, leave the issue open without a priority and say what is missing.

Do not call an issue invalid because the error is easy to avoid, or because upstream has not answered. A hang or a
silent wrong result on a file that was cut short, or that promises more data than it holds, is valid. An unclear error message for a file that no program writes
is not.

## Set the priority

The fuzzer files each issue without a priority. Every issue that you verify gets exactly one of these labels, in the
same step as `triage: llm-verified`. Judge the bug from the evidence of the review, not from the kind of failure alone:

| Label | When |
| --- | --- |
| `priority: high` | A user gets a wrong result or loses data without any warning, with ordinary input and default or common settings. Also a crash or a hang that stops a main use of the project |
| `priority: mid` | The wrong result needs a less common option, format or combination, or is small or easy to notice. Also a crash or a hang in ordinary but less central use |
| `priority: low` | The effect is small: a misleading error message, a wrong helper value that nothing else uses, slow code, or a rarely used function with an easy workaround |

Between two levels, choose the lower one, unless the wrong result is silent. An issue that is too rare for `priority: low`
is *valid but minor*: close it.

An issue from an older fuzzing run can already have a priority that the fuzzer set. Judge it again and replace it.
Change the priority of a verified issue only when new evidence changes the verdict on its effect. Never change the
priority of an issue with `triage: human-verified`: a person may have set it. If that issue has no priority, set one.
An issue that you close, or that stays undecided, gets no priority.

## Look for an upstream report

Do this for every issue that you verify. An issue whose bug has an open issue or pull request upstream gets a label,
and its text links to the report. The label is `submitted-upstream` when the owner of this repository opened the
report, and `known-upstream` when somebody else did. An issue with both kinds of reports gets both labels. It does not
matter whether the report came before the bio-fuzz issue.

1. Search the open issues and the open pull requests of the upstream repository. Use several searches: the function or
   class name, the error message, and the symptom in plain words. For example:
   `gh api -X GET search/issues -f q='repo:OWNER/REPO is:pull-request is:open FUNCTION in:title,body'`, and the same
   with `is:issue`.
2. Read the text of each candidate. It is the same bug when the report describes the same cause or symptom in the same
   function, or when the pull request makes the script in the issue pass. The same function alone is not enough, and
   neither is a refactoring or a feature request in the same file.
3. Start the `known-upstream` workflow with pairs such as `2729:2346,2527` (bio-fuzz issue, then upstream numbers).
   Name every open report of the bug. It checks that the reports are open, sets the right label from the author of each
   report, and writes the line.
   `owner/repo#18` names a report in another repository, and `2729:none` takes a wrong mark away.
4. When you are not sure, do not set the label. Name the possible match in the report of the review.

Do not set the label or write the line by hand. Never comment on, react to or link from an upstream page. Closed
reports do not count: check whether they fixed the bug.

Every three hours the workflow reads the linked reports again. When a pull request is merged, the issue says "Fixed
upstream by" and the label goes, unless another report is still open. When fuzzing saw the bug on code that has the
merged change, the issue says so instead: then the merge did not fix this bug, or only a part of it. Such an issue is
worth a new search. A merge alone is no reason to close an issue: run its script first
([how](#issues-that-closed-as-fixed)).

## Fix the harness

* Change the harness, not the list of issues: narrow the input, correct the reference, or set the tolerance from
  the arithmetic. [Findings that are not worth an issue](adding-a-project.md#findings-that-are-not-worth-an-issue)
  lists the causes seen so far. Add a line there for a new cause.
* Use `known_issues` in `project.yaml` only when the harness cannot tell the cases apart, and give the reason.
* Then replay the saved inputs of the **other** open issues of that target. A valid issue whose input the harness now
  skips would close as fixed. Check that a short local run still finds that bug, so that the next run saves a new input.
* Keep saved inputs decoding the same way: add new draws at the end, and skip unwanted input after it is decoded.
* Run `python -m pytest tests`, and commit directly to `main`.

## Find duplicates

`biofuzz close-duplicates` closes the issues that share a bug key ([One issue per bug](how-it-works.md#one-issue-per-bug)).
It cannot see one bug behind different errors or wrong results. So for each new issue, also:

1. Read the open issues of the same upstream function, class or file format, and the ones that its
   "Possible duplicate of" note names.
2. Name the upstream lines that need to change for each. The same lines mean one bug. The same function or the same
   message does not: two bugs can share both.
3. When "Introduced by" names two different commits, keep both issues.

Then prevent the next one. Where the harness checks one result in several ways, let the first failed check end the
input, or give the related checks one `check` name. Where a broken value fails later in many places, check it once
at its source. Where the bug key separates two forms of one error, change `biofuzz/bugs.py` and add a test.

## Give each script an assert

For each wrong result that stays open, look for the line "This script has no `assert`". It means that the script does
not show the value that the check compared. Add the missing step to `harness.code` in the harness, or say how to
compute the value in `projects/<name>/asserts.py` ([how](adding-a-project.md)). Cover the other checks of the same file
too. After the push, start the `refresh-scripts` workflow with these issue numbers. Keep the `print` only when the
script needs a server, a program or a download.

## Issues that closed as fixed

Look at the issues that closed as *completed* in the last days. When upstream did not change the function, run the
script in the issue. Reopen the issue if the script still fails. When it has no verified label, remove
its priority too, so that the next review looks at it.

An issue with the label `triage: llm-verified` or `triage: human-verified` does not close by itself. When its saved input passes, it gets the label
`no-longer-reproduces` and stays open. Run the script in each such issue. When the script passes because upstream
changed the code, name the upstream commit in a comment and close the issue as *completed*. When it still fails, only
the harness changed: leave the issue open.
The next hit of the bug saves a new input.
