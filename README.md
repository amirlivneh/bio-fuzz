# bio-fuzz

Continuous, coverage-guided fuzzing for open-source life-science software, in the spirit of
OSS-Fuzz.

**[Coverage dashboard](https://amirlivneh.github.io/bio-fuzz/)**: line coverage, corpus growth
and open issues for every project, updated after each fuzzing run.

Scientific software rarely crashes when it is wrong. A featurizer that mislabels one atom, a
transform that shifts an image by a voxel in scanner space, or a metric that miscounts an edge case
all return normal-looking numbers. bio-fuzz looks for those: every harness checks **correctness**
with differential and metamorphic oracles, not only crashes, and fuzzes the **settings, flags and
parameters** of each API together with its data.

## Projects

| Project | Upstream | Targets |
|---|---|---|
| [`chemprop`](projects/chemprop) | [chemprop/chemprop](https://github.com/chemprop/chemprop) `main` | `molgraph`, `featurizer_settings`, `reaction`, `mol_featurizers`, `data_pipeline`, `metrics`, `model`, `train_config`, `uncertainty` |
| [`monai`](projects/monai) | [Project-MONAI/MONAI](https://github.com/Project-MONAI/MONAI) `dev` | `spatial`, `spacing`, `compose`, `patches`, `intensity`, `metrics`, `losses`, `sliding_window`, `networks`, `datasets`, `postprocessing`, `boxes`, `io` |
| [`deepchem`](projects/deepchem) | [deepchem/deepchem](https://github.com/deepchem/deepchem) `master` | `metrics`, `transformers`, `splitters`, `featurizers`, `datasets` |
| [`boltz`](projects/boltz) | [jwohlwend/boltz](https://github.com/jwohlwend/boltz) `main` | `alignment`, `lddt`, `a3m` |
| [`biomni`](projects/biomni) | [snap-stanford/Biomni](https://github.com/snap-stanford/Biomni) `main` | `restriction`, `pcr`, `orfs`, `primers` |

### What the harnesses check

**chemprop** (ported from [chemprop-fuzz](https://github.com/amirlivneh/chemprop-fuzz)):

| Target | Oracles |
|---|---|
| `molgraph` | graph invariants for every SMILES RDKit accepts, under every `make_mol` flag and atom-feature mode; V1 features match chemprop v1's own featurizer (differential) |
| `featurizer_settings` | atom and bond featurizers built with custom choice lists (random subsets in random order, not only the presets) vs an independent one-hot encoding from RDKit |
| `reaction` | condensed-graph-of-reaction invariants in every `RxnMode`; every atom and bond feature vs an independent CGR built from atom map numbers |
| `mol_featurizers` | Morgan binary vs count fingerprints agree; charge featurizer equals the sum of formal charges |
| `data_pipeline` | scale/unscale round trips (targets and variances), batching never joins molecules, splits are disjoint; after any sequence of `normalize_inputs`, `reset()` and cache on/off, served graphs carry the dataset's current extra features |
| `metrics` | every metric matches scikit-learn or its definition (differential), with sample and task weights, censored targets, the pinball loss and multiclass MCC; plus metric identities |
| `model` | same prediction after renumbering atoms, rewriting the SMILES, batching, and save/load; matches an independent NumPy implementation of the MPNN equations (differential) |
| `train_config` | `chemprop train` + `chemprop predict` over random but valid flag combinations |

**MONAI**:

| Target | Oracles |
|---|---|
| `spatial` | Flip, Rotate90, pads, crops and Orientation chains on 1-D, 2-D and 3-D images with random affines: pad-then-crop round trips give the image back; every voxel keeps its world (scanner) position according to the output affine; `inverse()` undoes the chain; lazy resampling equals eager; dict transforms equal array transforms; NumPy equals torch |
| `intensity` | ScaleIntensity, ScaleIntensityRange(Percentiles), NormalizeIntensity, ThresholdIntensity, ShiftIntensity, ClipIntensityPercentiles against NumPy implementations of their documented formulas; `clip=True` really clips; dtype kept; input not modified; NumPy equals torch; dict equals array |
| `metrics` | Dice, IoU, confusion matrix vs their definitions; Hausdorff, average surface distance and normalized surface Dice vs brute force over mask boundaries; Dice/IoU identity; ROC AUC vs scikit-learn |
| `losses` | Dice, Tversky (any alpha, beta), Focal (sigmoid/softmax, with and without background) and Generalized Dice losses vs their formulas; Tversky(0.5, 0.5) equals Dice; reductions consistent; finite gradients; perfect prediction scores zero |
| `sliding_window` | patch-wise inference equals whole-image inference for voxel-wise predictors, over patch size, overlap, blending, padding, batching, buffering and output form (tensor, tuple, dict, upsampled, resized by a non-integer factor) |
| `spacing` | Spacing over voxel sizes, `align_corners`, `scale_extent`, size-1 axes: every output voxel has the value at the world position its affine gives it |
| `compose` | pipelines mixing OneOf/RandomOrder/SomeOf with multi-sample crops: each sample inverts, and its voxels return to their world positions |
| `patches` | GridPatch over any overlap, offset, `num_patches`, threshold and padding: each patch is the image region at its recorded location, documented stride, full coverage |
| `datasets` | random call sequences on SmartCacheDataset with failing loads (no duplicated items, `update_cache`/`shutdown` return); PersistentDataset recovers from damaged cache files |
| `networks` | UNet, BasicUNet, AttentionUnet, SegResNet, DynUNet, DenseNet121 over architecture settings: output shape, finite output, batch invariance in eval mode, determinism, state_dict round trip |

**DeepChem**:

| Target | Oracles |
|---|---|
| `metrics` | `dc.metrics.Metric` over every classification and regression score, multitask, thresholds and label formats vs scikit-learn/SciPy (differential); class labels vs one-hot give the same score; concordance index vs brute force; BEDROC independent of sample order |
| `transformers` | Normalization, MinMax, Log, Clipping, Power and Balancing transformers: `untransform` undoes `transform`; outputs have their documented properties (mean 0/std 1, range [0, 1], clipped, powers); balanced class weights; input dataset not modified |
| `splitters` | Random, index, stratified, group, scaffold, molecular-weight, MaxMin, Butina and fingerprint splitters over fractions and seeds: train/valid/test disjoint and covering, requested sizes, groups and scaffolds kept together, same seed same split, k-fold partitions |
| `featurizers` | Circular (Morgan) fingerprints, MACCS keys, RDKit descriptors and graph-convolution features over their settings: the same molecule written as different SMILES or as a Mol object gets the same features; fingerprints and descriptors match RDKit (differential), descriptors in the order requested; one node per atom and two edges per bond |

**Boltz**:

| Target | Oracles |
|---|---|
| `alignment` | weighted rigid (Kabsch) alignment of Boltz-1 and Boltz-2 on random, planar, collinear, tiny and huge point clouds with weights and masks: rigid, no reflection, optimal vs a float64 NumPy Kabsch (differential), exact recovery of a rotation, v1 equals v2, batch independence; weighted RMSD vs NumPy |
| `lddt` | lDDT (global and per atom) vs its definition; perfect and rigidly moved predictions score 1; range [0, 1]; atom renumbering invariance; v1 equals v2 |
| `a3m` | A3M (plain and gzip) and CSV MSA parsers vs a reference parser over gaps, insertions, duplicates, rare residues, comments, taxonomy and `max_seqs`; CSV equals A3M |

**Biomni** (the deterministic molecular-biology tools the agent calls):

| Target | Oracles |
|---|---|
| `restriction` | `digest_sequence` fragments vs Biopython's digestion (differential) over enzymes (including type IIS), planted sites and linear/circular topology; fragment coordinates; `find_restriction_sites` positions are 0-based as documented |
| `pcr` | `align_sequences` vs brute-force primer matching with one mismatch; every `pcr_simple` product starts with the forward primer and ends with the reverse primer's complement; the planted amplicon is found |
| `orfs` | `annotate_open_reading_frames` vs a brute-force ORF scan on both strands; every ORF is ATG..stop with correct coordinates, frame and translation; `filter_subsets` drops only what the docstring says |
| `primers` | `design_primer` returns a primer inside the window that meets the GC/Tm limits; same answer for lowercase sequences; `find_sequence_mutations` vs its definition |

## How it works

Each harness is an [Atheris](https://github.com/google/atheris) (libFuzzer for Python) target. The
project under test is instrumented, so libFuzzer's coverage feedback guides the search. Harnesses
decode **everything** from the fuzzer input with `biofuzz.harness.Params`: which API, its mode
and flags, sizes, numeric parameters, and the data. That way coverage steers the settings as well
as the data, which reaches code that fixed-setting fuzzing never touches.

Failures come in two kinds:

* **wrong result** (a failed check: the code ran but returned the wrong answer), priority **high**
  by default;
* **crash** (an uncaught exception on a valid input), **native crash**, **hang** or **out of
  memory**, priority **mid** or **low**.

Priority follows the evidence, not only the kind: an exception that the project raises on purpose
with a message (a *validation error*) is not filed at all; a wrong result that
needs unusual settings starts lower than one at default settings; and a finding that also fails on
the latest release is raised one step by the readiness pass below.

### Getting more out of each hour

* Each job runs one libFuzzer worker per CPU on a shared corpus (`--workers`, or `workers:` per
  target) and stops early once no input has reached new code for 30 minutes (`plateau_seconds:`).
* The harness's own branches are instrumented too, and `harness.feature(...)` and
  `harness.profile(name, values)` turn decisions that coverage cannot see (which memory layout,
  whether a value was NaN, zero, tiny or huge) into coverage, so libFuzzer keeps such inputs.
* A target can have a libFuzzer dictionary in `dicts/<target>.dict` (SMILES atoms and bonds,
  reaction arrows).
* Coverage is reported two ways: all lines executed, and **lines reached by fuzzing**, which leaves
  out the lines that run just by importing the package. The dashboard lists the files with the most
  unreached lines, which is where the next harness should go.
* Before an issue is filed, the failing input is shrunk (`--minimize`), preferring inputs with
  every setting at its default (`harness.setting(name, value, default)`).

### Known bugs never block fuzzing

* Python exceptions and failed checks are caught inside the harness, recorded once per
  **signature** (the check, or the exception type, the innermost function in the project and the
  message with its numbers blanked out; no line numbers, so a bug keeps its signature as upstream
  code moves, but a new crash in a function with a known crash gets its own issue), and fuzzing
  continues.
* Hangs, out-of-memory and native crashes end the libFuzzer process. The runner replays the input
  to find where it hangs or crashes (Python stack via `faulthandler`), records it, removes it from
  the corpus so it cannot crash the next start, and restarts fuzzing for the time left.
* A finding that already has an open issue only updates that issue. Jobs fail only when a harness
  itself is broken, never because of findings.
* A known bug that hides deeper code can be switched off in its harness (for example, chemprop's
  `FUZZ_FAIL_ON_*` variables), and a bug tracked elsewhere (such as a dependency's) can be listed
  under `known_issues` in `project.yaml`: it is still reported in the run, but no issue is filed.

### Issues

Each new finding opens one issue in this repository (never upstream), labelled `fuzz-finding`,
`project: <name>` and `priority: high|mid|low`. Issues are written to be read by a person:

* a title that says what is wrong in plain words;
* **What goes wrong**, and **Why it matters**;
* expected vs got;
* the input, described (for example the transforms, image shape and affine, or the SMILES and flags);
* a **standalone reproducer** script that needs only the project, plus a one-line replay of the raw
  fuzzer input;
* environment, traceback and fuzzer details in collapsed sections.

Later runs keep each issue current: a known finding updates "Last seen" and the hit count; an issue
closed as *completed* is reopened if the bug comes back; *not planned* stops tracking. Before
fuzzing, every run also replays the saved input of each open issue at the new upstream commit, and
labels issues whose input stopped failing `no-longer-reproduces` (with one comment), so fixes are
easy to spot. The same replay moves an issue to a finer signature when the signature format gains
detail (e.g. the message class), so the bug is not filed twice. The priority label is set once, so a priority changed by hand is kept.

What is **not** filed: an out-of-memory or hang that does not reproduce when its input is replayed
alone (counted in the job summary), an error that the project raises itself with a message
(it most likely rejects the input on purpose; listed in the job log), and a crash with no frame of the project on the stack (a
problem in the harness, also listed in the summary).

### Is it worth reporting upstream?

After fuzzing, the `readiness` job answers the questions a maintainer asks first, and writes the
answers into an **Upstream status** block at the top of each open issue:

* **Does it affect a release?** The saved input is replayed on the last three release tags
  (label `affects-release`).
* **Is it a regression?** If an older release passes, the issue names the range of releases in
  which it broke (label `regression`).
* **Is it already known?** Open and closed upstream issues and pull requests that mention the
  failing function or message are linked.
* **Did behavior change silently?** The whole corpus is run on the latest release and on the
  development branch, and every checked output is compared; a difference opens a `behavior-change`
  issue (set `regression: false` on a target to skip it).

New issues start as `triage: needs-triage`; move them by hand to `triage: confirmed`,
`upstream-candidate`, `reported-upstream` or `fixed-upstream`. Other labels: `default-settings`,
`validation-error`, `upstream-pr`.

[`upstream-prs.yml`](.github/workflows/upstream-prs.yml) fuzzes open upstream pull requests that
touch the package once a day, with the saved corpora, and files only findings that are new compared
with the tracker (label `upstream-pr`), so a bug can be reported while the pull request is still
open. The pull request's code runs in a job without write access.

## Continuous fuzzing

[`.github/workflows/fuzz.yml`](.github/workflows/fuzz.yml) runs every 6 hours on GitHub-hosted
runners (free for public repositories), one job per (project, target), each fuzzing for 2 hours
by default (with more than 20 targets, the jobs run in two waves on the 20 free runners, which still
fits in the 6-hour interval). Runs never overlap, so fuzzing is effectively nonstop. Each job installs the project at
the latest commit of its default branch, restores the target's corpus from the **Actions cache**
(the corpus is never committed), re-checks open issues, fuzzes, minimizes the corpus and the failing inputs, files issues,
saves the corpus under a new cache key and prunes older ones. A manual run can pick a project and
the fuzzing time.

The `dashboard` job ([dashboard.yml](.github/workflows/dashboard.yml)) then appends the run to
`history.json` and rebuilds the [dashboard](https://amirlivneh.github.io/bio-fuzz/), including
line-by-line coverage reports per target, and deploys it with GitHub Pages (Settings → Pages →
Source: GitHub Actions). The dashboard's state is kept in the Actions cache, never committed. Run
the `dashboard` workflow by hand to republish without fuzzing.

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs the unit tests and a 30-second smoke
fuzz of every target on each pull request.

## Running locally

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
biofuzz show projects/monai --commit dev | jq -r '.install[]' | sh   # install the project
biofuzz run projects/monai --target spatial --seconds 120            # fuzz, minimize, measure coverage
biofuzz reproduce projects/monai spatial input.bin                    # explain one input
biofuzz file-issues out/monai/spatial/report.json --repo OWNER/NAME --dry-run
python dashboard/build.py --artifacts out/monai --site site            # build the dashboard locally
```

`biofuzz run` writes `out/<project>/<target>/` with `report.json`, `stats.json`, `coverage.json`,
`coverage-html/` and `findings/`.

## Adding a project

1. `projects/<name>/project.yaml`:

   ```yaml
   name: mylib
   display_name: MyLib
   description: One line about the project.
   repo: https://github.com/org/mylib
   branch: main
   packages: [mylib]            # instrumented and measured for coverage
   install:
     - pip install "mylib @ git+https://github.com/org/mylib@{commit}"
   targets:                     # optional per-target settings
     slow_target: {timeout: 120, max_seconds: 12600, workers: 2, plateau_seconds: 0, dict: smiles, regression: false}
   known_issues: []             # optional: findings tracked elsewhere
   ```

2. One executable `projects/<name>/harnesses/fuzz_<target>.py` per target:

   ```python
   #!/usr/bin/env python3
   from biofuzz import harness

   with harness.instrumented_imports("mylib"):
       import mylib

   def test_one_input(data: bytes) -> None:
       p = harness.Params(data)
       mode = p.pick(["fast", "exact"])
       x = p.floats(p.int(1, 64), -1e3, 1e3)
       harness.note("mode", mode)                                  # shown in issues
       harness.code(f"mylib.f(x, mode={mode!r})", imports=["import mylib"])  # standalone reproducer
       got, want = mylib.f(x, mode=mode), reference_f(x)
       harness.check(abs(got - want) < 1e-9, f"f(mode={mode!r}) disagrees with the reference",
                     check="f matches reference", expected=want, got=got,
                     why="Every caller of f gets the wrong number.")

   if __name__ == "__main__":
       harness.run(test_one_input)
   ```

3. Optional seeds in `projects/<name>/seeds/<target>/`.

The workflows pick up new projects and targets automatically.

## License

MIT
