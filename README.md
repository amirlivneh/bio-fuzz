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
| [`chemprop`](projects/chemprop) | [chemprop/chemprop](https://github.com/chemprop/chemprop) `main` | `molgraph`, `featurizer_settings`, `reaction`, `mol_featurizers`, `data_pipeline`, `metrics`, `model`, `train_config`, `uncertainty`, `mol_atom_bond`, `mab_cli` |
| [`monai`](projects/monai) | [Project-MONAI/MONAI](https://github.com/Project-MONAI/MONAI) `dev` | `spatial`, `spacing`, `compose`, `patches`, `intensity`, `metrics`, `losses`, `sliding_window`, `networks`, `datasets`, `postprocessing`, `boxes`, `io`, `network_zoo`, `transform_zoo`, `inferers`, `score_zoo`, `detection` |
| [`biopython`](projects/biopython) | [biopython/biopython](https://github.com/biopython/biopython) `master` | `seq`, `seqio`, `align`, `features`, `seqio_files`, `align_files`, `searchio`, `phylo`, `motifs`, `pdb_files`, `records`, `sequtils`, `restriction`, `pairwise2`, `cluster` |

What each target checks: [docs/targets.md](docs/targets.md).

## How it works

Each target is an [Atheris](https://github.com/google/atheris) (libFuzzer for Python) harness that
decodes the API, its settings and the data from the fuzzer input, calls the project, and checks the
answer against an independent reference or a property that must hold. A failed check is a **wrong
result**; an uncaught exception, native crash or hang is a **crash**.

Fuzzing runs every 6 hours on GitHub Actions against the latest upstream commit. Known bugs never
block it: a failure is recorded once per signature and fuzzing continues.

## Issues

Each new finding opens one issue in this repository (never upstream) with a plain statement of the
problem, why it matters, the input in readable form, a standalone reproducer, and a priority label.
An **Upstream status** block says which releases are affected, whether it is a regression, and
links related upstream issues.

Not filed: errors a project most likely raises on purpose, findings that do not reproduce when
their input is replayed alone, and crashes in the harness itself.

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

## More

* [How it works](docs/how-it-works.md): signatures, priorities, issue upkeep, the upstream-status pass
* [Continuous fuzzing](docs/continuous-fuzzing.md): the workflows, corpus and dashboard
* [Reopened issues and flakiness](docs/flaky-issues.md): how reopened issues are investigated and fixed
* [Adding a project](docs/adding-a-project.md)

## License

MIT
