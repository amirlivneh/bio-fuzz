# bio-fuzz

Continuous, coverage-guided fuzzing for open-source life-science software, in the spirit of
OSS-Fuzz.

**[Coverage dashboard](https://amirlivneh.github.io/bio-fuzz/)**: line coverage, corpus growth
and open issues for every project, updated after each fuzzing run.

bio-fuzz continuously fuzzes life-science libraries, such as chemprop, MONAI, Biopython, anndata, Scanpy, ESM, Biotite, scikit-bio, BLAST+, PyMedPhys, hgvs, bcftools, pydicom and PharmCAT,
to find wrong results as well as crashes and hangs. Each harness checks its output against an independent
calculation or a known property, such as a rotated input giving a matching output. It fuzzes each
API's settings and parameters together with its input data, and it files a GitHub issue for each
finding.

## Projects

| Project | Upstream | Issues |
|---|---|---|
| [`chemprop`](projects/chemprop) | [chemprop/chemprop](https://github.com/chemprop/chemprop) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+chemprop%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) |
| [`monai`](projects/monai) | [Project-MONAI/MONAI](https://github.com/Project-MONAI/MONAI) `dev` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+monai%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) |
| [`biopython`](projects/biopython) | [biopython/biopython](https://github.com/biopython/biopython) `master` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+biopython%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) |
| [`anndata`](projects/anndata) | [scverse/anndata](https://github.com/scverse/anndata) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+anndata%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) |
| [`scanpy`](projects/scanpy) | [scverse/scanpy](https://github.com/scverse/scanpy) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+scanpy%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) |
| [`esm`](projects/esm) | [Biohub/esm](https://github.com/Biohub/esm) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+esm%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) |
| [`biotite`](projects/biotite) | [biotite-dev/biotite](https://github.com/biotite-dev/biotite) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+biotite%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) |
| [`scikit-bio`](projects/scikit-bio) | [scikit-bio/scikit-bio](https://github.com/scikit-bio/scikit-bio) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+scikit-bio%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) |
| [`pymedphys`](projects/pymedphys) | [pymedphys/pymedphys](https://github.com/pymedphys/pymedphys) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+pymedphys%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) |
| [`blast`](projects/blast) | [ncbi/ncbi-cxx-toolkit-public](https://github.com/ncbi/ncbi-cxx-toolkit-public), newest release | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+blast%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) |
| [`hgvs`](projects/hgvs) | [biocommons/hgvs](https://github.com/biocommons/hgvs) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+hgvs%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) |
| [`bcftools`](projects/bcftools) | [samtools/bcftools](https://github.com/samtools/bcftools) `develop` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+bcftools%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) |
| [`pydicom`](projects/pydicom) | [pydicom/pydicom](https://github.com/pydicom/pydicom) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+pydicom%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) |
| [`pharmcat`](projects/pharmcat) | [PharmGKB/PharmCAT](https://github.com/PharmGKB/PharmCAT) `development` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+pharmcat%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) |

What each target checks: [docs/targets.md](docs/targets.md).

## How it works

Each target is an [Atheris](https://github.com/google/atheris) (libFuzzer for Python) harness that
decodes the API, its settings and the data from the fuzzer input, calls the project, and checks the
answer against an independent reference or a property that must hold. A failed check is a **wrong
result**; an uncaught exception, native crash or hang is a **crash**.

Fuzzing runs every 6 hours on GitHub Actions against the latest upstream commit. Known bugs never
block it: a failure is recorded once per bug and fuzzing continues.

## Issues

Each new finding opens one issue in this repository (never upstream) with a plain statement of the
problem, why it matters, the input in readable form, and a standalone reproducer.
A later review checks each issue and sets its priority.
An **Introduced by** section names the upstream commit that caused the bug,
or says that a dependency did or that the bug is as old as the code. A **How it was found** section says whether
the test showed the bug at once or only after many inputs.

Not filed: errors a project most likely raises on purpose, findings that do not reproduce when
their input is replayed alone, and crashes in the harness itself.

## Running locally

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
biofuzz show projects/monai --commit dev | jq -r '.install[]' | sh     # install the project
biofuzz run projects/monai --target spatial --seconds 120              # fuzz, minimize, measure coverage
biofuzz reproduce projects/monai spatial input.bin                     # explain one input
biofuzz file-issues out/monai/spatial/report.json --repo OWNER/NAME --dry-run
python dashboard/build.py --artifacts out/monai --site site            # build the dashboard locally
```

`biofuzz run` writes `out/<project>/<target>/` with `report.json`, `stats.json`, `coverage.json`,
`coverage-html/` and `findings/`.

## More

* [How it works](docs/how-it-works.md): signatures, issue upkeep, the upstream-status pass
* [Continuous fuzzing](docs/continuous-fuzzing.md): the workflows, corpus and dashboard
* [Reopened issues and flakiness](docs/flaky-issues.md): how reopened issues are investigated and fixed
* [Reviewing new issues](docs/issue-review.md): which findings stay open, and how the others are closed for good
* [Failed workflow runs](docs/ci-failures.md): how failed CI and fuzzing runs are investigated and fixed
* [Adding a project](docs/adding-a-project.md)

## License

MIT
