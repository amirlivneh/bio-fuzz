# bio-fuzz

Continuous, coverage-guided fuzzing for open-source life-science software, in the spirit of
OSS-Fuzz.

**[Coverage dashboard](https://amirlivneh.github.io/bio-fuzz/)**: line coverage, corpus growth
and open issues for every project, updated after each fuzzing run.

bio-fuzz continuously fuzzes life-science libraries, such as chemprop, MONAI, Biopython, anndata, Scanpy, ESM, Biotite, scikit-bio and BLAST+,
to find wrong results as well as crashes and hangs. Each harness checks its output against an independent
calculation or a known property, such as a rotated input giving a matching output. It fuzzes each
API's settings and parameters together with its input data, and it files a GitHub issue for each
finding.

## Projects

| Project | Upstream | Issues | Targets |
|---|---|---|---|
| [`chemprop`](projects/chemprop) | [chemprop/chemprop](https://github.com/chemprop/chemprop) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+chemprop%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) | `molgraph`, `featurizer_settings`, `reaction`, `mol_featurizers`, `data_pipeline`, `metrics`, `model`, `train_config`, `uncertainty`, `mol_atom_bond`, `mab_cli`, `options`, `loaders`, `public_names`, `mixed_batches` |
| [`monai`](projects/monai) | [Project-MONAI/MONAI](https://github.com/Project-MONAI/MONAI) `dev` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+monai%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) | `spatial`, `spacing`, `compose`, `patches`, `intensity`, `metrics`, `losses`, `sliding_window`, `networks`, `datasets`, `postprocessing`, `boxes`, `io`, `network_zoo`, `transform_zoo`, `inferers`, `score_zoo`, `detection`, `interactive`, `pathology`, `detection_pipeline`, `engines`, `readers`, `auto3dseg`, `bundle`, `data_utils`, `net_utils`, `generative`, `utilities`, `apps`, `extras`, `inverse`, `integrations`, `prompts`, `federated`, `parts`, `toolbox`, `ignore_index`, `options`, `settings`, `functions`, `outputs`, `inputs_kept`, `number_types`, `copies`, `half_precision`, `seeds`, `nrrd_layouts`, `dicom_layouts`, `dicom_segments`, `fewer_steps`, `detection_scores`, `stain_colors`, `guided_maps`, `saliency_batches`, `image_likelihood`, `split_volumes`, `grid_cells`, `slide_levels`, `aperio_slides`, `repeated_maps`, `batched_tta`, `nuclei_filter`, `smooth_resize`, `organ_channels`, `nuclei_patches`, `organ_names`, `click_tools`, `ecg_signals`, `peaks_and_maps`, `inference_extras`, `image_values`, `result_files`, `frames_and_fields`, `unused_options`, `codebook`, `loader_seeds`, `gpu_readers`, `nnunet_batches` |
| [`biopython`](projects/biopython) | [biopython/biopython](https://github.com/biopython/biopython) `master` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+biopython%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) | `seq`, `seqio`, `align`, `features`, `seqio_files`, `align_files`, `searchio`, `phylo`, `motifs`, `pdb_files`, `records`, `sequtils`, `restriction`, `pairwise2`, `cluster`, `tree_build`, `codon`, `blast_legacy`, `traces`, `plates`, `fields`, `search_results`, `structure_edit`, `options`, `settings`, `functions`, `tree_files`, `copies`, `tree_names`, `tool_layouts`, `blast_tables`, `archive_files`, `uniprot_pairs`, `chain_files`, `chain_names`, `insdc_headers`, `search_outputs`, `hhsuite_profiles`, `paml_models`, `dn_ds_fit`, `tree_methods`, `duplex_strands` |
| [`anndata`](projects/anndata) | [scverse/anndata](https://github.com/scverse/anndata) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+anndata%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) | `io`, `subset`, `concat`, `backed`, `text`, `lifecycle`, `sparse_lifecycle`, `accessors`, `collection`, `arrays`, `object`, `files`, `merge`, `indexing`, `copies`, `view_values`, `text_names`, `lazy_files`, `selections`, `joined_files` |
| [`scanpy`](projects/scanpy) | [scverse/scanpy](https://github.com/scverse/scanpy) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+scanpy%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) | `preprocessing`, `rank_genes`, `hvg`, `neighbors`, `tools`, `readers`, `workflow`, `integration`, `getters`, `recipes`, `files`, `dask`, `plots`, `trajectory`, `graph_choice`, `options`, `settings`, `matrix_types`, `marker_groups`, `cell_order`, `destinations`, `number_groups`, `nullable_columns`, `geo_files`, `harmony_theta`, `duplicate_names`, `gene_sets`, `label_transfer`, `pseudotime`, `batch_names`, `count_types` |
| [`esm`](projects/esm) | [Biohub/esm](https://github.com/Biohub/esm) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+esm%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) | `structure`, `affine`, `metrics`, `msa`, `tokenizers`, `misc`, `sampling`, `complex`, `esmc`, `inputs`, `fold`, `esm3`, `molecular`, `assembly`, `guided`, `client`, `distributed`, `widgets`, `cif_files`, `comparisons`, `pdb_numbering`, `modified_residues`, `msa_formats`, `packed_proteins` |
| [`biotite`](projects/biotite) | [biotite-dev/biotite](https://github.com/biotite-dev/biotite) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+biotite%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) | `pairwise`, `align_tools`, `kmers`, `seq`, `seq_io`, `annotation`, `seq_files`, `phylo`, `geometry`, `celllist`, `bonds`, `atoms`, `pdb`, `pdbx`, `mol_files`, `struct_files`, `trajectories`, `rna`, `struct_tools`, `struct_extras`, `apps`, `viennarna`, `mmseqs`, `databases`, `plots`, `interfaces`, `options`, `conversions`, `matrices`, `settings`, `large_files`, `large_structures`, `gff_layouts`, `dcd_boxes`, `pdb_simulation`, `dssp_gaps`, `mmseqs_program`, `surface_points` |
| [`scikit-bio`](projects/scikit-bio) | [scikit-bio/scikit-bio](https://github.com/scikit-bio/scikit-bio) `main` | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+scikit-bio%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) | `seq`, `seq_distance`, `pair_align`, `align_path`, `msa`, `tree`, `tree_edit`, `tree_build`, `compact_tree`, `diversity`, `matrix`, `distance_stats`, `ordination`, `composition`, `seq_files`, `annotations`, `sampling`, `sample_stats`, `substitution`, `abundance_tests`, `multiomics`, `other_files`, `helpers`, `table_formats`, `options`, `measures`, `settings`, `number_types`, `copies`, `sample_order`, `number_names`, `gff_layouts`, `vegan_results`, `deep_samples`, `array_libraries` |
| [`blast`](projects/blast) | [ncbi/ncbi-cxx-toolkit-public](https://github.com/ncbi/ncbi-cxx-toolkit-public), newest release | [Verified issues](https://github.com/amirlivneh/bio-fuzz/issues?q=is%3Aissue+is%3Aopen+label%3A%22project%3A+blast%22+label%3A%22triage%3A+llm-verified%22%2C%22triage%3A+human-verified%22) | `table`, `formats`, `same_search`, `filters`, `database` |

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
