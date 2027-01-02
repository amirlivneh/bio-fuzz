# Adding a project

1. `projects/<name>/project.yaml`:

   ```yaml
   name: mylib
   display_name: MyLib
   description: One line about the project.
   repo: https://github.com/org/mylib
   branch: main
   packages: [mylib]            # instrumented and measured for coverage
   python: "3.12"               # optional: the Python version CI uses (default 3.12)
   install:
     - pip install "mylib @ git+https://github.com/org/mylib@{commit}"
   build_native: python setup.py build_ext --inplace  # optional: compiles C modules for `biofuzz bisect`
   native_sources: [src/rust, Cargo.toml]  # optional: what build_native compiles outside of the packages
   # (build_native runs in a checkout of the older version; $PROJECT_DIR is the folder of this file)
   renamed_parameters: {new: old}  # optional: lets `biofuzz bisect` call older versions
   targets:                     # optional per-target settings
     slow_target: {timeout: 120, max_seconds: 12600, workers: 2, plateau_seconds: 0, dict: smiles}
   release_command: mytool --version  # only for released programs that are not a Python package: no bisect (projects/blast)
   coverage_build: python projects/mytool/build_coverage.py  # optional, with release_command: builds programs that record their lines (biofuzz/programs.py); may contain {commit}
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

   In an issue, the `print` of the script becomes an `assert` when its value is the one that `check` got. When the script
   shows the wrong value in another way, say how to compute it in `projects/<name>/asserts.py`
   ([`biofuzz/asserts.py`](../biofuzz/asserts.py) lists the forms). The names are those of `check=`:

   ```python
   PROOFS = {"f matches reference": ("value", "mylib.f(x)[0]")}
   ```

   Give `harness.code` every step as code, also the odd value that causes the failure. A step in a comment
   (`# a nested list stored in uns`) gives a script that passes while the bug exists. After such a correction, start
   the `refresh-scripts` workflow with the issue numbers. It then also renews the scripts of crashes and hangs.

   For bugs that need several calls on one object or file, write a `stateful.Machine` instead of
   `test_one_input`. The start of [`biofuzz/stateful.py`](../biofuzz/stateful.py) has an example and the rules.

3. Optional seeds in `projects/<name>/seeds/<target>/`.

The workflows pick up new projects and targets automatically.

## Findings that are not worth an issue

Before you commit a harness, run it for a few minutes and check every finding by hand. Each one must be a bug that a
user can meet with ordinary input. Fix the harness when a finding is a mistake of the test, the right answer to bad
input, or a bug that only empty, tiny or contrived input shows. These causes were seen most often:

| Cause | How to avoid it |
| --- | --- |
| The file is damaged in a way that no program writes: control bytes, numbers of 20 digits | Skip it before the check. See `plausible` and `complete_blast` in `projects/biopython/harnesses/filefuzz.py`. A count larger than the file is different: test that the reader neither hangs nor makes up data, and accept every error (`read_promise`) |
| The error comes from reading the damaged input, inside a block that tests what happens afterwards | Read the whole input first, inside `harness.rejects()`, and test only what was accepted |
| Seeds are cut in the middle, so no seed is a complete file | Shorten test files by whole records |
| The value is outside the documented range, or a required option is missing | Draw only values that the documentation allows |
| Input is empty, has one element or one constant value | Start from sizes that people use, for example `max(p.int(0, 9), 2)`; test the empty case only if the documentation names it |
| A file holds a container without content: a phyloXML `<phylogeny>` without a `<clade>` gives a tree without a root | Skip the empty object after the file is read. See `test_one_input` in `projects/biopython/harnesses/fuzz_phylo.py` |
| All values are equal because the fuzzer ran out of bytes: all atoms on one point, a gene with one value | Add the drawn values to a fixed, realistic base. See `_layout` in `projects/esm/harnesses/esmgen.py` |
| Rounding decides the result: ties, a value on a bin edge or at a cutoff | Skip values close to the edge, or accept both answers |
| Two means are equal in the reference only because both sums round to the same number, so another way to add breaks the tie and changes the ranks | Compare ranks only when each tie is exact: whole numbers, or the same values in every cell. See `rounded_ties` in `projects/scanpy/harnesses/fuzz_vs_scipy.py` |
| A constant image has a value so large that its sum is rounded, so its spread is not exactly 0 | Use whole numbers whose sum is exact. See `exact` in `projects/monai/harnesses/fuzz_intensity.py` |
| The expected color of a label map treats 1 and 1.0 alike, but a Matplotlib color map reads a whole number as an index | Take the expected color from the color map. See `mode_label_colors` in `projects/monai/harnesses/fuzz_frames_and_fields.py` |
| Two decimals are compared with `==` after a sum or a difference: `2.05 - 0.05` is not exactly 2 | Allow a small difference, also when the result should be a whole number |
| Two options that nobody combines, such as patches of one voxel with an overlap | Correct one of them after the draw |
| The function refuses the input, but with another type of error than the test expects | Accept every refusal |
| The tolerance is a guess | Derive it from the precision and size of the values, or compare in float64 |
| The reference is wrong or uses another convention | Check the reference on published or hand-computed values first |
| Values depend on the order of a set, the time, a version string or random numbers | Sort them, remove them, or set the seed |
| An optional dependency is missing | Add it to `install`, or skip the function |
| The expected value comes from the first model of a stack, but the call covers all models | Compute it from everything that the call covers |
| A sparse matrix is made dense, so its zeros no longer mean "not stored" | Build the dense input directly, for example with all pairwise distances |
| Two runs with one seed differ, because the algorithm is not reproducible for equal rows | Repeat the call, and compare only when the repeat agrees |
| One bug fails on several lines, or with another error for each input | Report it under one check name, or let the input reach one of the lines |
| Two functions that a test checks separately share the line with the bug: a reversed slice of a `sparse_dataset` and of a backed object | Give both the same check name for the inputs that reach this line. See `backwards` in `projects/anndata/harnesses/fuzz_backed.py` |
| Two lines of the output can hold one line of the input: `bcftools merge -m none` puts T>A in the line TA>AA,AG of another file, and a third file adds the line T>A,TG | Take the line that has the values of the input, before the check counts lines. See `has_value` in `projects/bcftools/harnesses/fuzz_merge.py` |
| The check name depends on the input, so one bug gets several names: the two halves of a range change places, with or without a question mark | Take the name from the wrong result. See `cause` in `projects/hgvs/harnesses/fuzz_ranges.py` |
| A change gives exactly the letters of the reference, so the project calls it "no change" (`=`), but the test expects a replacement | Expect `=` for every kind of change that can give these letters. See `clear` in `projects/hgvs/harnesses/fuzz_gaps.py` |
| A bug reads memory that was never set, so each run ends in another way: a wrong number, an error or a crash | Give all of them one check name for the inputs that reach the bug. See `dies` in `projects/bcftools/harnesses/bcfgen.py` |
| Tiny test genes put two rare places next to each other: a gap of the alignment and the start or stop codon | Skip the input that covers both |
| A new check in one target meets a bug that a check of another target already reports | Search the open issues of the function first, and skip that case in the new check. See `back` in `other_rows` of `projects/biopython/harnesses/fuzz_alignment_ops.py` |
| One line reads whole and decimal numbers, so the same bad text gives two messages (`invalid literal for int()`, `could not convert string to float`) | Nothing to do: the bug key treats both messages as one (`_NOT_A_NUMBER` in `biofuzz/bugs.py`) |
| The result is of another type than the test expects, such as a list instead of text | Check the type before the comparison |
| Two rows, atoms or images are equal, or a row is empty: a kernel width is 0, or a cosine or correlation distance is undefined | Check the property only when all rows differ, and do not give such distances to another function. See `ordinary_cells` in `projects/scanpy/harnesses/fuzz_neighbors.py` |
| Two components have the same variance, so rounding rotates them | Compare only the components that `scgen.distinct` names |
| A component has two largest values with opposite signs and the same size, so rounding picks its sign | Compare such components up to their sign. See `same_result` in `projects/scanpy/harnesses/fuzz_tools.py` |
| An iteration of the project stops early for a few points in a special position: the spatial median of four samples lies on one of them | Skip the input when a longer iteration ends at another place. See `median` in `projects/scikit-bio/harnesses/fuzz_distance_stats.py` |
| A permutation test of 4 or 5 samples has few different orders, and many of them tie with the observed one | Check the p-value from 6 samples on |
| Two percentiles differ by less than the rounding of the voxels around them, so the range between them is empty | Compare the range with the largest value of the image, not with its own ends. See `largest` in `projects/monai/harnesses/fuzz_intensity.py` |
| A new release of a library moves a check from Python to C, so its refusal looks like a crash of the project: `np.min` of an empty array since NumPy 2.6 | Give the function an input of a usual size, so that it does not refuse it. See `sink_mode` in `projects/monai/harnesses/fuzz_transform_zoo.py` |
| A missed limit also makes the call run for minutes, so one bug gives a wrong result and a hang | Stop the call from inside, and report the missed limit. See `stop_after` in `projects/scikit-bio/harnesses/fuzz_pair_align.py` |
| A gene has one value other than 0 in all cells: rounding decides whether its variance is 0 | Leave it out. Compare the spread with the size of the values, not with 0 |
| All cells of a table are equal, so rounding decides whether the PCA solver fails or returns a variance of about 1e-16 | Skip the step when no gene varies by more than a rounding error. See `pca` in `projects/scanpy/harnesses/fuzz_workflow.py` |
| Many slow but normal calls on one input add up to the time limit, and the hang gets the name of the call that happens to run last | Call the slow function once for each item, and only for items of a usual size. See `LONGEST` in `projects/biopython/harnesses/fuzz_motifs.py` |
| The settings leave nothing to work on: all genes are excluded, the mask has one cell, the crop has one voxel, three zooms in a row leave no voxel | Skip these settings. A later step can hide them, such as a padding that makes the empty image large again. See `emptied` in `projects/monai/harnesses/fuzz_inverse.py` |
| The graph falls into parts, and the start lies in a part of one or two cells | Check that the graph is connected first |
| The test network returns its input itself, and the function writes into the result | Return a copy, as a real network does |
| The expected order comes from the test and not from the call | Build the expected value in the order of the arguments |
| The format does not say what its letters or marks mean: `ARKVN` is also DNA with mixed bases, and `.` means none in GFF3 | Skip such text, or compare what it means |
| One replacement leaves a new match: `:0:0]` becomes `:0]` | Remove all of them with one pattern |
| One value lies exactly on a border that the drawing or the format chooses, such as a gene that ends where a line of the figure ends | Skip this value. With random genes on a genome it almost never happens. See `linked_tracks` in `projects/biopython/harnesses/fuzz_graphics.py` |
| A bug that one check reports also changes a later result, such as the saved file | Test for the cause when the later check fails, and use the name of the first check. See `foreign_atoms` in `projects/biopython/harnesses/fuzz_structure_edit.py` |
| A wrong value changes from call to call (memory that was never set), so the first check passes by chance and a later one fails | Give the same check name to every check that can meet this value. See `_compare_rows` in `projects/chemprop/harnesses/fuzz_cuik.py` |
| Two readers get one file in different ways: one opens it as UTF-8, the test decodes it as Latin-1 for the other | Give both readers the same encoding and the same line ends, for example with `io.TextIOWrapper(io.BytesIO(body))` |
| Two calls spell one result differently, and the documentation says so: Biopython writes RNA with U for a record and with T for its sequence | Compare what both spellings mean. See `as_dna` in `projects/biopython/harnesses/fuzz_seqio_files.py` |
| A name or a type holds only marks that the format uses itself: a sequence called `*` in ClustalW, a percent sign in a GFF3 type | Skip such names |
| The documentation says that the default setting gives this result, and names an option that avoids it: whole numbers wrap around in MONAI's `ShiftIntensity` unless `safe=True` | Test the option that promises the right result |
| One function is a thin wrapper of another, or several functions write through one helper: `PathologyProbNMS` and `ProbNMS` | Give them one check name. When an issue is open, use the name in its signature |
| Another library reads a number from text, and its last digit differs: SQLite reads `-7.363178687` one rounding step lower | Put the limit of a query between two values, never on one. See `samples` in `projects/scikit-bio/harnesses/fuzz_annotations.py` |
| Two items have equal values at a quantile, so rounding decides which one is below it, and a search starts from another point | Compare only when all values differ. See `apart` in `projects/scikit-bio/harnesses/fuzz_composition.py` |
| An angle comes from `arccos` of a number close to 1, which rounds, so the angle is off by up to 3e-8 radians: Biopython's `coord_space` for two atoms on a line along the Z axis | Set the limit from that error and the size of the coordinates. See `frame_limit` in `projects/biopython/harnesses/fuzz_internal_coords.py` |
| An iterative search has several end points on a small table, so rounding decides where it ends: the bias of `ancombc` with fewer than about 15 features | When the results differ, repeat the first call on counts changed by a rounding error, and skip the input if that also changes the result. See `order_of_table` in `projects/scikit-bio/harnesses/fuzz_composition.py`, `same_study` in `projects/scikit-bio/harnesses/fuzz_abundance_tests.py` and `unstable` in `projects/scikit-bio/harnesses/fuzz_table_formats.py` |
| A covariance is computed in float32, and a gene with a large mean hardly varies: `sc.pp.pca(svd_solver='covariance_eigh')` gives a variance of 1e-6 instead of 0 | Add the rounding error of the mean square to the tolerance, once per row, because a sparse product adds the rows one by one. See `pca` in `projects/scanpy/harnesses/fuzz_neighbors.py` |
| A check assumes an upper limit that the project does not document: a PAGA connectivity of `model='v1.0'` can exceed 1 | Compare with the formula of the model. See `paga` in `projects/scanpy/harnesses/fuzz_tools.py` |
| More items are asked for than have a score: a gene without counts has no dispersion, so Scanpy cannot select it | Count only the items that have a score. See `scored` in `projects/scanpy/harnesses/fuzz_hvg.py` |
| Groups of one or two genes have no spread, so their scores are 0/0, infinite or a rounding error | Skip the input when a group has no spread. See `rounded` in `projects/scanpy/harnesses/fuzz_options.py` |
| One batch has no counts at all | Skip the input: such a batch does not pass the first quality check of an analysis |
| The format allows a character in free text, but the real files do not use it: an equals sign in the group names of GEO data sets | Look at a sample of real files first |
| A seeded result differs from run to run only on some input, and a second run agrees by chance: scikit-learn's t-SNE on a sparse table with many equal cells | Skip that input by its cause, not by one repeat. See `outputs` in `projects/scanpy/harnesses/fuzz_tools.py` |
| The reference comes from an iterative optimizer that stops before the best value and still reports success: statsmodels' `MixedLM` when the groups do not differ | Compare the likelihood of both answers with a dense search, and use the other library only where it reaches the best value. See `reml` in `projects/scikit-bio/harnesses/fuzz_multiomics.py` |
| A fixed limit for data with random noise: with few atoms, the noise alone is larger once in about 100 inputs | Compute the limit from the noise of this input. See `symmetry_copy` in `projects/biopython/harnesses/fuzz_structure_tools.py` |
| Part of an output is padding that nobody reads: ESMFold2 also returns coordinates for empty atom slots, and rounding decides them when the complex has two atoms | Compare only the real entries. See `same_outputs` in `projects/esm/harnesses/fuzz_fold.py` |
| A formula divides two lengths that are equal at the edge of its range, and rounding makes the ratio larger than 1, so the reference is not a number: two spheres that just touch | Give every ratio the same range check. See `two_atom_area` in `projects/biotite/harnesses/fuzz_surface_points.py` |
| The text pieces of a generator form a line that no real file has: an indented semicolon in a multi-line CIF text | Count such lines in a sample of real files, then skip them. See `INDENTED` in `projects/biotite/harnesses/fuzz_pdbx.py` |
| A fast search drops weak candidates by a quick first score, so a limit removes a hit whose final score passes: `-evalue` and `-max_target_seqs` in BLAST+ | Read which stage applies the limit. The quick score can also depend on the strand or on the other queries. Report a lost hit only when it holds a piece that clearly passes. See `pieces` in `projects/blast/harnesses/blastgen.py` |
| One broken alignment makes many values and formats wrong, so one bug gets an issue for each: `-use_sw_tback` in BLAST+ | Recognize the broken alignment once and skip the checks that depend on it, while one check still reports the bug. See `starts_with_gap` in `projects/blast/harnesses/blastgen.py` |
| Two alignments of one place have the same score but very different lengths, and the program may report either: 25 or 55 letters in BLAST+ | Accept a result with at least the same score when either one covers most of the other. See `missing` in `projects/blast/harnesses/blastgen.py` |
| A search stops at a long gap, and only a chance hit joins the two sides, so a stricter limit splits the alignment: `-evalue` in BLAST+ | Raise the drop-off of both alignment stages, so that the gap never stops the search. See `-xdrop_gap_final` in `projects/blast/harnesses/fuzz_filters.py` |
| A structure is too short for the method: a Protein Blocks letter needs the complete backbone of five residues in a row, so a peptide of five residues without one atom has none | Accept the refusal when no residue has a letter. See `no_blocks` in `projects/biotite/harnesses/fuzz_struct_extras.py` |
| The first pass of a search has its own limit for long gaps and weak starting pieces, which no option raises, so an option that works on the first pass loses the joined alignment: `-subject_besthit` in BLAST+ | Compute from the alignment whether the first pass can find it as a whole, and check only those hits. Take the score of the starting piece from the program itself. See `found_at_once` and `best_piece` in `projects/blast/harnesses/blastgen.py` |
| The harness raises a setting far above its default, and a fast mode of the program loses its best result only then: `-xdrop_gap 1000` with megablast in BLAST+ | Ask the slower, exact mode for the same result before the report, and skip the check when it shows what the fast mode lost. See `exact_hits` in `projects/blast/harnesses/blastgen.py` |
| The program aligns to the left and to the right of a start point, and a gap around this point costs its opening price twice, so the score in repeats is slightly too low: BLAST+ | Accept a score that is lower by exactly one gap opening when the alignment has a gap of two or more letters. Every other difference still fails. See `gap_paid_twice` in `projects/blast/harnesses/fuzz_table.py` |
| A piece of another repeat lies inside a hit but pairs other letters, so the check takes the wrong starting score: `-subject_besthit` in BLAST+ | Accept only pieces whose letter pairs are part of the alignment. See `best_piece` in `projects/blast/harnesses/blastgen.py` |
| A setting far above its default lets a weak alignment run on into another repeat and hide the better one: `-evalue` with `-xdrop_gap 1000` in BLAST+ | Before the report, repeat both searches with the default setting. Report the loss only when it is there too. See `without_drop_offs` in `projects/blast/harnesses/blastgen.py` |
| A file reader runs for minutes only when two numbers of one header are damaged together: entries of 0 bytes, and billions of them | Skip this combination, and still test each damaged number alone. See `endless_abi` in `projects/biopython/harnesses/filefuzz.py` |
| A softmax in float32 adds the exponentials of all bins one by one, so the loss of a very confident prediction is off by about 2e-6 | Let the tolerance grow with the number of bins. See `pae_loss` in `projects/esm/harnesses/fuzz_metrics.py` |
| A convention decides between two correct descriptions of one place, and only a single base is concerned: the middle base of an intron with an odd length in hgvs | Accept both names there, and still check that the name leads to the right place. See `middle` in `projects/hgvs/harnesses/fuzz_mapping.py` |
| The number of steps of a numerical integral depends on a tie, such as a jaw exactly on the line between two leaf pairs, so two correct sums differ by 0.01% | Move the input off the tie. See `scene` in `projects/pymedphys/harnesses/fuzz_metersetmap.py` |
| A search grows with its result, and the documentation names an option that limits it, so a very bad match takes minutes | Skip matches that are far outside the useful range. See `slow` in `projects/pymedphys/harnesses/fuzz_gamma.py` |
| The file leaves out the only position of a variant, or shows the reference there, but the test still expects the variant in the result | Remove the variant from the expected result too. See `unseen` in `projects/pharmcat/harnesses/fuzz_lowest_function.py` |
| The model gives a new item the place after the last one, but the project takes the first free place | Follow the rule of the format. See `place` in `projects/pydicom/harnesses/fuzz_dataset_edit.py` |
| The test puts an element at the end of a file, but the format puts another one after it, such as the digital signatures after the pixel data of a DICOM file | Compare in the order of the format, and expect nothing after the point where the documentation says that reading stops. See `in_order` in `projects/pydicom/harnesses/fuzz_file_roundtrip.py` |
| One slow file opens two hang issues, because the reader runs several loops over the same number from the file and the timer stops in any of them: the number of sequences in a PHYLIP header | Name the hang after the reader. See `READER_STEPS` in `biofuzz/harness.py` |
| The test plants a strong signal in random data and expects it to win, but in a few cells another gene separates the groups better by chance | When the planted answer does not win, compare with the same statistic from another library. See `top_gene` in `projects/scanpy/harnesses/fuzz_marker_groups.py` |
| Two programs or books define the sign of one number in different ways: Lewontin's D' of bcftools is never negative, because D is divided by a limit of the same sign | Read how the project divides, and compare with that definition. See `linked` in `projects/bcftools/harnesses/fuzz_site_plugins.py` |
| A joined file lists its chromosomes in the order of the first input file, and the format allows that order | Compare the lines of each chromosome, not the order of the chromosomes. See `join` in `projects/bcftools/harnesses/fuzz_site_plugins.py` |
| One bug makes a later check fail too, so each combination of bugs gets its own issue: overlaps after the first chromosome in `bcftools +remove-overlaps` | Let one check report the shared cause, and give the other checks input that does not meet it. See `overlaps` in `projects/bcftools/harnesses/fuzz_site_plugins.py` |

The daily review closes such issues and fixes their harness: [Reviewing new issues](issue-review.md).

## Bugs you already know

You often know a bug before continuous fuzzing reports it, because you read the code or saw the failure in a local
run while you wrote the test. Declare each one in `project.yaml` in the same commit as the test. The issue then
says so, and nobody takes the bug for a result of the search:

```yaml
known_when_written:
  - match: "^wrong result: f matches reference$"  # regular expression, searched in the signature
    how: read          # read (in the project's code), local run, or reported (somebody had reported it)
    targets: [exact]   # optional
```

`biofuzz run` prints the signature of each finding. This list only adds a line to the issue. To file no issue at all,
use `known_issues`.
