# What the harnesses check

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
| `uncertainty` | conformal calibrators reach their promised coverage and use the documented score rank; NLL evaluators vs their formulas; z-scaling |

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
| `postprocessing` | AsDiscrete, KeepLargestConnectedComponent, FillHoles, RemoveSmallObjects and label filters vs scikit-image/SciPy references |
| `boxes` | box format conversions round trip; IoU/GIoU vs definitions; clipping, flipping and resizing boxes agree with the same operation on a mask |
| `io` | NIfTI write then read returns the same voxels and affine over dtypes, axis orders, size-1 axes and resampling options |

**DeepChem**:

| Target | Oracles |
|---|---|
| `metrics` | `dc.metrics.Metric` over every classification and regression score, multitask, thresholds and label formats vs scikit-learn/SciPy (differential); class labels vs one-hot give the same score; concordance index vs brute force; BEDROC independent of sample order |
| `transformers` | Normalization, MinMax, Log, Clipping, Power and Balancing transformers: `untransform` undoes `transform`; outputs have their documented properties (mean 0/std 1, range [0, 1], clipped, powers); balanced class weights; input dataset not modified |
| `splitters` | Random, index, stratified, group, scaffold, molecular-weight, MaxMin, Butina and fingerprint splitters over fractions and seeds: train/valid/test disjoint and covering, requested sizes, groups and scaffolds kept together, same seed same split, k-fold partitions |
| `featurizers` | Circular (Morgan) fingerprints, MACCS keys, RDKit descriptors and graph-convolution features over their settings: the same molecule written as different SMILES or as a Mol object gets the same features; fingerprints and descriptors match RDKit (differential), descriptors in the order requested; one node per atom and two edges per bond |
| `datasets` | random sequences of reshard, select, merge, copy and shuffles on DiskDataset vs an in-memory model: no sample lost, duplicated or mismatched |

**Boltz**:

| Target | Oracles |
|---|---|
| `alignment` | weighted rigid (Kabsch) alignment of Boltz-1 and Boltz-2 on random, planar, collinear, tiny and huge point clouds with weights and masks: rigid, no reflection, optimal vs a float64 NumPy Kabsch (differential), exact recovery of a rotation, v1 equals v2, batch independence; weighted RMSD vs NumPy |
| `lddt` | lDDT (global and per atom) vs its definition; perfect and rigidly moved predictions score 1; range [0, 1]; atom renumbering invariance; v1 equals v2 |
| `a3m` | A3M (plain and gzip) and CSV MSA parsers vs a reference parser over gaps, insertions, duplicates, rare residues, comments, taxonomy and `max_seqs`; CSV equals A3M |
| `schema` | prediction requests (YAML, FASTA, dictionary) with proteins, DNA, RNA, ligands, modified residues, copies and constraints: the chain, residue and atom tables match the request; constraints point at the named atoms; the same request written another way gives the same chains |

**Biomni** (the deterministic molecular-biology tools the agent calls):

| Target | Oracles |
|---|---|
| `restriction` | `digest_sequence` fragments vs Biopython's digestion (differential) over enzymes (including type IIS), planted sites and linear/circular topology; fragment coordinates; `find_restriction_sites` positions are 0-based as documented |
| `pcr` | `align_sequences` vs brute-force primer matching with one mismatch; every `pcr_simple` product starts with the forward primer and ends with the reverse primer's complement; the planted amplicon is found |
| `orfs` | `annotate_open_reading_frames` vs a brute-force ORF scan on both strands; every ORF is ATG..stop with correct coordinates, frame and translation; `filter_subsets` drops only what the docstring says |
| `primers` | `design_primer` returns a primer inside the window that meets the GC/Tm limits; same answer for lowercase sequences; `find_sequence_mutations` vs its definition |
