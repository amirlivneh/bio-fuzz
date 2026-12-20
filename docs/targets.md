# What the harnesses check

**chemprop**:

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
| `mol_atom_bond` | `MolAtomBondMPNN` (molecule, atom and bond predictions from one network) over message passing, predictor kinds, constrainers and extra descriptors: one row per atom and bond, batching does not matter, constrained predictions sum to the constraint, save and reload, finite training loss |
| `mab_cli` | `chemprop train` + `chemprop predict` for mol-atom-bond models over datasets, task types, target groups, constraints, extras and uncertainty methods, and prediction with chemprop's shipped example models: one row per molecule, one value per atom and bond, same file twice |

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
| `network_zoo` | 56 network architectures (auto-encoders, classifiers, ResNet, DenseNet, EfficientNet, SENet, UNETR, SwinUNETR, ViT, VQ-VAE, AutoencoderKL, diffusion UNet, ControlNet, HoVerNet, DiNTS, NaViT, Restormer, VISTA3D, ...) built from fuzzed settings: finite output, same output twice, alone and in a batch, and after a `state_dict` round trip; NaViT also gives the same result for images packed into one sequence |
| `transform_zoo` | about 150 array transforms (intensity, utility, post-processing, spatial, crop and pad, smooth fields, signals, MixUp) and their dictionary twins on 1-D, 2-D and 3-D images: same call gives the same result, NumPy input equals PyTorch input, dictionary transform equals array transform |
| `inferers` | `PatchInferer`, `SliceInferer` and `SlidingWindowInfererAdapt` give back the image with an identity network; diffusion, latent diffusion and ControlNet inferers with DDPM, DDIM, PNDM and rectified-flow schedulers sample reproducibly; saliency maps |
| `score_zoo` | about 30 losses and 25 metrics over their settings: finite loss and gradient, same call gives the same result, batch order does not matter, a metric fed in two calls equals one call |
| `detection` | `monai.apps.detection`: box coding round trip, flips, rotations and zooms undo themselves, mask round trip, clipping, anchors per cell, ATSS matching, non-maximum suppression, COCO score of a perfect prediction |
| `interactive` | `monai.apps` DeepGrow, DeepEdit and NuClick click transforms: a click stays on its object through crops, resizes and restores; guidance signals are non-zero where the clicks are; label splitting and merging round trip |
| `pathology` | `monai.apps.pathology`: HoVerNet instance maps, boundaries, centroids and types vs the drawn nuclei, array vs dictionary transforms; stain extraction and normalisation; `HoVerNetLoss`; the HoVerNet sliding-window inferer; probability-map NMS |
| `detection_pipeline` | detection dictionary transforms (affine, zoom, flip, rotate, crop, mask conversion) on images with boxes drawn into them: each box still frames its object, and inverses restore it; `RetinaNetDetector` training losses and inference over backbones and samplers |
| `engines` | `SupervisedTrainer`, `SupervisedEvaluator`, `EnsembleEvaluator`, `GanTrainer` and `AdversarialTrainer` with their handlers: iteration counts, checkpoints that reload, metric handlers vs the metric classes, batch-size invariance; learning-rate schedulers vs their formulas; `Novograd`, `LearningRateFinder`, `generate_param_groups` |
| `readers` | files written with nibabel, pydicom, pynrrd, ITK, Pillow, NumPy and tifffile, read with every MONAI reader that accepts them: each voxel comes back with its value at its world position; two readers of one file agree; whole-slide regions and levels; the ITK bridge round trip |
| `auto3dseg` | the Auto3DSeg dataset report vs NumPy and SciPy: image, foreground and per-label statistics, connected components, histograms, the dataset summary, `DataAnalyzer` report files, and the helper functions |

**Biopython**:

| Target | Oracles |
|---|---|
| `seq` | `Seq` and `MutableSeq`: complement and reverse complement vs the IUPAC table; `translate` vs every NCBI codon table over `to_stop`, `stop_symbol`, `gap`, DNA/RNA; `count`, `find`, `split`, slicing vs Python strings; `gc_fraction` vs a direct count |
| `seqio` | write then read gives the same records for FASTA, tab, FASTQ variants, QUAL, GenBank, EMBL (with features), SeqXML, nib and for Clustal, Stockholm, PHYLIP, NEXUS, MAF alignments; the file is stable when rewritten; `convert`, `index` and `to_dict` agree with `parse` |
| `align` | `PairwiseAligner` (global/local, match/mismatch or BLOSUM62/PAM250, affine gaps, strand) vs an independent Gotoh implementation; every returned alignment has the score it reports and is made of the input sequences |
| `seqio_files` | each of the 49 formats `SeqIO.parse` reads, fed file bytes that start from Biopython's own test files: slices and reverse complements have the right length; a record written in another format and read back has the same letters |
| `align_files` | each format `Bio.Align.parse` and `AlignIO` read (A2M, BED, bigBed, chain, Clustal, EMBOSS, Exonerate, HHR, MAF, MSF, PSL, SAM, Stockholm ...): coordinates stay inside the sequences; rows agree with `shape`; a column slice equals the same slice of each row; Clustal, FASTA, PHYLIP and Stockholm round trips keep the rows |
| `searchio` | the 18 `SearchIO` formats (BLAST, BLAT, HMMER, Exonerate, FASTA, HH-suite, Infernal, InterProScan) and the `Bio.Blast` readers: hits are found under their ids; an accept-all filter keeps every hit; ids survive write and read |
| `phylo` | Newick, NEXUS, phyloXML, NeXML and PAML result files: tip counts agree between methods; distances add up through the common ancestor; ladderizing, Newick round trips and self-consensus keep the tips |
| `motifs` | JASPAR, MEME, MAST, TRANSFAC, AlignAce, Cluster Buster, XMS and PFM files: reverse complement twice is the identity; PWM columns sum to 1; the consensus gets the maximum PSSM score; `search` agrees with `calculate`; JASPAR and PFM round trips keep the counts |
| `pdb_files` | PDB, mmCIF, PQR, PDBML, PIC, DSSP and NACCESS files: PDB write and read keeps atoms and coordinates; a rotated copy superimposes back with zero RMSD, and SVD and QCP agree; `NeighborSearch` vs direct distances; centre of mass inside the bounding box |
| `records` | about forty database-record readers (Swiss-Prot, GenBank, Entrez XML, MEDLINE, KEGG, ExPASy, SCOP, UniGene, GEO, Affymetrix, phenotype microarrays, GenePop, ACE, PHD, GOA, BGZF ...): phenotype JSON and GenePop round trips; BGZF compress, read and seek |
| `sequtils` | `Bio.SeqUtils` vs definitions: checksums vs zlib and SHA-1; molecular weight is additive; `Tm_Wallace` vs its formula and strand symmetry of `Tm_NN`/`Tm_GC` over every table and salt correction; `ProteinAnalysis` vs formulas, zero charge at the isoelectric point; `nt_search`, `GC_skew`, `lcc_mult` vs `lcc_simp`; codon adaptation index |
| `restriction` | about 1,000 restriction enzymes on linear and circular DNA: fragments rebuild the DNA; cuts equal the occurrences of the site; `RestrictionBatch` and `Analysis` agree with single enzymes |
| `pairwise2` | `Bio.pairwise2` global and local alignment: compiled vs pure-Python implementation, vs `PairwiseAligner`, and vs the score recomputed from each returned alignment |
| `cluster` | `Bio.Cluster` (C extension) vs NumPy: distance matrices, PCA reconstruction, k-means centroids, tree cuts and monotone linkage distances, k-medoids, SOM grids |
| `features` | feature locations (joins, strands, fuzzy ends): `extract` vs direct slicing; GenBank location text round trip; record slicing, `reverse_complement` and addition keep each feature on the same letters |
| `tree_build` | `Bio.Phylo.TreeConstruction`: identity distances vs their definition; neighbour joining and UPGMA give back the distances of tree-like and clock-like matrices; the parsimony score vs independent Fitch and Sankoff counts; the NNI search never returns a worse tree; `DistanceMatrix` edits and PHYLIP text |
| `codon` | codon alignments and selection statistics: dN/dS (NG86, LWL85, YN00, ML), dN/dS matrices and the McDonald-Kreitman test agree between `Bio.codonalign` and `Bio.Align.analysis`, are symmetric and give 0 for identical sequences; `codonalign.build` and `codon_align` put each codon under its amino acid; `CodonSeq` and `CodonAligner` |
