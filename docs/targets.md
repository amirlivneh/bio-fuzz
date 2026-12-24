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
| `align_write` | generated pairwise alignments and MSAs written with `Bio.Align.write` in PSL, bigPsl, SAM, chain, Exonerate, MAF, BED, bigBed, bigMaf, Mauve, NEXUS, A2M, Stockholm, Clustal, PHYLIP and FASTA, then read back: coordinates, names, strand, scores and annotations survive; BED rows, PSL count columns and the SAM MD tag vs a direct count; bigBed region search vs overlap |
| `alignment_ops` | `Alignment` indexing, columns, blocks, `indices`, frequencies, substitutions and counts vs the letters; sort, add, reverse complement, comparisons; `map` composes two alignments; `PairwiseAligner` scores agree between `score`, `align`, `counts` and a pickled copy, FOGSAA vs global; `substitution_matrices.Array` vs NumPy |
| `seq_text` | `Seq` and `MutableSeq` text methods (strip, split, find, index, replace, join, comparisons, `search`, in-place edits) vs Python strings and lists; partly defined sequences keep the right letters and unknown regions through slicing, joining, repeating, complement and transcription |
| `internal_coords` | `Bio.PDB.internal_coords`: a peptide built from a sequence, edited through `set_angle`, `bond_set`, `bond_rotate` and `set_length`, reads the edits back and rebuilds the same atoms from its internal coordinates; PIC and PDB round trips, distance plots, OpenSCAD output; `Bio.PDB.vectors` angles, rotations and coordinate spaces vs NumPy |
| `graphics` | `Bio.Graphics`: GenomeDiagram tracks, features, graphs and cross-links drawn linear and circular give well-formed SVG with every label, the same drawing twice, valid PostScript and PDF; chromosome, distribution and comparative charts; KGML pathways round trip and render |
| `blast` | `Bio.Blast` XML and XML2 files: records are found under their keys and slices; `Blast.write` then `Blast.parse` keeps queries, hits, scores and coordinates |

**anndata**:

| Target | Oracles |
|---|---|
| `io` | random AnnData objects (dense, CSR, CSC and sparse-array data of many dtypes; categorical, nullable, string and boolean columns; layers, obsm, varm, obsp, varp, nested uns, raw) written with `write_h5ad` (compression, `as_dense`, `compat`), `write_zarr` (formats 2 and 3, chunks, consolidated metadata) and `write_elem`, and read back in memory, backed, lazily and with `read_elem`: the same object comes back, also after a second write; `anndata.settings` fuzzed too |
| `subset` | indexing with slices, integers, position arrays, boolean masks and names on both axes vs NumPy indexing of every slot; a view of a view equals one combined view; `copy()`, `to_memory()` and `_inplace_subset_*` equal the view; writing to a view never changes the parent; `T.T`, `to_df`, `obs_vector`, `var_vector`; `obs_names_make_unique` |
| `concat` | `anndata.concat` over axis, `join`, `merge`, `uns_merge`, `label`, `keys`, `index_unique`, `fill_value` and `pairwise`: every value found again at its cell and gene, missing ones are `fill_value`; `merge="same"` and `"only"` keep the right columns; `pairwise` puts `obsp` on the diagonal; concatenating along `var` equals transposing; `concat_on_disk` equals the in-memory result |
| `backed` | `sparse_dataset` over CSR and CSC in HDF5 and zarr: indexing with slices, integers, sorted, unsorted and repeated positions and masks vs SciPy; `to_memory`; `append` vs stacking; backed AnnData views, `chunked_X`, `chunk_X`, `obs_vector`, `to_df` and writing to a new file |
| `text` | `read_csv` / `read_text` of delimited files written by hand (delimiters, header, row names, comments, Windows line ends) give back the numbers and names; `read_mtx` vs `scipy.io.mmwrite` files (real, integer, pattern, symmetric, gzipped); `read_umi_tools` counts at their cell and gene; `write_csvs` read back with pandas; damaged text never gives an object whose X does not match its names |

**Scanpy**:

Every Scanpy target fuzzes the settings preset too (`scanpy-v1` and `scanpy-v2-preview`).

| Target | Oracles |
|---|---|
| `preprocessing` | `normalize_total` (`target_sum`, `exclude_highly_expressed`, `key_added`), `log1p` (any base, chunked), `sqrt`, `scale` (`zero_center`, `max_value`, `mask_obs`), `filter_cells` / `filter_genes`, `calculate_qc_metrics`, `sample`, `subsample`, `downsample_counts` and `regress_out` vs NumPy implementations of their formulas; dense equals sparse; `copy=True` equals in place |
| `rank_genes` | `rank_genes_groups` (t-test, t-test_overestim_var, Wilcoxon with and without tie correction, logreg; reference, groups, `n_genes`, `rankby_abs`, `pts`, Benjamini-Hochberg and Bonferroni) vs Welch's t-test from NumPy and the Mann-Whitney normal approximation from SciPy ranks: scores, p-values, adjusted p-values, log fold changes, order and `pts`; dense equals sparse; `rank_genes_groups_df`; `filter_rank_genes_groups` thresholds |
| `hvg` | `highly_variable_genes` (seurat, cell_ranger, seurat_v3, seurat_v3_paper; `n_top_genes` or cutoffs, `n_bins`, `span`, batches, `subset`) and the Pearson-residual functions: per-gene means, dispersions, variances and residuals vs NumPy; the right number of genes, all scoring above those left out; shuffling cells, dense vs sparse, and a one-batch batch column change nothing |
| `neighbors` | `pca` (every SVD solver, `zero_center`, `mask_var`): orthonormal loadings, scores equal data times loadings, variances match the singular values; `neighbors` (metrics, gauss and umap kernels, transformers): stored distances equal brute-force nearest neighbors, connectivities symmetric and in [0, 1]; `umap`, `tsne`, `diffmap`, `draw_graph`, `dpt`: finite, reproducible for a seed, eigenvalues at most 1, pseudotime 0 at the root |
| `tools` | `get.aggregate` vs pandas groupby; `leiden` (flavors, resolution, iterations, `restrict_to`): every cell labelled, connected clusters, reproducible, `restrict_to` leaves other cells alone; `paga` graph properties; `dendrogram`; `score_genes` unchanged by a shared offset; `morans_i` and `gearys_c` vs their formulas; `confusion_matrix` vs `pandas.crosstab`; `marker_gene_overlap` vs set arithmetic |
| `readers` | Cell Ranger v2 and v3 folders (prefix, compressed or not) and HDF5 files written with h5py, SciPy and gzip, read with `read_10x_mtx` and `read_10x_h5`: counts at their barcode and gene, `gex_only` keeps the gene expression features, unique names, `gene_ids` and `feature_types` |
