# Condition information

## Purpose

Measure how well each representation orders a participant's Movie map above their Rest map. Models are developed on 449 participants with nested cross-validation and evaluated once on a locked held-out benchmark of 121 HBN participants.

## Required inputs

Paired PSC-SD maps and masks, the ordered 63-region atlas and its plan, the frozen development cohort and folds, motion QC, and the connectivity and ReHo feature tables. The multiscale step reads the Stage 5A prediction bundle. The locked benchmark also requires the methodology freeze, the independence audit and authorized access to the reserve images. [Required inputs](../REPRODUCIBILITY.md#required-external-inputs)

## Execution

Run the data-free alignment and shuffling checks from the repository root:

```bash
python -B analysis/multiscale_information_preservation/stage_5_condition_information/scripts/check_condition_alignment.py
```

The development analysis runs [condition_information.py](scripts/condition_information.py), then [multiscale_condition_information.py](scripts/multiscale_condition_information.py), then the region-based step [atlas_orientation_correction.py](scripts/atlas_orientation_correction.py). The [locked benchmark](scripts/locked_benchmark.py) evaluates the frozen models on the held-out participants. These steps require the archived inputs listed in the [reproducibility guide](../REPRODUCIBILITY.md#condition-discrimination-449-development-participants). The [A10 source audit](scripts/a10_source_audit.py) rebuilds the ReHo and seed-connectivity features from their source rows.

| Component | Role |
| --- | --- |
| [`frozen_sources/`](scripts/frozen_sources/) | Original Stage 5A and 5B source files required for exact replay of the 389-participant confirmation |
| [`../shared/atlas_indexing.py`](../shared/atlas_indexing.py) | Atlas row ordering, plan-checksum verification and physical-coordinate checks |

## Important parameters

- Classifier: L2-regularized logistic regression with nested five-outer by four-inner cross-validation. Voxel models select the number of principal components and C in the inner folds; the locked benchmark fixes them at 64 components and C = 10.
- Anatomical features: mean and RMS in 63 Harvard–Oxford regions. Atlas rows are indexed in the same Fortran voxel order as the flattened image arrays.
- Within-region shuffling: voxel values are permuted within each anatomical region, with the same permutation for Rest and Movie, using three seeds (A6s1–A6s3).
- Endpoint: paired ordering accuracy, the proportion of participants whose Movie score exceeds their Rest score. Intervals resample participants within site.
- Multiscale development: nine representations are tested for noninferiority to G0m with a 0.03 margin and Bonferroni adjustment.
- Locked benchmark: G0, G0m, G4, G8, G12, D8 and A4 are fitted on the 449 development participants. Three primary noninferiority contrasts (D8 − G0m, G12 − G0m, D8 − G12) use a 0.03 margin, 20,000 site-stratified paired bootstrap replicates and Bonferroni adjustment across the three contrasts.

## Outputs

| Directory | Files |
| --- | --- |
| [development/](results/development/) | `performance_summary.tsv` (all configurations), `primary_contrasts.tsv`, `shuffle_control_comparison.tsv`, `permutation_null.tsv`, `cross_site_metrics.tsv` |
| [multiscale/](results/multiscale/) | `primary_noninferiority.tsv`, `noninferiority_margin_sensitivity.tsv`, `filtering_vs_sampling_contrasts.tsv`, `spatial_component_contrasts.tsv` |
| [locked_benchmark/](results/locked_benchmark/) | `benchmark_performance_summary.tsv`, `primary_noninferiority.tsv`, `secondary_comparisons.tsv`, `sensitivity_cohort_comparison.tsv`, `nested108_sensitivity.tsv`, `nested107_sensitivity.tsv`, `spatial_compactness_summary.tsv`, `bootstrap_configuration.json` |

## Results

### Development condition discrimination (449 participants)

| Configuration | Paired ordering accuracy | 95% CI |
| --- | ---: | --- |
| Technical features | 0.682 | [0.639, 0.722] |
| Global statistics and histogram | 0.697 | [0.653, 0.737] |
| Anatomical features | 0.940 | [0.918, 0.962] |
| Intact voxel PCA | 0.902 | [0.873, 0.929] |
| Shuffled voxel PCA (three shuffles) | 0.722–0.728 | — |
| Technical and global features | 0.742 | [0.702, 0.782] |
| Technical, global and anatomical features | 0.935 | [0.911, 0.958] |
| Technical, global and voxel features | 0.844 | [0.808, 0.878] |
| ReHo | 0.969 | [0.951, 0.984] |
| Six-network seed FC | 0.993 | [0.984, 1.000] |

Intervals are 95% site-stratified bootstrap intervals conditional on the fitted models. Primary paired contrasts, Bonferroni-adjusted across six comparisons:

| Contrast | Difference | Adjusted 95% CI |
| --- | ---: | --- |
| Intact voxel PCA − chance | +0.402 | [0.362, 0.438] |
| Anatomical − global statistics and histogram | +0.243 | [0.183, 0.303] |
| Intact voxel PCA − anatomical | −0.038 | [−0.078, 0.004] |
| Intact voxel PCA − shuffled voxel PCA | +0.177 | [0.120, 0.233] |
| Technical, global and anatomical − technical and global | +0.194 | [0.142, 0.249] |
| Technical, global and voxel − technical and global | +0.102 | [0.055, 0.151] |

Anatomical features improved on global statistics and added information to the technical and global model. Shuffling within regions reduced voxel PCA accuracy. The adjusted interval for intact voxel PCA minus anatomical features includes zero, and no equivalence margin was specified for that comparison. In the A4 permutation test (200 permutations), the observed accuracy of 0.940 exceeded every null value (p = 0.005). Fixed-threshold classification transferred less well across sites than paired ordering for several PSC-SD configurations ([cross-site metrics](results/development/cross_site_metrics.tsv)). Session order and scanner protocol remain possible confounders.

### Multiscale development (449 participants)

All nine processed representations (G2, G4, G6, G8, G9, G12, D4, D6, D8) met the development noninferiority criterion against G0m. [Noninferiority](results/multiscale/primary_noninferiority.tsv) · [Filtering versus sampling](results/multiscale/filtering_vs_sampling_contrasts.tsv)

### Locked held-out condition benchmark (121 participants)

| Representation | Paired ordering accuracy | 95% CI |
| --- | ---: | --- |
| G0 | 0.893 | [0.835, 0.942] |
| G0m | 0.909 | [0.860, 0.959] |
| G4 | 0.917 | [0.868, 0.959] |
| G8 | 0.917 | [0.868, 0.959] |
| G12 | 0.917 | [0.868, 0.959] |
| D8 | 0.901 | [0.843, 0.950] |
| A4 | 0.967 | [0.934, 0.992] |

| Contrast | Difference | Bonferroni one-sided lower bound | Decision |
| --- | ---: | ---: | --- |
| D8 − G0m | −0.0083 | −0.0661 | not established |
| G12 − G0m | +0.0083 | −0.0496 | not established |
| D8 − G12 | −0.0165 | −0.0552 | not established |

**Held-out noninferiority was not established** for any of the three primary contrasts at the 0.03 margin. The overlapping sensitivity subsets (108 participants admitted to the ISC analysis; 107 with no identified earlier pilot exposure) are descriptive. The benchmark is a within-HBN evaluation: reserve images were preprocessed before the benchmark, but no reserve participant was used for model development. [Sensitivity subsets](results/locked_benchmark/sensitivity_cohort_comparison.tsv) · [Secondary comparisons](results/locked_benchmark/secondary_comparisons.tsv)
