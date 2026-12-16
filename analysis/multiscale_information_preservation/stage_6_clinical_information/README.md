# Multiscale externalizing prediction

## Purpose

Compare cross-validated prediction of a continuous externalizing score across six spatial representations (G0, G0m, G4, G8, G12, D8) in two exploratory development-cohort experiments:

1. **Movie PSC-SD (449 participants).** Anatomical PCA–ridge is the primary model, with voxelwise and demographic comparisons as secondary analyses.
2. **Matched annotation-weighted extension (425 participants).** E0 uses Movie PSC-SD and sex. E9 adds the Positive and Negative annotation-weighted RMS maps.

## Required inputs

Development PSC-SD maps and masks, the ordered atlas, the frozen 449-participant cohort and folds, externalizing scores and demographics. The second experiment also uses the annotation-weighted maps of the 425 participants with both annotation representations. Before fitting, both drivers reproduce archived reference models: K_O2 for experiment 1 and E9 for experiment 2. [Required inputs](../REPRODUCIBILITY.md#externalizing-prediction-449-and-425-participants)

## Execution

```bash
export ARCHIVE="$PWD/local/authorized-study-archive"
ROOT="$ARCHIVE" HBN_PROJECT_ROOT="$ARCHIVE" \
  python -B analysis/multiscale_information_preservation/stage_6_clinical_information/scripts/multiscale_externalizing.py
ROOT="$ARCHIVE" HBN_PROJECT_ROOT="$ARCHIVE" \
  python -B analysis/multiscale_information_preservation/stage_6_clinical_information/scripts/multiscale_emotion.py
```

Experiment 2 verifies the archived report of experiment 1. `DEST` overrides the output directory (default `local/results/movie_pscsd/` and `local/results/emotion_aware/`). `SLURM_JOB_ID`, when present, is recorded in the run's configuration and completion records, and `SLURM_CPUS_PER_TASK` sets the worker count when present. The modules in [`replay_support/`](scripts/replay_support/) are imported by both drivers. They reproduce the reference models, demographic fits and annotation weights.

## Important parameters

Both experiments use the frozen five outer and four inner folds and select hyperparameters by pooled inner-validation squared error.

- **Experiment 1** ([plan](config/multiscale_externalizing.json)): regional mean and RMS, training-only median imputation and scaling, eight PCA components with standardized scores, and ridge regression. Secondary analyses are voxel PCA–ridge with 64 components, demographic baselines (training mean, age, sex, age + sex) and imaging plus age and sex. The primary endpoint is ΔMSE for G12 − G0m with 20,000 site-stratified bootstrap replicates.
- **Experiment 2** ([plan](config/multiscale_emotion.json)): regional mean and RMS of each map, training-only median imputation and scaling, and full-SVD PCA with 8, 16, 24, 32 or 64 components. Centered sex is appended to the unstandardized scores, and ridge α is 0.01, 0.1, 1, 10, 100, 1000, 3000 or 10000. The comparison family has eight paired MSE contrasts: E9 G12 − G0m, E9 D8 − G0m, and E9 − E0 for each representation. Intervals use 20,000 site-stratified bootstrap replicates with Bonferroni adjustment across the eight contrasts.

## Outputs

| Directory | Files |
| --- | --- |
| [movie_pscsd/](results/movie_pscsd/) | `performance_summary.tsv` (all models), `primary_comparison.tsv`, `secondary_comparisons.tsv`, `demographic_baselines.tsv`, `demographic_incremental_utility.tsv` |
| [emotion_aware/](results/emotion_aware/) | `performance_summary.tsv`, `paired_contrasts.tsv` (complete comparison family), `incremental_utility.tsv`, `bootstrap_sensitivity.tsv` |

The emotion-aware driver writes these tables to `experiment_B/` with an `externalizing_` prefix. It also writes an `experiment_A/` annotation-discrimination check, which is not part of the reported results.

## Results

### Movie PSC-SD (449 participants)

The anatomical imaging model reached R² = 0.0297 at G0m and 0.0257 at G12. G12 − G0m ΔMSE was +0.00375, nominal 95% CI [-0.00824, 0.01579]. **The comparison was inconclusive.** [Performance](results/movie_pscsd/performance_summary.tsv) · [Primary comparison](results/movie_pscsd/primary_comparison.tsv)

### Matched annotation-weighted extension (425 participants)

| Representation | E0 R² | E9 R² |
| --- | ---: | ---: |
| G0 | 0.0492 | 0.0528 |
| G0m | 0.0516 | 0.0522 |
| G4 | 0.0450 | 0.0362 |
| G8 | 0.0235 | 0.0280 |
| G12 | 0.0206 | 0.0207 |
| D8 | 0.0076 | 0.0082 |

E9 G12 − G0m ΔMSE was +0.0294 (adjusted CI [0.0009, 0.0585]) and E9 D8 − G0m was +0.0411 ([0.0041, 0.0793]). None of the six E9 − E0 contrasts established a difference after adjustment. [Complete comparison family](results/emotion_aware/paired_contrasts.tsv)

The [bootstrap sensitivity analysis](results/emotion_aware/bootstrap_sensitivity.tsv) recomputed the two scale intervals from the saved out-of-fold errors. It used 20,000 paired site-stratified participant resamples, Bonferroni-adjusted percentile bounds for eight comparisons, two seeds and two site traversal orders. The point estimates did not change. **The G12 finding was sensitive to the bootstrap implementation**: one setting gave an adjusted lower bound of −0.000239. **The D8 increase in prediction error remained supported**, with positive lower bounds in all four settings. These intervals are conditional on the fitted cross-validation models.

The `bootstrap_seed` column of `paired_contrasts.tsv` reads 20261212, a label inherited from the first experiment's reporting helper. The run's plan and execution record specify 20261213. With sorted site order, that seed reproduces the archived intervals exactly.

The emotion annotation features did not establish incremental predictive utility, and these development-cohort models do not establish clinical validity.
