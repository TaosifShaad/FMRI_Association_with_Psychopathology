# Clinical information across spatial scales

The final study's clinical endpoints are exploratory externalizing prediction on HBN development data. The earlier [retained model collection](../../../prediction_models/) includes both externalizing and internalizing investigations.

## Initial multiscale analysis

The initial analysis used 449 development participants, Movie PSC-SD and six representations (G0, G0m, G4, G8, G12, D8). The [verified driver](scripts/multiscale_externalizing.py) uses regional mean/RMS, training-only median imputation and feature scaling, eight standardized imaging PCs, and Ridge. The frozen five outer and four inner folds select alpha by pooled inner validation squared error. The secondary voxel PCA–Ridge and demographic comparators use the fixed capacities and settings in the [analysis plan](config/multiscale_externalizing.json).

In the main anatomical imaging-only pipeline, G0m and G12 pooled R² were 0.0297 and 0.0257. G12 minus G0m ΔMSE was +0.00375, with a nominal 95% CI of [−0.00824, 0.01579]. The comparison was inconclusive. [Performance](results/initial_externalizing/10298902/performance_summary.tsv) · [Primary contrast](results/initial_externalizing/10298902/primary_comparison.tsv)

## Matched emotion-aware analysis

The matched analysis compared E0 (Movie PSC-SD and sex) with E9 (Movie PSC-SD, Positive and Negative annotation-weighted RMS maps and sex) in the same 425 participants across all six representations. The [driver](scripts/multiscale_emotion.py) uses mask-normalized spatial transformations, common spatial support and native-grid and D8 regional eligibility rules. The model extracts anatomical mean and RMS, then fits median imputation, feature scaling and full-SVD PCA on training data. It appends centered, unscaled sex to the unstandardized PCA scores and fits Ridge with an intercept. The grid is 8, 16, 24, 32 or 64 components and Ridge α of 0.01, 0.1, 1, 10, 100, 1000, 3000 or 10000. The five outer and four inner frozen folds select by pooled inner-validation squared error. The original sex-only reference is included. [Analysis plan](config/multiscale_emotion.json)

| Representation | E0 R² | E0 MSE | E9 R² | E9 MSE |
| --- | ---: | ---: | ---: | ---: |
| G0 | 0.0492 | 0.8888 | 0.0528 | 0.8853 |
| G0m | 0.0516 | 0.8865 | 0.0522 | 0.8860 |
| G4 | 0.0450 | 0.8927 | 0.0362 | 0.9009 |
| G8 | 0.0235 | 0.9128 | 0.0280 | 0.9086 |
| G12 | 0.0206 | 0.9155 | 0.0207 | 0.9153 |
| D8 | 0.0076 | 0.9277 | 0.0082 | 0.9270 |

The eight-test exploratory family includes G12 versus G0m and D8 versus G0m within E9, plus six E9-versus-E0 comparisons. E9 G12 − G0m ΔMSE was +0.0294 (adjusted CI [0.0009, 0.0585]) and E9 D8 − G0m was +0.0411 ([0.0041, 0.0793]). The G12 interval crossed zero under one bootstrap sensitivity implementation. The D8 interval excluded zero under all checked implementations. The analysis did not establish incremental predictive benefit from emotion annotations or emotion-specific information loss. [Performance](results/emotion_externalizing/10385840/experiment_B/externalizing_performance_summary.tsv) · [Complete comparison family](results/emotion_externalizing/10385840/experiment_B/externalizing_paired_contrasts.tsv) · [Bootstrap audit](results/emotion_externalizing/10385840/bootstrap_audit.md)

## Historical replay inputs

Use a separate local directory with authorized data. Set `ROOT` to its absolute path and `DEST` to a fresh output directory. Set `HBN_PROJECT_ROOT="$ROOT"` for the production-map loaders. The original 449 development roster and folds, 425 inclusion evidence, atlas plan and atlas, production images and metadata, the development adapter with externalizing scores, and demographics remain private. The first run also requires the exact retained K_O2 reference predictions/configuration/metrics/selections and Stage 7B/benchmark receipts. The second run requires the exact retained E9 reference, annotation CSVs and archived W2 verification tables, original Stage 5B predictions and initial-clinical report. Set `HBN_ANNOTATION_REFERENCE` to the directory containing the archived `tables/` for W2 verification. The public aggregate JSONs in the retained model collection do not supply these participant-level references. Reported study results can be inspected using the tables above without accessing private inputs.
