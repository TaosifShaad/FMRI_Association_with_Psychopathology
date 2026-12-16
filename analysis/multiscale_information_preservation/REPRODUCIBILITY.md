# Reproducibility guide

The aggregate tables in each stage's `results/` directory can be inspected without any private data. Rerunning an analysis requires authorized HBN data and the study's frozen inputs: cohort and fold definitions, the ordered atlas, participant maps, processing receipts and the reference outputs that the drivers verify by checksum. These inputs cannot be regenerated from this repository. The drivers stop when a required input is missing or its checksum differs.

Commands assume Bash, the repository root and the activated environment from the [root installation guide](../../README.md#3-software-requirements-and-installation).

```bash
export ANALYSIS=analysis/multiscale_information_preservation
export ARCHIVE="$PWD/local/authorized-study-archive"
```

`ARCHIVE` is a local copy of the authorized study tree with its original relative layout. Write new outputs under `local/`, which Git ignores.

## Required external inputs

| Input | Used by |
| --- | --- |
| HBN BIDS and fMRIPrep derivatives at the pinned revisions, plus EmoCodes annotations and FSL/Yeo atlas files | Acquisition, preprocessing and representation generation |
| Motion-QC table and paired eligibility manifest (629 pairs) | Preprocessing, PSC-SD generation, Stage 5 |
| Frozen cohort and fold files: `cohorts.json` roster hashes, `methodological_roster_60.tsv`, `confirmation_cohort_389.tsv`, `development_cohort_449.tsv`, `development_folds_449.tsv`, the original split and ISC plan | Stages 2–7 |
| Ordered 63-region atlas (`atlas.npy`) and its plan | Stages 5–7 |
| PSC-SD maps and processing records for the 627 accepted pairs | Stages 2, 5 and 6 |
| Connectivity, ReHo and annotation-weighted feature tables with their receipts | Stages 5 and 6 |
| Archived Stage 5A, Stage 5B, Stage 2B and anatomical-alignment run directories | Stage 2B, anatomical alignment, locked benchmark, Stages 6 and 7 |
| Methodology freeze, independence audit and benchmark rosters | Locked benchmark and Stage 7 |
| Development adapter with externalizing scores, and demographics | Stage 6 |
| Archived K_O2 (Movie PSC-SD) and E9 (Movie PSC-SD + annotation RMS + sex) reference models with configuration, predictions, metrics and selections | Stage 6 |

## Source files that must keep their bytes

Several replay checks compare source files with recorded SHA-256 values. Do not edit these files.

| File | Requirement |
| --- | --- |
| [`frozen_sources/`](stage_5_condition_information/scripts/frozen_sources/) | Original Stage 5A and 5B sources. Stage 2B accepts only these bytes. |
| [`locked_benchmark.py`](stage_5_condition_information/scripts/locked_benchmark.py) | The final synthesis verifies its hash against the benchmark record. |
| [`replay_support/`](stage_6_clinical_information/scripts/replay_support/) | Modules imported by both Stage 6 drivers to reproduce the reference models and annotation weights. |
| [`shared/atlas_indexing.py`](shared/atlas_indexing.py) | Atlas row ordering and plan-checksum verification used by Stages 5–7. |
| [`shared/reproduction_consolidation.py`](shared/reproduction_consolidation.py) | Consolidates the methodological Stage 1–3 runs. |

## Public results and archived run directories

Replay drivers read archived inputs from their original run directories. The public tables are byte-identical copies or row selections of these files.

| Public results | Archived run directory |
| --- | --- |
| `stage_2_reliability/results/` | `stage_2_reliability/results/multiscale_reliability_confirmation_v01/9868863/` (`reliability_summary.tsv` is `integration_ready_summary.tsv`) |
| `stage_3_normalization/results/` | `stage_3_normalization/results/normalization_robustness_v01/9335501/` |
| `stage_4_spatial_information/results/` | `stage_4_spatial_information/results/spatial_information_consolidation_v01/10111715/` |
| `stage_5_condition_information/results/development/` | `stage_5_condition_information/results/atlas_orientation_correction_v01/9894342/` (`corrected_*.tsv`; `version = corrected` rows of the shuffle and permutation tables) |
| `stage_5_condition_information/results/multiscale/` | `stage_5_condition_information/results/multiscale_condition_information_v01/9852405/` |
| `stage_5_condition_information/results/locked_benchmark/` | `stage_7_integrated_evaluation/results/locked_benchmark_v01/10188138/` |
| `stage_6_clinical_information/results/movie_pscsd/` | `models/multiscale_clinical/results/externalizing/movie_pscsd/multiscale_exp/10298902/` |
| `stage_6_clinical_information/results/emotion_aware/` | `models/multiscale_emotion/results/emotion_preservation_exp/10385840/experiment_B/` (`externalizing_*.tsv`) |
| `stage_7_integrated_evaluation/results/` | `stage_7_integrated_evaluation/results/final_scientific_synthesis_v01/10193801/` (`final_*.tsv` and `tables/T03`, `T04`, `T07`, `T09`) |

## Methodological stages 1–3 (60 participants)

The feasibility driver imports the original Stage 2 preprocessing module through `HBN_HISTORICAL_STAGE2`. The diagnostics and robustness drivers require `EXPERIMENT_NAME` to match their analysis name. Place `methodological_roster_60.tsv` and `temporal_subset_manifest.tsv.gz` in the analysis `config/` directory.

```bash
export HBN_PROJECT_ROOT="$ARCHIVE"
export HBN_HISTORICAL_STAGE2="$ARCHIVE/scripts/preprocessing/stage_2/scripts/stage_2.py"
HBN_RUN_ID=1001 HBN_WORKERS=1 python -B "$ANALYSIS/stage_2_reliability/scripts/reconfiguration_feasibility.py"
export STAGE2_RESULT="$PWD/$ANALYSIS/stage_2_reliability/results/reconfiguration_feasibility_v01/1001"
EXPERIMENT_NAME=reconfiguration_diagnostics_v01 HBN_RUN_ID=1002 \
  python -B "$ANALYSIS/stage_3_normalization/scripts/reconfiguration_diagnostics.py"
export STAGE3_DIAG_RESULT="$PWD/$ANALYSIS/stage_3_normalization/results/reconfiguration_diagnostics_v01/1002"
EXPERIMENT_NAME=normalization_robustness_v01 HBN_RUN_ID=1003 \
  python -B "$ANALYSIS/stage_3_normalization/scripts/normalization_robustness.py"
STAGE2_JOB=1001 DIAG_JOB=1002 NORM_JOB=1003 HBN_RUN_ID=1004 \
  python -B "$ANALYSIS/shared/reproduction_consolidation.py"
```

These three drivers keep their original run-directory layout because the consolidation step reads them from there. The consolidation writes the Stage 1 audit. Set `HISTORICAL_COMPARISON=1` and `HBN_HISTORICAL_RESULTS` to compare the new tables with the archived methodological runs. Set `HBN_RETAINED_RESULTS` if the archived reference-model bundle is outside `$ARCHIVE/models/retained_validation_results`.

## Temporal-subset confirmation (389 participants)

Stage 2B accepts only the original Stage 5B source bytes. In a working copy of the archive, place the two [frozen sources](stage_5_condition_information/scripts/frozen_sources/) at `analysis/multiscale_information_preservation/stage_5_condition_information/scripts/`, because they resolve their dependencies from that location. Run the public Stage 2B driver from the same relative location in that copy.

```bash
(
  cd "$ARCHIVE" || exit 1
  ROOT="$PWD" HBN_PROJECT_ROOT="$PWD" HBN_RUN_ID=1007 HBN_WORKERS=1 \
    python -B "$ANALYSIS/stage_2_reliability/scripts/multiscale_reliability.py" \
    --output-dir "$PWD/local/results/reliability_confirmation/1007"
)
```

The driver also reads the archived Stage 5A and 5B run directories and the frozen subset manifest. Set `HBN_FROZEN_STAGE5_DIR` if the frozen sources are elsewhere.

## Condition discrimination (449 development participants)

The development analysis has three steps.

1. `condition_information.py` fits the technical, global, voxelwise, ReHo and seed-connectivity configurations and writes the prediction bundle used by later steps.
2. `multiscale_condition_information.py` evaluates the spatial representations against G0m on the same folds. It reads the step-1 bundle through `HBN_STAGE5A_RESULT`.
3. `atlas_orientation_correction.py` estimates the region-based configurations: regional coverage (A2), anatomical mean and RMS (A4), within-region shuffles (A6), and technical, global and anatomical features (A8). It uses atlas rows expressed in the voxel order of the image arrays and recomputes the A4 permutation test, the six primary contrasts and the Stage 5B regional fidelity. It writes the final development tables. Use these tables for all region-based results.

```bash
export HBN_PROJECT_ROOT="$ARCHIVE"
export HBN_SPLIT="$PWD/local/original_split.json"
export HBN_ISC_PLAN="$PWD/local/original_isc_plan.json"
export HBN_ATLAS="$PWD/local/frozen/atlas.npy"
export HBN_ATLAS_PLAN="$PWD/local/frozen/plan.json"
export HBN_QC="$ARCHIVE/metadata/fmri_motion_qc_stage2_v01.csv"
export HBN_PROD="$PWD/local/psc_sd"
export HBN_CONNECTIVITY_RESULT="$PWD/local/connectivity"
export HBN_TEMP_DIR="$PWD/local/work"
mkdir -p "$HBN_TEMP_DIR"
HBN_RUN_ID=1005 HBN_WORKERS=1 python -B "$ANALYSIS/stage_5_condition_information/scripts/condition_information.py"
HBN_STAGE5A_RESULT="$ARCHIVE/$ANALYSIS/stage_5_condition_information/results/condition_information_baseline_v01/9360273" \
  HBN_RUN_ID=1006 HBN_WORKERS=1 \
  python -B "$ANALYSIS/stage_5_condition_information/scripts/multiscale_condition_information.py"
```

New runs write to `local/results/condition_development/<run-id>/` and `local/results/multiscale/<run-id>/`. Step 2 reads the step-1 report, predictions, configuration and `independent_audit_addendum.md` and checks that they remain unchanged during the run. Point `HBN_STAGE5A_RESULT` at the archived reference run to reproduce the published multiscale results.

Step 3 compares the Stage 5A and 5B sources with the hashes recorded by the archived runs and reads the archived Stage 5A, 5B and 2B run directories. Run it in a working copy of the archive, with this driver and [`shared/atlas_indexing.py`](shared/atlas_indexing.py) at their relative locations:

```bash
(
  cd "$ARCHIVE" || exit 1
  ROOT="$PWD" HBN_PROJECT_ROOT="$PWD" \
    python -B "$ANALYSIS/stage_5_condition_information/scripts/atlas_orientation_correction.py" \
    --output-dir "$PWD/local/results/development/aligned"
)
```

It writes `corrected_performance_summary.tsv`, `corrected_primary_contrasts.tsv`, `corrected_shuffle_control_comparison.tsv`, `corrected_cross_site_metrics.tsv` and `corrected_permutation_null.tsv`, published as `results/development/`. It also writes verification tables against the archived inputs. The [data-free check](stage_5_condition_information/scripts/check_condition_alignment.py) tests the indexing and shuffling helpers without study inputs.

## Locked condition benchmark (121 participants)

The [locked driver](stage_5_condition_information/scripts/locked_benchmark.py) verifies the methodology freeze, the independence audit, the Stage 5A and 5B implementations and the benchmark rosters before it opens reserve images. Replay therefore requires authorization to use the reserve.

```bash
ROOT="$ARCHIVE" DEST="$PWD/local/results/locked_benchmark" \
  python -B "$ANALYSIS/stage_5_condition_information/scripts/locked_benchmark.py"
```

## Externalizing prediction (449 and 425 participants)

Both Stage 6 drivers read the development maps, atlas, folds, externalizing scores and demographics from `ROOT`. Before fitting, they reproduce the archived reference models: K_O2 for the Movie PSC-SD experiment and E9 for the annotation-weighted experiment. The second experiment also verifies the EmoCodes annotations, the archived W2 annotation tables, the Stage 5B out-of-fold predictions and the first experiment's report.

```bash
ROOT="$ARCHIVE" HBN_PROJECT_ROOT="$ARCHIVE" \
  python -B "$ANALYSIS/stage_6_clinical_information/scripts/multiscale_externalizing.py"
ROOT="$ARCHIVE" HBN_PROJECT_ROOT="$ARCHIVE" \
  python -B "$ANALYSIS/stage_6_clinical_information/scripts/multiscale_emotion.py"
```

Outputs go to `local/results/movie_pscsd/<run>/` and `local/results/emotion_aware/<run>/` unless `DEST` is set. Set `HBN_RETAINED_RESULTS` if the K_O2 and E9 references are outside `$ARCHIVE/models/retained_validation_results`. Set `HBN_ANNOTATION_REFERENCE` if the archived W2 tables are elsewhere.

## Spatial consolidation and integrated synthesis

The integration driver reads the archived Stage 1–5 outputs, recomputes paired accuracy from saved predictions and writes the Stage 4 and Stage 7 development tables. The synthesis driver combines the accepted integration run with the locked benchmark. It verifies the archived reports, freeze, models, predictions and source hashes under `ROOT`.

```bash
ROOT="$ARCHIVE" DEST4="$PWD/local/results/spatial_information" DEST7="$PWD/local/results/development_integration" \
  python -B "$ANALYSIS/stage_7_integrated_evaluation/scripts/integrated_evaluation.py"
ROOT="$ARCHIVE" DEST="$PWD/local/results/final_synthesis" \
  python -B "$ANALYSIS/stage_7_integrated_evaluation/scripts/final_synthesis.py"
```

The public drivers report the final aligned estimates and the two Stage 6 experiments. The synthesis reads the accepted integration outputs from the archive, so its checks compare against the archived integration driver rather than the public copy. A byte-exact copy of the archived synthesis report requires the archived synthesis driver.
