# Reproducibility guide

The aggregate tables in each stage's `results/` directory can be inspected without any private data. Rerunning an analysis requires authorized HBN data and the study's frozen inputs: cohort and fold definitions, the ordered atlas, participant maps, processing receipts and the reference outputs that the drivers verify by checksum. These inputs cannot be regenerated from this repository. The drivers stop when a required input is missing or its checksum differs.

Commands assume Bash, the repository root and the activated environment from the [root installation guide](../../README.md#3-software-requirements-and-installation).

```bash
export ANALYSIS=analysis/multiscale_information_preservation
export ARCHIVE="$PWD/local/authorized-study-archive"
```

`ARCHIVE` is a local copy of the authorized study tree with its original relative layout. Write new outputs under `local/`, which Git ignores.

**Output layout.** Each driver writes to one descriptive directory under `local/results/`, for example `local/results/reliability_feasibility/` or `local/results/multiscale/`. No job number is added to the path. Run labels are optional: `HBN_RUN_ID` for Stages 2, 3 and 5, and `SLURM_JOB_ID` for the correction and Stages 6 and 7. They appear only in logs, configuration records and completion records. Bounded test runs write to a `_smoke` sibling. A rerun reuses the same directory and may resume from its checkpoints. To keep runs apart, set the driver's output override (`HBN_OUTPUT_DIR`, `--output-dir` or `DEST`, as listed below). For the two Stage 5 development drivers, which have no override, move the previous output aside.

**Archived run directories.** The original study runs are stored under their Slurm job numbers, for example `.../multiscale_condition_information_v01/9852405/`. These directories and their recorded identities are unchanged. [`config/archive_runs.json`](config/archive_runs.json) is the only place that maps each descriptive run name to its job number and archive path, and [`shared/archive_runs.py`](shared/archive_runs.py) resolves those paths under `ROOT` or `HBN_PROJECT_ROOT`. Exceptions:

- The hash-locked files ([`locked_benchmark.py`](stage_5_condition_information/scripts/locked_benchmark.py), [`replay_support/`](stage_6_clinical_information/scripts/replay_support/) and [`frozen_sources/`](stage_5_condition_information/scripts/frozen_sources/)) keep their original constants.
- The provenance strings that the Stage 7 checks compare also keep their original constants.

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

**Imaging inputs.** The study used RBC [`HBN_fMRIPrep-Func`](https://github.com/ReproBrainChart/HBN_fMRIPrep-Func) at commit `0185632b5b7e948421251ee229a02999606a1e6d`. These are fMRIPrep 25.0.0 `space-MNI152NLin6Asym_res-2_desc-preproc_bold` images with their brain masks and confounds, at TR 0.8 s, with no temporal filtering, nuisance regression or smoothing applied before this study's own preprocessing. The raw inventory used RBC `HBN_BIDS` at commit `053dfef3ec6179298ed3bbf39b54f8ec360df0d7`. Retrieve exactly these commits, because later RBC releases can differ. The RBC TR metadata notice does not affect these inputs. The [root README](../../README.md#4-dataset) gives the evidence and the DataLad commands.

## Source files that must keep their bytes

Several replay checks compare source files with recorded SHA-256 values. Do not edit these files.

| File | Requirement |
| --- | --- |
| [`frozen_sources/`](stage_5_condition_information/scripts/frozen_sources/) | Original Stage 5A and 5B sources. Stage 2B accepts only these bytes. |
| [`locked_benchmark.py`](stage_5_condition_information/scripts/locked_benchmark.py) | The final synthesis verifies its hash against the benchmark record. |
| [`replay_support/`](stage_6_clinical_information/scripts/replay_support/) | Modules imported by both Stage 6 drivers to reproduce the reference models and annotation weights. |

The repository copies of the other drivers and of [`shared/atlas_indexing.py`](shared/atlas_indexing.py) differ from the archived bytes, mainly in their path and output handling. The locked benchmark and the final synthesis hash the archived copies under `ROOT`, not the repository copies. The anatomical-alignment driver records whether each current source equals the executed one, but it does not stop on a difference.

## Public results and archived run directories

Replay drivers read archived inputs from their original run directories. The public tables are byte-identical copies or row selections of these files. The names in brackets are the entries in `config/archive_runs.json`.

| Public results | Archived run directory |
| --- | --- |
| `stage_2_reliability/results/` | `stage_2_reliability/results/multiscale_reliability_confirmation_v01/9868863/` [`reliability_confirmation`] (`reliability_summary.tsv` is `integration_ready_summary.tsv`) |
| `stage_3_normalization/results/` | `stage_3_normalization/results/normalization_robustness_v01/9335501/` [`normalization_robustness`] |
| `stage_4_spatial_information/results/` | `stage_4_spatial_information/results/spatial_information_consolidation_v01/10111715/` [`spatial_information`] |
| `stage_5_condition_information/results/development/` | `stage_5_condition_information/results/atlas_orientation_correction_v01/9894342/` [`development`] (`corrected_*.tsv`; `version = corrected` rows of the shuffle and permutation tables) |
| `stage_5_condition_information/results/multiscale/` | `stage_5_condition_information/results/multiscale_condition_information_v01/9852405/` [`multiscale_development`] |
| `stage_5_condition_information/results/locked_benchmark/` | `stage_7_integrated_evaluation/results/locked_benchmark_v01/10188138/` [`locked_benchmark`] |
| `stage_6_clinical_information/results/movie_pscsd/` | `models/multiscale_clinical/results/externalizing/movie_pscsd/multiscale_exp/10298902/` [`movie_pscsd`] |
| `stage_6_clinical_information/results/emotion_aware/` | `models/multiscale_emotion/results/emotion_preservation_exp/10385840/experiment_B/` [`emotion_aware`] (`externalizing_*.tsv`) |
| `stage_7_integrated_evaluation/results/` | `stage_7_integrated_evaluation/results/final_scientific_synthesis_v01/10193801/` [`final_synthesis`] (`final_*.tsv` and `tables/T03`, `T04`, `T07`, `T09`) |

## Methodological stages 1–3 (60 participants)

The feasibility driver imports the original Stage 2 preprocessing module through `HBN_HISTORICAL_STAGE2`. Place `methodological_roster_60.tsv` and `temporal_subset_manifest.tsv.gz` in the analysis `config/` directory.

```bash
export HBN_PROJECT_ROOT="$ARCHIVE"
export HBN_HISTORICAL_STAGE2="$ARCHIVE/scripts/preprocessing/stage_2/scripts/stage_2.py"
HBN_WORKERS=1 python -B "$ANALYSIS/stage_2_reliability/scripts/reconfiguration_feasibility.py"
python -B "$ANALYSIS/stage_3_normalization/scripts/reconfiguration_diagnostics.py"
python -B "$ANALYSIS/stage_3_normalization/scripts/normalization_robustness.py"
python -B "$ANALYSIS/shared/reproduction_consolidation.py"
```

| Step | Reads | Writes |
| --- | --- | --- |
| Feasibility (Stage 2A) | `HBN_PROJECT_ROOT` | `local/results/reliability_feasibility/` |
| Diagnostics (Stage 3) | `STAGE2_RESULT` (default: the feasibility output) | `local/results/reconfiguration_diagnostics/` |
| Normalization robustness (Stage 3) | `STAGE2_RESULT`, `STAGE3_DIAG_RESULT` | `local/results/normalization_robustness/` |
| Consolidation | The three outputs above (overridable with `STAGE2_RESULT`, `STAGE3_DIAG_RESULT` and `STAGE3_NORM_RESULT`) | `local/results/representation_audit/` (Stage 1 audit), `local/results/spatial_information_reproduction/` (Stage 4), `local/results/retained_clinical_manifest/` and `local/results/reproduction/` (report and manifest) |

`HBN_OUTPUT_DIR` overrides the output directory of any of these four drivers. Each driver reads the run label of its inputs from their `completion.json`.

Set `HISTORICAL_COMPARISON=1` and `HBN_HISTORICAL_RESULTS` to compare the new tables with the archived methodological runs. The `historical_*` entries in `config/archive_runs.json` give their paths. Set `HBN_RETAINED_RESULTS` if the archived reference-model bundle is outside `$ARCHIVE/models/retained_validation_results`.

## Temporal-subset confirmation (389 participants)

Stage 2B accepts only the original Stage 5B source bytes. In a working copy of the archive, place the two [frozen sources](stage_5_condition_information/scripts/frozen_sources/) at `analysis/multiscale_information_preservation/stage_5_condition_information/scripts/`, because they resolve their dependencies from that location. Run the public Stage 2B driver from the same relative location in that copy.

```bash
(
  cd "$ARCHIVE" || exit 1
  ROOT="$PWD" HBN_PROJECT_ROOT="$PWD" HBN_WORKERS=1 \
    python -B "$ANALYSIS/stage_2_reliability/scripts/multiscale_reliability.py" \
    --output-dir "$PWD/local/results/reliability_confirmation"
)
```

The driver also reads the archived Stage 5A and 5B run directories (`condition_development` and `multiscale_development` in `config/archive_runs.json`) and the frozen subset manifest. Without `--output-dir`, it writes to `local/results/reliability_confirmation/`. Set `HBN_FROZEN_STAGE5_DIR` if the frozen sources are elsewhere.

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
HBN_WORKERS=1 python -B "$ANALYSIS/stage_5_condition_information/scripts/condition_information.py"
HBN_STAGE5A_RESULT="$PWD/local/results/condition_development" HBN_WORKERS=1 \
  python -B "$ANALYSIS/stage_5_condition_information/scripts/multiscale_condition_information.py"
```

New runs write to `local/results/condition_development/` and `local/results/multiscale/`. Without `HBN_STAGE5A_RESULT`, step 2 reads the archived reference run (`condition_development` in `config/archive_runs.json`). Step 2 reads the step-1 report, predictions, configuration and `independent_audit_addendum.md` and checks that they remain unchanged during the run. Leave `HBN_STAGE5A_RESULT` unset to reproduce the published multiscale results against the archived reference run.

Step 3 compares the Stage 5A and 5B sources with the hashes recorded by the archived runs and reads the archived Stage 5A, 5B and 2B run directories. Run it in a working copy of the archive, with this driver, [`shared/atlas_indexing.py`](shared/atlas_indexing.py), [`shared/archive_runs.py`](shared/archive_runs.py) and [`config/archive_runs.json`](config/archive_runs.json) at their relative locations. Do not run the locked benchmark or the synthesis in that copy afterwards: they verify the archived `atlas_indexing.py` bytes.

```bash
(
  cd "$ARCHIVE" || exit 1
  ROOT="$PWD" HBN_PROJECT_ROOT="$PWD" \
    python -B "$ANALYSIS/stage_5_condition_information/scripts/atlas_orientation_correction.py" \
    --output-dir "$PWD/local/results/development"
)
```

It writes `corrected_performance_summary.tsv`, `corrected_primary_contrasts.tsv`, `corrected_shuffle_control_comparison.tsv`, `corrected_cross_site_metrics.tsv` and `corrected_permutation_null.tsv`, published as `results/development/`. It also writes verification tables against the archived inputs. The [data-free check](stage_5_condition_information/scripts/check_condition_alignment.py) tests the indexing and shuffling helpers without study inputs.

## Locked condition benchmark (121 participants)

The [locked driver](stage_5_condition_information/scripts/locked_benchmark.py) verifies the methodology freeze, the independence audit, the Stage 5A and 5B implementations and the benchmark rosters before it opens reserve images. Replay therefore requires authorization to use the reserve.

```bash
ROOT="$ARCHIVE" DEST="$PWD/local/results/locked_benchmark" \
  python -B "$ANALYSIS/stage_5_condition_information/scripts/locked_benchmark.py"
```

This driver is hash-locked, so it keeps its original defaults. Always set `DEST`: without it, the driver writes into the archive under `locked_benchmark_v01/<SLURM_JOB_ID or local>/`.

## Externalizing prediction (449 and 425 participants)

Both Stage 6 drivers read the development maps, atlas, folds, externalizing scores and demographics from `ROOT`. Before fitting, they reproduce the archived reference models: K_O2 for the Movie PSC-SD experiment and E9 for the annotation-weighted experiment. The second experiment also verifies the EmoCodes annotations, the archived W2 annotation tables, the Stage 5B out-of-fold predictions and the first experiment's report.

```bash
ROOT="$ARCHIVE" HBN_PROJECT_ROOT="$ARCHIVE" \
  python -B "$ANALYSIS/stage_6_clinical_information/scripts/multiscale_externalizing.py"
ROOT="$ARCHIVE" HBN_PROJECT_ROOT="$ARCHIVE" \
  python -B "$ANALYSIS/stage_6_clinical_information/scripts/multiscale_emotion.py"
```

Outputs go to `local/results/movie_pscsd/` and `local/results/emotion_aware/` unless `DEST` is set. Set `HBN_RETAINED_RESULTS` if the K_O2 and E9 references are outside `$ARCHIVE/models/retained_validation_results`. Set `HBN_ANNOTATION_REFERENCE` if the archived W2 tables are elsewhere.

## Spatial consolidation and integrated synthesis

The integration driver reads the archived Stage 1–5 outputs, recomputes paired accuracy from saved predictions and writes the Stage 4 and Stage 7 development tables. The synthesis driver combines the accepted integration run with the locked benchmark. It verifies the archived reports, freeze, models, predictions and source hashes under `ROOT`.

```bash
ROOT="$ARCHIVE" DEST4="$PWD/local/results/spatial_information" DEST7="$PWD/local/results/development_integration" \
  python -B "$ANALYSIS/stage_7_integrated_evaluation/scripts/integrated_evaluation.py"
ROOT="$ARCHIVE" DEST="$PWD/local/results/final_synthesis" \
  python -B "$ANALYSIS/stage_7_integrated_evaluation/scripts/final_synthesis.py"
```

The repository drivers report the final aligned estimates and the two Stage 6 experiments. The synthesis reads the accepted integration outputs from the archive, so its checks compare against the archived integration driver rather than the repository copy. A byte-exact copy of the archived synthesis report requires the archived synthesis driver.
