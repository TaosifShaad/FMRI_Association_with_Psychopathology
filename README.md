# Beyond Reliability: Multiscale Information Preservation in Functional Brain Images

Does spatial processing that improves the reliability of compact 3D fMRI representations also preserve information about experimental condition and individual differences? This workflow transforms paired 4D Rest and MovieTP recordings into 3D maps of residual percent-signal-change standard deviation (PSC-SD).

Gaussian smoothing, anti-aliased spatial downsampling and spatial decomposition test different ways to retain information at coarser scales. Regional homogeneity and seed connectivity provide comparison baselines. Prediction of psychopathology scores is a secondary, exploratory application.

## Contents

1. [Research objectives](#1-research-objectives)
2. [Workflow](#2-workflow)
3. [Repository structure](#3-repository-structure)
4. [Software installation](#4-software-installation)
5. [Dataset preparation](#5-dataset-preparation)
6. [Sequential execution](#6-sequential-execution)
7. [Research results](#7-research-results)
8. [HPC execution](#8-hpc-execution)
9. [Known limitations](#9-known-limitations)
10. [References and external resources](#10-references-and-external-resources)

## 1. Research objectives

1. Measure the reliability of compact functional representations under independent temporal subsets.
2. Characterize normalization effects and signal validity, including low baselines and mask boundaries.
3. Compare Gaussian smoothing, downsampling and scale-specific components.
4. Evaluate preservation of information that distinguishes Rest from MovieTP.
5. Evaluate preservation of participant differences, including individual identification and amplitude or variance retention.
6. Explore prediction of harmonized internalizing and externalizing scores.

Reliability asks how consistently a measurement is recovered. Information preservation asks what signal survives spatial processing. Predictive performance asks how a fitted model generalizes to held-out participants. Biological accuracy requires separate evidence.

## 2. Workflow

```mermaid
flowchart TD
  H["Healthy Brain Network"] --> A["Inventory and selective acquisition"]
  A --> Q["Motion QC and paired eligibility"]
  Q --> P["Stage 2 preprocessing"]
  P --> S["Stage 3 PSC-SD maps"]
  S --> C["Cohort preparation and atlas"]
  P --> R["ReHo and seed connectivity"]
  P --> E["Emotion-aware representations"]
  C --> R
  C --> E
  S --> E
  S --> M["Primary multiscale analyses"]
  C --> M
  R --> M
  S --> Y["Exploratory clinical prediction"]
  E --> Y
  M -.-> I["Integrated evaluation protocol"]
  Y -.-> I
```

## 3. Repository structure

```text
README.md
.gitignore
requirements.txt
requirements-catboost.txt
config/
  preprocessing_motion_policy_v02.json
scripts/
  data_acquisition/scripts/
  qc/scripts/
  cohort_preparation/scripts/
  preprocessing/
    stage_2/scripts/
    stage_3/
      variability_sd/scripts/
      connectivity/scripts/
      emotion_aware/scripts/
prediction_models/
  config/
  scripts/
  results/{externalizing,internalizing}/
analysis/multiscale_information_preservation/
  config/
  shared/
  stage_1_representation_audit/results/
  stage_2_reliability/{scripts,results}/
  stage_3_normalization/scripts/
  stage_4_spatial_information/
  stage_5_condition_information/{scripts,results}/
  stage_6_clinical_information/
  stage_7_integrated_evaluation/
```

[Scripts](scripts/) prepare inputs and generate representations. [Prediction models](prediction_models/) contain the retained model registry, evaluator and aggregate metrics. [Permanent analysis](analysis/multiscale_information_preservation/) contains the stage sources, protocol and selected aggregate evidence. Braces group sibling directories.

## 4. Software installation

Use Python 3.11 and a POSIX environment. Install Git and Git-annex through your system package manager. The Python requirements include DataLad. The full dependency set is a portable version target based on the Fir environment. Clean-environment installation and participant-level execution have not been verified.

```bash
git clone https://github.com/TaosifShaad/FMRI_Association_with_Psychopathology.git
cd FMRI_Association_with_Psychopathology
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create a separate environment for the CatBoost model, which targets NumPy 1.26.4. Use its Python executable for the CatBoost invocation in Step 19.

```bash
python3.11 -m venv .venv-catboost
.venv-catboost/bin/python -m pip install -r requirements-catboost.txt
```

The [main](requirements.txt) and [CatBoost](requirements-catboost.txt) requirements are separate. Atlas files are external inputs, supplied as NIfTI, XML or LUT files as described below. Slurm is optional for the standard Python entry points.

## 5. Dataset preparation

Request authorized clinical and phenotype access through the [HBN data portal](https://data.healthybrainnetwork.org/) and complete its data use process. Follow the data providers' conditions for other inputs. The workflow uses paired Rest and MovieTP, TR **0.8 s**, with **fMRIPrep 25.0.0**, **MNI152NLin6Asym**, **2 mm** functional derivatives. Each condition needs a preprocessed BOLD NIfTI, matching brain-mask NIfTI and confounds TSV.

| Dataset | Pinned revision |
| --- | --- |
| [HBN BIDS](https://github.com/ReproBrainChart/HBN_BIDS) | `053dfef3ec6179298ed3bbf39b54f8ec360df0d7` |
| [HBN fMRIPrep-Func](https://github.com/ReproBrainChart/HBN_fMRIPrep-Func) | `0185632b5b7e948421251ee229a02999606a1e6d` |

Plan storage for selective retrieval. The saved complete download was approximately **1,557.81 GiB**. The commands below use these **local, private paths**:

```text
local/
  HBN_BIDS/                       # raw Git metadata and authorized timing files
  HBN_fMRIPrep-Func/              # derivative Git-annex checkout
  candidates.csv                  # authorized candidate list
  paired.csv                      # authorized QC eligibility and input paths
  original_split.json             # original participant partitions and folds
  accepted_plan.json              # historical accepted production plan
  isc_config.json                 # timing, atlas and frozen input identities
  original_isc_plan.json          # optional cohort verification reference
  timing_admission.json           # emotion timing receipts
  participant_accounting.tsv      # original emotion worklist evidence
  participant_temporal_support.tsv
  atlas_inputs/                   # Harvard–Oxford images and XML definitions
  yeo7/                           # Yeo labels, LUT and conformed reference
  fsl/                            # FSL 2 mm T1 and brain mask
  emocodes_low.csv
  emocodes_high.csv
  targets.tsv
  demographics.tsv
  clinical_cohort.json
  clinical_folds.json
```

| Local input | Schema or source |
| --- | --- |
| `candidates.csv` | `participant_id` column from the authorized Rest/ThePresent EEG candidate list. |
| `paired.csv` | Unique `participant_id`, boolean `censoring_paired_eligible`, `paired_exclusion_reasons`, `rest_confounds_path` and `movie_confounds_path`. Supply `movie_bold_path` and all other columns of the original manifest when preparing the historical cohort. |
| Cohort and timing evidence | Original split with development IDs/sites and ordered folds; accepted plan with `plan.cohort` and shared-mask hashes; matching frozen ISC settings and raw event/sidecar evidence. The frozen configuration pins the original split, accepted plan and Stage 2 manifest by hash. |
| FSL and Yeo atlases | [Harvard–Oxford](https://fsl.fmrib.ox.ac.uk/fsl/docs/other/datasets.html) cortical and subcortical `maxprob-thr25-2mm` maps with XML labels. [Yeo-7](https://www.freesurfer.net/fswiki/CorticalParcellation_Yeo2011) needs the official tight cortical mask, LUT and conformed FSL reference. Use the versions expected by the source hashes. |
| Emotion codes | [EmoCodes](https://emocodes.org/datasets/) *The Present* 1.2 Hz and 10 Hz CSVs. Use the original license and attribution. |
| Clinical inputs | Development-only target and demographic TSVs, original 449/425 rosters and ordered nested folds. See [Step 19](#step-19--evaluate-retained-clinical-models). |

## 6. Sequential execution

Run from the repository root with the main environment active, except for the CatBoost variant. The numbered steps cover upstream processing, representation branches, research analysis and clinical evaluation. The analysis replay blocks describe the published interfaces and their additional private prerequisites.

### Step 1 — Check out dataset metadata

**Purpose.** Pin dataset file inventories without retrieving bulk annex content. **Scripts.** Git and Git-annex.

**Inputs.** The two dataset URLs and revisions above. **Run.**

```bash
mkdir -p local
git clone https://github.com/ReproBrainChart/HBN_BIDS local/HBN_BIDS
git -C local/HBN_BIDS checkout 053dfef3ec6179298ed3bbf39b54f8ec360df0d7
git clone https://github.com/ReproBrainChart/HBN_fMRIPrep-Func local/HBN_fMRIPrep-Func
git -C local/HBN_fMRIPrep-Func checkout 0185632b5b7e948421251ee229a02999606a1e6d
git -C local/HBN_fMRIPrep-Func annex init
```

**Outputs and next step.** The two checkouts under `local/` feed Steps 2–6. Retrieve any required raw timing files selectively under authorized access.

### Step 2 — Inventory raw Rest and MovieTP pairs

**Purpose.** Intersect the candidate list with tracked raw BOLD paths for both tasks. **Script.** [find_fmri_overlap.py](scripts/data_acquisition/scripts/find_fmri_overlap.py).

**Inputs.** `local/candidates.csv` and the raw checkout. **Run.**

```bash
python -B scripts/data_acquisition/scripts/find_fmri_overlap.py \
  --candidates local/candidates.csv --bids-repo local/HBN_BIDS --output local/raw_pairs.csv
```

**Outputs and next step.** `local/raw_pairs.csv` supplies the participant inventory to Step 3. The saved inventory had **985 pairs**.

### Step 3 — Match complete derivative pairs

**Purpose.** Find eligible derivative acquisitions with a BOLD, mask and confounds triplet. **Script.** [check_fmriprep_overlap.py](scripts/data_acquisition/scripts/check_fmriprep_overlap.py).

**Inputs.** The raw pair CSV and pinned derivative checkout. **Run.**

```bash
python -B scripts/data_acquisition/scripts/check_fmriprep_overlap.py \
  --matched local/raw_pairs.csv --derivative-repo local/HBN_fMRIPrep-Func \
  --output local/derivative_pairs.csv
```

**Outputs and next step.** `local/derivative_pairs.csv` lists complete candidates by condition for Step 4. The saved inventory had **949 complete pairs**.

### Step 4 — Select the six files per participant

**Purpose.** Select a Rest and MovieTP triplet. **Script.** [create_fmri_download_manifest.py](scripts/data_acquisition/scripts/create_fmri_download_manifest.py).

**Inputs and settings.** Use the derivative inventory. Rest prefers `run-1` and otherwise uses the first listed Rest path. MovieTP uses the first listed candidate. Keep the original inventory for exact replay when a participant has multiple complete MovieTP candidates because the matcher has no additional MovieTP tie-break.

```bash
python -B scripts/data_acquisition/scripts/create_fmri_download_manifest.py \
  --inventory local/derivative_pairs.csv --output local/manifest.txt
```

**Outputs and next step.** `local/manifest.txt` contains derivative-relative paths for Step 5. The saved selection contained **5,694 files**.

### Step 5 — Retrieve selected files and recover missing content

**Purpose.** Retrieve manifest paths with DataLad. On missing-file recovery, verify HTTP ranges, expected size and SHA-256 before annex reinjection. **Script.** [download_fmri_s3_batch.py](scripts/data_acquisition/scripts/download_fmri_s3_batch.py) for recovery.

**Run selective retrieval.**

```bash
(
  cd local/HBN_fMRIPrep-Func || exit 1
  while IFS= read -r path; do
    if [[ -n "$path" ]]; then
      datalad get -- "$path"
    fi
  done < ../manifest.txt
)
```

**Run recovery if required.** After a completeness check, place only missing derivative-relative paths in `local/missing.txt`, with one unique path per line. Preserve the staging directory if resuming an interrupted transfer. The downloader uses eight ranges per file and expects supported SHA256E annex keys.

```bash
python -B scripts/data_acquisition/scripts/download_fmri_s3_batch.py \
  --batch batch_00 --derivative-repo local/HBN_fMRIPrep-Func \
  --manifest local/missing.txt --staging local/recovery
```

**Outputs and next step.** Annex content becomes available through the checkout. Recovery staging is under `local/recovery/batch_00/`. Run Step 6 after retrieval and again after any recovery.

### Step 6 — Verify acquisition completeness

**Purpose.** Check that all required paths resolve to nonempty files. **Script.** [check_downloaded_fmri.py](scripts/data_acquisition/scripts/check_downloaded_fmri.py).

**Inputs and settings.** Use the six-path manifest and derivative checkout. This is an availability check. The recovery downloader handles hash verification of newly assembled contents.

```bash
python -B scripts/data_acquisition/scripts/check_downloaded_fmri.py \
  --derivative-repo local/HBN_fMRIPrep-Func --manifest local/manifest.txt \
  --status local/status.csv --complete local/complete.csv
```

**Outputs and next step.** `local/status.csv` reports required, available and missing counts by participant. `local/complete.csv` lists complete pairs for eligibility review. The original audit recorded **zero missing files**.

### Step 7 — Supply paired eligibility and check Stage 2

**Purpose.** Supply the authorized eligibility table and optionally check one pair before writing maps. **Script.** [stage_2.py](scripts/preprocessing/stage_2/scripts/stage_2.py).

**Inputs.** Place the schema described in Section 5 at `local/paired.csv`. The completeness table alone lacks eligibility and confounds paths. The [QC guidance](scripts/qc/README.md) describes the frozen input; there is no published exact generator for the historical 629-row manifest. Confounds paths resolve relative to `--project-root` or may be absolute. BOLD and mask filenames are derived from the policy suffixes.

| Setting | Production policy |
| --- | --- |
| Time window | Original frame indices [3,250), TR 0.8 s |
| Motion | FD strictly greater than 0.5 mm and nonsteady-state censoring; DVARS is diagnostic |
| Design and scaling | Expanded motion, five aCompCor components, intercept and linear trend; retained-frame voxel baseline for PSC; SVD rank determines residual degrees of freedom |
| Pair and shared mask | Both conditions must pass temporal support; anatomical intersection with finite signal, positive-median intensity and zero-occupancy gates in both scans |

**Run an optional per-pair check.** Supply a real ID only at your private terminal prompt. Keep it set for Steps 8 and 9, and repeat those steps for the authorized cohort needed downstream.

```bash
read -r -p 'Local eligible participant ID: ' SUBJECT
python -B scripts/preprocessing/stage_2/scripts/stage_2.py \
  --subject "$SUBJECT" --config config/preprocessing_motion_policy_v02.json \
  --manifest local/paired.csv --project-root "$PWD"
```

**Outputs and next step.** The CLI prints eligibility and signal QC as JSON. It writes no cleaned BOLD or maps. Step 8 imports `preprocess_participant()` and the participant residual-block interface directly, so this check is optional.

### Step 8 — Write paired PSC-SD maps

**Purpose.** Reduce float64 residual sums of squares using `n_usable − rank` and publish float32 maps atomically. **Script.** [variability_sd.py](scripts/preprocessing/stage_3/variability_sd/scripts/variability_sd.py).

**Inputs.** The same pair, [policy](config/preprocessing_motion_policy_v02.json) and manifest. Select a new local output root separate from historical production maps.

```bash
python -B scripts/preprocessing/stage_3/variability_sd/scripts/variability_sd.py \
  --subject "$SUBJECT" --config config/preprocessing_motion_policy_v02.json \
  --manifest local/paired.csv --project-root "$PWD" --output-root local/psc_sd
```

**Outputs and next step.** The writer verifies a compatible completion record on restart. Stage 2 and Stage 3 run together without writing cleaned 4D residuals. Historical production accepted **627 pairs**.

```text
local/psc_sd/<participant>/
  rest_sd.nii.gz
  movie_sd.nii.gz
  shared_mask.nii.gz
  processing_record.json
```

### Step 9 — Validate completed variability maps

**Purpose.** Verify a completed pair's image geometry, mask support, valid signal, receipt and payload checksums. **Script.** [validate_stage3_variability_v01.py](scripts/qc/scripts/validate_stage3_variability_v01.py).

```bash
python -B scripts/qc/scripts/validate_stage3_variability_v01.py \
  --subject "$SUBJECT" --output-root local/psc_sd
```

**Inputs and settings.** Validate only after the maps exist. An optional `--historical-manifest PATH` adds frozen producer, config and motion checks for archived outputs. **Outputs and next step.** The command prints result JSON and leaves the record unchanged. Verified masks and production identities feed the cohort and representation branches.

### Step 10 — Reconstruct the development cohort and atlas

**Purpose.** Apply frozen MovieTP timing admission, project the original folds and construct the ordered 63-region Harvard–Oxford atlas. **Script.** [prepare_cohort.py](scripts/cohort_preparation/scripts/prepare_cohort.py).

**Inputs.** The original authorized split, 629-row manifest, accepted plan, timing and atlas configuration with expected hashes, raw timing evidence and matching production masks. The cohort program checks source identities and does not create a replacement random split. Use the original accepted mask files if portable outputs have different bytes.

```bash
python -B scripts/cohort_preparation/scripts/prepare_cohort.py \
  --config local/isc_config.json --split local/original_split.json \
  --accepted-plan local/accepted_plan.json --stage2-manifest local/paired.csv \
  --project-root "$PWD" --mask-root local/psc_sd --atlas-root local/atlas_inputs \
  --output-dir local/frozen --reference-plan local/original_isc_plan.json
```

**Settings.** The output directory must be new. Omit `--reference-plan` if the original verification plan is unavailable. Use `--original-root PATH` to rebase recorded paths when required. **Outputs and next step.** `local/frozen/plan.json` and `local/frozen/atlas.npy` feed Steps 11, 12 and 19. Historically, 627 accepted pairs included 488 original development participants, of whom 449 passed timing admission. The emotion models use 425 of those 449 with both Positive and Negative available.

### Step 11 — Generate ReHo and seed connectivity

**Purpose.** Produce tie-corrected Kendall W ReHo on a 27-voxel neighborhood and signed, leave-target-out Yeo-7 seed connectivity from retained residuals. **Script.** [stage_3_connectivity.py](scripts/preprocessing/stage_3/connectivity/scripts/stage_3_connectivity.py).

**Inputs and settings.** Use the development plan, matching atlas, Yeo/FSL inputs and PSC-SD records. Use a new run directory with at least 40 GiB free. `produce` defaults to all 60 shards; optionally supply `--shard 0` through `--shard 59` and complete all shards before `final`. The `check` mode runs estimator checks without study data.

```bash
python -B scripts/preprocessing/stage_3/connectivity/scripts/stage_3_connectivity.py check
for mode in prepare produce final; do
  python -B scripts/preprocessing/stage_3/connectivity/scripts/stage_3_connectivity.py "$mode" \
    --run local/connectivity --cohort local/frozen/plan.json --harvard-oxford local/frozen/atlas.npy \
    --yeo-root local/yeo7 --fsl-t1 local/fsl/MNI152_T1_2mm.nii.gz \
    --fsl-mask local/fsl/MNI152_T1_2mm_brain_mask.nii.gz --psc-sd-root local/psc_sd \
    --policy config/preprocessing_motion_policy_v02.json --stage2-manifest local/paired.csv \
    --project-root "$PWD" || break
done
```

**Outputs and next step.** `anatomical_features.tsv` includes participant, representation, condition and region keys, support counts and mean/RMS. Stage 5A uses regional ReHo and six networks, omitting limbic and restricting features to original Rest and Movie rows.

```text
local/connectivity/
  network_connectivity/yeo7_v01/
  regional_homogeneity/reho27_v01/
  anatomical_features.tsv
  representation_manifest.tsv
  atlas_metadata.json
  completion.json
  report.md
```

### Step 12 — Generate emotion-aware maps and anatomical features

**Purpose.** Compute stimulus-weighted RMS over uncensored Movie residuals and extract regional features. **Script.** [stage_3_emotion.py](scripts/preprocessing/stage_3/emotion_aware/scripts/stage_3_emotion.py).

**Inputs.** The original local timing, accounting and temporal-support evidence plus the Step 10 plan/atlas, PSC-SD receipts and both annotation CSVs. Timing receipt paths must resolve and the recorded Movie path must match the chosen derivative. The driver checks expected support against the supplied records. See the [emotion input details](scripts/preprocessing/stage_3/emotion_aware/README.md).

**Settings.** W2 holds 10 Hz codes on 0.1 s bins, applies a causal nonnegative double-gamma kernel and aligns to original frame starts before censoring. Support requires Kish ESS ≥30, at least 80% retained emotional weight, at least three episodes and at most 50% of retained weight from one episode. The codes describe stimulus content. They provide no measured participant emotion labels.

```bash
for mode in produce final; do
  python -B scripts/preprocessing/stage_3/emotion_aware/scripts/stage_3_emotion.py "$mode" \
    --run local/emotion --low-annotations local/emocodes_low.csv \
    --high-annotations local/emocodes_high.csv --cohort local/frozen/plan.json \
    --atlas local/frozen/atlas.npy --timing local/timing_admission.json \
    --accounting local/participant_accounting.tsv --support local/participant_temporal_support.tsv \
    --policy config/preprocessing_motion_policy_v02.json --stage2-manifest local/paired.csv \
    --psc-sd-root local/psc_sd --project-root "$PWD" || break
done
```

**Outputs and next step.** Production defaults to 24 shards. Optionally pass one `--shard` index from 0 to 23 to `produce`. After all shards, `final` writes anatomy and control tables. The anatomy table includes Rest and Movie PSC-SD, whole-Rest/whole-Movie RMS and supported stimulus-weighted representations. Supply it to Step 19.

```text
local/emotion/
  maps/<participant>/            # supported <emotion>_rms.nii.gz and metadata.json
  anatomical_features.tsv
  control_features.tsv
  representation_manifest.tsv
  participant_accounting.tsv
  completion.json
  report.md
```

### Step 13 — Run Stage 2A temporal-subset reliability

**Purpose.** Estimate within-session split-half reliability by recomputing PSC-SD with independently fitted nuisance designs and baselines. **Script.** [reconfiguration_feasibility.py](analysis/multiscale_information_preservation/stage_2_reliability/scripts/reconfiguration_feasibility.py).

**Inputs.** The original verified Stage 2 replay source and hash-protected artifacts, paired derivatives, original PSC-SD maps, methodological 60-person cohort, split and development adapter, QC, phenotype metadata used by the source, and matching atlas/plan. Restore the authorized original layout or use the published `HBN_*` path overrides. The public Stage 2 module lacks the frozen replay interface. Supply the original local module selected below. The [saved feasibility configuration](analysis/multiscale_information_preservation/config/feasibility_config_9128063.json) documents the parameters rather than acting as a CLI argument.

**Run with the authorized historical inputs in place.**

```bash
ANALYSIS=analysis/multiscale_information_preservation
export HBN_PROJECT_ROOT="$PWD/local/historical"
export HBN_HISTORICAL_STAGE2="$HBN_PROJECT_ROOT/scripts/preprocessing/stage_2/scripts/stage_2.py"
export HBN_RUN_ID=1001 HBN_WORKERS=1
python -B "$ANALYSIS/stage_2_reliability/scripts/reconfiguration_feasibility.py"
export STAGE2_RESULT="$PWD/$ANALYSIS/stage_2_reliability/results/reconfiguration_feasibility_v01/1001"
```

**Outputs and next step.** Use a fresh numeric run ID and keep the matching result path. Key files in `$STAGE2_RESULT` include `production_reproduction.tsv`, `temporal_subset_manifest.tsv.gz`, `gaussian_baseline_comparison.tsv`, `report.md` and `completion.json`. Stage 3 consumes these outputs. The saved 60-person replay retained feasibility Category C.

### Step 14 — Run Stage 3 normalization diagnostics and robustness

**Purpose.** Assess extreme values, baseline/denominator effects and boundaries, then examine alternative normalizations and simulation robustness. **Scripts.** [Diagnostics](analysis/multiscale_information_preservation/stage_3_normalization/scripts/reconfiguration_diagnostics.py) and [robustness](analysis/multiscale_information_preservation/stage_3_normalization/scripts/normalization_robustness.py).

**Inputs and settings.** Keep the historical environment from Step 13. Diagnostics reads `STAGE2_RESULT`; robustness also reads `STAGE3_DIAG_RESULT`. The published [diagnostic](analysis/multiscale_information_preservation/config/diagnostics_config_9236822.json), [normalization](analysis/multiscale_information_preservation/config/normalization_config_9287169.json) and [simulation](analysis/multiscale_information_preservation/config/simulation_config_9287169.json) JSON files are parameter snapshots. Both drivers accept positional `--resume RUN_ID` for an existing local run, with their saved checkpoints and compatibility checks.

```bash
HBN_RUN_ID=1002 python -B "$ANALYSIS/stage_3_normalization/scripts/reconfiguration_diagnostics.py"
export STAGE3_DIAG_RESULT="$PWD/$ANALYSIS/stage_3_normalization/results/reconfiguration_diagnostics_v01/1002"
HBN_RUN_ID=1003 python -B "$ANALYSIS/stage_3_normalization/scripts/normalization_robustness.py"
```

**Outputs and next step.** The diagnostics directory contains `diagnostic_decision.json`, `spatial_scale_reliability.tsv`, `report.md` and `completion.json`. The corresponding robustness directory is `stage_3_normalization/results/normalization_robustness_v01/1003/` under the analysis root. It contains `normalization_decision.json`, `simulation_accuracy.tsv`, `report.md` and `completion.json`. The shared consolidation uses both.

### Step 15 — Consolidate Stages 1 and 4, with the Stage 6 inventory

**Purpose.** Audit representation geometry and numerical reproduction (Stage 1), collate spatial results (Stage 4), and inventory archived clinical results (Stage 6). **Script.** [reproduction_consolidation.py](analysis/multiscale_information_preservation/shared/reproduction_consolidation.py). Stages 1, 4 and 6 have no separate executables.

**Inputs.** The driver reads the three result directories by ID, the frozen methodological roster and temporal subset manifest in the analysis `config/`, original production inputs, and the legacy `models/retained_validation_results/` bundle relative to the project checkout. Stage 6 runs as part of the driver and does not read the public `prediction_models/` layout. Supply the authorized legacy bundle and create the analysis `reports/` directory first. To compare with old exploratory results as well, set `HISTORICAL_COMPARISON=1` and point `HBN_HISTORICAL_RESULTS` to the original comparison results. That comparison is optional.

```bash
mkdir -p "$ANALYSIS/reports"
STAGE2_JOB=1001 DIAG_JOB=1002 NORM_JOB=1003 HBN_RUN_ID=1004 \
  python -B "$ANALYSIS/shared/reproduction_consolidation.py"
```

**Outputs and next step.** Under the analysis root, the driver writes:

```text
stage_1_representation_audit/results/audit_1001/
  representation_inventory.tsv
  geometry_verification.tsv
  report.md
stage_4_spatial_information/results/consolidated_1001_1002_1003/
  scale_reliability_stage2_gaussian.tsv
  fine_scale_components.tsv
  report.md
stage_6_clinical_information/results/
  clinical_results.tsv
  clinical_manifest.json
```

Stage 1 reuses the reproduction evidence rather than recomputing PSC-SD. [Stage 4](analysis/multiscale_information_preservation/stage_4_spatial_information/README.md) is partial. The independent condition-information branch can proceed using its own frozen inputs without these consolidated outputs.

### Step 16 — Run Stage 5A condition discrimination and A10 source audit

**Purpose.** Compare technical, nonspatial, regional, voxel and connectivity baselines on paired Rest/Movie data. **Scripts.** [condition_information.py](analysis/multiscale_information_preservation/stage_5_condition_information/scripts/condition_information.py) and [a10_source_audit.py](analysis/multiscale_information_preservation/stage_5_condition_information/scripts/a10_source_audit.py).

**Inputs.** Under the analysis `config/`, supply the authorized development cohort/fold TSVs, methodological and confirmation rosters and the published cohort metadata. Use the original split and full ISC admission plan for the reserve-disjointness check. The development-only plan from Step 10 does not carry the reserve membership the driver checks. Use exact fold TSV bytes for the historical checksum gate. The original QC CSV and motion policy are required. Place the original policy at `metadata/preprocessing_motion_policy_v02.json` under `HBN_PROJECT_ROOT`; this driver does not have a CLI override for that path.

**Run after preparing the authorized local artifacts.**

```bash
export ANALYSIS=analysis/multiscale_information_preservation
export HBN_PROJECT_ROOT="$PWD/local/historical"
export HBN_SPLIT="$PWD/local/original_split.json"
export HBN_ISC_PLAN="$PWD/local/original_isc_plan.json"
export HBN_ATLAS="$PWD/local/frozen/atlas.npy"
export HBN_QC="$PWD/local/historical/metadata/fmri_motion_qc_stage2_v01.csv"
export HBN_PROD="$PWD/local/psc_sd"
export HBN_CONNECTIVITY_RESULT="$PWD/local/connectivity"
HBN_RUN_ID=1005 HBN_WORKERS=1 \
  python -B "$ANALYSIS/stage_5_condition_information/scripts/condition_information.py"
STAGE5A_RESULT="$PWD/$ANALYSIS/stage_5_condition_information/results/condition_information_baseline_v01/1005"
python -B "$ANALYSIS/stage_5_condition_information/scripts/a10_source_audit.py" \
  --source local/connectivity/anatomical_features.tsv \
  --atlas-plan local/frozen/plan.json --stage5a-result "$STAGE5A_RESULT"
```

**Outputs and next step.** Stage 5A writes `performance_summary.tsv`, `paired_ordering_metrics.tsv`, `report.md`, private prediction/fold TSVs and checkpoints under `$STAGE5A_RESULT`. The A10 audit reads a trusted local `checkpoint/compact_features.npz` and prints its comparisons. It does not write an addendum. For resume, the driver accepts `--resume RUN_ID` and optional `--allow-impl-change` for report-only fixes against compatible checkpoints. Stage 5B consumes a complete Stage 5A reference bundle.

### Step 17 — Run Stage 5B multiscale condition analysis

**Purpose.** Compare same-grid Gaussian smoothing, anti-aliased downsampling and spatial-scale components against G0 and matched-support G0m. **Script.** [multiscale_condition_information.py](analysis/multiscale_information_preservation/stage_5_condition_information/scripts/multiscale_condition_information.py).

**Inputs and settings.** Retain Step 16's environment and the same development cohort. Point `HBN_STAGE5A_RESULT` to a complete, authorized reference bundle. The source checks `report.md`, `independent_audit_addendum.md`, `config.json`, out-of-fold and cross-site prediction TSVs, the participant roster and fold manifest, selected hyperparameters, matched quality sensitivity and `checkpoint/pca_info.json`. These are required by this driver even for a new Stage 5B run. A newly generated Stage 5A directory alone lacks the audit addendum. Exact regeneration of the complete historical reference bundle is unverified. The primary noninferiority margin against G0m is 0.03, with multiplicity adjustment.

```bash
export HBN_STAGE5A_RESULT="$PWD/local/verified_stage5a_bundle"
export HBN_TEMP_DIR="$PWD/local/work"
mkdir -p "$HBN_TEMP_DIR"
HBN_RUN_ID=1006 HBN_WORKERS=1 \
  python -B "$ANALYSIS/stage_5_condition_information/scripts/multiscale_condition_information.py"
```

**Outputs and next step.** Under `stage_5_condition_information/results/multiscale_condition_information_v01/1006/`, use `candidate_selection.json`, `primary_noninferiority.tsv`, `image_fidelity_summary.tsv`, `change_amplitude_retention.tsv`, `completion.json` and `report.md`. The driver accepts `--resume RUN_ID` and `--allow-impl-change` with compatible checkpoints. Stage 2B consumes the frozen Stage 5B selection and evidence.

### Step 18 — Locate the Stage 2B reliability confirmation

**Purpose.** Confirm split-half reliability for selected multiscale representations on the nonoverlapping 389 development participants. **Script.** [multiscale_reliability.py](analysis/multiscale_information_preservation/stage_2_reliability/scripts/multiscale_reliability.py).

**Inputs and execution boundary.** The driver reads the original fixed-layout Stage 5A and 5B results and predictions, frozen 389/449/60 rosters, original subset indices, atlas, QC and production inputs. The public file imports the adapted public Stage 5B source but checks it against the original implementation SHA-256. That check blocks the public checkout even if the saved selection is provided. Use the original verified environment for historical replay. The published interface can be inspected safely with:

```bash
python -B analysis/multiscale_information_preservation/stage_2_reliability/scripts/multiscale_reliability.py --help
```

**Outputs and next step.** The driver uses `HBN_RUN_ID` (default `local`) and accepts `--resume RUN_ID` and `--allow-impl-change`. Its normal output root is `stage_2_reliability/results/multiscale_reliability_confirmation_v01/<run-id>/` under the analysis root, with `condition_specific_reliability.tsv`, `amplitude_retention.tsv`, `integration_ready_summary.tsv` and `completion.json`. Use the [reviewed Stage 2B results](analysis/multiscale_information_preservation/stage_2_reliability/results/stage_2b.json) for interpretation. The saved run passed 68 of 68 recorded checks.

### Step 19 — Evaluate retained clinical models

**Purpose.** Generate the required local feature blocks and evaluate a retained configuration with the original ordered nested folds. **Scripts.** [spatial_gradients.py](prediction_models/scripts/spatial_gradients.py) and [evaluate_retained.py](prediction_models/scripts/evaluate_retained.py).

**Inputs and settings.** For PSC-SD and emotion models, use Step 12's anatomy TSV or an authorized equivalent with the same feature definitions, 63-region order and support. The repository has no separate PSC-SD-only parcel-table CLI. The TSV columns are `participant_id`, `representation`, `parcel_index`, `parcel`, `voxel_count`, `spatial_mean` and `spatial_rms`. Empty parcels use missing statistics. The gradient extractor substitutes `gradient_mean` and `gradient_rms`; it uses centered differences in PSC/mm and common voxel support. For clinical evaluation, supply the selected harmonized McElroy target column, applicable demographic fields, the development cohort JSON with `development` and `emotion_broad` when needed, and the ordered `folds` JSON with five outer and four inner partitions. See the [clinical input guide](prediction_models/README.md) and [registry](prediction_models/config/retained.json).

```bash
read -r -p 'Local gradient participant ID: ' SUBJECT
python -B prediction_models/scripts/spatial_gradients.py \
  --participant "$SUBJECT" --rest "local/psc_sd/$SUBJECT/rest_sd.nii.gz" \
  --movie "local/psc_sd/$SUBJECT/movie_sd.nii.gz" \
  --mask "local/psc_sd/$SUBJECT/shared_mask.nii.gz" \
  --atlas local/frozen/atlas.npy --atlas-plan local/frozen/plan.json \
  > "local/gradient-$SUBJECT.tsv"
```

Collect gradient rows for the full authorized model roster in a local TSV with a single header. Use that TSV with a gradient configuration, or use the anatomy table as in the example below.

```bash
python -B prediction_models/scripts/evaluate_retained.py \
  --model emotion_movie_sex --features local/emotion/anatomical_features.tsv \
  --targets local/targets.tsv --metadata local/demographics.tsv \
  --cohort local/clinical_cohort.json --folds local/clinical_folds.json \
  --atlas-plan local/frozen/plan.json
```

| Model key | Target | n | Input and estimator |
| --- | --- | ---: | --- |
| `emotion_movie_sex` | Externalizing | 425 | Movie PSC-SD + Positive + Negative + sex, PCA/Ridge |
| `movie_pscsd_sex` | Externalizing | 449 | Movie PSC-SD + sex, PCA/Ridge |
| `movie_pscsd_standardized_pca` | Externalizing | 449 | Movie PSC-SD, eight standardized PCs and Ridge |
| `movie_standardized_pca_separate_penalty_m8` | Externalizing | 449 | Eight standardized Movie PCs + age, sex, BMI and handedness, separate Ridge penalties |
| `signed_gradient_change` | Internalizing | 449 | Signed Movie-minus-Rest parcel gradient change, PCA/Ridge |
| `signed_gradient_change_age` | Internalizing | 449 | Signed gradient change + age, PCA/Ridge |
| `absolute_pscsd_change` | Internalizing | 449 | Absolute Movie-minus-Rest regional PSC-SD feature change, PCA/Ridge |
| `signed_emotional_change` | Internalizing | 425 | Positive-minus-whole-Rest and Negative-minus-whole-Rest features, PCA/Ridge |
| `signed_emotional_change_catboost` | Internalizing | 425 | Same emotional change features, eight imaging PCs and CatBoost |

For CatBoost use the same cohort, anatomy and target inputs in the separate environment:

```bash
.venv-catboost/bin/python -B prediction_models/scripts/evaluate_retained.py \
  --model signed_emotional_change_catboost --features local/emotion/anatomical_features.tsv \
  --targets local/targets.tsv --cohort local/clinical_cohort.json \
  --folds local/clinical_folds.json --atlas-plan local/frozen/plan.json
```

**Outputs and next step.** The runner prints aggregate JSON and selected hyperparameters. Ordinary evaluation uses training-only imputation, encoding, scaling and PCA without archived predictions. Optional `--replay PATH` uses a local descriptor with frozen identities, historical predictions, selections and metrics. Saved aggregates are under [externalizing](prediction_models/results/externalizing/) and [internalizing](prediction_models/results/internalizing/).

### Step 20 — Read the Stage 6 clinical synthesis

**Purpose and inputs.** Compare the retained clinical results in context, including differences in cohorts and feature definitions. The [Stage 6 synthesis](analysis/multiscale_information_preservation/stage_6_clinical_information/README.md) uses the nine saved aggregates. For the archived machine-readable inventory, use the shared driver in Step 15 with its legacy inputs. There is no standalone synthesis command.

### Step 21 — Read the Stage 7 integration protocol

**Purpose.** Review the plan to integrate representation validity, compression, fidelity, reliability, amplitude retention, condition and individual information, and exploratory clinical results. The [Stage 7 protocol](analysis/multiscale_information_preservation/stage_7_integrated_evaluation/README.md) has no standalone executable or combined outcome.

## 7. Research results

- The historical audit reproduced 120 PSC-SD maps bitwise on the methodological 60. The normalization study retained formal Outcome C, with mixed evidence. [Representation audit](analysis/multiscale_information_preservation/stage_1_representation_audit/results/summary.md) · [Normalization](analysis/multiscale_information_preservation/stage_3_normalization/README.md)
- Stage 5A reported regional ordering accuracy 0.886 and voxel-PCA ordering accuracy 0.902. Paired ordering asks whether the Movie score exceeds the Rest score for the same participant. The comparison does not establish equivalence of the regional and voxel representations. [Stage 5A results](analysis/multiscale_information_preservation/stage_5_condition_information/results/stage_5a.md)
- Stage 5B selected G12 and D8. Its noninferiority comparisons concern a specified paired-ordering margin and matched spatial support. The fidelity and amplitude results track different properties and can move in different directions. [Stage 5B results](analysis/multiscale_information_preservation/stage_5_condition_information/results/stage_5b.md)
- In the 389-person confirmation, D8 had a measured sample compression ratio of 65.162738, signed-change centered RMS retention of 0.21982698 versus G0m and within-site signed-change identification of 0.99871465. The table also reports within-session reliability and between-participant variance retention. [Stage 2B aggregate](analysis/multiscale_information_preservation/stage_2_reliability/results/stage_2b.json)
- The strongest retained externalizing result had R² 0.05283448385127276. The strongest retained internalizing result had R² 0.019964643425104622. These are exploratory development estimates with different feature/cohort requirements. [Clinical synthesis](analysis/multiscale_information_preservation/stage_6_clinical_information/README.md)

## 8. HPC execution

Use HPC for cohort-scale 4D processing. Slurm is optional and no wrapper is required. From the repository root with the main venv active:

```bash
read -r -p 'Local eligible participant ID: ' SUBJECT
export SUBJECT
sbatch --cpus-per-task=1 --mem=8G --time=01:00:00 \
  --wrap='python -B scripts/preprocessing/stage_3/variability_sd/scripts/variability_sd.py --subject "$SUBJECT" --config config/preprocessing_motion_policy_v02.json --manifest local/paired.csv --project-root "$PWD" --output-root local/psc_sd'
```

This is an example allocation for a single pair. Size it for your data and scheduler.

## 9. Known limitations

- HBN data, phenotype access, original manifests and reference evidence are external. Exact recovery of the 629-row selection and the original cohort and fold identities from public inputs alone has not been demonstrated.
- The portable code passed lightweight checks. Exact participant-level parity, archived W2 trace equality and end-to-end reproduction remain unverified. Archived stages require the original evidence and, for particular checks, exact historical source bytes.
- Stage 4 is partial and Stage 7 is protocol-only. Historical Stages 5A/5B applied Fortran-order indices to the C-order atlas for selected regional operations. Their published aggregate results retain that limitation.
- Scan order and scanner protocol may confound condition comparisons. Within-session split-half reliability does not establish test–retest reliability or biological accuracy.
- The retained clinical configurations are exploratory development selections. Emotion weights describe annotated stimulus content, with nominal rather than verified individual playback alignment.

## 10. References and external resources

Acknowledge the Healthy Brain Network and the source derivatives in publications using this workflow. Follow dataset citation and use instructions. [HBN access and citation guidance](https://data.healthybrainnetwork.org/) · [HBN BIDS](https://github.com/ReproBrainChart/HBN_BIDS) · [HBN functional derivatives](https://github.com/ReproBrainChart/HBN_fMRIPrep-Func)

Acknowledge the anatomical and cortical network atlases when used. Obtain their original files externally. [FSL datasets and atlases](https://fsl.fmrib.ox.ac.uk/fsl/docs/other/datasets.html) · [FreeSurfer Yeo 2011 parcellation](https://www.freesurfer.net/fswiki/CorticalParcellation_Yeo2011)

Attribute EmoCodes for *The Present* stimulus codes, link the license and indicate changes when applicable. The codes used in this work were supplied under CC BY-NC 4.0. [EmoCodes datasets](https://emocodes.org/datasets/) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
