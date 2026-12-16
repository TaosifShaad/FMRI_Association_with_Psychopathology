# Multiscale Spatial Processing of BOLD Variability Maps

This Healthy Brain Network study asks how much information survives spatial smoothing, downsampling and decomposition of 3D BOLD variability maps. Paired Rest and MovieTP fMRI recordings yield maps of the standard deviation of residual percent signal change (PSC-SD). The workflow measures temporal-subset agreement, spatial fidelity, condition discrimination and retention of participant differences. Externalizing prediction is an exploratory development-cohort endpoint.

## 1. Research workflow

![Workflow from acquisition to the final development and locked benchmark evaluations](figures/research_workflow.png)

[PSC-SD generation diagram](figures/psc_sd_generation.png) · [Spatial representation hierarchy](figures/multiscale_representations.png)

## 2. Dataset source, access and formats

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
| Clinical inputs | Development-only target and demographic TSVs, original 449/425 rosters and ordered nested folds. See [Stage 6](analysis/multiscale_information_preservation/stage_6_clinical_information/README.md). |

## 3. Installation and software dependencies

Use Python 3.11 and a POSIX environment. Install Git and Git-annex through your system package manager. The Python requirements include DataLad. The full dependency set is a portable version target based on the Fir environment. Clean-environment installation and participant-level execution have not been verified.

```bash
git clone https://github.com/TaosifShaad/FMRI_Association_with_Psychopathology.git
cd FMRI_Association_with_Psychopathology
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create a separate environment for the CatBoost model, which targets NumPy 1.26.4. Use its Python executable for the exploratory CatBoost configuration.

```bash
python3.11 -m venv .venv-catboost
.venv-catboost/bin/python -m pip install -r requirements-catboost.txt
```

The [main](requirements.txt) and [CatBoost](requirements-catboost.txt) requirements are separate. Atlas files are external inputs, supplied as NIfTI, XML or LUT files as described below. Slurm is optional for the standard Python entry points.


## 4. Repository structure

| Path | Contents |
| --- | --- |
| [scripts/](scripts/) | Acquisition, QC, cohort/atlas preparation and representation generation |
| [analysis/multiscale_information_preservation/](analysis/multiscale_information_preservation/README.md) | Stages 1–7, study drivers and aggregate results |
| [prediction_models/](prediction_models/README.md) | Earlier exploratory externalizing and internalizing models and their aggregate results |
| [figures/](figures/README.md) | Selected figures and plotting provenance |

The final study's two multiscale externalizing analyses are in [Analysis Stage 6](analysis/multiscale_information_preservation/stage_6_clinical_information/README.md).

## 5. Sequential execution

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

**Outputs and next step.** Production defaults to 24 shards. Optionally pass one `--shard` index from 0 to 23 to `produce`. After all shards, `final` writes anatomy and control tables. The anatomy table includes Rest and Movie PSC-SD, whole-Rest/whole-Movie RMS and supported stimulus-weighted representations. The archived anatomy table is one of the local reference inputs for Step 19 and the retained clinical models.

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


### Step 15 — Reproduce the condition baseline and apply the atlas correction

Use [condition_information.py](analysis/multiscale_information_preservation/stage_5_condition_information/scripts/condition_information.py) with the Stage 5A development cohort/folds, authorization evidence, atlas, PSC-SD and connectivity inputs. Use [atlas_orientation_correction.py](analysis/multiscale_information_preservation/stage_5_condition_information/scripts/atlas_orientation_correction.py) for the authoritative anatomical, shuffle and associated comparison results. The correction reuses original Stage 5A/5B and Stage 2B runs and protected source artifacts. Its synthetic checks require no study data.

```bash
export ANALYSIS=analysis/multiscale_information_preservation
export HBN_PROJECT_ROOT="$PWD/local/historical"
export HBN_SPLIT="$PWD/local/original_split.json"
export HBN_ISC_PLAN="$PWD/local/original_isc_plan.json"
export HBN_ATLAS="$PWD/local/frozen/atlas.npy"
export HBN_ATLAS_PLAN="$PWD/local/frozen/plan.json"
export HBN_QC="$PWD/local/historical/metadata/fmri_motion_qc_stage2_v01.csv"
export HBN_PROD="$PWD/local/psc_sd"
export HBN_CONNECTIVITY_RESULT="$PWD/local/connectivity"
HBN_RUN_ID=1005 HBN_WORKERS=1 python -B "$ANALYSIS/stage_5_condition_information/scripts/condition_information.py"
python -B "$ANALYSIS/stage_5_condition_information/scripts/atlas_orientation_correction.py" --synthetic-checks
```

The baseline writes `performance_summary.tsv`, `paired_ordering_metrics.tsv` and reference artifacts under `stage_5_condition_information/results/condition_information_baseline_v01/1005/`. For full correction, prepare the authorized archive with the original relative layout and the published correction driver. Run from the public checkout with the data and source layout described in the stage guide.

```bash
(
  cd local/authorized-study-archive || exit 1
  ROOT="$PWD" HBN_PROJECT_ROOT="$PWD" \
    python -B "$ANALYSIS/stage_5_condition_information/scripts/atlas_orientation_correction.py" \
    --output-dir "$PWD/local/corrected-condition"
)
```

The correction writes `corrected_performance_summary.tsv`, `corrected_shuffle_control_comparison.tsv` and `corrected_primary_contrasts.tsv` for synthesis. For a historical benchmark, use the saved correction artifacts. [Stage 5 replay inputs](analysis/multiscale_information_preservation/stage_5_condition_information/README.md)

### Step 16 — Run multiscale condition discrimination

Use Step 15's environment and the complete authorized Stage 5A reference bundle. The [Stage 5B driver](analysis/multiscale_information_preservation/stage_5_condition_information/scripts/multiscale_condition_information.py) requires `report.md`, `independent_audit_addendum.md`, `config.json`, saved out-of-fold and cross-site predictions, roster, fold manifest, selected hyperparameters, matched quality sensitivity and `checkpoint/pca_info.json`. The development noninferiority margin is 0.03 with adjusted comparisons.

```bash
export HBN_STAGE5A_RESULT="$PWD/local/verified_stage5a_bundle"
export HBN_TEMP_DIR="$PWD/local/work"
mkdir -p "$HBN_TEMP_DIR"
HBN_RUN_ID=1006 HBN_WORKERS=1 python -B "$ANALYSIS/stage_5_condition_information/scripts/multiscale_condition_information.py"
```

`stage_5_condition_information/results/multiscale_condition_information_v01/1006/` receives `candidate_selection.json`, `primary_noninferiority.tsv`, fidelity/retention summaries and completion evidence. The frozen Stage 5B outputs feed agreement confirmation and integration.

### Step 17 — Confirm agreement and consolidate information preservation

[Stage 2B](analysis/multiscale_information_preservation/stage_2_reliability/scripts/multiscale_reliability.py) uses the frozen 389-person roster, the original 60/449 rosters and subset indices, atlas, QC and production inputs, and the archived Stage 5A/5B selection and predictions. Exact replay uses the original Stage 5 source hashes. See [the replay instructions](analysis/multiscale_information_preservation/stage_2_reliability/README.md).

```bash
(
  cd local/authorized-study-archive || exit 1
  ROOT="$PWD" HBN_PROJECT_ROOT="$PWD" HBN_RUN_ID=1007 HBN_WORKERS=1 \
    python -B "$ANALYSIS/stage_2_reliability/scripts/multiscale_reliability.py" \
    --output-dir "$PWD/local/reliability-confirmation"
)
```

The historical driver writes `condition_specific_reliability.tsv`, `amplitude_retention.tsv`, `integration_ready_summary.tsv` and `completion.json` under `stage_2_reliability/results/multiscale_reliability_confirmation_v01/<run-id>/`. Stage 7 consumes these results. Stage 4 consolidation is part of the Stage 7 development driver in Step 20.

### Step 18 — Locked held-out condition evaluation

[The locked driver](analysis/multiscale_information_preservation/stage_5_condition_information/scripts/locked_benchmark.py) uses the frozen development and benchmark rosters, audit and approved methodology, exact historical Stage 5 source, and PSC-SD maps. The archived execution trained on 449 and evaluated the frozen models on 121, with descriptive 108- and 107-person sensitivity subsets. The historical command below requires authorization for the reserve images and a complete replay tree. Inspecting the aggregate results requires neither.

```bash
ROOT="$PWD/local/authorized-study-archive" DEST="$PWD/local/locked-replay"   python -B "$ANALYSIS/stage_5_condition_information/scripts/locked_benchmark.py"
```

The output directory contains `benchmark_performance_summary.tsv`, `primary_noninferiority.tsv`, `nested108_sensitivity.tsv`, `nested107_sensitivity.tsv` and `spatial_compactness_summary.tsv`, which feed final synthesis. The margin is 0.03 and the three primary contrasts are multiplicity adjusted.

### Step 19 — Evaluate externalizing at multiple spatial scales

[Initial analysis](analysis/multiscale_information_preservation/stage_6_clinical_information/scripts/multiscale_externalizing.py) uses Movie PSC-SD, the 449 development roster, frozen folds and authorized clinical/demographic inputs, plus the historical retained K_O2 and synthesis references. [Extended analysis](analysis/multiscale_information_preservation/stage_6_clinical_information/scripts/multiscale_emotion.py) uses the matched 425 and additionally requires the Positive and Negative RMS maps, W2 verification files, original retained E9 and Stage 5B references, and the archived initial-clinical report. Both use five outer and four inner folds. Their PCA and Ridge parameter settings are described separately in [Stage 6](analysis/multiscale_information_preservation/stage_6_clinical_information/README.md).

```bash
ROOT="$PWD/local/authorized-study-archive" HBN_PROJECT_ROOT="$PWD/local/authorized-study-archive" DEST="$PWD/local/initial-clinical"   python -B "$ANALYSIS/stage_6_clinical_information/scripts/multiscale_externalizing.py"
ROOT="$PWD/local/authorized-study-archive" HBN_PROJECT_ROOT="$PWD/local/authorized-study-archive" DEST="$PWD/local/emotion-clinical"   python -B "$ANALYSIS/stage_6_clinical_information/scripts/multiscale_emotion.py"
```

The first output includes `performance_summary.tsv` and `primary_comparison.tsv`. The second includes `experiment_B/externalizing_performance_summary.tsv` and `experiment_B/externalizing_paired_contrasts.tsv`. Both feed the final clinical interpretation. The second driver's archive gate requires the original accepted first-run report, even if a new local run generated an equivalent table.

### Step 20 — Compile spatial and integrated evidence

[Integrated development evaluation](analysis/multiscale_information_preservation/stage_7_integrated_evaluation/scripts/integrated_evaluation.py) consumes the saved Stage 1, 2, 3 and 5 runs, including the atlas correction, and writes the Stage 4 spatial summaries and Stage 7 development evaluation. [Final synthesis](analysis/multiscale_information_preservation/stage_7_integrated_evaluation/scripts/final_synthesis.py) also consumes the approved benchmark, original development integration and their exact historical records. It consolidates results and produces tables and figures from saved artifacts. The archived synthesis predates the two later Stage 6 multiscale experiments.

```bash
export ROOT="$PWD/local/authorized-study-archive"
DEST4="$PWD/local/spatial-information" DEST7="$PWD/local/development-integration"   python -B "$ANALYSIS/stage_7_integrated_evaluation/scripts/integrated_evaluation.py"
DEST="$PWD/local/final-synthesis"   python -B "$ANALYSIS/stage_7_integrated_evaluation/scripts/final_synthesis.py"
```

The synthesis writes `final_representation_summary.tsv`, `final_benchmark_summary.tsv` and numbered `tables/` and `figures/`. Its fixed hashes refer to the original stage receipts and artifacts. The published tables support inspection without replay. [Stage 7 archive requirements](analysis/multiscale_information_preservation/stage_7_integrated_evaluation/README.md)

## 6. Selected research results

- **Agreement and information retention.** On 389 participants, D8 increased within-participant signed-change agreement from 0.622 (G0m) to 0.906. Centered RMS retention was 0.220 and between-participant variance retention was 0.239. Its full grid has 14,812 samples versus 902,629 on the native grid, a factor of 60.94. [Agreement and fidelity](analysis/multiscale_information_preservation/stage_7_integrated_evaluation/results/final_scientific_synthesis_v01/10193801/tables/T04_reliability_and_fidelity_389.tsv) · [Compactness](analysis/multiscale_information_preservation/stage_7_integrated_evaluation/results/final_scientific_synthesis_v01/10193801/tables/T07_spatial_compactness.tsv)

  ![Temporal-subset agreement, amplitude retention and variance retention across representations](figures/agreement_information_tradeoff.png)

- **Condition discrimination.** Corrected developmental A4 pair ordering was 0.940. The 121-person locked benchmark achieved 0.967 with A4 and 0.901 with D8. None of the three primary held-out contrasts established noninferiority. [Corrected condition analysis and benchmark](analysis/multiscale_information_preservation/stage_5_condition_information/README.md)

  ![Held-out condition discrimination and compactness](figures/condition_discrimination_compactness.png)

- **Externalizing prediction.** The initial G12 versus G0m comparison was inconclusive. In the 425-person emotion-aware analysis, D8 had higher E9 MSE than G0m after adjustment. G12 inference depended on the resampling implementation. The adjusted E9-versus-E0 contrasts did not establish incremental predictive benefit from the annotations. [Clinical results and audit](analysis/multiscale_information_preservation/stage_6_clinical_information/README.md)

  ![Matched-cohort externalizing prediction across spatial scales](figures/clinical_prediction_multiscale.png)

## 7. Optional Slurm execution

Use HPC for cohort-scale 4D processing. Slurm is optional and no wrapper is required. From the repository root with the main venv active:

```bash
read -r -p 'Local eligible participant ID: ' SUBJECT
export SUBJECT
sbatch --cpus-per-task=1 --mem=8G --time=01:00:00 \
  --wrap='python -B scripts/preprocessing/stage_3/variability_sd/scripts/variability_sd.py --subject "$SUBJECT" --config config/preprocessing_motion_policy_v02.json --manifest local/paired.csv --project-root "$PWD" --output-root local/psc_sd'
```

This is an example allocation for a single pair. Size it for your data and scheduler.


## 8. Known limitations and reproducibility requirements

- The methodological 60, agreement-confirmation 389, development 449, matched clinical 425 and locked benchmark 121 have distinct roles. Agreement uses within-session temporal subsets. The held-out benchmark is within HBN and includes participants with earlier pilot exposure.
- Original motion QC and the exact paired eligibility manifest remain external. The published cohort/atlas builder checks its frozen input identities. Clinical scores, demographics, cohort/split manifests, reference predictions and imaging are local private inputs.
- Stage 5A/5B and Stage 2B exact replay require historical evidence. Stage 5B needs the complete Stage 5A audit bundle. The corrected atlas and shuffle checks can run on synthetic arrays in the public checkout. The locked benchmark, clinical drivers and synthesis require the authorized archived inputs described in their stage guides.
- Ordered acquisition and scanner protocol can confound condition comparisons. Annotation weights describe nominal stimulus content. Externalizing results are exploratory estimates conditional on the fitted nested folds.

## 9. Dataset and external resource acknowledgments

Acknowledge the Healthy Brain Network and the source derivatives in publications using this workflow. Follow dataset citation and use instructions. [HBN access and citation guidance](https://data.healthybrainnetwork.org/) · [HBN BIDS](https://github.com/ReproBrainChart/HBN_BIDS) · [HBN functional derivatives](https://github.com/ReproBrainChart/HBN_fMRIPrep-Func)

Acknowledge the anatomical and cortical network atlases when used. Obtain their original files externally. [FSL datasets and atlases](https://fsl.fmrib.ox.ac.uk/fsl/docs/other/datasets.html) · [FreeSurfer Yeo 2011 parcellation](https://www.freesurfer.net/fswiki/CorticalParcellation_Yeo2011)

Attribute EmoCodes for *The Present* stimulus codes, link the license and indicate changes when applicable. The codes used in this work were supplied under CC BY-NC 4.0. [EmoCodes datasets](https://emocodes.org/datasets/) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
