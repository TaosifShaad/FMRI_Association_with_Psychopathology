# Multiscale Spatial Processing of BOLD Variability Maps

## 1. Introduction

How much information survives when 3D fMRI variability maps are smoothed, downsampled or split into spatial components? This study uses paired Rest and MovieTP recordings from the Healthy Brain Network (HBN). It compares temporal-subset agreement, spatial fidelity, retention of participant differences and discrimination of experimental conditions. Externalizing score prediction is an exploratory development-cohort analysis.

## 2. Overall workflow

![Overview of the HBN multiscale fMRI workflow](figures/research_workflow.png)

Paired fMRIPrep derivatives feed motion QC and nuisance regression. Residual percent-signal-change standard deviation (PSC-SD) maps feed the multiscale analysis. ReHo and network connectivity provide condition-discrimination references, and annotation-weighted RMS maps extend the clinical analysis.

## 3. Software requirements and installation

Use Python 3.11. The verified Fir environment used Python 3.11.4 and the versions in [requirements.txt](requirements.txt), including cluster builds where available. Install Git and Git-annex with your system package manager. The Python requirements include DataLad. Obtain the FSL Harvard–Oxford atlas images and XML labels separately. For seed connectivity, also obtain the FSL 2 mm T1 and brain mask, the Yeo-7 atlas and lookup table, and the matching FreeSurfer reference. Use the versions specified by the local frozen configuration.

```bash
git clone https://github.com/TaosifShaad/FMRI_Association_with_Psychopathology.git
cd FMRI_Association_with_Psychopathology
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For subsequent sessions, run from the repository root.

```bash
source .venv/bin/activate
```

## 4. Dataset

Use paired Rest and *The Present* (MovieTP) scans acquired at TR 0.8 s. Each condition requires a preprocessed BOLD NIfTI, a matching brain-mask NIfTI and a confounds TSV from fMRIPrep 25.0.0 in MNI152NLin6Asym space at 2 mm. Request access and follow the data use and citation guidance. [Healthy Brain Network](https://data.healthybrainnetwork.org/)

| Source | Study revision or input |
| --- | --- |
| [HBN BIDS](https://github.com/ReproBrainChart/HBN_BIDS) | `053dfef3ec6179298ed3bbf39b54f8ec360df0d7` |
| [HBN fMRIPrep-Func](https://github.com/ReproBrainChart/HBN_fMRIPrep-Func) | `0185632b5b7e948421251ee229a02999606a1e6d` |
| [EmoCodes](https://emocodes.org/datasets/) | *The Present* annotation CSVs at 10 Hz and 1.2 Hz. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [FSL atlas data](https://fsl.fmrib.ox.ac.uk/fsl/docs/other/datasets.html), [Yeo-7](https://www.freesurfer.net/fswiki/CorticalParcellation_Yeo2011) | Anatomical regions, network seeds and alignment references |

## 5. Data acquisition

**Purpose.** Inventory and selectively retrieve complete paired derivatives.

**Inputs.** The pinned Git checkouts and an authorized candidate CSV with a `participant_id` column. The [acquisition guide](scripts/data_acquisition/README.md) includes checkout, DataLad retrieval and missing-file recovery commands.

**Execution.**

```bash
mkdir -p local
python -B scripts/data_acquisition/scripts/find_fmri_overlap.py \
  --candidates local/candidates.csv --bids-repo local/HBN_BIDS --output local/raw_pairs.csv
python -B scripts/data_acquisition/scripts/check_fmriprep_overlap.py \
  --matched local/raw_pairs.csv --derivative-repo local/HBN_fMRIPrep-Func --output local/derivative_pairs.csv
python -B scripts/data_acquisition/scripts/create_fmri_download_manifest.py \
  --inventory local/derivative_pairs.csv --output local/manifest.txt
(
  cd local/HBN_fMRIPrep-Func || exit 1
  while IFS= read -r path; do
    [[ -z "$path" ]] || datalad get -- "$path" || exit 1
  done < ../manifest.txt
)
python -B scripts/data_acquisition/scripts/check_downloaded_fmri.py \
  --derivative-repo local/HBN_fMRIPrep-Func --manifest local/manifest.txt \
  --status local/status.csv --complete local/complete.csv
```

**Parameters.** Select six paths per pair. Rest run 1 is preferred, with inventory order breaking other ties. Keep the original inventory order for exact replay.

**Outputs.** The inventories, download manifest and completeness tables stay in `local/`. Use the complete acquisitions to prepare the local eligibility input.

## 6. Quality control and preprocessing

**Purpose.** Check paired eligibility, censor unusable frames and fit nuisance regressors independently within each scan.

**Inputs.** BOLD, brain masks and confounds from acquisition, the [preprocessing policy](config/preprocessing_motion_policy_v02.json), and the authorized manifest CSV described in the [QC guide](scripts/qc/README.md).

**Execution.**

```bash
read -r -p "Local eligible participant ID: " SUBJECT
python -B scripts/preprocessing/stage_2/scripts/stage_2.py \
  --subject "$SUBJECT" --config config/preprocessing_motion_policy_v02.json \
  --manifest local/paired.csv --project-root "$PWD"
```

**Parameters.** The study used frame indices [3, 250), framewise displacement strictly above 0.5 mm and nonsteady-state censoring. The nuisance design includes expanded motion, five aCompCor components, an intercept and a linear trend.

**Outputs.** The [Stage 2 CLI](scripts/preprocessing/stage_2/README.md) prints per-pair QC JSON. The map writer consumes the retained residual series in memory.

## 7. Image representation generation

### PSC-SD and map validation

![Rank-adjusted PSC-SD generation](figures/psc_sd_generation.png)

**Purpose.** Reduce the retained nuisance-regressed series to one 3D variability map per condition on a shared mask.

**Inputs.** The same local participant, manifest, policy and fMRIPrep files as preprocessing.

**Execution.**

```bash
python -B scripts/preprocessing/stage_3/variability_sd/scripts/variability_sd.py \
  --subject "$SUBJECT" --config config/preprocessing_motion_policy_v02.json \
  --manifest local/paired.csv --project-root "$PWD" --output-root local/psc_sd
python -B scripts/qc/scripts/validate_stage3_variability_v01.py \
  --subject "$SUBJECT" --output-root local/psc_sd
```

**Parameters.** The estimator uses the retained-frame voxel baseline for PSC and residual degrees of freedom `n_retained − rank`. The validator optionally takes `--historical-manifest` to check archived processing identities.

**Outputs.** `local/psc_sd/<participant>/` contains Rest and Movie PSC-SD NIfTIs, the shared mask and `processing_record.json`. [PSC-SD writer](scripts/preprocessing/stage_3/variability_sd/README.md)

### Cohort and atlas

**Purpose.** Apply the frozen MovieTP timing admission, project the original folds and build the ordered 63-region atlas.

**Inputs.** The [authorized cohort inputs](scripts/cohort_preparation/README.md) include split and plan JSONs, paired manifest CSV, verified production masks, timing evidence, and the original Harvard–Oxford images and XML labels.

**Execution.**

```bash
python -B scripts/cohort_preparation/scripts/prepare_cohort.py \
  --config local/isc_config.json --split local/original_split.json \
  --accepted-plan local/accepted_plan.json --stage2-manifest local/paired.csv \
  --project-root "$PWD" --mask-root local/psc_sd --atlas-root local/atlas_inputs \
  --output-dir local/frozen --reference-plan local/original_isc_plan.json
```

**Parameters.** Use a fresh output directory. `--original-root` rebases archived paths. The optional verification plan checks the regenerated identities.

**Outputs.** The private `local/frozen/plan.json` and `atlas.npy` feed the representation and evaluation branches.

### ReHo, seed connectivity and annotation-weighted RMS

**Purpose.** Compute reference condition features and additional Movie maps weighted by positive and negative annotations.

**Inputs.** Verified development plan, atlas, PSC-SD records, and paired manifest. Connectivity needs Yeo/FSL inputs. Annotation weighting uses the two EmoCodes CSVs and authorized timing and support receipts.

**Execution.** Run the [connectivity driver](scripts/preprocessing/stage_3/connectivity/README.md) in `prepare`, `produce`, then `final` mode with the documented arguments. Run the [annotation-weighted driver](scripts/preprocessing/stage_3/emotion_aware/README.md) in `produce` then `final` mode. The linked guides provide complete commands. The connectivity estimator also offers a data-free check.

```bash
python -B scripts/preprocessing/stage_3/connectivity/scripts/stage_3_connectivity.py check
```

**Parameters.** ReHo uses 27 voxels. The later condition model uses six seed networks, excluding limbic. Annotation support requires Kish ESS ≥30, at least 80% retained weight, at least three episodes and at most 50% of weight from one episode.

**Outputs.** `local/connectivity/` and `local/emotion/` contain maps, `anatomical_features.tsv` and completion evidence for the evaluation branches.

## 8. Multiscale spatial processing

![Native grid, common support, smoothing, decimation and spatial components](figures/multiscale_representations.png)

**Purpose.** Compare common-support Gaussian representations, anti-aliased downsampling and signed spatial components.

**Inputs.** Paired PSC-SD maps, masks, atlas, frozen development folds and the authorized Stage 5A reference bundle. [Condition-analysis inputs](analysis/multiscale_information_preservation/stage_5_condition_information/README.md)

**Execution.** Set the authorized input paths in the [Stage 5 replay commands](analysis/multiscale_information_preservation/stage_5_condition_information/README.md#development-replay) before running the multiscale driver.

```bash
export ANALYSIS=analysis/multiscale_information_preservation
export HBN_STAGE5A_RESULT="$PWD/local/verified_stage5a_bundle"
export HBN_TEMP_DIR="$PWD/local/work"
mkdir -p "$HBN_TEMP_DIR"
HBN_RUN_ID=1006 HBN_WORKERS=1 \
  python -B "$ANALYSIS/stage_5_condition_information/scripts/multiscale_condition_information.py"
```

**Parameters.** G0 uses native support. G0m uses common support and serves as the primary reference. G4, G8 and G12 use the indicated Gaussian FWHM in millimeters. D8 samples the G12-prefiltered map at stride four. Fine and intermediate components are G0m − G4 and G4 − G8, and the broad component is G8.

**Outputs.** The Stage 5B run directory contains the representation selection, fidelity and retention summaries, and paired comparisons.

## 9. Evaluation and analysis

**Purpose.** Verify map geometry, quantify temporal-subset agreement, assess normalization, and evaluate Rest–Movie discrimination.

**Inputs.** Use the methodological set (60), agreement confirmation set (389), development set (449), or locked condition benchmark (121), according to the linked stage guide. Historical runs require the original cohort, configuration and archive receipts.

**Execution.** Follow the [analysis stage index](analysis/multiscale_information_preservation/README.md) for the temporal-subset, normalization and synthesis commands. Run the following independent test of atlas alignment and shuffle behavior without study inputs.

```bash
python -B "$ANALYSIS/stage_5_condition_information/scripts/atlas_orientation_correction.py" --synthetic-checks
```

**Parameters.** Temporal-subset agreement uses independent nuisance fits. Stage 5 corrects C/Fortran array indexing for anatomical features and within-region shuffling. The locked test freezes the development fit and uses a paired-ordering noninferiority margin of 0.03 with adjustment across three primary contrasts.

**Outputs.** See [Stage 2](analysis/multiscale_information_preservation/stage_2_reliability/README.md) for reliability contrasts, [Stage 5](analysis/multiscale_information_preservation/stage_5_condition_information/README.md) for corrected and locked condition results, and [Stage 7](analysis/multiscale_information_preservation/stage_7_integrated_evaluation/README.md) for final synthesis tables.

## 10. Clinical prediction

**Purpose.** Compare exploratory externalizing prediction across spatial scales. The first experiment uses Movie PSC-SD on 449 development participants. The second compares Movie PSC-SD plus sex (E0) against the same inputs plus positive and negative RMS maps (E9) on a matched 425-person subset.

**Inputs.** Use the authorized archive with the fixed nested folds, atlas, development maps, clinical targets, demographics and reference evidence. [Stage 6 inputs](analysis/multiscale_information_preservation/stage_6_clinical_information/README.md#historical-replay-inputs)

**Execution.**

```bash
archive="$PWD/local/authorized-study-archive"
ROOT="$archive" HBN_PROJECT_ROOT="$archive" DEST="$PWD/local/initial-clinical" \
  python -B "$ANALYSIS/stage_6_clinical_information/scripts/multiscale_externalizing.py"
ROOT="$archive" HBN_PROJECT_ROOT="$archive" DEST="$PWD/local/emotion-clinical" \
  python -B "$ANALYSIS/stage_6_clinical_information/scripts/multiscale_emotion.py"
```

**Parameters.** Both experiments use PCA–ridge and five outer by four inner folds. [Stage 6](analysis/multiscale_information_preservation/stage_6_clinical_information/README.md) describes the distinct PCA scoring and selection rules.

**Outputs.** The initial run writes `performance_summary.tsv` and `primary_comparison.tsv`. The extended run writes `experiment_B/externalizing_performance_summary.tsv` and `experiment_B/externalizing_paired_contrasts.tsv`.

## 11. Results

### Agreement and information retention

Across 389 participants, within-participant signed-change agreement rose from 0.622 at G0m to 0.906 at D8. D8 retained 0.220 of centered RMS amplitude and 0.239 of between-participant variance. [Reliability and fidelity table](analysis/multiscale_information_preservation/stage_7_integrated_evaluation/results/final_scientific_synthesis_v01/10193801/tables/T04_reliability_and_fidelity_389.tsv)

![Temporal-subset agreement, fidelity and retention by representation](figures/agreement_information_tradeoff.png)

### Condition discrimination and compactness

On the 449-person development cohort, paired ordering accuracy was 0.940 for corrected anatomical features, 0.902 for intact voxel PCA, 0.697 for global statistics and histogram, and 0.722–0.728 for corrected shuffled voxel features. In the 121-person locked HBN benchmark, G0m reached 0.909, D8 reached 0.901 and A4 reached 0.967. None of the three primary benchmark comparisons established noninferiority. [Corrected development results](analysis/multiscale_information_preservation/stage_5_condition_information/results/stage_5a.md) · [Locked condition results](analysis/multiscale_information_preservation/stage_5_condition_information/README.md#locked-held-out-condition-discrimination)

D8 reduced the full grid from 902,629 to 14,812 spatial samples, a factor of 60.94. This factor describes grid geometry. [Spatial compactness table](analysis/multiscale_information_preservation/stage_7_integrated_evaluation/results/final_scientific_synthesis_v01/10193801/tables/T07_spatial_compactness.tsv)

![Locked condition accuracy versus spatial sample count](figures/condition_discrimination_compactness.png)

### Exploratory externalizing prediction

In the initial 449-person experiment, the G12–G0m prediction-error difference was inconclusive. In the matched 425-person experiment, E9 R² was 0.0522 for G0m and 0.0082 for D8. D8's higher prediction error remained supported across the resampling checks, while G12 inference varied with the resampling implementation. The adjusted comparisons did not establish incremental predictive benefit from the annotation-weighted features. [Clinical results and bootstrap audit](analysis/multiscale_information_preservation/stage_6_clinical_information/README.md)

![Cross-validated exploratory externalizing prediction across spatial representations](figures/clinical_prediction_multiscale.png)

## 12. Repository structure

| Path | Contents |
| --- | --- |
| [scripts/](scripts/) | Data acquisition, QC, cohort preparation, preprocessing and representation generation |
| [analysis/multiscale_information_preservation/](analysis/multiscale_information_preservation/README.md) | Research analysis stages, configurations and selected aggregate results |
| [prediction_models/](prediction_models/README.md) | Earlier exploratory PCA–ridge models and historical aggregate evidence |
| [figures/](figures/README.md) | Figures and source notes |

## 13. Limitations and reproducibility

- Exact historical membership requires the authorized motion-QC and eligibility records, cohort and fold definitions, and timestamped timing receipts. The archive replay guides identify required private reference outputs and checksum checks.
- Published participant-level processing tools were checked at the CLI and synthetic levels. Exact end-to-end replay of the study has not been verified from the public checkout.
- Agreement is between temporal subsets within a session. Scan order and acquisition protocol may confound condition discrimination. The locked sample is within HBN and includes earlier pilot exposure.
- Annotation weights describe nominal stimulus content. The clinical analyses are exploratory and use development-cohort cross-validation.
