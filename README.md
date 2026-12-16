# Multiscale Spatial Processing of BOLD Variability Maps

## 1. Introduction

How much information survives when 3D fMRI variability maps are smoothed, downsampled or split into spatial components? This study uses paired Rest and *The Present* movie-viewing (MovieTP) recordings from the Healthy Brain Network (HBN). It reduces each recording to a percent-signal-change standard deviation (PSC-SD) map and then compares spatial representations on four criteria: temporal-subset agreement, spatial fidelity, retention of differences between participants and discrimination of the two conditions. Two exploratory development-cohort experiments examine whether the representations predict a continuous externalizing score.

## 2. Overall workflow

![Study workflow: HBN data, motion QC, preprocessing, PSC-SD map generation, multiscale processing and evaluation](figures/research_workflow.png)

Of 949 participants with complete paired derivatives, 629 were motion-eligible, and 627 yielded accepted paired PSC-SD maps. The maps were computed from nuisance-regressed BOLD on a shared mask. Each map was processed at several spatial scales, and the resulting representations were evaluated for agreement, fidelity, condition discrimination and externalizing prediction. ReHo and seed connectivity serve as reference condition features. Annotation-weighted RMS maps extend the externalizing analysis.

## 3. Software requirements and installation

Use Python 3.11. The study environment used Python 3.11.4 and the package versions in [requirements.txt](requirements.txt). Install Git and git-annex with your system package manager; DataLad is installed with the Python requirements.

```bash
git clone https://github.com/TaosifShaad/FMRI_Association_with_Psychopathology.git
cd FMRI_Association_with_Psychopathology

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For subsequent sessions:

```bash
source .venv/bin/activate
```

Run all commands from the repository root. Keep data and generated outputs in `local/`, which Git ignores.

External software and atlases:

- FSL Harvard–Oxford cortical and subcortical `maxprob-thr25-2mm` atlases and their XML labels, for anatomical regions
- FSL `MNI152_T1_2mm` and brain mask, the Yeo-7 network atlas with its lookup table, and the matching FreeSurfer reference, for seed connectivity

## 4. Dataset

The study uses paired resting-state (Rest) and *The Present* movie-viewing (MovieTP) fMRI from the [Healthy Brain Network](https://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/MRI_EEG.html) (HBN; Alexander et al., 2017). It does not use raw HBN images. Its inputs are HBN functional derivatives preprocessed with fMRIPrep, distributed by [Reproducible Brain Charts](https://reprobrainchart.github.io/docs/get_data) (RBC; Shafiei et al., 2025) as the DataLad dataset [`HBN_fMRIPrep-Func`](https://github.com/ReproBrainChart/HBN_fMRIPrep-Func).

**Provenance.** The following details were checked against the acquisition records and the pinned dataset.

| Item | Value |
| --- | --- |
| Derivative dataset | RBC `HBN_fMRIPrep-Func`, commit `0185632b5b7e948421251ee229a02999606a1e6d` (6 July 2026, part of RBC's fMRIPrep/XCP-D release of that date; still the upstream `main` on 15 December 2026) |
| Raw inventory | RBC `HBN_BIDS`, commit `053dfef3ec6179298ed3bbf39b54f8ec360df0d7` (17 June 2024). Upstream has moved on since; pin this commit to reproduce the inventory. |
| Preprocessing | fMRIPrep 25.0.0 (Esteban et al., 2019): head-motion correction, slice-timing correction, fieldmap-based susceptibility distortion correction, boundary-based coregistration, and a single resampling step to standard space. Full details are in the dataset's `logs/CITATION.md`. |
| Files used per condition | `space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz`, the matching `desc-brain_mask.nii.gz` and `desc-confounds_timeseries.tsv` |
| Grid | MNI152NLin6Asym, 2 mm isotropic, 91 × 109 × 91; TR 0.8 s; Rest 375 frames, MovieTP 250 frames |
| Filtering before PSC-SD | None by RBC: `desc-preproc_bold` is not temporally filtered, nuisance-regressed or smoothed. The study applies its own censoring and nuisance regression (Section 6) and no temporal filter. RBC's XCP-D and C-PAC outputs and its QC tables were not used. |
| Retrieved | 5,694 files (949 complete pairs) via DataLad/git-annex from the public `fcp-indi` S3 remote |

**RBC TR notice.** RBC reports that a TR metadata error affected bandpass filtering in some functional derivatives. Affected releases have been withdrawn and are being replaced, so they may change. The inputs used here are not affected:

- they come from fMRIPrep, not C-PAC;
- no bandpass filter was applied by RBC or by this study;
- the NIfTI headers of all 1,898 BOLD inputs (949 Rest, 949 MovieTP) record TR 0.8 s, and so do the BIDS sidecars that were checked;
- the preprocessing requires a header TR of 0.8 ± 0.01 s.

No published result was regenerated for this check.

**Access.** The fMRIPrep derivatives are public. Clone the dataset and retrieve only the files needed:

```bash
datalad clone https://github.com/ReproBrainChart/HBN_fMRIPrep-Func.git local/HBN_fMRIPrep-Func
git -C local/HBN_fMRIPrep-Func checkout 0185632b5b7e948421251ee229a02999606a1e6d
cd local/HBN_fMRIPrep-Func
datalad get sub-*/ses-1/func/*_task-rest_run-1_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz      # Rest
datalad get sub-*/ses-1/func/*_task-movieTP_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz         # The Present
```

Replace `desc-preproc_bold.nii.gz` with `desc-brain_mask.nii.gz` to get the masks. For the confounds, use `*_task-<task>_desc-confounds_timeseries.tsv`. Some participants have only acquisition variants (`_acq-VARIANT…`). Section 5 builds the exact per-participant file list.

Each BOLD file is about 0.7–1.05 GB, and the full set of pairs takes about 1.52 TiB. The externalizing scores and demographics come from the HBN phenotypic data, which HBN distributes separately under its own access terms.

Clinical data used in the prediction experiments (target `externalizing_mcelroy_harmonized_all_samples`, with age and sex) are in [study-HBN_desc-participants.tsv](data/HBN_BIDS/study-HBN_desc-participants.tsv), an unmodified copy of the file from RBC [`HBN_BIDS`](https://github.com/ReproBrainChart/HBN_BIDS) at commit `053dfef3ec6179298ed3bbf39b54f8ec360df0d7` (Healthy Brain Network; Reproducible Brain Charts), redistributed under the dataset's CC BY-NC-SA licence for non-commercial use with attribution.

**Licence and citation.** HBN data are distributed under CC BY 4.0, but some participants' data are under CC BY-NC-SA, which excludes commercial use. RBC's `HBN_BIDS` dataset declares CC BY-NC-SA. Follow the HBN and RBC terms and cite:

- Alexander LM, et al. An open resource for transdiagnostic research in pediatric mental health and learning disorders. *Sci Data* 4, 170181 (2017). https://doi.org/10.1038/sdata.2017.181
- Shafiei G, et al. Reproducible Brain Charts: an open data resource for mapping brain development and its associations with mental health. *Neuron* 113, 3758–3779 (2025). https://doi.org/10.1016/j.neuron.2025.08.026
- Esteban O, et al. fMRIPrep: a robust preprocessing pipeline for functional MRI. *Nat Methods* 16, 111–116 (2019). https://doi.org/10.1038/s41592-018-0235-4
- The fMRIPrep boilerplate and software references in the dataset's `logs/CITATION.md`

Other inputs:

| Source | Use |
| --- | --- |
| [EmoCodes](https://emocodes.org/datasets/) | *The Present* annotation CSVs at 10 Hz and 1.2 Hz, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [FSL atlas data](https://fsl.fmrib.ox.ac.uk/fsl/docs/other/datasets.html), [Yeo-7](https://www.freesurfer.net/fswiki/CorticalParcellation_Yeo2011) | Anatomical regions, network seeds and alignment references |

A synthetic example of every derived map is in [`sample_data/`](sample_data/README.md) (Section 8).

## 5. Data acquisition

**Purpose.** Find participants with both Rest and MovieTP recordings and retrieve only the required derivative files.

**Inputs.** The pinned BIDS and fMRIPrep checkouts in `local/`, and an authorized candidate CSV with a `participant_id` column. The [acquisition guide](scripts/data_acquisition/README.md) covers the checkouts and recovery of missing files.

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

**Parameters.** Six files per pair: BOLD, mask and confounds for each condition. Rest run 1 is preferred; other ties follow inventory order.

**Outputs.** `raw_pairs.csv` and `derivative_pairs.csv` list matched participants and paths. `manifest.txt` lists the files to retrieve. `complete.csv` lists participants with all six files and is the starting point for the motion-QC eligibility table. The study found 949 complete pairs.

## 6. Quality control and preprocessing

**Purpose.** Apply paired motion eligibility, censor unusable frames and fit nuisance regression separately within each scan.

**Inputs.** BOLD, masks and confounds from acquisition, the [preprocessing policy](config/preprocessing_motion_policy_v02.json), and a local eligibility CSV in the format given in the [QC guide](scripts/qc/README.md).

**Execution.**

```bash
read -r -p "Local eligible participant ID: " SUBJECT
python -B scripts/preprocessing/stage_2/scripts/stage_2.py \
  --subject "$SUBJECT" --config config/preprocessing_motion_policy_v02.json \
  --manifest local/paired.csv --project-root "$PWD"
```

**Parameters.** Frames [3, 250) are analysed. Frames with framewise displacement above 0.5 mm and nonsteady-state frames are censored. The nuisance design contains expanded motion regressors, five aCompCor components, an intercept and a linear trend.

**Outputs.** The command prints the paired QC summary for one participant. The map writer in the next step uses the same module to obtain residuals in memory. In the study, 629 of 949 pairs were motion-eligible. [Preprocessing guide](scripts/preprocessing/stage_2/README.md)

## 7. Image representation generation

### PSC-SD maps

![Rank-adjusted PSC-SD generation](figures/psc_sd_generation.png)

**Purpose.** Reduce each retained, nuisance-regressed series to one 3D variability map per condition on a mask shared by both conditions.

**Inputs.** The participant, eligibility CSV, policy and fMRIPrep files used in preprocessing.

**Execution.**

```bash
python -B scripts/preprocessing/stage_3/variability_sd/scripts/variability_sd.py \
  --subject "$SUBJECT" --config config/preprocessing_motion_policy_v02.json \
  --manifest local/paired.csv --project-root "$PWD" --output-root local/psc_sd
python -B scripts/qc/scripts/validate_stage3_variability_v01.py \
  --subject "$SUBJECT" --output-root local/psc_sd
```

**Parameters.** PSC uses the voxel baseline of the retained frames. The standard deviation uses `n_retained − rank` residual degrees of freedom.

**Outputs.** `local/psc_sd/<participant>/` contains `rest_sd.nii.gz`, `movie_sd.nii.gz`, `shared_mask.nii.gz` and `processing_record.json`. These maps feed cohort preparation, connectivity, annotation weighting and every analysis stage. The study accepted 627 pairs. [PSC-SD guide](scripts/preprocessing/stage_3/variability_sd/README.md)

### Development cohort and atlas

**Purpose.** Apply the frozen MovieTP timing admission, project the original folds onto the admitted participants and build the ordered 63-region atlas.

**Inputs.** The [authorized cohort inputs](scripts/cohort_preparation/README.md): configuration, original split, accepted plan, eligibility CSV, PSC-SD masks, and the Harvard–Oxford images and labels.

**Execution.**

```bash
python -B scripts/cohort_preparation/scripts/prepare_cohort.py \
  --config local/isc_config.json --split local/original_split.json \
  --accepted-plan local/accepted_plan.json --stage2-manifest local/paired.csv \
  --project-root "$PWD" --mask-root local/psc_sd --atlas-root local/atlas_inputs \
  --output-dir local/frozen --reference-plan local/original_isc_plan.json
```

**Parameters.** Use a new output directory. `--original-root` rebases archived absolute paths. `--reference-plan` checks the result against the original plan.

**Outputs.** `local/frozen/plan.json` (449 development participants and their five outer and four inner folds) and `local/frozen/atlas.npy`. Connectivity, annotation weighting and Stages 5–7 use both files.

### ReHo, seed connectivity and annotation-weighted RMS

**Purpose.** Compute reference condition features, and Movie maps weighted by Positive and Negative stimulus annotations.

**Inputs.** The development plan and atlas, PSC-SD maps and records, and the eligibility CSV. Connectivity also needs the Yeo-7 and FSL files. Annotation weighting needs the two EmoCodes CSVs and the authorized timing and temporal-support records.

**Execution.** Run the [connectivity driver](scripts/preprocessing/stage_3/connectivity/README.md) in `prepare`, `produce` and `final` mode, and the [annotation-weighting driver](scripts/preprocessing/stage_3/emotion_aware/README.md) in `produce` and `final` mode. The linked guides give the complete commands. The connectivity estimators have a data-free check:

```bash
python -B scripts/preprocessing/stage_3/connectivity/scripts/stage_3_connectivity.py check
```

**Parameters.** ReHo uses a 27-voxel neighbourhood. The condition model uses six Yeo seed networks and excludes the limbic network. An annotation map is supported when Kish ESS ≥ 30, retained weight ≥ 80%, at least three episodes contribute and no episode contributes more than 50% of the weight.

**Outputs.** `local/connectivity/anatomical_features.tsv` feeds the Stage 5 ReHo and seed-connectivity configurations. `local/emotion/` holds the Positive and Negative maps used by the second externalizing experiment. 425 development participants have both maps.

## 8. Multiscale spatial processing

![Native grid, common support, smoothing, decimation and spatial components](figures/multiscale_representations.png)

**Purpose.** Derive the spatial representations and compare them with the original map on the same development folds.

**Inputs.** PSC-SD maps and masks, the atlas and folds, and the Stage 5A prediction bundle from the [condition analysis](analysis/multiscale_information_preservation/stage_5_condition_information/README.md).

**Execution.** Set the development input variables listed in the [reproducibility guide](analysis/multiscale_information_preservation/REPRODUCIBILITY.md#condition-discrimination-449-development-participants), then run:

```bash
export ANALYSIS=analysis/multiscale_information_preservation
export HBN_STAGE5A_RESULT="$PWD/local/results/condition_development"
export HBN_TEMP_DIR="$PWD/local/work"
mkdir -p "$HBN_TEMP_DIR"
HBN_WORKERS=4 \
  python -B "$ANALYSIS/stage_5_condition_information/scripts/multiscale_condition_information.py"
```

**Parameters.**

| Representation | Definition |
| --- | --- |
| G0 | Original map on the full shared mask |
| G0m | Original map on the common support of the smoothed maps (primary reference) |
| G4, G8, G12 | Gaussian smoothing with FWHM 4, 8 or 12 mm on the common support |
| D8 | G12-filtered map sampled every fourth voxel (8 mm grid) |
| Fine, intermediate, broad | G0m − G4, G4 − G8 and G8 |

**Outputs.** `local/results/multiscale/` holds the representation inventory, fidelity and retention summaries, per-representation performance and the noninferiority comparisons. The temporal-subset confirmation and the locked benchmark reuse the representation selection.

### Example on synthetic data

![Synthetic example: Rest, Movie and Movie − Rest PSC-SD maps at G0, G4, G8, G12, A4, D4 and D8](sample_data/visualization/spatial_representations.png)

[`sample_data/`](sample_data/README.md) holds every map along this path for one synthetic participant:

- Rest and Movie PSC-SD maps;
- Gaussian scales G2–G12;
- fine and intermediate components;
- the D4, D6 and D8 grids;
- A4 regional features;
- a Movie − Rest difference map.

The maps were produced by the study's own PSC-SD writer and Stage 5 functions on synthetic BOLD inputs. They are not participant data and do not represent the cohort. HBN derivatives are not redistributed here because their redistribution terms are unclear. The sample README explains how authorized users can build the same files from their own data.

## 9. Evaluation and analysis

**Purpose.** Verify map geometry, measure temporal-subset agreement and normalization robustness, and evaluate Rest–Movie discrimination in development and held-out participants.

**Inputs.** The cohorts are the methodological set (60), the agreement confirmation set (389), the development set (449) and the locked benchmark (121). The [analysis stage index](analysis/multiscale_information_preservation/README.md) lists the inputs for each stage.

**Execution.** Each stage README gives the command. Exact reruns use the authorized archive described in the [reproducibility guide](analysis/multiscale_information_preservation/REPRODUCIBILITY.md). The atlas alignment and within-region shuffling can be checked without study data:

```bash
python -B "$ANALYSIS/stage_5_condition_information/scripts/check_condition_alignment.py"
```

Optional Slurm example (adjust resources to your cluster):

```bash
sbatch --job-name=condition-development --cpus-per-task=4 --mem=16G --time=04:00:00 \
  --wrap 'source .venv/bin/activate && HBN_RUN_ID=$SLURM_JOB_ID HBN_WORKERS=$SLURM_CPUS_PER_TASK \
          python -B "$ANALYSIS/stage_5_condition_information/scripts/condition_information.py"'
```

**Parameters.** Temporal subsets alternate 12-frame blocks, each with its own nuisance fit. Anatomical features index the atlas in the voxel order of the flattened images. The within-region shuffle applies the same permutation to Rest and Movie in each region. The locked benchmark freezes the development fits and uses a paired-ordering noninferiority margin of 0.03 with Bonferroni adjustment across three primary contrasts.

**Outputs.** [Stage 2](analysis/multiscale_information_preservation/stage_2_reliability/README.md): reliability, amplitude, variance and fidelity tables. [Stage 5](analysis/multiscale_information_preservation/stage_5_condition_information/README.md): development, multiscale and locked benchmark tables. [Stage 7](analysis/multiscale_information_preservation/stage_7_integrated_evaluation/README.md): integrated representation summaries.

## 10. Externalizing prediction

**Purpose.** Compare cross-validated prediction of a continuous externalizing score across G0, G0m, G4, G8, G12 and D8. Experiment 1 uses Movie PSC-SD in 449 development participants. Experiment 2 uses a matched set of 425 participants and compares E0 (Movie PSC-SD + sex) with E9 (Movie PSC-SD + Positive and Negative annotation-weighted RMS maps + sex).

**Inputs.** The authorized archive with development maps, atlas, folds, externalizing scores, demographics and the archived reference models that both drivers reproduce before fitting. [Stage 6 inputs](analysis/multiscale_information_preservation/REPRODUCIBILITY.md#externalizing-prediction-449-and-425-participants)

**Execution.**

```bash
archive="$PWD/local/authorized-study-archive"
ROOT="$archive" HBN_PROJECT_ROOT="$archive" \
  python -B "$ANALYSIS/stage_6_clinical_information/scripts/multiscale_externalizing.py"
ROOT="$archive" HBN_PROJECT_ROOT="$archive" \
  python -B "$ANALYSIS/stage_6_clinical_information/scripts/multiscale_emotion.py"
```

**Parameters.** Both experiments use PCA–ridge with the frozen five outer and four inner folds, selecting hyperparameters by pooled inner-validation squared error. Experiment 1 uses eight standardized components and includes the voxelwise and demographic comparisons. Experiment 2 selects 8–64 components and ridge α. [Stage 6](analysis/multiscale_information_preservation/stage_6_clinical_information/README.md) gives the full settings.

**Outputs.** `local/results/movie_pscsd/` (`performance_summary.tsv`, `primary_comparison.tsv`) and `local/results/emotion_aware/experiment_B/` (`externalizing_performance_summary.tsv`, `externalizing_paired_contrasts.tsv`).

## 11. Results

### Agreement and information retention (389 participants)

- Within-participant signed-change agreement: 0.622 for G0m and 0.906 for D8.
- D8 centered RMS retention: 0.220.
- D8 between-participant variance retention: 0.239.

![Temporal-subset agreement, fidelity and retention by representation](figures/agreement_information_tradeoff.png)

Agreement rose with spatial scale while amplitude, between-participant variance and opposite-subset fidelity fell. [Reliability and fidelity](analysis/multiscale_information_preservation/stage_7_integrated_evaluation/results/reliability_and_fidelity_389.tsv) · [Full Stage 2 tables](analysis/multiscale_information_preservation/stage_2_reliability/README.md#outputs)

### Development condition discrimination (449 participants)

| Configuration | Paired ordering accuracy |
| --- | ---: |
| Technical features | 0.682 |
| Global statistics and histogram | 0.697 |
| Anatomical features | 0.940 |
| Intact voxel PCA | 0.902 |
| Shuffled voxel PCA | 0.722–0.728 |
| Technical and global features | 0.742 |
| Technical, global and anatomical features | 0.935 |
| Technical, global and voxel features | 0.844 |
| ReHo | 0.969 |
| Six-network seed FC | 0.993 |

Confidence intervals and the adjusted paired contrasts are in the [Stage 5 results](analysis/multiscale_information_preservation/stage_5_condition_information/README.md#development-condition-discrimination-449-participants). [Performance table](analysis/multiscale_information_preservation/stage_5_condition_information/results/development/performance_summary.tsv) · [Primary contrasts](analysis/multiscale_information_preservation/stage_5_condition_information/results/development/primary_contrasts.tsv)

### Locked held-out condition benchmark (121 participants)

| Representation | Paired ordering accuracy |
| --- | ---: |
| G0 | 0.893 |
| G0m | 0.909 |
| G4 | 0.917 |
| G8 | 0.917 |
| G12 | 0.917 |
| D8 | 0.901 |
| A4 | 0.967 |

**Held-out noninferiority was not established** in any of the three primary comparisons (D8 − G0m, G12 − G0m and D8 − G12) at the 0.03 margin. [Primary comparisons](analysis/multiscale_information_preservation/stage_5_condition_information/results/locked_benchmark/primary_noninferiority.tsv) · [Sensitivity subsets](analysis/multiscale_information_preservation/stage_5_condition_information/results/locked_benchmark/sensitivity_cohort_comparison.tsv)

### Spatial compactness

The native grid has 902,629 samples and the D8 grid has 14,812, a 60.94-fold reduction in full-grid sample count. This is a count of grid positions, not a measured storage compression. [Compactness table](analysis/multiscale_information_preservation/stage_7_integrated_evaluation/results/spatial_compactness.tsv)

![Locked condition accuracy versus spatial sample count](figures/condition_discrimination_compactness.png)

### Externalizing prediction

**Experiment 1 (449 participants).** Anatomical PCA–ridge R² was 0.0297 for G0m and 0.0257 for G12. The G12 − G0m ΔMSE was +0.00375, with a nominal 95% CI of [−0.00824, 0.01579]. The comparison was inconclusive.

**Experiment 2 (425 participants).**

| Representation | E0 R² | E9 R² |
| --- | ---: | ---: |
| G0 | 0.0492 | 0.0528 |
| G0m | 0.0516 | 0.0522 |
| G4 | 0.0450 | 0.0362 |
| G8 | 0.0235 | 0.0280 |
| G12 | 0.0206 | 0.0207 |
| D8 | 0.0076 | 0.0082 |

![Cross-validated externalizing prediction across spatial representations](figures/clinical_prediction_multiscale.png)

The higher prediction error of D8 relative to G0m remained supported in every bootstrap sensitivity check. The G12 result depended on the bootstrap implementation. None of the E9 − E0 comparisons showed that the annotation-weighted features improved prediction, and the models have not established clinical validity. [Stage 6 results](analysis/multiscale_information_preservation/stage_6_clinical_information/README.md#results) · [Complete comparison family](analysis/multiscale_information_preservation/stage_6_clinical_information/results/emotion_aware/paired_contrasts.tsv)

## 12. Repository structure

| Path | Contents |
| --- | --- |
| [scripts/](scripts/) | Data acquisition, QC, preprocessing, PSC-SD, connectivity, annotation weighting and cohort preparation |
| [config/](config/) | Preprocessing and motion policy |
| [analysis/multiscale_information_preservation/](analysis/multiscale_information_preservation/README.md) | Analysis stages 1–7, shared modules, configurations and aggregate results |
| [REPRODUCIBILITY.md](analysis/multiscale_information_preservation/REPRODUCIBILITY.md) | Authorized inputs and commands for exact reruns |
| [figures/](figures/README.md) | Figures and their sources |
| [sample_data/](sample_data/README.md) | Synthetic one-participant example of every map from PSC-SD to the D8 grid, with generator and figure scripts |

## 13. Limitations and reproducibility

- Exact reruns require authorized HBN data and the study's frozen inputs: motion-QC and eligibility records, cohort and fold definitions, timing receipts and archived reference outputs. The drivers verify these by checksum, and they cannot be regenerated from this repository. The [reproducibility guide](analysis/multiscale_information_preservation/REPRODUCIBILITY.md) lists them.
- The participant-level tools were checked at the command-line and synthetic-data levels. End-to-end replay from a fresh public checkout has not been performed.
- Agreement compares temporal subsets within one session; it is not test–retest reliability. Scan order and acquisition protocol may confound condition discrimination. The locked benchmark is a within-HBN evaluation.
- Annotation weights describe the stimulus, not participant-specific emotion. The externalizing experiments are exploratory and use development-cohort cross-validation.
