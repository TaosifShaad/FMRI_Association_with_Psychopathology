# Sample data: one synthetic participant

**Every file in this directory is synthetic.** It is not participant data and does not represent the HBN cohort. The example uses the study's code and file formats so the processing stages can be inspected without access to HBN.

![Synthetic Rest and Movie PSC-SD maps across spatial representations](visualization/spatial_representations.png)

The figure shows a single axial slice (z = 24 mm) through each representation. Rows show Rest, Movie (*The Present*) and Movie − Rest. Rest and Movie share one viridis colour scale, set from the 2nd–98th percentiles of G0 across both conditions. The difference row uses a symmetric diverging scale. Grey marks voxels outside the representation's support.

## Why the example is synthetic

The study's inputs are HBN fMRIPrep derivatives distributed by Reproducible Brain Charts (RBC). The terms we found for redistributing participant-level derivatives were incomplete:

- HBN distributes its data under CC BY 4.0, but a subset of the MRI data is under CC BY-NC-SA.
- RBC's `HBN_BIDS` dataset declares CC BY-NC-SA.
- `HBN_fMRIPrep-Func` declares no licence.
- This repository has no licence of its own.

Because redistribution of individual maps is not clearly permitted, no HBN image, derivative or identifier is included here. Authorized researchers can repeat every step on their own HBN data (see [Reproducing with HBN data](#reproducing-with-hbn-data)).

## How the example was generated

[`scripts/make_synthetic_sample.py`](scripts/make_synthetic_sample.py) (seed 20261215) proceeds in four steps.

1. **Synthetic inputs.** The script writes a participant labelled `sample-01` in fMRIPrep layout to a work directory, outside the repository. For each condition it writes:
   - a 4D BOLD series, 91 × 109 × 91 × 250 at 2 mm, TR 0.8 s, on the MNI152NLin6Asym res-2 grid;
   - an ellipsoidal brain mask;
   - a confounds TSV with motion, framewise displacement, aCompCor and nonsteady-state columns.

   Each target SD map is a smooth spatial field. For Movie, an occipital increase is added. Frames 0–1 are nonsteady. Rest frames 60, 61, 140 and 200, and Movie frames 90, 170 and 171, have FD > 0.5 mm. [`input/README.md`](input/README.md) describes the real inputs that these files stand in for.
2. **PSC-SD.** The public [PSC-SD writer](../scripts/preprocessing/stage_3/variability_sd/README.md) runs with the production [motion policy](../config/preprocessing_motion_policy_v02.json), unchanged.
3. **Spatial representations.** These come from the Stage 5B `derive()` function and the Stage 2A mask-aware Gaussian, both unchanged.
4. **Regional features.** The A4 features are computed with the Stage 5A loader on the ordered 63-region atlas.

[`sample_manifest.json`](sample_manifest.json) records:

- the SHA-256 of every file;
- the policy checksum and motion summary;
- the shared-mask voxel count (128,839) and common-support voxel count (126,317);
- recovery of the synthetic target: Pearson r 0.978 for Rest and 0.982 for Movie, median ratio 0.998;
- the decomposition error (0.0);
- the atlas checksum.

## Files

Common properties:

- All images are float32 NIfTI-1 files in RAS orientation, with qform and sform code 4 (MNI).
- Every image has origin (−90, −126, −72) mm.
- Values are PSC-SD in percent signal change, except the masks.
- "NaN outside support" means voxels outside the representation's support are stored as NaN.

| File | Stage | Shape, voxel size | Contents |
| --- | --- | --- | --- |
| `psc_sd/rest_psc_sd.nii.gz`, `psc_sd/movie_psc_sd.nii.gz` | PSC-SD (Stage 3) | 91 × 109 × 91, 2 mm | Representation G0: standard deviation of the nuisance-regressed percent-signal-change series. The SD uses `n_retained − rank` degrees of freedom. Values are 0 outside the shared mask. These are the writer's `rest_sd`/`movie_sd` outputs, renamed. |
| `psc_sd/shared_mask.nii.gz` | PSC-SD (Stage 3) | 91 × 109 × 91, 2 mm | Rest mask ∩ Movie mask (1/0). |
| `gaussian/common_support.nii.gz` | Multiscale (Stage 5B) | 91 × 109 × 91, 2 mm, uint8 | Common support C: shared mask AND kernel mass ≥ 0.5 at every Gaussian scale. G0m is G0 restricted to C. |
| `gaussian/{rest,movie}_G{2,4,6,8,9,12}.nii.gz` | Multiscale (Stage 5B) | 91 × 109 × 91, 2 mm | Mask-aware Gaussian smoothing, G(map·mask)/G(mask), at FWHM 2, 4, 6, 8, 9 and 12 mm. σ (voxels) = FWHM / (2√(2 ln 2)) / 2 mm. The kernel is truncated at 4 SD with a constant-zero boundary and computed in float64. NaN outside C. |
| `components/{rest,movie}_F.nii.gz` | Multiscale (Stage 5B) | 91 × 109 × 91, 2 mm | Fine component F = G0m − G4. NaN outside C. |
| `components/{rest,movie}_M.nii.gz` | Multiscale (Stage 5B) | 91 × 109 × 91, 2 mm | Intermediate component M = G4 − G8. The broad component B is G8 itself. NaN outside C. |
| `downsampled/{rest,movie}_D4.nii.gz` | Multiscale (Stage 5B) | 46 × 55 × 46, 4 mm | G6 sampled every 2nd voxel (`[::2, ::2, ::2]`). NaN outside C[::2]. |
| `downsampled/{rest,movie}_D6.nii.gz` | Multiscale (Stage 5B) | 31 × 37 × 31, 6 mm | G9 sampled every 3rd voxel. NaN outside C[::3]. |
| `downsampled/{rest,movie}_D8.nii.gz` | Multiscale (Stage 5B) | 23 × 28 × 23, 8 mm | G12 sampled every 4th voxel. NaN outside C[::4]. The affine is the 2 mm affine scaled by the stride, so the first voxel stays at the same position. |
| `difference/movie_minus_rest_G0.nii.gz` | Illustration only | 91 × 109 × 91, 2 mm | Movie − Rest G0, NaN outside the shared mask. The analysis pipeline does not write this map; it is included for the figure. |
| `atlas/A4_regional_features.tsv` | Regional (Stage 5A) | 63 rows | A4 features: Harvard–Oxford regional mean and RMS of PSC-SD. One row per region, giving the region index, name, voxel count in the atlas and in the shared mask, eligibility, and Rest/Movie mean and RMS. A region is eligible if it has ≥ 10 voxels and ≥ 50% of its voxels in the shared mask. 40 of 63 regions are eligible here because the synthetic mask is an ellipsoid. Values are blank for ineligible regions. |
| `sample_manifest.json` | — | — | Generation settings, QC summary and SHA-256 checksums. |
| `visualization/spatial_representations.png` | — | 2640 × 1280 px | The figure above. |

The atlas has 48 cortical and 15 subcortical regions:

- FSL 6.0.7 Harvard–Oxford `maxprob-thr25-2mm`;
- ordered as in [cohort preparation](../scripts/cohort_preparation/README.md);
- flattened in C order to match the flattened images.

The atlas is not redistributed here. The TSV holds only the region names and the synthetic values.

The real analyses use G0, G0m, G4, G8, G12, D8 and A4. The manuscript's figures and tables also report G2, G6, G9, D4 and D6, and they are included here because they are intermediate steps of the same derivation.

## Reproducing the example

The steps below need the [Python environment](../README.md#3-software-requirements-and-installation), about 2 GB of RAM and about 2 GB of free disk for the synthetic 4D work files. The A4 table needs the ordered atlas and plan from [cohort preparation](../scripts/cohort_preparation/README.md). These are authorized inputs, so without them the A4 table and the A4 figure panel cannot be reproduced.

```bash
python -B sample_data/scripts/make_synthetic_sample.py \
  --work local/sample_work --output sample_data \
  --atlas local/frozen/atlas.npy --atlas-plan local/frozen/plan.json
python -B sample_data/scripts/draw_sample_figure.py --atlas local/frozen/atlas.npy
```

The same seed reproduces the same maps. `--seed` gives a different synthetic participant. The 4D work files can be deleted afterwards.

## Reproducing with HBN data

Authorized researchers can produce the same files for one of their own participants:

1. Retrieve the participant's Rest and *The Present* derivatives as described in [`input/README.md`](input/README.md).
2. Run [motion QC and preprocessing](../README.md#6-quality-control-and-preprocessing) and the [PSC-SD writer](../scripts/preprocessing/stage_3/variability_sd/README.md).
3. Derive the representations from the writer's output, skipping the synthetic steps:

```bash
python -B sample_data/scripts/make_synthetic_sample.py \
  --psc-sd-dir "local/psc_sd/$SUBJECT" --output local/sample_hbn \
  --atlas local/frozen/atlas.npy --atlas-plan local/frozen/plan.json
```

In this mode the script refuses to write inside `sample_data/`. Its manifest contains no participant label.

Keep such outputs in `local/` and do not commit or share them unless your data-use terms allow it. A single participant does not represent the cohort. Cohort-level results are in the [main README](../README.md#11-results).
