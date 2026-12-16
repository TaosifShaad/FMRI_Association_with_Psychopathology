# Inputs

No 4D input is stored in this repository. A real pair takes about 1.75 GB compressed, and the synthetic work files take about 2 GB uncompressed.

## Real inputs used by the study

There are six files per participant, all from RBC [`HBN_fMRIPrep-Func`](https://github.com/ReproBrainChart/HBN_fMRIPrep-Func) at commit `0185632b5b7e948421251ee229a02999606a1e6d`, session `ses-1`:

| Condition | File (in `sub-<label>/ses-1/func/`) | Size (typical) |
| --- | --- | --- |
| Rest | `sub-<label>_ses-1_task-rest_run-1_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz` | about 1.05 GB |
| Rest | `sub-<label>_ses-1_task-rest_run-1_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz` | about 10 KB |
| Rest | `sub-<label>_ses-1_task-rest_run-1_desc-confounds_timeseries.tsv` | about 1.8 MB |
| Movie | `sub-<label>_ses-1_task-movieTP_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz` | about 0.70 GB |
| Movie | `sub-<label>_ses-1_task-movieTP_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz` | about 10 KB |
| Movie | `sub-<label>_ses-1_task-movieTP_desc-confounds_timeseries.tsv` | about 0.9 MB |

Some participants have only acquisition variants:

- Rest: `_acq-VARIANTPlumb` or `_acq-VARIANTNumVolumes…`.
- Movie: `_acq-VARIANTPlumb`.

In that case the [acquisition inventory](../../scripts/data_acquisition/README.md) selects Rest run 1 first, otherwise the first listed candidate.

The `desc-preproc_bold` images are float32 on a 91 × 109 × 91 grid at 2 mm with TR 0.8 s. Rest has 375 frames and *The Present* has 250. fMRIPrep 25.0.0 applied:

- motion correction and slice-timing correction;
- susceptibility distortion correction;
- a single resampling step to MNI152NLin6Asym.

The images are not temporally filtered, nuisance-regressed or smoothed. The study's own preprocessing handles all of that:

- frames [3, 250) of each run are kept;
- frames with FD > 0.5 mm and nonsteady-state frames are censored;
- the retained frames are regressed on 24 motion terms, 5 aCompCor components, an intercept and a linear trend.

The [main README](../../README.md#4-dataset) covers access, provenance and the RBC TR notice.

To retrieve one participant's pair (after accepting the HBN data-use terms):

```bash
datalad clone https://github.com/ReproBrainChart/HBN_fMRIPrep-Func.git local/HBN_fMRIPrep-Func
cd local/HBN_fMRIPrep-Func
git checkout 0185632b5b7e948421251ee229a02999606a1e6d
sub="sub-<label>"; d="$sub/ses-1/func"
for task in task-rest_run-1 task-movieTP; do
  datalad get "$d/${sub}_ses-1_${task}_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz" \
              "$d/${sub}_ses-1_${task}_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz" \
              "$d/${sub}_ses-1_${task}_desc-confounds_timeseries.tsv"
done
```

## Synthetic inputs for the sample

[`make_synthetic_sample.py`](../scripts/make_synthetic_sample.py) writes the six corresponding files to `<work>/sample-01/func/` (default `local/sample_work/`). The files are named `sample-01_task-{rest_run-1,movieTP}_…` and have the same suffixes, columns and grid as the real files. They differ from the real inputs as follows:

| Property | Synthetic input |
| --- | --- |
| Frames | 250 in both conditions (TR 0.8 s), so the analysis window [3, 250) is the same as in the study |
| Brain mask | A smooth ellipsoid |
| Confounds | Random motion traces and aCompCor components |
| Censored frames | FD > 0.5 mm at fixed frames, nonsteady-state frames 0–1 |
| Voxel time series | A smooth positive baseline (about 900; Movie scaled by 0.97). Added to it are Gaussian noise scaled to the target SD map, motion and aCompCor signals, a linear drift and spikes at the censored frames. |

None of these files are committed.
