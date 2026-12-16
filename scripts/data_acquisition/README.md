# HBN acquisition

## Source

The study's inputs are HBN functional derivatives preprocessed with fMRIPrep 25.0.0, which Reproducible Brain Charts (RBC) distributes as a DataLad dataset. No raw HBN images are used. Sources:

- [HBN MRI/EEG data page](https://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/MRI_EEG.html)
- [RBC data access guide](https://reprobrainchart.github.io/docs/get_data)
- [`HBN_fMRIPrep-Func`](https://github.com/ReproBrainChart/HBN_fMRIPrep-Func)

| Item | Recorded value |
| --- | --- |
| Derivatives | `HBN_fMRIPrep-Func` at `0185632b5b7e948421251ee229a02999606a1e6d` (6 July 2026; RBC's fMRIPrep/XCP-D release) |
| Raw inventory | `HBN_BIDS` at `053dfef3ec6179298ed3bbf39b54f8ec360df0d7` (17 June 2024; upstream has newer commits) |
| Files | `ses-1` `space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz`, `desc-brain_mask.nii.gz` and `desc-confounds_timeseries.tsv` for `task-rest` and `task-movieTP` |
| Grid | 91 × 109 × 91, 2 mm, TR 0.8 s (header and sidecar) |
| Processing by fMRIPrep | Motion correction, slice-timing correction, fieldmap-based distortion correction, BBR coregistration and one-step resampling. No temporal filtering, nuisance regression or smoothing. Full boilerplate is in the dataset's `logs/CITATION.md`. |
| Annex source | Public S3 special remote `fcp-indi` (`https://fcp-indi.s3.amazonaws.com/data/Projects/RBC/HBN_fMRIPrep-Func/`) |

The fMRIPrep derivatives are not affected by RBC's TR metadata notice:

- the notice concerns bandpass-filtered derivatives;
- every BOLD input used here has a header TR of 0.8 s;
- [Stage 2](../preprocessing/stage_2/README.md) rejects headers outside 0.8 ± 0.01 s.

Do not substitute the current upstream state, or another RBC pipeline, without rechecking file names, headers and the confounds columns. RBC's QC tables (`study-HBN_desc-*_qc.tsv`) were not used: participants were selected by the study's own motion QC. Licence and citation requirements are in the [main README](../../README.md#4-dataset).

## Commands

Check access and terms with the dataset providers. Install Git, git-annex, DataLad and Python with pandas. Keep all input lists and generated inventories local. Run these commands from the repository root with an existing local working directory named `local` for generated tables.

```sh
datalad clone https://github.com/ReproBrainChart/HBN_BIDS.git local/HBN_BIDS
git -C local/HBN_BIDS checkout 053dfef3ec6179298ed3bbf39b54f8ec360df0d7
datalad clone https://github.com/ReproBrainChart/HBN_fMRIPrep-Func.git local/HBN_fMRIPrep-Func
git -C local/HBN_fMRIPrep-Func checkout 0185632b5b7e948421251ee229a02999606a1e6d
python scripts/data_acquisition/scripts/find_fmri_overlap.py --candidates local/candidates.csv --bids-repo local/HBN_BIDS --output local/raw_pairs.csv
python scripts/data_acquisition/scripts/check_fmriprep_overlap.py --matched local/raw_pairs.csv --derivative-repo local/HBN_fMRIPrep-Func --output local/derivative_pairs.csv
python scripts/data_acquisition/scripts/create_fmri_download_manifest.py --inventory local/derivative_pairs.csv --output local/manifest.txt
```

Supply the authorized Rest/ThePresent EEG candidate CSV with a `participant_id`
column. The raw inventory matches tracked Rest and MovieTP BOLD paths. The
derivative inventory requires a preprocessed BOLD image, matching brain mask
and confounds TSV for each acquisition. The BOLD and mask must be fMRIPrep 25.0.0
MNI152NLin6Asym 2 mm derivatives. Prefer Rest run-1, otherwise select the first
listed Rest path. Select the first listed MovieTP candidate. The historical
matcher did not impose a separate MovieTP tie-break when multiple complete
acquisitions existed. Preserve local inventory order for historical replay.

For selective retrieval, run the following from the publication repository root.
The manifest paths are relative to the derivative checkout.

```sh
(
  cd local/HBN_fMRIPrep-Func
  while IFS= read -r path; do
    [ -z "$path" ] || datalad get -- "$path"
  done < ../manifest.txt
)
python scripts/data_acquisition/scripts/check_downloaded_fmri.py --derivative-repo local/HBN_fMRIPrep-Func --manifest local/manifest.txt --status local/status.csv --complete local/complete.csv
```

For missing-file recovery, put only the missing paths in a duplicate-free local
batch file, then run:

```sh
python scripts/data_acquisition/scripts/download_fmri_s3_batch.py --batch batch_00 --derivative-repo local/HBN_fMRIPrep-Func --manifest local/missing.txt --staging local/recovery
```

The recovery script checks HTTP ranges and verifies the assembled size and
SHA-256 against the annex key before reinjection. The completeness checker
tests file availability and nonzero size and reports counts. It does not
rehash existing annex content. Re-run completeness verification after recovery.

The saved acquisition audit reports 985 raw paired participants, 949 complete
derivative pairs, six files per pair, and 5,694 required files. It recorded
zero missing files and approximately 1,557.81 GiB (1.52 TiB) downloaded.
