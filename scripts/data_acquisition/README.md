# HBN acquisition

Check access and terms with the dataset providers. Clone the Git metadata and
check out the pinned revisions before inventorying files. Install Git, Git-annex,
DataLad and Python with pandas. Keep all input lists and generated inventories
local. Run these commands from the repository root with an existing local
working directory named `local` for generated tables.

```sh
git clone https://github.com/ReproBrainChart/HBN_BIDS local/HBN_BIDS
git -C local/HBN_BIDS checkout 053dfef3ec6179298ed3bbf39b54f8ec360df0d7
git clone https://github.com/ReproBrainChart/HBN_fMRIPrep-Func local/HBN_fMRIPrep-Func
git -C local/HBN_fMRIPrep-Func checkout 0185632b5b7e948421251ee229a02999606a1e6d
git -C local/HBN_fMRIPrep-Func annex init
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
zero missing files and approximately 1,557.81 GiB downloaded.
