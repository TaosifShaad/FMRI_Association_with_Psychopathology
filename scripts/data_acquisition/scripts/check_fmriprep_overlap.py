import pandas as pd
import subprocess
from pathlib import Path
from collections import defaultdict

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--matched", required=True, type=Path)
parser.add_argument("--derivative-repo", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
matched_csv = args.matched
repo = args.derivative_repo
output_csv = args.output

# ---------------------------------------------------------
# Candidate participants
# ---------------------------------------------------------
candidate_ids = set(
    pd.read_csv(matched_csv)["participant_id"]
    .astype(str)
    .str.strip()
)

print(f"Raw-BIDS eligible participants: {len(candidate_ids)}")

# ---------------------------------------------------------
# Get repository file tree
# ---------------------------------------------------------
result = subprocess.run(
    [
        "git",
        "-C",
        str(repo),
        "ls-tree",
        "-r",
        "--name-only",
        "HEAD",
    ],
    capture_output=True,
    text=True,
    check=True,
)

files = set(result.stdout.splitlines())

# ---------------------------------------------------------
# Find complete fMRIPrep acquisitions
# Each acquisition should have:
#   1. MNI 2-mm preprocessed BOLD
#   2. matching MNI brain mask
#   3. matching confounds TSV
# ---------------------------------------------------------
rest_complete = defaultdict(list)
movie_complete = defaultdict(list)

bold_suffix = (
    "_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"
)

for path in files:

    if not path.endswith(bold_suffix):
        continue

    parts = path.split("/")

    if not parts:
        continue

    subject = parts[0]

    if subject not in candidate_ids:
        continue

    # Everything before the MNI-space suffix
    prefix = path[:-len(bold_suffix)]

    mask = (
        prefix
        + "_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz"
    )

    confounds = (
        prefix
        + "_desc-confounds_timeseries.tsv"
    )

    # Require all three files
    if mask not in files or confounds not in files:
        continue

    record = {
        "bold": path,
        "mask": mask,
        "confounds": confounds,
    }

    if "task-rest" in path:
        rest_complete[subject].append(record)

    elif "task-movieTP" in path:
        movie_complete[subject].append(record)

# ---------------------------------------------------------
# Participant overlap
# ---------------------------------------------------------
have_rest = set(rest_complete)
have_movie = set(movie_complete)

have_both = candidate_ids & have_rest & have_movie

print("\n--------------------------------------------")
print(f"Raw-BIDS eligible:                 {len(candidate_ids)}")
print(f"Complete preprocessed Rest:        {len(candidate_ids & have_rest)}")
print(f"Complete preprocessed MovieTP:     {len(candidate_ids & have_movie)}")
print(f"Complete BOTH conditions:          {len(have_both)}")
print("--------------------------------------------")

# ---------------------------------------------------------
# Rest-run distribution in the final overlap
# ---------------------------------------------------------
rest_counts = pd.Series(
    [len(rest_complete[s]) for s in have_both]
).value_counts().sort_index()

print("\nNumber of complete Rest runs:")
print(rest_counts)

# ---------------------------------------------------------
# Save inventory
# ---------------------------------------------------------
rows = []

for subject in sorted(have_both):

    rows.append({
        "participant_id": subject,
        "n_rest_runs": len(rest_complete[subject]),
        "n_movieTP_runs": len(movie_complete[subject]),
        "rest_bold_files": " | ".join(
            x["bold"] for x in sorted(
                rest_complete[subject],
                key=lambda x: x["bold"]
            )
        ),
        "movieTP_bold_files": " | ".join(
            x["bold"] for x in movie_complete[subject]
        ),
    })

pd.DataFrame(rows).to_csv(output_csv, index=False)

print(f"\nSaved to:\n{output_csv}")
