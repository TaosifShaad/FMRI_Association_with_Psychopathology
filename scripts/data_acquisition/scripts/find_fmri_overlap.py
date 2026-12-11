import pandas as pd
import subprocess
import re
from pathlib import Path

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--candidates", required=True, type=Path)
parser.add_argument("--bids-repo", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
candidate_csv = args.candidates
bids_repo = args.bids_repo
output_csv = args.output

# ---------------------------------------------------------
# Load EEG candidate participant IDs
# ---------------------------------------------------------
df = pd.read_csv(candidate_csv)

candidate_ids = set(
    df["participant_id"]
    .astype(str)
    .str.strip()
)

print(f"EEG candidate participants: {len(candidate_ids)}")

# ---------------------------------------------------------
# Read tracked files from the HBN MRI repository
# ---------------------------------------------------------
result = subprocess.run(
    ["git", "-C", str(bids_repo), "ls-files"],
    capture_output=True,
    text=True,
    check=True
)

files = result.stdout.splitlines()

rest_subjects = set()
movie_subjects = set()

for path in files:

    # Only use actual BOLD NIfTI files
    if not path.endswith("_bold.nii.gz"):
        continue

    match = re.search(r"(sub-NDAR[A-Za-z0-9]+)", path)
    if not match:
        continue

    subject = match.group(1)

    if "task-rest" in path:
        rest_subjects.add(subject)

    if "task-movieTP" in path:
        movie_subjects.add(subject)

# ---------------------------------------------------------
# Intersections
# ---------------------------------------------------------
candidate_with_rest = candidate_ids & rest_subjects
candidate_with_movie = candidate_ids & movie_subjects
eligible = candidate_ids & rest_subjects & movie_subjects

print("\n--------------------------------------------")
print(f"EEG candidate participants:       {len(candidate_ids)}")
print(f"Have Rest fMRI:                   {len(candidate_with_rest)}")
print(f"Have MovieTP fMRI:                {len(candidate_with_movie)}")
print(f"Have BOTH Rest + MovieTP fMRI:    {len(eligible)}")
print("--------------------------------------------")

# ---------------------------------------------------------
# Save matched participant IDs
# ---------------------------------------------------------
out = pd.DataFrame({
    "participant_id": sorted(eligible)
})

out.to_csv(output_csv, index=False)

print(f"\nSaved matched participants to:")
print(output_csv)