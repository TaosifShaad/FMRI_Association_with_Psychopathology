import pandas as pd
from pathlib import Path

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--inventory", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
csv_file = args.inventory
out_file = args.output

df = pd.read_csv(csv_file)

files = []

for _, row in df.iterrows():

    # ------------------------------------------------------
    # Select ONE Rest scan
    # Prefer run-1 if there are two runs
    # ------------------------------------------------------
    rest_candidates = [
        x.strip()
        for x in str(row["rest_bold_files"]).split("|")
    ]

    run1 = [x for x in rest_candidates if "_run-1_" in x]

    if run1:
        rest_bold = run1[0]
    else:
        rest_bold = rest_candidates[0]

    # ------------------------------------------------------
    # Select MovieTP
    # ------------------------------------------------------
    movie_candidates = [
        x.strip()
        for x in str(row["movieTP_bold_files"]).split("|")
    ]

    movie_bold = movie_candidates[0]

    # ------------------------------------------------------
    # Add required files for each condition
    # ------------------------------------------------------
    for bold in [rest_bold, movie_bold]:

        files.append(bold)

        # Brain mask
        mask = bold.replace(
            "_desc-preproc_bold.nii.gz",
            "_desc-brain_mask.nii.gz"
        )
        files.append(mask)

        # Confounds
        confounds = bold.split(
            "_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"
        )[0] + "_desc-confounds_timeseries.tsv"

        files.append(confounds)

# Remove duplicates while preserving order
files = list(dict.fromkeys(files))

out_file.write_text("\n".join(files) + "\n")

print(f"Participants: {len(df)}")
print(f"Files selected: {len(files)}")
print(f"Expected: approximately {len(df) * 6} files")
print(f"\nManifest saved to:\n{out_file}")
