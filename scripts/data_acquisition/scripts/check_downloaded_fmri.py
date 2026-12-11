
from pathlib import Path
from collections import defaultdict
import csv
import os

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--derivative-repo", required=True, type=Path)
parser.add_argument("--manifest", required=True, type=Path)
parser.add_argument("--status", required=True, type=Path)
parser.add_argument("--complete", required=True, type=Path)
args = parser.parse_args()
DATASET = args.derivative_repo
MANIFEST = args.manifest
OUTPUT = args.status
COMPLETE = args.complete

REQUIRED_PER_SUBJECT = 6

if not MANIFEST.is_file():
    raise FileNotFoundError(MANIFEST)

records = defaultdict(list)

for line in MANIFEST.read_text().splitlines():
    relative = line.strip()

    if not relative or relative.startswith("#"):
        continue

    # Reject unexpected paths rather than accessing files
    # outside the dataset directory.
    rel_path = Path(relative)

    if (
        rel_path.is_absolute()
        or ".." in rel_path.parts
        or not rel_path.parts
        or not rel_path.parts[0].startswith("sub-")
    ):
        raise ValueError(f"Unexpected manifest path: {relative}")

    subject = rel_path.parts[0]
    path = DATASET / rel_path

    # For git-annex symlinks, is_file() only returns True
    # when the symlink resolves to existing file content.
    downloaded = path.is_file() and path.stat().st_size > 0

    # Stat dereferences annex symlinks.
    size = path.stat().st_size if downloaded else 0

    records[subject].append({
        "relative_path": relative,
        "downloaded": downloaded,
        "size_bytes": size,
        "is_symlink": path.is_symlink(),
    })

rows = []
complete_rows = []

for subject, files in sorted(records.items()):
    expected = len(files)
    downloaded_files = sum(f["downloaded"] for f in files)

    # We expect exactly six paths per participant.
    if expected != REQUIRED_PER_SUBJECT:
        raise ValueError(
            f"{subject}: expected 6 manifest entries, got {expected}"
        )

    complete = downloaded_files == REQUIRED_PER_SUBJECT

    row = {
        "participant_id": subject,
        "required_files": expected,
        "downloaded_files": downloaded_files,
        "missing_files": expected - downloaded_files,
        "downloaded_gib": round(
            sum(f["size_bytes"] for f in files) / 1024**3, 4
        ),
        "complete": complete,
    }

    rows.append(row)

    if complete:
        complete_rows.append(row)

fieldnames = [
    "participant_id",
    "required_files",
    "downloaded_files",
    "missing_files",
    "downloaded_gib",
    "complete",
]

for output, content in [
    (OUTPUT, rows),
    (COMPLETE, complete_rows),
]:
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(content)

total_files = sum(r["required_files"] for r in rows)
downloaded_files = sum(r["downloaded_files"] for r in rows)
total_gib = sum(r["downloaded_gib"] for r in rows)

complete_count = len(complete_rows)
partial_count = sum(
    0 < r["downloaded_files"] < 6 for r in rows
)
not_started = sum(
    r["downloaded_files"] == 0 for r in rows
)

print("\n========== fMRI DOWNLOAD STATUS ==========")
print(f"Participants in manifest : {len(rows)}")
print(f"Required files           : {total_files}")
print(f"Downloaded files         : {downloaded_files}")
print(f"Missing files            : {total_files - downloaded_files}")
print(f"Downloaded data          : {total_gib:.2f} GiB")
print()
print(f"Complete participants    : {complete_count}")
print(f"Partial participants     : {partial_count}")
print(f"Not started              : {not_started}")
print()
print(f"Saved detailed status    : {OUTPUT}")
print(f"Saved complete cohort    : {COMPLETE}")
print("==========================================")
