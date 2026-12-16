#!/usr/bin/env python3
"""Data-free checks of anatomical atlas alignment and within-region shuffling.

The checks build synthetic volumes and confirm that atlas rows select the intended voxels when images are
flattened in Fortran order, that a deliberately mismatched order is detected, and that the paired within-region
shuffle uses the same permutation for Rest and Movie inside each region. No study inputs are read.

    python -B analysis/multiscale_information_preservation/stage_5_condition_information/scripts/check_condition_alignment.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlas_orientation_correction import synthetic_checks  # noqa: E402


def main():
    checks = synthetic_checks()
    for row in checks:
        print(row["status"], row["check"], row["detail"])
    return int(any(row["status"] != "PASS" for row in checks))


if __name__ == "__main__":
    raise SystemExit(main())
