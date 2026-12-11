#!/usr/bin/env python3
"""Read-only post-write validation for Stage 3 variability-SD outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


EXPECTED_FILES = {
    "rest_sd.nii.gz",
    "movie_sd.nii.gz",
    "shared_mask.nii.gz",
    "processing_record.json",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_row(manifest: pd.DataFrame, subject: str) -> pd.Series:
    selected = manifest.loc[manifest["participant_id"] == subject]
    if len(selected) != 1:
        raise ValueError(f"Expected one manifest row for {subject}, found {len(selected)}")
    return selected.iloc[0]


def validate_subject(subject: str, output_root: Path, historical_manifest: Path | None = None) -> dict:
    if not subject or subject in {".", ".."} or Path(subject).name != subject:
        raise ValueError("Expected a participant ID without path components")
    row = manifest_row(pd.read_csv(historical_manifest), subject) if historical_manifest else None
    subject_dir = output_root / subject
    record_path = subject_dir / "processing_record.json"
    if not record_path.is_file():
        raise FileNotFoundError(f"Missing processing record: {record_path}")
    record = json.loads(record_path.read_text())

    try:
        if record.get("status") != "COMPLETE":
            raise ValueError("Processor did not report COMPLETE")
        if record.get("scientific_inclusion") != "INCLUDE_PAIRED":
            raise ValueError("Processor did not report INCLUDE_PAIRED")
        actual_files = {path.name for path in subject_dir.iterdir() if path.is_file()}
        if actual_files != EXPECTED_FILES:
            raise ValueError(f"Unexpected output file set: {sorted(actual_files)}")

        for condition in ("rest", "movie"):
            motion = record["motion_qc"][condition]
            usable = 247 - int(motion["n_contaminated"])
            rank = int(motion["rank"])
            if not 0 < rank < usable or motion["residual_df"] != usable - rank:
                raise ValueError(f"{condition}: invalid retained design or residual degrees of freedom")

        if row is not None:
            provenance = record.get("provenance", {})
            if provenance.get("config_sha256") != row["policy_config_sha256"]:
                raise ValueError("Configuration hash differs from frozen manifest")
            if provenance.get("script_sha256") != row["processing_script_sha256"]:
                raise ValueError("Processing-script hash differs from frozen manifest")

            for condition in ("rest", "movie"):
                motion = record["motion_qc"][condition]
                expected = {
                    "n_contaminated": int(row[f"{condition}_expected_contaminated_frames"]),
                    "rank": int(row[f"{condition}_expected_retained_design_rank"]),
                    "residual_df": int(row[f"{condition}_expected_effective_residual_df"]),
                }
                for key, value in expected.items():
                    if int(motion[key]) != value:
                        raise ValueError(f"{condition} {key}: observed {motion[key]}, expected {value}")
                usable = 247 - int(motion["n_contaminated"])
                if usable != int(row[f"{condition}_expected_usable_frames"]):
                    raise ValueError(f"{condition}: usable-frame mismatch")

        images = {
            name: nib.load(str(subject_dir / name))
            for name in ("rest_sd.nii.gz", "movie_sd.nii.gz", "shared_mask.nii.gz")
        }
        mask_image = images["shared_mask.nii.gz"]
        if mask_image.shape != (91, 109, 91):
            raise ValueError(f"Unexpected shared-mask shape: {mask_image.shape}")
        arrays = {name: np.asarray(image.dataobj) for name, image in images.items()}
        mask_values = arrays["shared_mask.nii.gz"]
        if not np.isfinite(mask_values).all() or not set(np.unique(mask_values)).issubset({0, 1}):
            raise ValueError("Shared mask is not finite and binary")
        mask = mask_values > 0
        if int(mask.sum()) != int(record["signal_quality"]["retained_voxels"]):
            raise ValueError("Shared-mask voxel count differs from processing record")

        for name in ("rest_sd.nii.gz", "movie_sd.nii.gz"):
            image, values = images[name], arrays[name]
            if image.shape != mask_image.shape or not np.allclose(image.affine, mask_image.affine):
                raise ValueError(f"{name}: grid or affine mismatch")
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"{name}: nonfinite or negative values")
            if np.any(values[~mask] != 0) or np.any(values[mask] <= 0):
                raise ValueError(f"{name}: invalid inside/outside-mask values")

        if set(record["output_sha256"]) != EXPECTED_FILES - {"processing_record.json"}:
            raise ValueError("Record must hash all three image outputs")
        for name, expected_hash in record["output_sha256"].items():
            observed_hash = sha256_file(subject_dir / name)
            if observed_hash != expected_hash:
                raise ValueError(f"{name}: output hash mismatch")

        minimum_fraction = 0.98
        if float(record["signal_quality"]["retained_fraction"]) < minimum_fraction:
            raise ValueError("Shared-mask retained fraction below policy minimum")

        validation = {
            "status": "PASS",
            "reason_codes": ["PASS"],
            "validated_utc": datetime.now(timezone.utc).isoformat(),
            "validator_path": str(Path(__file__).resolve()),
            "validator_sha256": sha256_file(Path(__file__).resolve()),
            "validated_output_sha256": record["output_sha256"],
        }
        return validation
    except (ValueError, KeyError) as error:
        raise ValueError(f"PSC-SD validation failed: {error}") from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--historical-manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate_subject(args.subject, args.output_root, args.historical_manifest), indent=2))


if __name__ == "__main__":
    main()
