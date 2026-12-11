"""Generate and validate a paired PSC-SD representation using frozen Stage 2 math."""

import argparse
import fcntl
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[5]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.preprocessing.stage_2.scripts import stage_2

MAPS = {"rest": "rest_sd.nii.gz", "movie": "movie_sd.nii.gz"}
MASK = "shared_mask.nii.gz"
RECORD = "processing_record.json"


def save_map(values, reference, destination):
    """Use the condition's original affine and header and write float32 voxels."""
    image = nib.Nifti1Image(values.astype(np.float32), reference.affine, reference.header)
    image.set_data_dtype(np.float32)
    nib.save(image, destination)


def validate_output(directory, expected_provenance, config):
    """Verify the new run's receipt, payload hashes, map geometry and mask support."""
    names = {*MAPS.values(), MASK}
    files = list(directory.iterdir())
    if ({path.name for path in files} != names | {RECORD}
            or any(path.is_symlink() or not path.is_file() for path in files)):
        raise ValueError("Unexpected PSC-SD output file set")
    record = json.loads((directory / RECORD).read_text())
    if record["subject"] != expected_provenance["subject"]:
        raise ValueError("PSC-SD processing record has the wrong participant")
    if (record["status"], record["scientific_inclusion"]) != ("COMPLETE", "INCLUDE_PAIRED"):
        raise ValueError("PSC-SD record does not describe an eligible completed pair")
    if record["provenance"] != expected_provenance or set(record["output_sha256"]) != names:
        raise ValueError("PSC-SD receipt does not match the requested inputs and implementation")
    for name in names:
        if stage_2.sha256_file(directory / name) != record["output_sha256"][name]:
            raise ValueError(f"Output hash mismatch: {name}")

    mask_image = nib.load(directory / MASK)
    values = np.asarray(mask_image.dataobj)
    mask = values == 1
    quality = record["signal_quality"]
    spatial = config["spatial_mask"]
    if (mask_image.shape != (91, 109, 91) or mask_image.get_data_dtype() != np.float32
            or not np.all((values == 0) | mask)
            or mask.sum() != quality["retained_voxels"]
            or mask.sum() < spatial["minimum_retained_voxels"]
            or quality["retained_fraction"] < spatial["minimum_fraction_of_intensity_screened_mask"]):
        raise ValueError("Shared mask fails production validation")
    for condition, name in MAPS.items():
        image = nib.load(directory / name)
        values = np.asarray(image.dataobj)
        if (image.shape != mask.shape or image.get_data_dtype() != np.float32
                or not np.allclose(image.affine, mask_image.affine)
                or not np.isfinite(values).all() or np.any(values[~mask] != 0)
                or np.any(values[mask] <= 0)):
            raise ValueError(f"{name}: invalid geometry or PSC-SD values")
        motion = record["motion_qc"][condition]
        window = config["selected_window"]
        n_frames = window["stop_index_exclusive"] - window["start_index_inclusive"]
        n_usable = n_frames - motion["n_contaminated"]
        if (motion["rank"] <= 0 or motion["residual_df"] != n_usable - motion["rank"]
                or motion["residual_df"] < config["condition_eligibility"]["minimum_effective_residual_df"]):
            raise ValueError(f"{condition}: invalid residual degrees of freedom")
    return record


def produce(subject, config_path, manifest_path, output_root, project_root=ROOT):
    """Publish a complete new participant directory or verify an existing one."""
    if not subject or subject in {".", ".."} or Path(subject).name != subject:
        raise ValueError("Expected a participant ID without path components")
    output_root = output_root.resolve()
    protected = (ROOT / "processed/variability_sd").resolve()
    destination = output_root / subject
    resolved = destination.resolve()
    if (output_root.is_relative_to(protected) or resolved.is_relative_to(protected)
            or protected.is_relative_to(resolved) or destination.is_symlink()):
        raise ValueError("Choose an output destination separate from the historical variability maps")

    config_path, manifest_path = config_path.resolve(), manifest_path.resolve()
    config = json.loads(config_path.read_text())
    config["cohort_qc_table"] = str(manifest_path)
    config["project_root"] = str(project_root.resolve())
    row = stage_2.load_cohort_row(subject, config)
    paths = {condition: stage_2.condition_paths(row, condition, config) for condition in MAPS}

    def provenance():
        return {
            "subject": subject,
            "project_root": config["project_root"],
            "config_path": str(config_path),
            "config_sha256": stage_2.sha256_file(config_path),
            "cohort_qc_table": str(manifest_path),
            "manifest_sha256": stage_2.sha256_file(manifest_path),
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": stage_2.sha256_file(Path(__file__)),
            "stage2_sha256": stage_2.sha256_file(Path(stage_2.__file__)),
            "input_sha256": {
                condition: {kind: stage_2.sha256_file(path) for kind, path in inputs.items()}
                for condition, inputs in paths.items()
            },
        }

    expected = provenance()
    if destination.exists():
        return validate_output(destination, expected, config)

    pair = stage_2.preprocess_participant(subject, config=config)
    if not pair.eligible:
        raise ValueError(f"Pair fails Stage 2 eligibility: {', '.join(pair.exclusion_reasons)}")
    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".psc_sd_", dir=output_root) as temporary:
        staged = Path(temporary) / subject
        staged.mkdir()
        save_map(pair.shared_mask, pair.conditions["rest"]._image, staged / MASK)
        for condition, name in MAPS.items():
            values = stage_2.psc_sd_for_validation(pair, condition)
            save_map(values, pair.conditions[condition]._image, staged / name)
        if provenance() != expected:
            raise ValueError("Inputs changed during PSC-SD production")
        record = {
            "subject": subject,
            "status": "COMPLETE",
            "scientific_inclusion": "INCLUDE_PAIRED",
            "motion_qc": {condition: scan.diagnostics for condition, scan in pair.conditions.items()},
            "signal_quality": pair.signal_quality,
            "provenance": expected,
            "output_sha256": {name: stage_2.sha256_file(staged / name) for name in (*MAPS.values(), MASK)},
        }
        (staged / RECORD).write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        validate_output(staged, expected, config)
        # Serialize competing publishers without leaving a persistent lock file.
        directory_fd = os.open(output_root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX)
            if destination.is_symlink():
                raise ValueError("Refusing a symlink at the output destination")
            if destination.exists():
                return validate_output(destination, expected, config)
            staged.rename(destination)
        finally:
            os.close(directory_fd)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    produce(args.subject, args.config, args.manifest, args.output_root, args.project_root)


if __name__ == "__main__":
    main()
