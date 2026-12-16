#!/usr/bin/env python3
"""Reusable, censor-aware Stage 2 preprocessing for paired functional scans.

The numerical core follows the processor used by production array 4522398
(build_preprocessing_candidate_v02.py, SHA-256 c553fe8f…).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.linalg import svd

ROOT = Path(__file__).resolve().parents[4]
POLICY = ROOT / "config/preprocessing_motion_policy_v02.json"
OCCUPANCY_X_CHUNK = 8
VOXEL_CHUNK = 12000
CONDITIONS = ("rest", "movie")

@dataclass(frozen=True)
class ResidualBlock:
    """Columns are C-order spatial indices. Rows follow retained original indices."""

    voxel_indices: np.ndarray
    psc: np.ndarray
    retained_mean_bold: np.ndarray

    @property
    def residual_bold(self) -> np.ndarray:
        """Residual in input BOLD units, by linearity of the intercept model."""
        return self.psc * (self.retained_mean_bold.astype(float) / 100.0)


@dataclass(frozen=True)
class Condition:
    participant_id: str
    condition: str
    selected_indices: np.ndarray
    temporal_valid: np.ndarray
    shape: tuple[int, ...]
    affine: np.ndarray
    paths: dict[str, Path]
    diagnostics: dict
    _image: nib.spatialimages.SpatialImage = field(repr=False)
    _q_basis: np.ndarray = field(repr=False)

    @property
    def retained_indices(self) -> np.ndarray:
        return self.selected_indices[self.temporal_valid]

    @property
    def censored_indices(self) -> np.ndarray:
        return self.selected_indices[~self.temporal_valid]


@dataclass(frozen=True)
class Participant:
    participant_id: str
    eligible: bool
    exclusion_reasons: tuple[str, ...]
    conditions: dict[str, Condition] = field(default_factory=dict)
    shared_mask: np.ndarray | None = field(default=None, repr=False)
    signal_quality: dict = field(default_factory=dict)
    _means: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def voxel_indices(self) -> np.ndarray:
        if self.shared_mask is None:
            raise ValueError("Shared mask is unavailable")
        return np.flatnonzero(self.shared_mask.ravel())

    def residual_blocks(self, condition: str) -> Iterator[ResidualBlock]:
        """Yield one condition's float64 PSC residuals, with no censored rows."""
        if not self.eligible:
            raise ValueError(f"{self.participant_id}: {self.exclusion_reasons}")
        scan = self.conditions[condition]
        selected = scan.selected_indices
        data = np.asarray(scan._image.dataobj[..., selected[0]:selected[-1] + 1],
                          dtype=np.float32)
        flat = data.reshape(-1, len(selected))
        indices = self.voxel_indices
        means = self._means[condition].ravel()
        q_basis = scan._q_basis
        for offset in range(0, len(indices), VOXEL_CHUNK):
            voxel_ids = indices[offset:offset + VOXEL_CHUNK]
            values = flat[voxel_ids, :][:, scan.temporal_valid].T.astype(np.float64)
            voxel_means = means[voxel_ids]
            if not np.isfinite(values).all() or not np.isfinite(voxel_means).all():
                raise ValueError("Nonfinite BOLD survived the shared mask")
            psc = 100.0 * (values / voxel_means[None, :] - 1.0)
            residual = psc - q_basis @ (q_basis.T @ psc)
            yield ResidualBlock(voxel_ids, residual, voxel_means)


def sha256_file(path: Path) -> str:
    """Return an annex content hash without rereading large annex objects."""
    if path.is_symlink():
        match = re.search(r"SHA256E-s\d+--([0-9a-f]{64})", os.readlink(path))
        if match:
            return match.group(1)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def max_consecutive(mask: np.ndarray) -> int:
    best = current = 0
    for value in mask:
        current = current + 1 if value else 0
        best = max(best, current)
    return int(best)


def condition_paths(row: pd.Series, condition: str, config: dict) -> dict[str, Path]:
    confounds = Path(config.get("project_root", ROOT)) / str(row[f"{condition}_confounds_path"])
    suffix = config["input_suffixes"]["confounds"]
    if not confounds.name.endswith(suffix):
        raise ValueError(f"Unexpected confounds filename: {confounds}")
    prefix = confounds.name[: -len(suffix)]
    return {
        "confounds": confounds,
        "bold": confounds.parent / (prefix + config["input_suffixes"]["bold"]),
        "mask": confounds.parent / (prefix + config["input_suffixes"]["mask"]),
    }


def load_cohort_row(subject: str, config: dict) -> pd.Series:
    table = pd.read_csv(config["cohort_qc_table"])
    selected = table.loc[table["participant_id"] == subject]
    if len(selected) != 1:
        raise ValueError(f"Expected one frozen cohort row for {subject}, found {len(selected)}")
    row = selected.iloc[0]
    return row


def validate_grid(bold: nib.spatialimages.SpatialImage, mask: nib.spatialimages.SpatialImage,
                  subject: str, condition: str, config: dict) -> None:
    stop = config["selected_window"]["stop_index_exclusive"]
    if bold.ndim != 4 or bold.shape[3] < stop:
        raise ValueError(f"{subject} {condition}: invalid BOLD shape {bold.shape}")
    if bold.shape[:3] != mask.shape or not np.allclose(bold.affine, mask.affine):
        raise ValueError(f"{subject} {condition}: BOLD/mask grid mismatch")
    tr = config["selected_window"]["tr_seconds"]
    if not np.isclose(bold.header.get_zooms()[3], tr, atol=0.01):
        raise ValueError(f"{subject} {condition}: unexpected TR")


def build_censored_design(confounds: pd.DataFrame, config: dict) -> dict:
    window = config["selected_window"]
    start, stop = window["start_index_inclusive"], window["stop_index_exclusive"]
    selected = confounds.iloc[start:stop].copy()
    if len(selected) != window["expected_frames"]:
        raise ValueError(f"Expected {window['expected_frames']} confound rows")

    nuisance = []
    for motion in config["nuisance_model"]["motion_parameters"]:
        nuisance.extend([motion, motion + "_derivative1", motion + "_power2",
                         motion + "_derivative1_power2"])
    nuisance.extend(config["nuisance_model"]["acompcor_components"])
    required = ["framewise_displacement", "dvars", "std_dvars", *nuisance]
    missing = [column for column in required if column not in selected]
    if missing:
        raise ValueError(f"Missing required confounds: {missing}")

    fd = pd.to_numeric(selected["framewise_displacement"], errors="coerce").to_numpy(float)
    matrix = selected[nuisance].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(fd).all() or not np.isfinite(matrix).all():
        raise ValueError("Nonfinite FD or nuisance values in selected window")

    contaminated = fd > config["motion_detection"]["fd_threshold_mm"]
    if config["motion_detection"]["also_censor_in_window_nonsteady_state_outliers"]:
        for column in confounds.columns:
            if column.startswith("non_steady_state_outlier"):
                values = pd.to_numeric(confounds[column], errors="coerce").fillna(0).to_numpy()
                contaminated |= values[start:stop] > 0
    usable = ~contaminated

    eligibility = config["condition_eligibility"]
    partitions = np.array_split(np.arange(len(usable)), eligibility["coverage_partitions"])
    retained_fractions = [float(usable[index].mean()) for index in partitions]
    usable_indices = np.flatnonzero(usable)
    span = (
        float((usable_indices[-1] - usable_indices[0] + 1) / len(usable))
        if usable_indices.size else 0.0
    )

    usable_matrix = matrix[usable]
    scale = usable_matrix.std(axis=0)
    keep = scale > 1e-10
    standardized = (usable_matrix[:, keep] - usable_matrix[:, keep].mean(axis=0)) / scale[keep]
    full_trend = np.linspace(-1.0, 1.0, len(selected))
    design = np.column_stack([np.ones(int(usable.sum())), full_trend[usable], standardized])
    u, singular, _ = svd(design, full_matrices=False)
    tolerance = max(design.shape) * np.finfo(float).eps * singular[0]
    rank = int(np.sum(singular > tolerance))
    residual_df = int(usable.sum()) - rank

    failures = []
    if contaminated.mean() > eligibility["maximum_contaminated_fraction"]:
        failures.append("CONTAMINATED_FRACTION")
    if usable.sum() < eligibility["minimum_usable_frames"]:
        failures.append("USABLE_FRAMES")
    if residual_df < eligibility["minimum_effective_residual_df"]:
        failures.append("EFFECTIVE_RESIDUAL_DF")
    if span < eligibility["minimum_retained_span_fraction"]:
        failures.append("TEMPORAL_SPAN")
    if min(retained_fractions) < eligibility["minimum_retained_fraction_per_partition"]:
        failures.append("TEMPORAL_PARTITION_COVERAGE")
    if max_consecutive(contaminated) > eligibility["maximum_consecutive_contaminated_frames"]:
        failures.append("CONSECUTIVE_CONTAMINATION")
    if failures:
        raise ValueError("Condition fails motion policy: " + ",".join(failures))

    return {
        "q_basis": u[:, :rank],
        "usable": usable,
        "rank": rank,
        "residual_df": residual_df,
        "n_contaminated": int(contaminated.sum()),
        "retained_span_fraction": span,
        "retained_partition_fractions": retained_fractions,
        "condition_number": float(singular[0] / singular[rank - 1]),
    }


def temporal_stats(img, usable: np.ndarray, start: int, stop: int, epsilon: float):
    mean = np.empty(img.shape[:3], dtype=np.float32)
    occupancy = np.empty(img.shape[:3], dtype=np.float32)
    nonfinite = np.zeros(img.shape[:3], dtype=bool)
    for x0 in range(0, img.shape[0], OCCUPANCY_X_CHUNK):
        x1 = min(x0 + OCCUPANCY_X_CHUNK, img.shape[0])
        data = np.asarray(img.dataobj[x0:x1, :, :, start:stop], dtype=np.float32)
        nonfinite[x0:x1] = ~np.isfinite(data).all(axis=3)
        mean[x0:x1] = np.mean(data[..., usable], axis=3, dtype=np.float64).astype(np.float32)
        occupancy[x0:x1] = np.mean(np.abs(data) <= epsilon, axis=3).astype(np.float32)
    return mean, occupancy, nonfinite



def load_policy(path: Path = POLICY) -> dict:
    """Load the scientific policy. Paths are supplied by the caller."""
    return json.loads(path.read_text())


def preprocess_participant(subject: str, *, config: dict | None = None) -> Participant:
    """Read a pair and prepare its shared mask and lazily computed residuals.

    Frozen scientific exclusions are returned in the result. Unexpected input
    or integrity failures raise exceptions. The optional config should come
    from load_policy() when a caller wants to reuse it across participants.
    """
    if config is None or "cohort_qc_table" not in config:
        raise ValueError("Supply the policy and an explicit cohort_qc_table path")
    row = load_cohort_row(subject, config)
    eligible = str(row["censoring_paired_eligible"]).strip().lower()
    if eligible not in {"true", "false", "1", "0"}:
        raise ValueError("Expected boolean paired eligibility in the local table")
    if eligible in {"false", "0"}:
        return Participant(subject, False, tuple(str(row["paired_exclusion_reasons"]).split(";")))

    start = config["selected_window"]["start_index_inclusive"]
    stop = config["selected_window"]["stop_index_exclusive"]
    selected = np.arange(start, stop)
    scans = {}
    conditions = {}
    for condition in CONDITIONS:
        paths = condition_paths(row, condition, config)
        bold = nib.load(paths["bold"])
        mask_img = nib.load(paths["mask"])
        confounds = pd.read_csv(paths["confounds"], sep="\t")
        validate_grid(bold, mask_img, subject, condition, config)
        if len(confounds) != bold.shape[3]:
            raise ValueError(f"{subject} {condition}: BOLD/confounds length mismatch")
        design = build_censored_design(confounds, config)
        scans[condition] = {"bold": bold, "mask": np.asarray(mask_img.dataobj) > 0,
                            "design": design}
        diagnostics = {k: v for k, v in design.items() if k not in {"q_basis", "usable"}}
        diagnostics["std_dvars_gt_1p5_frames"] = int(
            (pd.to_numeric(confounds["std_dvars"].iloc[start:stop], errors="coerce")
             > config["motion_detection"]["std_dvars_diagnostic_threshold"]).sum()
        )
        conditions[condition] = Condition(
            subject, condition, selected, design["usable"], bold.shape[:3], bold.affine.copy(),
            paths, diagnostics, bold, design["q_basis"],
        )

    rest, movie = scans["rest"]["bold"], scans["movie"]["bold"]
    if rest.shape[:3] != movie.shape[:3] or not np.allclose(rest.affine, movie.affine):
        raise ValueError(f"{subject}: Rest/Movie grids do not match")
    common = scans["rest"]["mask"] & scans["movie"]["mask"]
    if not common.any():
        return Participant(subject, False, ("EMPTY_ANATOMICAL_INTERSECTION",), conditions)

    start = config["selected_window"]["start_index_inclusive"]
    stop = config["selected_window"]["stop_index_exclusive"]
    spatial = config["spatial_mask"]
    temporal = {}
    for condition in ("rest", "movie"):
        temporal[condition] = temporal_stats(
            scans[condition]["bold"], scans[condition]["design"]["usable"],
            start, stop, spatial["zero_definition_absolute_bold_le"],
        )

    rmean, rocc, rnonfinite = temporal["rest"]
    mmean, mocc, mnonfinite = temporal["movie"]
    valid = common & ~rnonfinite & ~mnonfinite & np.isfinite(rmean) & np.isfinite(mmean)
    rpositive = valid & (rmean > 0)
    mpositive = valid & (mmean > 0)
    if not rpositive.any() or not mpositive.any():
        return Participant(subject, False, ("NO_POSITIVE_FINITE_MEAN",), conditions)
    rreference, mreference = float(np.median(rmean[rpositive])), float(np.median(mmean[mpositive]))
    intensity_mask = (
        valid
        & (rmean >= spatial["minimum_mean_bold_fraction_of_positive_median"] * rreference)
        & (mmean >= spatial["minimum_mean_bold_fraction_of_positive_median"] * mreference)
    )
    final_mask = (
        intensity_mask
        & (rocc <= spatial["maximum_zero_occupancy_fraction_each_condition"])
        & (mocc <= spatial["maximum_zero_occupancy_fraction_each_condition"])
    )
    retained_fraction = float(final_mask.sum() / max(intensity_mask.sum(), 1))
    signal_quality = {
        "common_mask_voxels": int(common.sum()),
        "intensity_screened_voxels": int(intensity_mask.sum()),
        "retained_voxels": int(final_mask.sum()),
        "retained_fraction": retained_fraction,
        "rest_reference_bold": rreference,
        "movie_reference_bold": mreference,
    }
    reasons = ()
    if final_mask.sum() < spatial["minimum_retained_voxels"]:
        reasons = ("MINIMUM_RETAINED_VOXELS",)
    elif retained_fraction < spatial["minimum_fraction_of_intensity_screened_mask"]:
        reasons = ("MINIMUM_RETAINED_MASK_FRACTION",)
    return Participant(subject, not reasons, reasons, conditions, final_mask, signal_quality,
                       {"rest": rmean, "movie": mmean})


def psc_sd_for_validation(pair: Participant, condition: str) -> np.ndarray:
    """Reduce each residual block using the original rank-adjusted estimator."""
    scan = pair.conditions[condition]
    result = np.zeros(scan.shape, dtype=np.float32)
    flat = result.ravel()
    for block in pair.residual_blocks(condition):
        flat[block.voxel_indices] = np.sqrt(
            np.sum(block.psc * block.psc, axis=0) / scan.diagnostics["residual_df"]
        ).astype(np.float32)
    return result
def independent_temporal_indices(confounds_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct original indices from the frozen rule with the CSV parser."""
    with confounds_path.open(newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        selected, retained = [], []
        for index, row in enumerate(rows):
            if 3 <= index < 250:
                selected.append(index)
                nonsteady = any(
                    float(value) > 0.0 for key, value in row.items()
                    if key.startswith("non_steady_state_outlier") and value not in ("", "n/a")
                )
                if float(row["framewise_displacement"]) <= 0.5 and not nonsteady:
                    retained.append(index)
    return np.asarray(selected), np.asarray(retained)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--config", type=Path, default=POLICY)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    config = load_policy(args.config)
    config.update(cohort_qc_table=str(args.manifest.resolve()), project_root=str(args.project_root.resolve()))
    pair = preprocess_participant(args.subject, config=config)
    print(json.dumps(dict(eligible=pair.eligible, exclusion_reasons=pair.exclusion_reasons,
                          signal_quality=pair.signal_quality), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
