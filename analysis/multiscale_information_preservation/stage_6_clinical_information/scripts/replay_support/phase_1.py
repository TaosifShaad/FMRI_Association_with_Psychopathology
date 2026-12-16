#!/usr/bin/env python3
"""Phase 1 nominal-alignment feasibility using only stimulus and scan metadata."""

import hashlib
import json
import os
import re
import resource
import socket
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gamma

HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE.parents[4]
ROOT = Path(os.environ.get("ROOT", SOURCE_ROOT)).resolve()
sys.path.insert(0, str(SOURCE_ROOT))
from scripts.preprocessing.stage_2.scripts import stage_2 as s2

EXPERIMENT = os.environ.get("EXPERIMENT_NAME", "annotation_feasibility_v01")
LIMIT = os.environ.get("N_SUBJECTS", "8")
STAGE3 = HERE.parents[1]
ANNOTATIONS = ROOT / "metadata/emotion_annotations"
TIMING_ROOT = STAGE3 / "validation/ISC"
TIMING = TIMING_ROOT / "results/timing_audit_exp/7759108/qc/timing_admission.json"
PRESENTATION = TIMING_ROOT / "protocol/HBN_movieTP_psychopy_source.txt"
ISC = STAGE3 / "ISC/config/frozen_isc_v01.json"
CNN = ROOT / "models/cnn_isc"
MANIFEST = CNN / "config/development_manifest.json"
RGB = CNN / "results/stage4_rgb_predictive_investigation_report.md"
SPLIT = ROOT / "metadata/stage4_predictive_benchmark_v01.json"
EMOTIONS = ["positive", "negative", "happy", "anger", "excited", "fear", "sad"]
SENSORY = ["brightness", "loudness", "motion"]
SOCIAL = ["num_chars", "faces", "spoken_words", "written_words"]
DESIGNS = {
    "G1": EMOTIONS[:2],
    "G2": EMOTIONS[2:5],
    "G3": EMOTIONS[2:],
    "G4": SENSORY,
    "G5": EMOTIONS[:2] + SENSORY,
    "G6": EMOTIONS[2:5] + SENSORY,
    "G7": EMOTIONS[:2] + SENSORY + SOCIAL,
}
FILES = {key: ANNOTATIONS / f"ThePresent_summary_codes_{label}_intuitivenames.csv"
         for key, label in [("low", "1.2Hz"), ("high", "10Hz")]}
LICENSE = ANNOTATIONS / "license.txt"
ALIASES = {"face": "faces", "numbercharacters": "num_chars", "spokenwords": "spoken_words",
           "writtenwords": "written_words", "saliencyfraction": "saliency"}
CODE = "https://github.com/catcamacho/hbn_analysis/blob/00dfba6b218c33a0bcccd839e87bdc3d5b052214"
TR, END, DT = .8, 200., .1
GRID = np.arange(2000) * DT
LAGS = np.arange(321) * DT
SIGNED = gamma.pdf(LAGS, 6) - gamma.pdf(LAGS, 13) / 6
SIGNED /= SIGNED.sum()
POSITIVE = np.maximum(SIGNED, 0)
POSITIVE /= POSITIVE.sum()
EPS = 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def identity(path, digest=False):
    st = path.stat()
    result = dict(size=st.st_size, mtime_ns=st.st_mtime_ns, device=st.st_dev, inode=st.st_ino)
    if digest:
        result["sha256"] = s2.sha256_file(path)
    return result


def ess(weights):
    square = weights @ weights
    return float(weights.sum() ** 2 / square) if square else 0.


def hold(times, values, query, end=END):
    """Left-closed, right-open sample bins with zero outside the stimulus."""
    indices = np.searchsorted(np.round(times, 9), np.round(query, 9), side="right") - 1
    return np.where((indices >= 0) & (query < end), values[np.maximum(indices, 0)], 0.)


def convolve(values, kernel):
    return np.convolve(values, kernel)[:len(values)]


def intervals(values):
    changes = np.diff(np.r_[False, values > 0, False].astype(int))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def weights(values, frames):
    result = {"W0": hold(GRID, values, frames),
              "W2": hold(GRID, convolve(values, POSITIVE), frames),
              "W3": hold(GRID, convolve(values, SIGNED).clip(0), frames)}
    for delay in (4, 5, 6):
        result[f"W1_{delay}s"] = hold(GRID, values, frames - delay)
    # Positive source intensity after the fixed five-second delay.
    result["W4"] = (result["W1_5s"] > 0).astype(float)
    require(all(np.isfinite(w).all() and (w >= 0).all() for w in result.values()),
            "Nonfinite or negative amplitude weights")
    return result


def episode_weights(values, frames, target):
    # For nonlinear clipping or binarization, allocate actual weight in proportion
    # to the positive counterfactual contribution of each isolated source episode.
    contributions = {policy: [] for policy in target}
    for a, b in intervals(values):
        isolated = np.zeros_like(values)
        isolated[a:b] = values[a:b]
        for policy, w in weights(isolated, frames).items():
            contributions[policy].append(w)
    for policy, rows in contributions.items():
        arr = np.asarray(rows).reshape(-1, len(frames))
        total = arr.sum(axis=0)
        require(np.all(total[target[policy] > 0] > 0), "Unattributed emotional weight")
        contributions[policy] = arr * np.divide(
            target[policy], total, out=np.zeros_like(total), where=total > 0)
    return contributions


def describe(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    out = {"missing": int(np.isnan(values).sum()), "infinite": int(np.isinf(values).sum())}
    if len(finite):
        out.update(zip(("min", "p05", "q25", "median", "q75", "p95", "max"),
                       np.quantile(finite, [0, .05, .25, .5, .75, .95, 1])))
        out.update(mean=finite.mean(), sd=finite.std(), nonzero=np.mean(finite != 0))
    return out


def support(w, parts, keep, fd=None):
    selected = w[keep]
    mass = selected.sum()
    full = w.sum()
    episodes = parts[:, keep].sum(axis=1)
    shares = episodes / mass if mass else episodes
    result = dict(candidate=len(w), retained=int(keep.sum()), positive_frames=int((selected > 0).sum()),
                  original_mass=full, mass=mass, retained_mass=mass / full if full else np.nan,
                  lost_mass=full-mass, ess=ess(selected),
                  minimum=selected.min() if len(selected) else np.nan,
                  maximum=selected.max() if len(selected) else np.nan,
                  max_frame_share=selected.max() / mass if mass else np.nan,
                  concentration=1 / ess(selected) if mass else np.nan,
                  episode_count=int((episodes > EPS).sum()),
                  max_episode_share=shares.max() if len(shares) and mass else np.nan,
                  episode_shares=json.dumps(shares.tolist()))
    reasons = []
    if result["ess"] < 30:
        reasons.append("ESS_LT_30")
    if not full or mass / full < .8:
        reasons.append("RETAINED_MASS_LT_80_PERCENT")
    if result["episode_count"] < 3:
        reasons.append("FEWER_THAN_3_EPISODES")
    if mass and result["max_episode_share"] > .5:
        reasons.append("DOMINANT_EPISODE_GT_50_PERCENT")
    result.update(eligible=not reasons, reason=",".join(reasons) if reasons else "SUPPORTED")
    if fd is not None:
        valid = np.isfinite(fd) & keep
        active = fd[valid & (w > 0)]
        result.update(full_movie_mean_fd=np.nanmean(fd), retained_mean_fd=np.mean(fd[valid]),
                      active_mean_fd=active.mean() if len(active) else np.nan,
                      weighted_mean_fd=np.average(fd[valid], weights=w[valid])
                      if w[valid].sum() else np.nan)
    return result


def audit_annotations(frames, save):
    inventory, stats, episodes, characterization, overlaps = [], [], [], [], []
    aligned, weight_rows, overlap_weights, audiovisual = [], [], [], []
    matrices, traces, variants = {}, {}, {}
    source_frames = {}
    for source, path in FILES.items():
        df = pd.read_csv(path)
        timepoints = df["seconds"].to_numpy(float)
        steps = np.diff(timepoints)
        step = float(np.round(np.median(steps), 8))
        inventory.append(dict(source=source, path=str(path), **identity(path, True),
                              rows=len(df), columns=len(df.columns), column_order=json.dumps(list(df)),
                              start=timepoints[0], end=timepoints[-1], median_interval=step,
                              hz=1 / step, min_interval=steps.min(), max_interval=steps.max(),
                              duplicate_times=int(df.seconds.duplicated().sum())))
        require(timepoints[0] == 0 and np.allclose(steps, step) and
                np.isfinite(timepoints).all() and timepoints[-1] >= END,
                f"{path}: irregular or incomplete timeline")
        for count, col in enumerate(df.columns):
            stats.append(dict(source=source, position=count, column=col, dtype=str(df[col].dtype),
                              **describe(df[col])))
        df = df.rename(columns=lambda c: ALIASES.get(c.lower(), c.lower()))
        require(df.columns.is_unique and np.isfinite(df.to_numpy()).all() and
                (df[EMOTIONS] >= 0).all().all(), f"{path}: invalid annotation values")
        source_frames[source] = df
        raw = pd.DataFrame({col: hold(timepoints, df[col].to_numpy(), GRID)
                            for col in df if col != "seconds"})
        signed_grid = raw.apply(lambda col: convolve(col.to_numpy(), SIGNED))
        raw_frames = raw.apply(lambda col: hold(GRID, col.to_numpy(), frames))
        signed_frames = signed_grid.apply(lambda col: hold(GRID, col.to_numpy(), frames))
        matrices[source] = signed_frames
        traces[source] = (raw, signed_grid)
        broad = raw.positive.gt(0).astype(int) + 2 * raw.negative.gt(0).astype(int)
        for index, name in enumerate(("neither", "positive_only", "negative_only", "both")):
            overlaps.append(dict(source=source, category=name, duration_seconds=(broad == index).sum()*DT))
        for emotion in EMOTIONS:
            values = raw[emotion].to_numpy()
            segments = intervals(values)
            for number, (a, b) in enumerate(segments, start=1):
                episodes.append(dict(source=source, emotion=emotion, episode=number,
                                     start=a*DT, stop=b*DT, duration=(b-a)*DT,
                                     mass=values[a:b].sum()*DT))
            characterization.append(dict(source=source, emotion=emotion, episodes=len(segments),
                                         duration_seconds=(values > 0).sum()*DT,
                                         mass_intensity_seconds=values.sum()*DT,
                                         frame_support=int((raw_frames[emotion] > 0).sum()),
                                         raw_ess=ess(raw_frames[emotion].to_numpy()),
                                         **describe(values)))
            candidate = weights(values, frames)
            attribution = episode_weights(values, frames, candidate)
            for policy, w in candidate.items():
                variants[(source, emotion, policy)] = (w, attribution[policy])
                weight_rows.append(dict(source=source, emotion=emotion, policy=policy,
                                        **support(w, attribution[policy], np.ones(len(w), bool))))
            for offset in (-.8, -.4, .4, .8):
                shifted = weights(values, frames+offset)["W2"]
                weight_rows.append(dict(source=source, emotion=emotion, policy=f"W2_offset_{offset:+g}s",
                                        **support(shifted, episode_weights(values, frames+offset,
                                                  weights(values, frames+offset))["W2"],
                                                  np.ones(len(shifted), bool))))
        for label, matrix in [("raw_bins", raw), ("raw_frames", raw_frames),
                              ("signed_hrf", signed_frames)]:
            for method in ("pearson", "spearman"):
                correlations = matrix.corr(method=method)
                for emotion in EMOTIONS:
                    for variable in correlations:
                        audiovisual.append(dict(source=source, processing=label, method=method,
                                                emotion=emotion, variable=variable,
                                                correlation=correlations.loc[emotion, variable],
                                                overlap_seconds=(raw[emotion].gt(0) &
                                                                 raw[variable].gt(0)).sum()*DT))
        for policy in weights(raw.positive.to_numpy(), frames):
            for i, first in enumerate(EMOTIONS):
                for second in EMOTIONS[i+1:]:
                    a, b = [variants[(source, emotion, policy)][0] for emotion in (first, second)]
                    overlap_weights.append(dict(source=source, policy=policy, first=first, second=second,
                                                shared_frames=int(((a > 0) & (b > 0)).sum()),
                                                pearson=pd.Series(a).corr(pd.Series(b)),
                                                weighted_overlap=np.minimum(a/a.sum(), b/b.sum()).sum()
                                                if a.sum() and b.sum() else np.nan))
        columns = {f"raw_{col}": raw_frames[col] for col in raw_frames}
        columns.update({f"signed_{col}": signed_frames[col] for col in signed_frames})
        columns.update({f"{p}_{e}": w for (src, e, p), (w, _) in variants.items() if src == source})
        aligned.append(pd.DataFrame(dict(source=source, index=np.rint(frames/TR).astype(int),
                                         seconds=frames, **columns)))
    inventory.append(dict(source="license", path=str(LICENSE), **identity(LICENSE, True)))
    for name, data in [("annotation_inventory", inventory), ("annotation_summary", stats),
                       ("emotional_intervals", episodes), ("emotion_characterization", characterization),
                       ("valence_overlap", overlaps), ("weighting_policy_summary", weight_rows),
                       ("weight_overlap", overlap_weights), ("audiovisual_correlations", audiovisual)]:
        save(name, data)
    save("aligned_annotation_traces", pd.concat(aligned, ignore_index=True))
    save("hrf_kernel", dict(seconds=LAGS, signed=SIGNED, positive=POSITIVE))
    high, low = source_frames["high"], source_frames["low"]
    comparison = []
    for col in sorted((set(low) & set(high)) - {"seconds"}):
        t = low.seconds.to_numpy()
        high_on_low = np.interp(t, high.seconds, high[col])
        common_bins = (t + .8 <= high.seconds.iloc[-1] + DT + EPS)
        means = np.array([high.loc[(high.seconds >= v-EPS) &
                                   (high.seconds < v+.8-EPS), col].mean() for v in t[common_bins]])
        for mode, a, b in [("left_edge", low[col], high_on_low),
                           ("800ms_mean", low.loc[common_bins, col], means),
                           ("signed_hrf_at_TR", matrices["low"][col], matrices["high"][col])]:
            a, b = np.asarray(a), np.asarray(b)
            comparison.append(dict(variable=col, method=mode, n=len(a), equal=bool(np.allclose(a, b)),
                                   rmse=np.sqrt(np.mean((a-b)**2)), max_error=np.max(abs(a-b)),
                                   pearson=pd.Series(a).corr(pd.Series(b))))
    save("resolution_comparison", comparison)
    print("Annotation inventory", inventory)
    print("Common [0, 200) valence overlap", overlaps)
    return matrices, traces, variants, inventory, weight_rows


def projector(q, x):
    return x - q @ (q.T @ x)


def glm_diagnostic(matrix, q, columns):
    raw = matrix[columns].to_numpy()
    scale = raw.std(axis=0)
    # Full candidate-timeline SD is supplied by upstream standardization.
    adjusted = projector(q, raw)
    u, singular, vh = np.linalg.svd(adjusted, full_matrices=False)
    rank = int((singular > max(EPS, singular[0]*max(adjusted.shape)*np.finfo(float).eps)).sum())
    basis = vh[:rank]
    energy = np.sum(adjusted**2, axis=0)
    norms = np.sqrt(energy)
    normalized = adjusted / np.where(norms > EPS, norms, 1)
    standardized_singular = np.linalg.svd(normalized, compute_uv=False)
    full = rank == len(columns)
    condition = standardized_singular[0]/standardized_singular[-1] if full else np.inf
    vif = []
    for j in range(len(columns)):
        other = np.delete(adjusted, j, axis=1)
        x = adjusted[:, j]
        residual = x - other @ np.linalg.lstsq(other, x, rcond=EPS)[0]
        vif.append(float(energy[j] / (residual @ residual)) if residual @ residual > EPS else None)
    contrasts = np.eye(len(columns))
    broad = "positive" in columns and "negative" in columns
    if broad:
        contrasts = np.vstack([contrasts, contrasts[columns.index("negative")] -
                               contrasts[columns.index("positive")]])
    estimable = np.linalg.norm(contrasts - (contrasts @ basis.T) @ basis, axis=1) < 1e-8
    contrast_variance = ((contrasts[-1] @ basis.T / singular[:rank])**2).sum() if broad and estimable[-1] else np.nan
    energy_fraction = energy / np.maximum(np.sum((raw - raw.mean(axis=0))**2, axis=0), EPS)
    return dict(rank=rank, columns=len(columns), nuisance_rank=q.shape[1],
                residual_df=len(raw)-q.shape[1]-rank, condition=condition,
                singular_values=json.dumps(singular.tolist()),
                means=json.dumps(raw.mean(axis=0).tolist()), variances=json.dumps((scale**2).tolist()),
                near_constant=json.dumps([c for c, a in zip(columns, scale) if a < EPS]),
                vif=json.dumps(dict(zip(columns, vif))), energy=json.dumps(dict(zip(columns, energy))),
                energy_fraction=json.dumps(dict(zip(columns, energy_fraction))),
                effect_estimable=json.dumps(dict(zip(columns, estimable.tolist()))),
                contrast_estimable=bool(broad and estimable[-1]), contrast_variance=contrast_variance,
                numerical_pass=full and condition <= 30 and len(raw)-q.shape[1]-rank >= 30)


def synthetic_checks():
    impulse = np.zeros(1000)
    impulse[30] = 1
    expected = np.r_[np.zeros(30), POSITIVE, np.zeros(649)]
    require(np.array_equal(convolve(impulse, POSITIVE), expected), "Causal impulse and zero padding")
    require(np.array_equal(convolve(impulse, POSITIVE), convolve(impulse, POSITIVE)), "Determinism")
    late = np.zeros_like(GRID)
    late[-1] = 1
    require(not weights(late, np.array([.8, 2.4]))["W1_5s"].any(), "No wrapped delay")
    step = (GRID >= 2).astype(float)
    require(np.array_equal(weights(step, np.array([6.4, 7.2]))["W1_5s"], [0, 1]),
            "Fractional-TR delay")
    require(ess(np.ones(8)) == 8 and ess(np.array([2., 0])) == 1 and ess(np.zeros(8)) == 0,
            "Kish limiting cases")
    require(not convolve(np.zeros(8), SIGNED).any() and
            np.isclose(convolve(np.ones(500), POSITIVE)[-1], 1), "Constant and zero convolution")
    keep = np.arange(20) % 3 != 1
    data = np.arange(20)
    require(np.array_equal(data[keep][:5], [0, 2, 3, 5, 6]), "Original indices")
    require(not np.allclose(convolve(impulse, POSITIVE)[np.arange(1000) % 3 != 1],
                            convolve(impulse[np.arange(1000) % 3 != 1], POSITIVE)),
            "Convolution must precede censoring")
    w = np.ones(20)
    result = support(w, w[None], keep)
    require(result["ess"] == keep.sum() and result["episode_count"] == 1 and
            result["retained_mass"] == keep.mean(), "Support accounting")
    q = np.ones((12, 1)) / np.sqrt(12)
    x = np.arange(12.)
    diagnostic = glm_diagnostic(pd.DataFrame(dict(positive=x, negative=x, constant=x*0+1)),
                                q, ["positive", "negative", "constant"])
    require(diagnostic["rank"] == 1 and not diagnostic["numerical_pass"] and
            diagnostic["contrast_estimable"] is False and
            np.allclose(projector(q, np.ones(12)), 0), "Nuisance projection and rank deficiency")
    try:
        s2.build_censored_design(pd.DataFrame(), s2.load_policy())
    except ValueError as exc:
        require("confound rows" in str(exc), "Missing confound handling")
    else:
        raise ValueError("Missing confounds accepted")
    print("Synthetic engineering checks PASS")


def select_cohort():
    document = load(MANIFEST)
    people = {row["id"]: row for row in document["participants"]}
    require(len(people) == len(document["participants"]) == 449, "Frozen cohort size")
    require(s2.sha256_file(SPLIT) == document["source_split_sha256"], "Frozen split hash")
    split = {row["id"]: row["site"] for row in load(SPLIT)["development"] if row["id"] in people}
    require(set(split) == set(people) and set(split.values()) == {"HBNsiteRU", "HBNsiteCBIC"},
            "Frozen cohort identity or site mismatch")
    require(s2.sha256_file(RGB) == "af768ed6d23267892b65c47c01760890d1207385389d31fa631b438ce5348a09",
            "Archived RGB report hash")
    # Read the membership block alone. The report also contains outcome-derived results.
    with RGB.open() as stream:
        for line in stream:
            if line.strip() == "### Membership and exclusion ledger":
                break
        for line in stream:
            if line.strip() == "````json":
                break
        ledger = json.loads("".join(iter(lambda: next(stream), "````\n")))
    require(set(ledger) == set(people), "RGB membership ledger mismatch")
    common = {pid for pid in ledger if ledger[pid]["included"]}
    require(len(common) == 427, "RGB-common membership count")
    require(s2.sha256_file(s2.MANIFEST) == s2.FROZEN[s2.MANIFEST], "Frozen Stage 2 manifest")
    stage = pd.read_csv(s2.MANIFEST).set_index("participant_id")
    require(stage.index.is_unique, "Duplicate Stage 2 manifest IDs")
    stage = stage.loc[sorted(people)]
    if LIMIT == "ALL":
        selected = sorted(people)
    else:
        count = int(LIMIT)
        require(2 <= count <= 16, "Pilot participant limit must be 2 through 16")
        selected = []
        for i, site in enumerate(sorted(set(split.values()))):
            subset = [pid for pid in stage.index if split[pid] == site]
            ordered = stage.loc[subset].sort_values("movie_expected_contaminated_frames", kind="stable")
            selected.extend(ordered.index[np.linspace(0, len(ordered)-1,
                                                       (count+i)//2).round().astype(int)])
    return people, split, common, stage, selected


def check_timing(pid, receipt, split_site, bold, tr):
    expected_events = [["MovieOn", 0., END], ["MovieOff", END, 0.]]
    require(receipt["decision"] == "ADMIT_NOMINAL_ZERO_SHIFT" and
            receipt["group"] == "development" and receipt["site"] == split_site and
            receipt["events"] == expected_events and receipt["nominal_tr"] == tr and
            receipt["raw_entity"] == receipt["derivative_entity"] and
            Path(receipt["derivative_bold"]) == bold and
            receipt["applied_shift_tr"] == 0, f"{pid}: nominal timing receipt contradiction")
    for key, hash_key in [("raw_event_path", "event_sha256"), ("raw_json_path", "raw_json_sha256")]:
        require(s2.sha256_file(Path(receipt[key])) == receipt[hash_key],
                f"{pid}: changed acquisition timing evidence: {key}")
    if bold.is_symlink():
        require(s2.sha256_file(bold) == receipt["derivative_identity"],
                f"{pid}: derivative annex identity changed")
    require(receipt["derivative_header"]["shape"][-1] == 250 and
            np.isclose(receipt["derivative_header"]["zooms"][-1], tr),
            f"{pid}: inconsistent frozen acquisition header")


def inspect_participants(selected, stage, sites, common, receipts, policy, indices,
                         matrices, variants, save):
    participants, supports, glms, timings, correlations, controls = [], [], [], [], [], []
    standardized = {source: (matrix-matrix.mean()) / matrix.std(ddof=0).where(
        matrix.std(ddof=0) > EPS, 1.) for source, matrix in matrices.items()}
    for number, pid in enumerate(selected, start=1):
        row = stage.loc[pid]
        info = dict(participant_id=pid, site=sites[pid], rgb_common=pid in common)
        paths = s2.condition_paths(row, "movie", policy)
        require(paths["bold"] == ROOT / row.movie_bold_path, f"{pid}: inconsistent manifest path")
        try:
            check_timing(pid, receipts[pid], sites[pid], paths["bold"], TR)
        except FileNotFoundError as exc:
            print(f"{pid} missing timing input: {exc}")
            participants.append(dict(**info, status="MISSING_TIMING_INPUT", detail=str(exc)))
            continue
        timings.append(dict(**info, raw_event=receipts[pid]["raw_event_path"],
                            derivative_bold=str(paths["bold"]), decision=receipts[pid]["decision"]))
        try:
            confounds = pd.read_csv(paths["confounds"], sep="\t")
        except FileNotFoundError as exc:
            print(f"{pid} missing confounds: {exc}")
            participants.append(dict(**info, status="MISSING_CONFOUNDS", detail=str(exc)))
            continue
        require(len(confounds) == 250, f"{pid}: acquisition and confound row mismatch")
        try:
            design = s2.build_censored_design(confounds, policy)
        except ValueError as exc:
            print(f"{pid} unusable frozen confounds: {exc}")
            participants.append(dict(**info, status="INVALID_STAGE2_CONFOUNDS", detail=str(exc)))
            continue
        keep, q = design["usable"], design["q_basis"]
        fd = confounds["framewise_displacement"].to_numpy(float)[indices]
        independent = fd <= policy["motion_detection"]["fd_threshold_mm"]
        for col in confounds.filter(regex="^non_steady_state_outlier"):
            independent &= ~(confounds[col].iloc[indices].fillna(0).to_numpy() > 0)
        require(np.array_equal(keep, independent), f"{pid}: censoring/index mismatch")
        for output, frozen in [("n_contaminated", "contaminated_frames"),
                               ("rank", "retained_design_rank"),
                               ("residual_df", "effective_residual_df")]:
            require(design[output] == row[f"movie_expected_{frozen}"],
                    f"{pid}: frozen Stage 2 {output} mismatch")
        require(int(keep.sum()) == row.movie_expected_usable_frames and
                np.allclose(q.T @ q, np.eye(q.shape[1])), f"{pid}: invalid nuisance basis")
        participants.append(dict(**info, status="ACCOUNTED", mean_fd=np.nanmean(fd),
                                 full_scan_mean_fd=confounds.framewise_displacement.mean(),
                                 nuisance_rank=design["rank"], nuisance_df=design["residual_df"],
                                 retained=len(indices[keep]), retained_original_indices=json.dumps(indices[keep].tolist()),
                                 censored_original_indices=json.dumps(indices[~keep].tolist())))
        for (source, emotion, name), (w, parts) in variants.items():
            supports.append(dict(**info, source=source, emotion=emotion, policy=name,
                                 **support(w, parts, keep, fd)))
        for source, matrix in standardized.items():
            retained = matrix.loc[keep].reset_index(drop=True)
            adjusted = pd.DataFrame(projector(q, retained.to_numpy()), columns=retained.columns)
            for name, columns in DESIGNS.items():
                glms.append(dict(**info, source=source, design=name, names=",".join(columns),
                                 **glm_diagnostic(retained, q, columns)))
            limited = adjusted[EMOTIONS + SENSORY + SOCIAL]
            for method in ("pearson", "spearman"):
                corr = limited.corr(method=method)
                for emotion in EMOTIONS:
                    correlations.extend(dict(**info, source=source, method=method, emotion=emotion,
                                             variable=col, correlation=corr.loc[emotion, col])
                                        for col in limited.columns)
        # Rest support controls use only frozen confounds, with no emotional interpretation.
        try:
            rest = s2.build_censored_design(pd.read_csv(ROOT / row.rest_confounds_path, sep="\t"), policy)
        except (FileNotFoundError, ValueError) as exc:
            print(f"{pid} Rest control unavailable: {exc}")
            rest = None
        for emotion in EMOTIONS[:2]:
            primary = variants[("high", emotion, "W2")][0]
            n = int(np.clip(round(ess(primary)), 1, len(keep)))
            anchor = (len(keep)-n)//2
            window = np.zeros(len(keep))
            window[anchor:anchor+n] = 1
            # Time reversal matches the complete-grid distribution and smoothness.
            sensory = matrices["high"].brightness.to_numpy().clip(0)
            for name, w in [("C0_uniform", np.ones(len(keep))), ("C1_centered_window", window),
                            ("C2_circular_61TR", np.roll(primary, 61)),
                            ("C3_reversed_weights", primary[::-1]), ("C4_brightness", sensory)]:
                controls.append(dict(**info, emotion=emotion, control=name,
                                     candidate_ess=ess(w), retained_ess=ess(w[keep]),
                                     retained_fraction=w[keep].sum()/w.sum() if w.sum() else np.nan,
                                     roughness=np.sum(np.diff(w)**2)/max(w@w, EPS)))
            if rest is not None:
                controls.append(dict(**info, emotion=emotion, control="C5_rest_reversed_weights",
                                     candidate_ess=ess(primary), retained_ess=ess(primary[::-1][rest["usable"]]),
                                     retained_fraction=primary[::-1][rest["usable"]].sum()/primary.sum()
                                     if primary.sum() else np.nan,
                                     roughness=np.sum(np.diff(primary)**2)/max(primary@primary, EPS)))
        if number <= 8 or number % 25 == 0 or number == len(selected):
            print(f"{number}/{len(selected)} {pid} {sites[pid]} retained={keep.sum()} nuisance rank={q.shape[1]}")
    outputs = [pd.DataFrame(x) for x in (participants, supports, glms, timings, correlations, controls)]
    for name, frame in zip(("participant_accounting", "participant_temporal_support",
                            "glm_design_diagnostics", "timing_evidence", "nuisance_adjusted_correlations",
                            "temporal_controls"), outputs):
        save(name, frame)
    return outputs[:3]


def summarize(participants, support_df, glms, save):
    rows, joints, glm_rows = [], [], []
    scopes = {"development": participants, "rgb_common": participants[participants.rgb_common]}
    scopes.update({site: part for site, part in participants.groupby("site")})
    for scope, part in scopes.items():
        eligible_ids = set(part.participant_id)
        ss = support_df[support_df.participant_id.isin(eligible_ids)]
        gg = glms[glms.participant_id.isin(eligible_ids)]
        for keys, group in ss.groupby(["source", "emotion", "policy"]):
            counts = {f"ess_ge_{n}": int((group.ess >= n).sum()) for n in (20, 30, 40, 50)}
            counts.update({f"mass_ge_{n}": int((group.retained_mass >= n/100).sum()) for n in (50, 70, 80, 90)})
            common = dict(scope=scope, source=keys[0], emotion=keys[1], policy=keys[2],
                          n_cohort=len(part), n_accounted=len(group), n_supported=int(group.eligible.sum()), **counts)
            for metric in ("ess", "retained_mass", "lost_mass", "positive_frames", "episode_count",
                           "max_episode_share", "max_frame_share", "weighted_mean_fd"):
                rows.append(dict(**common, metric=metric, **describe(group[metric])))
        for (source, policy), pair in ss[ss.emotion.isin(EMOTIONS[:2])].groupby(["source", "policy"]):
            for ess_floor in (20, 30, 40, 50):
                for mass in (.5, .7, .8, .9):
                    passed = pair.assign(pass_=(pair.ess >= ess_floor) & (pair.retained_mass >= mass))
                    joint = passed.pivot(index="participant_id", columns="emotion", values="pass_")
                    joints.append(dict(scope=scope, source=source, policy=policy, ess_floor=ess_floor,
                                       mass_floor=mass, n_cohort=len(part), joint=int(joint.all(axis=1).sum())))
        for (source, name), group in gg.groupby(["source", "design"]):
            for metric in ("rank", "residual_df", "condition", "contrast_variance"):
                glm_rows.append(dict(scope=scope, source=source, design=name, metric=metric,
                                     n_cohort=len(part), n_diagnosed=len(group),
                                     numerical_pass=int(group.numerical_pass.sum()),
                                     contrast_estimable=int(group.contrast_estimable.sum()),
                                     **describe(group[metric])))
    save("cohort_support_summary", rows)
    save("joint_valence_thresholds", joints)
    save("cohort_glm_summary", glm_rows)
    return pd.DataFrame(rows), pd.DataFrame(glm_rows)


def figures(run, traces, variants, frames, support_df, glms, weights_table):
    plt.rcParams.update({"figure.dpi": 135, "axes.spines.top": False, "axes.spines.right": False})

    def finish(fig, name):
        fig.savefig(run / "plots" / f"{name}.png", bbox_inches="tight")
        plt.close(fig)

    raw, hrf = traces["high"]
    fig, axes = plt.subplots(4, 2, figsize=(13, 10), layout="constrained")
    for ax, emotion in zip(axes.flat, EMOTIONS):
        ax.step(GRID, raw[emotion], where="post", label="10 Hz")
        ax.step(GRID, traces["low"][0][emotion], where="post", alpha=.7, label="1.25 Hz")
        ax.plot(GRID, hrf[emotion], color="black", alpha=.55, label="Signed HRF")
        ax.set(title=emotion.capitalize(), xlabel="Nominal movie time (s)", ylabel="Intensity")
    axes.flat[0].legend()
    ax = axes.flat[-1]
    both = raw.positive.gt(0).astype(int) + 2*raw.negative.gt(0).astype(int)
    ax.step(GRID, both, where="post")
    ax.set(title="Broad-valence overlap", xlabel="Nominal movie time (s)",
           yticks=[0, 1, 2, 3], yticklabels=["Neither code", "Positive", "Negative", "Both"])
    finish(fig, "annotation_timelines")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for source, (signal, _) in traces.items():
        axes[0, 0].plot(EMOTIONS, (signal[EMOTIONS] > 0).sum()*DT, "o-", label=source)
        table = weights_table.query("source == @source and policy == 'W0'").set_index("emotion")
        axes[0, 1].plot(EMOTIONS, table.loc[EMOTIONS, "ess"], "o-", label=source)
    axes[0, 0].set(ylabel="Nonzero annotation duration (s)")
    axes[0, 1].set(ylabel="Raw Kish ESS (frames)")
    axes[0, 0].legend()
    axes[1, 0].plot(LAGS, SIGNED/DT, label="Signed")
    axes[1, 0].plot(LAGS, POSITIVE/DT, label="Nonnegative")
    axes[1, 0].set(xlabel="HRF lag (s)", ylabel="Kernel density (1/s)")
    axes[1, 0].legend()
    for emotion in EMOTIONS[:2]:
        tab = weights_table.query("source == 'high' and emotion == @emotion")
        tab = tab[~tab.policy.str.contains("offset")]
        axes[1, 1].plot(tab.policy, tab.max_frame_share, "o-", label=emotion)
    axes[1, 1].set(ylabel="Largest frame share of weight")
    axes[1, 1].legend()
    finish(fig, "annotation_support_and_hrf")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for ax, emotion in zip(axes[0], EMOTIONS[:2]):
        for name in ("W0", "W1_5s", "W2", "W3", "W4"):
            w = variants[("high", emotion, name)][0]
            ax.plot(frames, w / max(w.max(), EPS), label=name)
        ax.set(title=emotion.capitalize(), xlabel="Frame start (s)", ylabel="Weight / maximum")
    axes[0, 0].legend(ncol=3, fontsize=8)
    w = pd.DataFrame({e: variants[("high", e, "W2")][0] for e in EMOTIONS})
    for ax, values, title in [(axes[1, 0], w.corr(), "W2 correlation"),
                              (axes[1, 1], w.gt(0).astype(int).T @ w.gt(0).astype(int),
                               "W2 shared positive frames")]:
        im = ax.imshow(values, cmap="coolwarm" if title.endswith("correlation") else "viridis",
                       vmin=-1 if title.endswith("correlation") else 0,
                       vmax=1 if title.endswith("correlation") else len(frames))
        ax.set(xticks=range(7), yticks=range(7), yticklabels=EMOTIONS, title=title)
        ax.set_xticklabels(EMOTIONS, rotation=35, ha="right")
        fig.colorbar(im, ax=ax, shrink=.8)
    finish(fig, "weight_policies")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    for column, (label, data) in enumerate([("Raw", raw), ("Signed HRF", hrf)]):
        for row, cols in enumerate([EMOTIONS, SENSORY + SOCIAL]):
            correlation = data[EMOTIONS+list(dict.fromkeys(c for c in cols if c not in EMOTIONS))].corr()
            ax = axes[row, column]
            im = ax.imshow(correlation.loc[EMOTIONS, cols], cmap="coolwarm", vmin=-1, vmax=1)
            ax.set(xticks=range(len(cols)), yticks=range(7), yticklabels=EMOTIONS, title=label)
            ax.set_xticklabels(cols, rotation=35, ha="right")
            fig.colorbar(im, ax=ax, shrink=.8, label="Pearson r")
    finish(fig, "emotion_and_sensory_correlations")

    data = support_df.query("source == 'high' and policy == 'W2' and emotion in ['positive','negative']")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for row, (emotion, group) in enumerate(data.groupby("emotion")):
        for site, subset in group.groupby("site"):
            axes[row, 0].hist(subset.ess, alpha=.55, label=site)
            axes[row, 1].hist(subset.retained_mass, alpha=.55)
            axes[row, 2].scatter(subset.full_movie_mean_fd, subset.ess, s=8, alpha=.5)
        axes[row, 0].set(title=emotion.capitalize(), xlabel="Kish ESS (frames)", ylabel="Participants")
        axes[row, 1].set(xlabel="Fraction of candidate weight retained")
        axes[row, 2].set(xlabel="Candidate mean FD (mm)", ylabel="Kish ESS (frames)")
    axes[0, 0].legend(fontsize=8)
    finish(fig, "cohort_motion_and_support")

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    designs = glms.query("source == 'high'")
    names = list(DESIGNS)
    grouped = [designs[designs.design == n] for n in names]
    for ax, field, label in [(axes[0, 0], "condition", "Standardized condition number"),
                             (axes[0, 1], "rank", "Stimulus rank"),
                             (axes[0, 2], "residual_df", "Residual degrees of freedom")]:
        ax.boxplot([g[field].replace([np.inf, -np.inf], np.nan).dropna() for g in grouped])
        ax.set(xticks=range(1, len(names)+1), xticklabels=names, ylabel=label)
    for emotion, group in data.groupby("emotion"):
        thresholds = np.arange(20, 51)
        axes[1, 0].plot(thresholds, [(group.ess >= t).sum() for t in thresholds], label=emotion)
        g1 = designs.query("design == 'G1'")
        axes[1, 1].hist([json.loads(v)[emotion] for v in g1.energy_fraction],
                        alpha=.55, label=emotion)
    axes[1, 0].set(xlabel="Minimum Kish ESS", ylabel="Participants")
    axes[1, 1].set(xlabel="Fraction of emotional energy after nuisance projection", ylabel="Participants")
    axes[1, 0].legend()
    axes[1, 1].legend()
    broad = designs[designs.design.isin(["G1", "G5", "G7"])]
    axes[1, 2].bar(["G1", "G5", "G7"], broad.groupby("design").contrast_estimable.mean())
    axes[1, 2].set(ylabel="Fraction with estimable Negative − Positive", ylim=(0, 1.05))
    finish(fig, "eligibility_and_glm")


def protected_inputs(people, stage):
    files = [*FILES.values(), LICENSE, MANIFEST, SPLIT, RGB, TIMING, PRESENTATION, ISC,
             Path(s2.__file__), *s2.FROZEN, HERE / "phase_1.slurm", Path(__file__),
             CNN / "results/stage4_anatomical_regression_investigation_report.md",
             CNN / "results/stage4_regional_temporal_dynamics_investigation_report.md"]
    strong = {str(path): identity(path, True) for path in dict.fromkeys(files)}
    imaging = [Path(row[k]) for row in people.values() for k in ("movie", "rest", "mask")]
    imaging.extend(ROOT / path for col in ("movie_bold_path", "rest_bold_path", "movie_mask_path",
                                         "rest_mask_path", "movie_confounds_path", "rest_confounds_path")
                   for path in stage[col])

    def file_stat(path):
        try:
            return identity(path)
        except FileNotFoundError:
            return {"missing": True}

    state = {str(path): file_stat(path) for path in imaging}
    samples = {str(path): identity(path, True) for path in
               [Path(people[pid][field]) for pid in [min(people), max(people)]
                for field in ("movie", "rest", "mask")] if path.is_file()}
    return dict(sources=strong, files=state, map_checksum_sample=samples,
                permanent_emotion_directory=(ROOT / "processed/emotion_aware").exists())


def report(run, inventory, cohort, glm, summary, spent):
    weights = cohort.query("source == 'high' and policy == 'W2' and metric == 'ess'")
    designs = glm.query("source == 'high' and metric == 'rank'")
    wlines = ["| Scope | Emotion | Diagnosed / planned | Median ESS | 5th percentile ESS | Supported |",
              "|---|---|---:|---:|---:|---:|"]
    for r in weights.itertuples():
        wlines.append(f"| {r.scope} | {r.emotion} | {r.n_accounted}/{r.n_cohort} | "
                      f"{r.median:.1f} | {r.p05:.1f} | {r.n_supported} |")
    glines = ["| Scope | Design | Diagnosed / planned | Numerical pass | Contrast estimable |",
              "|---|---|---:|---:|---:|"]
    for r in designs.itertuples():
        glines.append(f"| {r.scope} | {r.design} | {r.n_diagnosed}/{r.n_cohort} | "
                      f"{r.numerical_pass} | {r.contrast_estimable} |")
    source_lines = [f"- `{x['path']}`, {x['size']:,} bytes, SHA-256 `{x['sha256']}`"
                    for x in inventory]
    links = [f"- [{p.stem}]({p.relative_to(run)})" for d in ("tables", "plots") for p in sorted((run/d).iterdir())]
    support_summary = summary["primary_support"]
    run.joinpath("report.md").write_text(f"""# The Present emotion annotation feasibility

## Executive summary

**{summary['scientific_readiness']}**. The {summary['mode']} accounted for {summary['n_accounted']} of
{summary['n_planned']} planned participants, with {summary['n_missing']} lacking usable scan inputs.
The provisional primary annotation is the finer 10 Hz series. All estimates use conditional nominal
alignment. At the descriptive W2 threshold, {support_summary['positive']} participants qualify for
Positive, {support_summary['negative']} for Negative, and {summary['joint_support']} for both.
GLM feasibility is numerical and stimulus-level. Temporal autocorrelation and episode concentration
limit interpretation of both weighted support and GLM estimates.

## Objective and scope

This investigation tests whether annotated emotional context has sufficient timing, motion-retained
support and design estimability to justify later representation validation. The frozen development
manifest defines 449 participants (266 RU, 183 CBIC). The earlier RGB archive defines the original
427-person sensitivity subset. Stage 2 supplies the frozen censor mask and nuisance projection.
The existing Rest and Movie PSC-SD maps and shared masks remain in place. Their 3D values cannot recover
temporal residuals. This job uses scan metadata and confounds, with zero 4D payload reads,
phenotype-value reads, predictive fits or emotion image writes.

## Provenance and annotation columns

User-supplied original EmoCodes files are attributed to Camacho and colleagues under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the
[EmoCodes repository](https://emocodes.org/datasets/),
[public distribution](https://wustl.app.box.com/v/emocodespublicdata/folder/165162908841),
[coding methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC9383008/),
[HBN activation analysis](https://doi.org/10.1038/s41593-023-01358-9) and
[HBN social-anxiety analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC12035772/).
The inventory records local content identities. An independent publisher checksum was unavailable.

{chr(10).join(source_lines)}

Both tables contain elapsed seconds, broad Positive and Negative valence codes and specific Happy,
Anger, Excited, Fear and Sad. The published notebook constructs character valence weighted by coded
intensity and tallies specific facial, bodily and verbal cues, with additional intensity-weighted
variants. Exact exported per-column calibration is unverified. Context fields describe closeups,
visible bodies and faces, number of characters, speaking, whole written words and, at 10 Hz, letter
presence. Sensory fields include brightness, saliency fraction, sharpness, vibrance, loudness, tempo
and motion. LowLevelChange occurs only in the lower-frequency file. The notebook computes a composite
mean gradient of low-level features. Auditory loudness corresponds to amplitude/RMS in published code.
Motion computation and scaling differ across export grids and require source-specific interpretation.
Exact header order, storage dtypes, missingness, ranges and quantiles are in the inventory and summary.

The lower file has {inventory[0]['rows']} observations at {inventory[0]['median_interval']} s
({inventory[0]['hz']} Hz), from {inventory[0]['start']} to {inventory[0]['end']} s.
The high file has {inventory[1]['rows']} observations at {inventory[1]['median_interval']} s,
from {inventory[1]['start']} to {inventory[1]['end']} s. The
[pinned processing notebook]({CODE}/0_process_videos/Process_Codes.ipynb) separately bins annotations at
800 and 100 ms, with within-stream rounding and source aggregation. The resolution comparison tests
left-edge sampling, 800 ms averaging where all source bins exist, and HRF trace similarity. These
operations cannot establish an exact inverse of separate character/rater rounding and feature extraction.

## Timing and hemodynamics

EmoCodes and the published HBN code identify The Present. The frozen ISC receipt links each admitted
participant to MovieOn 0 s, MovieOff 200 s, a 250-volume acquisition at TR 0.8 s and matching raw/derivative
task/acquisition labels. The official keyed presentation source references `the_present.mp4` and schedules
a 203.2-s movie routine. The [HBN MRI protocol page](https://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/MRI_Protocol.html)
lists a 3:21 clip. The published annotation notebook produces timelines extending past 202 s.
This supports a longer nominal presentation timeline and a 200-s scan/event window.
Terminal content, encoding identity and participant-specific playback triggers or dropped frames remain
unverified. The nominal analysis starts at original index 3 and ends at 249 inclusive (2.4–199.2 s).
The common annotation time domain is [0, 200) s. The terminal difference cannot affect causal convolution
sampled at or before 199.2 s. No offset is fitted. W2 sensitivity samples nominal offsets ±0.4 and ±0.8 s.

The activation paper specifies a double-gamma response with 5-s peak and 12-s undershoot parameters.
The [archived GLM consumes prebuilt regressors]({CODE}/1_activation/regressors/movieTP_general.csv),
and the [first-level code]({CODE}/1_activation/firstlevelactivation.py) scales the supplied design.
The builder, library/version, temporal registration, exact dispersion, ratio, normalization, filtering and
derivatives used to build the archived columns are unverified. Both pinned published designs contain 250 rows. In a comparison assuming row zero at 0 s and 0.8 s
spacing, the reference signed Positive and Negative correlations with the published broad design
were 0.940 and 0.856 at 10 Hz and 0.935 and 0.879 at 1.25 Hz. This check used the published general
CSV with SHA-256 `37f909de05be36d3ec399dd20b53463be50e45da00e3ad43c70a48a37350c3a6`.
The traces differ numerically. The assumed row-to-time convention and exact HRF reproduction remain
unverified. The 10 Hz source offers finer timing and slightly higher Positive agreement, while the
lower-rate source has higher Negative agreement in this check.

The reference signed kernel is Gamma(shape 6, scale 1 s) minus Gamma(shape 13, scale 1 s)/6,
sampled every 0.1 s on [0, 32] s and normalized to unit discrete sum. The component modes are 5 and
12 s. W2 clips the kernel itself at zero and normalizes again to unit mass. Both use causal,
zero-initialized linear convolution on the uncensored grid at 10 Hz. Native samples represent
left-closed, right-open bins, held at their source value. Regressors are sampled at original frame
starts. This implementation uses no temporal derivative or additional filter.

## Emotional intervals, overlap and weights

Emotional intervals are maximal contiguous nonzero source bins in [0, 200), and their durations
are sums of bin widths. Annotation mass has intensity-second units. The absence of both broad codes leaves emotional neutrality undetermined. See the interval table and overlap table for exact durations and timing.
W0 uses raw frame-start weights. W1 delays the zero-extended held source by 5 s, with 4- and 6-s
sensitivities, on the sub-TR grid. W2 uses positive kernel convolution. W3 clips the signed convolution
output. W4 selects every nonzero bin after the 5-s delay. Multiple emotions may overlap. For W3/W4,
actual weights are allocated across episodes using isolated positive contribution proportions.
The diagnostics report maximum frame and episode concentration, retained mass and Kish ESS
(square of the sum of weights divided by the sum of squared weights), with zero mass assigned ESS zero.
Kish ESS measures concentration and ignores autocorrelation.

## Motion support and proposed eligibility

Stage 2 excludes FD strictly greater than 0.5 mm and in-window nonsteady frames. It constructs 24
motion terms, five aCompCor terms, intercept and a trend indexed on the original grid, with
constant nuisance terms dropped before SVD. The scan-level mask and rank are checked against
the frozen expectations. Emotional weights are restricted to retained original indices only after alignment
and convolution. All frozen cohort members remain in the accounting. The support table gives explicit
failure reasons. The table below uses ESS ≥30, weight retained ≥80%, at least three contributing
episodes and maximum episode share ≤50%. These are outcome-independent descriptive thresholds
chosen to expose low-count and highly concentrated estimates. Tables also provide individual and
joint ESS and retention threshold sensitivities.

{chr(10).join(wlines)}

## GLM and audiovisual controls

G1 includes broad valence. G2 includes Happy, Anger and Excited. G3 adds Fear and Sad. G4 has
brightness, loudness and motion. G5 and G6 add that minimal block to G1/G2. G7 adds character
count, faces, spoken words and written words to G5 as a distinct contextual sensitivity.
Raw/stimulus-HRF Pearson and Spearman diagnostics and participant-specific post-nuisance
diagnostics quantify redundancy. A prespecified minimal brightness, loudness and motion block
separates basic sensory structure from social context and should have an audiovisual-only comparison.
Social context may carry the process of interest, so test G7 as a sensitivity.

Signed predictors are centered and divided by their complete candidate-grid SD within source.
The Stage 2 nuisance basis projects the retained design as X − QQᵀX. A future
Frisch–Waugh–Lovell fit would apply the same projection to BOLD and regressors. The
Negative − Positive contrast compares coefficients per one candidate-grid SD and is assessed by
its projection onto the estimable parameter subspace. Relative variance is cᵀ(XᵀX)⁺c after
nuisance projection. The descriptive numerical pass requires full stimulus rank, unit-norm column
condition number ≤30 and residual df ≥30. VIFs and retained predictor energies are in the table.
Numerical estimability does not establish temporal reliability.

{chr(10).join(glines)}

## Temporal controls

C0 gives equal weights over all retained movie frames and uses comparable RMS. C1 applies a
centered rectangular window of length equal to rounded complete-grid W2 ESS as an outcome-independent
duration benchmark. C2 rotates W2 by 61 frames for a diagnostic with artificial wraparound. C3 reverses
W2 on the candidate grid, preserving uncensored weight distribution, episode lengths and squared
first-difference roughness. Reversal can overlap the original episodes and should be audited before
use as a matched comparator. C4 uses the positive part of HRF-convolved brightness as a sensory
weight. C5 applies reversed W2 mathematics to retained original Rest indices as a support-only
control. Participant-specific censoring can disrupt matching, so the control table reports retained ESS,
mass fraction and full-grid roughness. Use C0, C1, C3 and C4 as bounded primary comparisons
if Phase 2 is approved, with C5 for Rest comparisons and C2 as a sensitivity.

## Representation decisions

Use W2 as the physiologically motivated nonnegative reference. W1/W3 check modeling dependence.
RMS is sqrt(Σwr²/Σw). Centered weighted SD is sqrt(Σw(r−μw)²/Σw), where μw=Σwr/Σw.
The squared RMS includes the squared local mean. Emotion-weighted subsets do not inherit the
original full-run degrees-of-freedom adjustment. Signed/absolute Negative-minus-Positive feature
contrasts require support in both contexts. For changes from Rest, compute a comparable PSC residual
RMS in Rest, plus a support-matched Rest sensitivity. Preserve the existing D4 convention of taking
the absolute Rest-to-Movie difference after anatomical aggregation.

The externalizing hypothesis combines original Movie PSC-SD with separately constructed Positive
and Negative weighted RMS. At 63 regions and mean/RMS summaries that is 126 features each,
378 in combination if both emotion channels qualify. The original Movie PSC-SD reference R² values
were 0.02839 (449) and 0.03536 (427). The internalizing hypothesis combines the existing absolute
regional Rest-to-Movie PSC-SD change with comparable Positive/Negative context-minus-Rest regional
RMS changes. The original D4 R² values were 0.00592 and 0.01159. If Negative support is limited,
assess the Positive-only addition before considering a three-channel input. Preserve every original
input and construct any future approved channels separately with frozen Stage 2 residuals.
Specific-emotion support counts are in the table. The provisional W2 decision requires ≥80% of
diagnosed and planned participants at the stated threshold for promotion, and sparse categories
should be deferred. Recommended candidates under this rule are
{', '.join(summary['supported_emotions']) or 'none'}. Timing verification and scientific review
remain prerequisites for production.

## Execution, integrity and limitations

Execution completed in {spent:.2f} seconds before report writing.
Participant processing took {summary['participant_processing_seconds']:.2f} seconds. The conservative
full-run time estimate at this stage was {summary['projected_full_seconds']:.2f} seconds. Peak RSS at summary generation
was {summary['peak_rss_mib']:.1f} MiB. One CPU core, 4 GiB requested memory and a 20-minute time
limit were used. No GPU was requested or used. Scheduler allocation and elapsed time can be
verified with sacct. The input snapshot covers metadata, original file identities across the frozen
development cohort and bounded map SHA-256 checks. It remained unchanged. The output structure
contains diagnostic tables and figures. Remaining scientific limitations include unresolved exact
playback alignment, cross-export feature calibration, unverified published HRF details and potential
temporal dependence across samples or episodes. Phase 2 was neither implemented nor launched.

## Artifacts

{chr(10).join(links)}
""")


def main():
    start = time.monotonic()
    job_id = os.environ.get("SLURM_JOB_ID", "")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", EXPERIMENT) and
            re.fullmatch(r"[0-9]+", job_id), "Valid experiment and numerical Slurm job ID required")
    run = HERE / "results" / EXPERIMENT / job_id
    print(datetime.now(timezone.utc).isoformat(), EXPERIMENT, job_id,
          os.environ.get("SLURM_JOB_NAME"), "N_SUBJECTS", LIMIT, "output", run)
    completion = dict(computational_status="FAILED", engineering_status="UNVERIFIED",
                      full_cohort_accounting="UNVERIFIED", protected_artifacts="UNVERIFIED",
                      alignment="UNVERIFIED", hrf_reproduction="UNVERIFIED",
                      positive_feasibility="UNVERIFIED", negative_feasibility="UNVERIFIED",
                      glm_feasibility="UNVERIFIED", scientific_readiness="UNVERIFIED")
    try:
        require((run / "log.txt").is_file(), "Use the Slurm wrapper to initialize logging")
        (run / "tables").mkdir()
        (run / "plots").mkdir()

        def save(name, values):
            pd.DataFrame(values).to_csv(run / "tables" / f"{name}.tsv", sep="\t", index=False)

        require("Attribution-NonCommercial 4.0" in LICENSE.read_text(), "Unexpected annotation license")
        policy = s2.load_policy()
        window = policy["selected_window"]
        indices = np.arange(window["start_index_inclusive"], window["stop_index_exclusive"])
        require(np.array_equal(indices, np.arange(3, 250)) and window["tr_seconds"] == TR,
                "Frozen temporal policy differs")
        frames = indices * TR
        timing = load(TIMING)
        require(load(ISC)["timing"]["conclusion"] == timing["conclusion"] and
                s2.sha256_file(PRESENTATION) == timing["presentation_src_sha256"],
                "Frozen timing metadata does not match presentation evidence")
        require(s2.sha256_file(Path(s2.__file__)) ==
                "9a0c72c548c2f8a4a0ca8e658d84c08814db36152feb2dd36833d7e728346e61",
                "Frozen Stage 2 source changed")
        people, sites, common, stage, selected = select_cohort()
        print("Recording protected source and imaging identities")
        protected = protected_inputs(people, stage)
        require(not protected["permanent_emotion_directory"], "Unexpected permanent emotion directory")
        require(all(not protected["files"][row[field]].get("missing")
                    for row in people.values() for field in ("movie", "rest", "mask")),
                "Original PSC-SD inputs are missing")
        analysis_code = {path: protected["sources"][path]["sha256"]
                         for path in (str(Path(__file__)), str(HERE / "phase_1.slurm"))}
        cohort_identity = hashlib.sha256(("\n".join(sorted(people)) + "\n").encode()).hexdigest()
        if LIMIT == "ALL":
            pilot_id = os.environ.get("PILOT_JOB_ID", "")
            require(re.fullmatch(r"[0-9]+", pilot_id), "Full cohort requires a successful pilot receipt")
            pilot = load(run.parent / pilot_id / "completion.json")
            require(pilot["engineering_status"] == "PASS" and pilot["computational_status"] == "PASS"
                    and pilot["mode"] == "pilot" and pilot["cohort_sha256"] == cohort_identity
                    and pilot["analysis_code"] == analysis_code
                    and pilot["input_hashes"] == {p: meta["sha256"] for p, meta in protected["sources"].items()},
                    "Pilot receipt or inputs differ")
        configuration = dict(job_id=job_id, job_name=os.environ.get("SLURM_JOB_NAME"),
                             experiment=EXPERIMENT, node=socket.gethostname(), python=sys.executable,
                             versions={p: version(p) for p in ["pandas", "numpy", "scipy", "matplotlib", "nibabel"]},
                             n_subjects=LIMIT, pilot_job_id=os.environ.get("PILOT_JOB_ID"),
                             participants=selected, n_primary=449, n_rgb_common=427, cohort_sha256=cohort_identity,
                             rgb_common_sha256=hashlib.sha256(("\n".join(sorted(common)) + "\n").encode()).hexdigest(),
                             allocated_cpu=1, allocation_ceiling_core_hours=5, job_time_limit_minutes=20,
                             gpu_count=0, stage2_window=window, stage2_motion=policy["motion_detection"],
                             stage2_nuisance=policy["nuisance_model"], designs=DESIGNS,
                             hrf=dict(step_seconds=DT, duration_seconds=32, shapes=[6,13], scale_seconds=1,
                                      undershoot_multiplier=1/6, normalization="unit discrete sum"),
                             support_thresholds=dict(ess=30, retained_mass=.8, episodes=3,
                                                     maximum_episode_share=.5),
                             design_thresholds=dict(condition=30, residual_df=30, svd_atol=EPS),
                             protected=protected)
        write_json(run / "config.json", configuration)
        print("Configuration", {k:v for k,v in configuration.items() if k != "protected"})
        print("Source identities", protected["sources"])
        print("Alignment nominal frame-start, published HRF reference approximation")
        synthetic_checks()
        matrices, traces, variants, inventory, weight_rows = audit_annotations(frames, save)
        processing_started = time.monotonic()
        participants, supports, glms = inspect_participants(selected, stage, sites, common,
                                                          timing["participants"], policy, indices,
                                                          matrices, variants, save)
        processing_elapsed = time.monotonic() - processing_started
        accounted = int((participants.status == "ACCOUNTED").sum())
        require(len(participants) == participants.participant_id.nunique() == len(selected),
                "Incomplete participant accounting")
        require(accounted > 0 and len(supports) == accounted*len(variants) and
                len(glms) == accounted*len(FILES)*len(DESIGNS), "Incomplete analysis diagnostics")
        if LIMIT != "ALL":
            require(accounted == len(selected) and len(set(participants.site)) == 2,
                    "Pilot inputs incomplete")
        cohorts, glm = summarize(participants, supports, glms, save)
        figures(run, traces, variants, frames, supports, glms, pd.DataFrame(weight_rows))
        require(protected_inputs(people, stage) == protected, "Protected artifact identity changed")
        primary = supports.query("source == 'high' and policy == 'W2'")
        counts = {e: int(primary.loc[primary.emotion == e, "eligible"].sum()) for e in EMOTIONS}
        supported = [emotion for emotion, count in counts.items() if count >= .8*len(selected)]
        paired = primary[primary.emotion.isin(EMOTIONS[:2])].pivot(
            index="participant_id", columns="emotion", values="eligible")
        numerical = glms.query("source == 'high'").groupby("design").numerical_pass.sum().astype(int).to_dict()
        mode = "full" if LIMIT == "ALL" else "pilot"
        disposition = ("CONDITIONALLY_READY_FOR_PHASE_2" if "positive" in supported
                       else "NOT_READY_FOR_PHASE_2") if mode == "full" else "PILOT_ONLY"
        elapsed = time.monotonic()-start
        summary = dict(mode=mode, n_planned=len(selected), n_accounted=accounted,
                       n_missing=len(selected)-accounted, rgb_common_in_run=int(participants.rgb_common.sum()),
                       primary_support=counts, supported_emotions=supported, joint_support=int(paired.all(axis=1).sum()),
                       numerical_design_pass=numerical, scientific_readiness=disposition,
                       peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                       runtime_seconds=elapsed, participant_processing_seconds=processing_elapsed,
                       projected_full_seconds=(elapsed-processing_elapsed) +
                       2*processing_elapsed*449/max(accounted, 1) if mode == "pilot" else elapsed,
                       gpus=0)
        write_json(run / "summary.json", summary)
        print("Summary", summary)
        # The requested 20 minutes is the enforced allocation cap per job.
        # Keep fixed cost once and double extrapolated participant work for analysis and output growth.
        if mode == "pilot":
            require(summary["projected_full_seconds"] < 1200, "Projected full runtime exceeds requested walltime")
        report(run, inventory, cohorts, glm, summary, elapsed)
        outputs = [*run.glob("tables/*.tsv"), *run.glob("plots/*.png"), run/"report.md",
                   run/"summary.json", run/"config.json", run/"log.txt"]
        require(len(outputs) >= 29 and all(p.stat().st_size for p in outputs), "Missing Phase 1 outputs")
        completion.update(computational_status="PASS", engineering_status="PASS",
                          full_cohort_accounting="PASS" if mode == "full" else "PILOT_ONLY",
                          mode=mode, n_planned=len(selected), n_accounted=accounted,
                          alignment="QUALIFIED_NOMINAL", hrf_reproduction="REFERENCE_APPROXIMATION",
                          positive_feasibility="SUPPORTED" if "positive" in supported else "LIMITED",
                          negative_feasibility="SUPPORTED" if "negative" in supported else "LIMITED",
                          glm_feasibility=numerical, scientific_readiness=disposition,
                          protected_artifacts="PASS_BOUNDED_CHECK", analysis_code=analysis_code,
                          input_hashes={p: meta["sha256"] for p, meta in protected["sources"].items()},
                          cohort_sha256=cohort_identity, report_sha256=s2.sha256_file(run/"report.md"))
        write_json(run / "completion.json", completion)
        print("PASS", run / "completion.json")
    except BaseException as exc:
        completion["error"] = str(exc)
        write_json(run / "completion.json", completion)
        raise


if __name__ == "__main__":
    main()

# Engineering pilot (run this block in Bash on Fir).
# ROOT=/scratch/taosif/HBN_FMRI
# EXP=annotation_feasibility_v01
# PILOT_JOB_ID=$(sbatch --parsable --account=def-cevacu_cpu --partition=cpubase_bycore_b2 --job-name=emotion_phase1_pilot --export=ALL,ROOT="$ROOT",EXPERIMENT_NAME="$EXP",N_SUBJECTS=8 "$ROOT/scripts/preprocessing/stage_3/emotion_aware/validation/phase_1.slurm")
#
# Full cohort (same shell, requires a successful pilot and its matching receipt).
# sbatch --parsable --account=def-cevacu_cpu --partition=cpubase_bycore_b2 --job-name=emotion_phase1_full --dependency="afterok:${PILOT_JOB_ID%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROOT="$ROOT",EXPERIMENT_NAME="$EXP",N_SUBJECTS=ALL,PILOT_JOB_ID="${PILOT_JOB_ID%%;*}" "$ROOT/scripts/preprocessing/stage_3/emotion_aware/validation/phase_1.slurm"
