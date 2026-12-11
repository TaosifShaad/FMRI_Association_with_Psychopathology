"""Align The Present stimulus annotations and compute production W2 weights."""

import json

import numpy as np
import pandas as pd
from scipy.stats import gamma

EMOTIONS = ("positive", "negative", "happy", "anger", "excited")
ANNOTATED_EMOTIONS = (*EMOTIONS, "fear", "sad")
VALENCE = EMOTIONS[:2]
INDICES = np.arange(3, 250)
FRAMES = INDICES * .8
END, DT = 200., .1
GRID = np.arange(2000) * DT
LAGS = np.arange(321) * DT
SIGNED = gamma.pdf(LAGS, 6) - gamma.pdf(LAGS, 13) / 6
SIGNED /= SIGNED.sum()
POSITIVE = np.maximum(SIGNED, 0)
POSITIVE /= POSITIVE.sum()
SUPPORT_CRITERIA = dict(ess=30, mass=.8, episodes=3, maximum_episode_share=.5)
SPLIT_ESS = 12


def hold(times, values, query):
    """Sample the left-closed annotation bins, with zero outside the stimulus."""
    indices = np.searchsorted(np.round(times, 9), np.round(query, 9), side="right") - 1
    return np.where((indices >= 0) & (query < END), values[np.maximum(indices, 0)], 0.)


def convolve(values, kernel):
    """Convolve causally on the original timeline before any frame censoring."""
    return np.convolve(values, kernel)[:len(values)]


def intervals(values):
    changes = np.diff(np.r_[False, values > 0, False].astype(int))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def load_annotation_grid(path):
    """Read an external EmoCodes CSV and sample the original 0.1-second grid."""
    raw = pd.read_csv(path).rename(columns=str.lower)
    columns = ["seconds", *ANNOTATED_EMOTIONS, "brightness"]
    if not raw.columns.is_unique:
        raise ValueError("Duplicate annotation columns")
    table = raw[columns].to_numpy(dtype=float)
    times = table[:, 0]
    steps = np.diff(times)
    if (not np.isfinite(table).all() or len(times) < 2 or times[0] != 0 or times[-1] < END
            or not np.all(steps > 0) or not np.allclose(steps, np.round(np.median(steps), 8))
            or np.any(table[:, 1:-1] < 0)):
        raise ValueError("Invalid or incomplete stimulus annotation timeline")
    return {name: hold(times, values, GRID) for name, values in zip(columns[1:], table[:, 1:].T)}


def annotations(low_path, high_path):
    """Return candidate W2 traces, high-rate offsets, episode weights and brightness control."""
    sources, offsets, episodes = {}, {}, {}
    for source, path in (("low", low_path), ("high", high_path)):
        aligned = load_annotation_grid(path)
        sources[source] = {}
        for emotion in ANNOTATED_EMOTIONS:
            values = aligned[emotion]
            full = convolve(values, POSITIVE)
            primary = hold(GRID, full, FRAMES)
            sources[source][emotion] = primary
            if source != "high" or emotion not in EMOTIONS:
                continue
            parts = []
            for start, stop in intervals(values):
                isolated = np.zeros_like(values)
                isolated[start:stop] = values[start:stop]
                parts.append(hold(GRID, convolve(isolated, POSITIVE), FRAMES))
            episodes[emotion] = np.asarray(parts).reshape(-1, len(FRAMES))
            if not np.allclose(episodes[emotion].sum(axis=0), primary, atol=1e-13):
                raise ValueError(f"Episode attribution does not sum to W2: {emotion}")
            if emotion in VALENCE:
                offsets[emotion] = {shift: hold(GRID, full, FRAMES + shift) for shift in (-.8, .8)}
    brightness = hold(GRID, convolve(aligned["brightness"], SIGNED), FRAMES).clip(0)
    return sources, offsets, episodes, brightness


def ess(weights):
    square = weights @ weights
    return float(weights.sum() ** 2 / square) if square else 0.


def support(weights, parts, keep, fd=None):
    """Apply the production emotional support gates after participant censoring."""
    selected = weights[keep]
    mass, full = selected.sum(), weights.sum()
    episodes = parts[:, keep].sum(axis=1)
    shares = episodes / mass if mass else episodes
    effective_frames = ess(selected)
    result = {
        "candidate": len(weights), "retained": int(keep.sum()),
        "positive_frames": int((selected > 0).sum()), "original_mass": full,
        "mass": mass, "retained_mass": mass / full if full else np.nan,
        "lost_mass": full - mass, "ess": effective_frames,
        "minimum": selected.min() if len(selected) else np.nan,
        "maximum": selected.max() if len(selected) else np.nan,
        "max_frame_share": selected.max() / mass if mass else np.nan,
        "concentration": 1 / effective_frames if mass else np.nan,
        "episode_count": int((episodes > 1e-10).sum()),
        "max_episode_share": shares.max() if len(shares) and mass else np.nan,
        "episode_shares": json.dumps(shares.tolist()),
    }
    reasons = []
    if effective_frames < SUPPORT_CRITERIA["ess"]:
        reasons.append("ESS_LT_30")
    if not full or mass / full < SUPPORT_CRITERIA["mass"]:
        reasons.append("RETAINED_MASS_LT_80_PERCENT")
    if result["episode_count"] < SUPPORT_CRITERIA["episodes"]:
        reasons.append("FEWER_THAN_3_EPISODES")
    if mass and result["max_episode_share"] > SUPPORT_CRITERIA["maximum_episode_share"]:
        reasons.append("DOMINANT_EPISODE_GT_50_PERCENT")
    result.update(eligible=not reasons, reason=",".join(reasons) if reasons else "SUPPORTED")
    if fd is not None:
        valid = np.isfinite(fd) & keep
        active = fd[valid & (weights > 0)]
        result.update(full_movie_mean_fd=np.nanmean(fd), retained_mean_fd=np.mean(fd[valid]),
                      active_mean_fd=active.mean() if len(active) else np.nan,
                      weighted_mean_fd=np.average(fd[valid], weights=weights[valid])
                      if weights[valid].sum() else np.nan)
    return result
