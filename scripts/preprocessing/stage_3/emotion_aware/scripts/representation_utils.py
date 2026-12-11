"""Buffered Stage 2 preprocessing and production regional representation utilities."""

from types import FunctionType, SimpleNamespace

import nibabel as nib
import numpy as np

from scripts.preprocessing.stage_2.scripts import stage_2 as s2


class CachedCandidateWindow:
    """Read the Stage 2 candidate window once, with its original float32 dtype."""

    def __init__(self, proxy, start=3, stop=250):
        self.proxy = proxy
        self.shape, self.dtype, self.ndim = proxy.shape, proxy.dtype, proxy.ndim
        self.bounds = slice(start, stop)
        self.window = None

    def __getitem__(self, index):
        if not isinstance(index, tuple) or not index or index[-1] != self.bounds:
            return self.proxy[index]
        if self.window is None:
            self.window = np.asarray(self.proxy[..., self.bounds], dtype=np.float32)
        return self.window[index[:-1] + (slice(None),)]


def load_buffered_pair(participant, policy):
    """Run the unchanged Stage 2 algorithm with a per-call BOLD image loader."""
    suffix = policy["input_suffixes"]["bold"]
    window = policy["selected_window"]

    def load_image(path):
        image = nib.load(path)
        if str(path).endswith(suffix):
            image._dataobj = CachedCandidateWindow(
                image.dataobj, window["start_index_inclusive"], window["stop_index_exclusive"])
        return image

    # Stage 2 has no loader argument. Bind its function in a private namespace
    # to avoid temporarily replacing the shared Stage 2 module's nibabel binding.
    original = s2.preprocess_participant
    namespace = {**original.__globals__, "nib": SimpleNamespace(load=load_image)}
    preprocess = FunctionType(original.__code__, namespace, original.__name__)
    return preprocess(participant, config=policy)


def matrix_weights(weights):
    """Normalize each retained-frame weight row for weighted RMS."""
    total = weights.sum(axis=1)
    if not (np.isfinite(weights).all() and (weights >= 0).all() and (total > 0).all()):
        raise ValueError("An RMS estimator has missing, negative or zero-mass weights")
    return weights / total[:, None]


def weighted_rms(residuals, normalized_weights):
    """Compute float64 RMS for each weight row and residual-block voxel."""
    second_moment = normalized_weights @ np.square(residuals, dtype=np.float64)
    if not np.isfinite(second_moment).all() or np.any(second_moment < 0):
        raise ValueError("Invalid weighted residual second moments")
    return np.sqrt(second_moment)


def parcel_indices(parcels, mask):
    """Restrict flattened atlas indices to the shared mask in atlas order."""
    flat = mask.ravel()
    return [parcel[flat[parcel]] for parcel in parcels]


def features(grid, parcels):
    """Return voxel count, spatial mean and RMS per emotion production parcel."""
    flat = grid.ravel()
    output = []
    for indices in parcels:
        values = flat[indices].astype(np.float64)
        output.append([len(values), float(values.mean()), float(np.sqrt(np.mean(values * values)))]
                      if len(values) else [0, None, None])
    return output


def parcels_for_mask(voxels, atlas_masks):
    """Map the atlas to compact connectivity voxel positions."""
    parcels = []
    for region in atlas_masks:
        support = np.flatnonzero(region)
        shared = np.intersect1d(voxels, support, assume_unique=True)
        parcels.append((np.searchsorted(voxels, shared), len(support)))
    return parcels


def regional(values, parcels, common):
    """Summarize connectivity parcels with the production count and coverage gates."""
    rows = []
    for indices, total in parcels:
        selected = indices[common[indices]]
        count = len(selected)
        data = values[selected].astype(float)
        supported = count >= 10 and 2 * count >= total
        rows.append(dict(valid_voxels=count, original_voxels=total, coverage=count / total,
                         mean=float(data.mean()) if supported else None,
                         rms=float(np.sqrt(np.mean(data**2))) if supported else None))
    return rows


def regional_pair(rest, movie, parcels):
    common = np.isfinite(rest) & np.isfinite(movie)
    return regional(rest, parcels, common), regional(movie, parcels, common)
