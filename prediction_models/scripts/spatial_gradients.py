"""Extract S3 parcel gradients from an authorized local PSC-SD pair."""

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def gradient_support(valid):
    """Centers whose six axial neighbors are all valid; array edges are never centers."""
    e = np.zeros(valid.shape, bool)
    c = (slice(1, -1),) * 3
    e[c] = valid[c]
    for ax in range(3):
        for s in (slice(2, None), slice(None, -2)):
            sl = list(c)
            sl[ax] = s
            e[c] &= valid[tuple(sl)]
    return e


def gradient_magnitude(image, support, spacing):
    out = np.full(image.shape, np.nan)
    c = (slice(1, -1),) * 3
    total = np.zeros(tuple(n - 2 for n in image.shape))
    for ax in range(3):
        hi, lo = list(c), list(c)
        hi[ax], lo[ax] = slice(2, None), slice(None, -2)
        total += ((image[tuple(hi)] - image[tuple(lo)]) / (2 * spacing[ax])) ** 2
    out[c] = np.sqrt(total)
    out[~support] = np.nan  # Values that touched background are discarded, never used.
    return out


def parcel_gradients(rest, movie, mask, atlas, spacing):
    """Use common axial-neighbor support and the original parcel coverage gates."""
    images = [im.astype(np.float64) for im in (rest, movie)]
    support = gradient_support(mask & np.isfinite(images[0]) & np.isfinite(images[1])).ravel()
    magnitudes = [gradient_magnitude(im, support.reshape(mask.shape), spacing).ravel() for im in images]
    output = []
    for region in atlas:
        size = int(region.sum())
        selected = region & support
        count = int(selected.sum())
        for condition, magnitude in zip(("rest", "movie"), magnitudes, strict=True):
            if count >= 10 and count >= .5 * size:
                values = magnitude[selected]
                output.append((condition, count, float(values.mean()), float(np.sqrt(np.mean(values * values)))))
            else:
                output.append((condition, 0, "", ""))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participant", required=True)
    for name in ("rest", "movie", "mask", "atlas", "atlas-plan"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.atlas_plan.read_text())
    atlas = np.load(args.atlas, allow_pickle=False, mmap_mode="r")
    affine = plan["affine"]
    shape = (91, 109, 91)
    labels = plan["atlas_labels"]
    if atlas.dtype != bool or atlas.shape != (63, int(np.prod(shape))) or len(set(labels)) != 63:
        raise ValueError("Unexpected ordered atlas masks")
    import hashlib
    with args.atlas.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != plan["atlas_sha256"]:
            raise ValueError("Atlas identity mismatch")
    volumes = [nib.load(path) for path in (args.rest, args.movie, args.mask)]
    if any(vol.shape != shape or not np.array_equal(vol.affine, affine)
           or not np.allclose(vol.header.get_zooms(), (2.,)*3) for vol in volumes):
        raise ValueError("Unexpected PSC-SD/atlas geometry")
    if any(vol.get_data_dtype() != np.float32 for vol in volumes[:2]):
        raise ValueError("Expected float32 PSC-SD maps")
    rest, movie, mask_raw = [np.asarray(vol.dataobj) for vol in volumes]
    if not np.isin(mask_raw, [0, 1]).all():
        raise ValueError("Invalid shared mask")
    mask = mask_raw.astype(bool)
    if any(not np.isfinite(im).all() or (im[mask] <= 0).any() or (im[~mask] != 0).any()
           for im in (rest, movie)):
        raise ValueError("Invalid PSC-SD values")
    rows = parcel_gradients(rest, movie, mask, atlas, volumes[0].header.get_zooms())
    import sys
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(["participant_id", "representation", "parcel_index", "parcel",
                     "voxel_count", "gradient_mean", "gradient_rms"])
    for i, (condition, count, mean, rms) in enumerate(rows):
        writer.writerow([args.participant, "gradient_" + condition, i//2 + 1,
                         labels[i//2], count, mean, rms])


if __name__ == "__main__":
    main()
