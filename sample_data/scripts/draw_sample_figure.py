#!/usr/bin/env python3
"""Draw the synthetic sample's spatial representations on one axial slice (z = 24 mm).

Reads the NIfTI and TSV files in sample_data/ and, for the anatomical panel, the ordered 63-region atlas
(--atlas or HBN_ATLAS), which is not distributed with the repository. Writes visualization/spatial_representations.png.
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[1]
Z = 48                       # Stage 5B figure plane: divisible by strides 2, 3 and 4, so every grid samples it
SHAPE = (91, 109, 91)
COLUMNS = [("G0", "Original PSC-SD\n2 mm"), ("G4", "Gaussian\nFWHM 4 mm"), ("G8", "Gaussian\nFWHM 8 mm"),
           ("G12", "Gaussian\nFWHM 12 mm"), ("A4", "Anatomical regions\n(regional mean, A4)"),
           ("D4", "Downsampled\n4 mm grid"), ("D8", "Downsampled\n8 mm grid")]


def load(path):
    img = nib.load(path)
    return np.asarray(img.dataobj, dtype=np.float64), img.affine


def axial(vol, affine, mask=None):
    """Axial plane at world z = 24 mm, oriented with anterior up and the subject's left on the left."""
    k = int(round((24.0 - affine[2, 3]) / affine[2, 2]))
    sl = vol[:, :, k].copy()
    if mask is not None:
        sl[~mask[:, :, k]] = np.nan
    x0, y0 = affine[0, 3], affine[1, 3]
    sx, sy = affine[0, 0], affine[1, 1]
    extent = (x0 - sx / 2, x0 + sx * (sl.shape[0] - 0.5), y0 - sy / 2, y0 + sy * (sl.shape[1] - 0.5))
    return sl.T, extent


def regional_volume(atlas_path, table, column):
    atlas = np.load(atlas_path, allow_pickle=False)
    labels = np.full(atlas.shape[1], -1)
    for r in range(atlas.shape[0] - 1, -1, -1):      # lower region index wins overlaps (Stage 5A convention)
        labels[atlas[r]] = r
    values = table.set_index(table.region_index - 1)[column]
    out = np.full(labels.shape, np.nan)
    ok = labels >= 0
    out[ok] = values.reindex(labels[ok]).to_numpy()
    return out.reshape(SHAPE, order="C")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, default=os.environ.get("HBN_ATLAS"), help="ordered atlas.npy (63 x 902629, C order)")
    ap.add_argument("--output", type=Path, default=SAMPLE / "visualization/spatial_representations.png")
    a = ap.parse_args()
    if a.atlas is None:
        ap.error("supply --atlas or HBN_ATLAS for the anatomical panel")

    mask, aff = load(SAMPLE / "psc_sd/shared_mask.nii.gz")
    mask = mask > 0
    table = pd.read_csv(SAMPLE / "atlas/A4_regional_features.tsv", sep="\t")
    maps = {}
    for cond in ("rest", "movie"):
        g0, _ = load(SAMPLE / f"psc_sd/{cond}_psc_sd.nii.gz")
        maps[(cond, "G0")] = axial(g0, aff, mask)
        for g in ("G4", "G8", "G12"):
            maps[(cond, g)] = axial(*load(SAMPLE / f"gaussian/{cond}_{g}.nii.gz"))
        for d in ("D4", "D8"):
            maps[(cond, d)] = axial(*load(SAMPLE / f"downsampled/{cond}_{d}.nii.gz"))
        maps[(cond, "A4")] = axial(regional_volume(a.atlas, table, f"{cond}_mean"), aff)
    for key, _ in COLUMNS:
        (r, ext), (m, _) = maps[("rest", key)], maps[("movie", key)]
        maps[("diff", key)] = (m - r, ext)

    both = np.concatenate([maps[(c, "G0")][0][np.isfinite(maps[(c, "G0")][0])] for c in ("rest", "movie")])
    vmin, vmax = np.percentile(both, [2, 98])
    d0 = maps[("diff", "G0")][0]
    dlim = float(np.percentile(np.abs(d0[np.isfinite(d0)]), 98))

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(3, len(COLUMNS), figsize=(13.2, 6.4), constrained_layout=True)
    rows = [("rest", "Rest", "viridis", (vmin, vmax)), ("movie", "Movie (The Present)", "viridis", (vmin, vmax)),
            ("diff", "Movie − Rest", "RdBu_r", (-dlim, dlim))]
    ims = {}
    for i, (cond, label, cmap, (lo, hi)) in enumerate(rows):
        for j, (key, title) in enumerate(COLUMNS):
            ax = axes[i, j]
            sl, ext = maps[(cond, key)]
            cm = plt.get_cmap(cmap).copy()
            cm.set_bad("#e9e9e9")
            ims[cond] = ax.imshow(sl, origin="lower", extent=ext, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_xlim(-80, 80)
            ax.set_ylim(-112, 80)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=8.5)
            if j == 0:
                ax.set_ylabel(label, fontsize=9.5, fontweight="bold")
    fig.colorbar(ims["movie"], ax=axes[:2, :].ravel().tolist(), shrink=0.75, pad=0.01,
                 label="PSC-SD (% signal change)")
    fig.colorbar(ims["diff"], ax=axes[2, :].ravel().tolist(), shrink=0.9, pad=0.01, label="Movie − Rest (% signal change)")
    fig.suptitle("SYNTHETIC EXAMPLE (not participant data): spatial representations of one simulated Rest/Movie pair, "
                 "axial slice z = 24 mm (MNI152NLin6Asym), left = left; grey = outside the representation's support",
                 fontsize=9)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=200, metadata={"Software": None})
    print(a.output)


if __name__ == "__main__":
    main()
