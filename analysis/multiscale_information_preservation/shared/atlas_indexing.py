#!/usr/bin/env python3
"""Verified indexing helpers for the frozen Harvard–Oxford atlas (atlas.npy) — shared implementation.

Created by the atlas-orientation correction (stage_5_condition_information/scripts/atlas_orientation_correction.py).
Historical source files are not modified; new research code that needs anatomical regions should import this module.

Authoritative definition (established and verified against the FSL source images by physical coordinates)
-----------------------------------------------------------------------------------------------------------
* Source: FSL 6.0.7.20 HarvardOxford-cort-maxprob-thr25-2mm + HarvardOxford-sub-maxprob-thr25-2mm (checksums frozen
  in the ISC plan ``atlas_inputs``); 48 cortical labels + 15 subcortical labels (white matter, cerebral cortex and
  ventricle labels excluded) = 63 regions, in ``plan['atlas_labels']`` order.
* Creator: ``scripts/preprocessing/stage_3/ISC/scripts/stage_3_isc.py::atlas`` — nearest-neighbour
  ``resample_from_to`` onto the production grid, then ``np.ravel`` (C / row-major order).
* ``atlas.npy``: bool array (63, 91*109*91). Row r is region r+1. Column k is the C-order flat index of voxel
  (i, j, k3) = ``np.unravel_index(k, SHAPE, order="C")`` on the 91x109x91 grid whose affine is ``plan['affine']``
  (2 mm, RAS+, origin (-90, -126, -72) mm). World coordinate = affine @ (i, j, k3, 1).
* Overlaps (cortical and subcortical maxprob maps overlap on a few voxels): when one label per voxel is needed,
  the lower region index wins and voxels outside all regions get label 63 (the Stage 5A A6 convention).

The defect this module prevents
-------------------------------
Stage 5A / 5B flatten images with ``reshape(-1, order="F")`` but used raw atlas rows (C order) as if they were
Fortran-order indices, so every "region" was a scrambled voxel set (median Dice with the true region 0.008).
Rule: atlas rows may only index arrays flattened in **C order**. Code that flattens in another order must use
``atlas_rows(atlas, order)`` or ``convert_flat``. ``self_test()`` contains a deliberately wrong-order check that
must fail; call it in new pipelines to guard against recurrence.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import archive_runs  # same folder: archived run directories, config/archive_runs.json

ROOT = Path(os.getenv("HBN_PROJECT_ROOT", os.getenv("ROOT", Path(__file__).resolve().parents[3])))
FROZEN = archive_runs.path("isc_atlas", ROOT)
ATLAS = Path(os.getenv("HBN_ATLAS", FROZEN / "atlas.npy"))
PLAN = Path(os.getenv("HBN_ATLAS_PLAN", FROZEN / "plan.json"))
SHAPE = (91, 109, 91)
N_REGIONS = 63
OUTSIDE = 63
SUB_EXCLUDE = ("white matter", "cerebral cortex", "ventricle")


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_atlas(verify=True):
    """Return (atlas (63, N) bool with C-order columns, labels, affine, plan). Verifies the frozen checksum."""
    plan = json.loads(PLAN.read_text())
    if verify and _sha(ATLAS) != plan["atlas_sha256"]:
        raise RuntimeError("atlas.npy checksum differs from the frozen ISC plan")
    atlas = np.load(ATLAS, allow_pickle=False)
    if atlas.shape != (N_REGIONS, int(np.prod(SHAPE))) or atlas.dtype != bool:
        raise RuntimeError(f"unexpected atlas array {atlas.shape} {atlas.dtype}")
    return atlas, list(plan["atlas_labels"]), np.asarray(plan["affine"], float), plan


def atlas_volume(atlas, shape=SHAPE):
    """(R, *shape) region volumes. atlas rows are C-order, so the reshape must be C-order."""
    return atlas.reshape((atlas.shape[0],) + tuple(shape), order="C")


def atlas_rows(atlas, order, shape=SHAPE):
    """Atlas rows re-expressed for arrays flattened in ``order`` ("C" or "F")."""
    if order == "C":
        return atlas
    vol = atlas_volume(atlas, shape)
    return np.stack([v.reshape(-1, order=order) for v in vol])


def region_indices(atlas, order, shape=SHAPE):
    """List of flat indices (in ``order``) of each region's voxels."""
    return [np.flatnonzero(r) for r in atlas_rows(atlas, order, shape)]


def convert_flat(idx, src, dst, shape=SHAPE):
    """Convert flat indices between C and F conventions through the 3D voxel coordinate."""
    idx = np.asarray(idx)
    if src == dst:
        return idx.copy()
    return np.ravel_multi_index(np.unravel_index(idx, shape, order=src), shape, order=dst)


def label_volume_flat(atlas, outside=OUTSIDE):
    """One label per voxel (C-order flat array): lower region index wins overlaps; ``outside`` elsewhere."""
    lab = np.full(atlas.shape[1], outside, np.int16)
    for r in range(atlas.shape[0] - 1, -1, -1):
        lab[atlas[r]] = r
    return lab


def strata(flat_idx, atlas, order, shape=SHAPE, outside=OUTSIDE):
    """Region label (lower index wins, ``outside`` if none) at flat indices given in ``order``."""
    return label_volume_flat(atlas, outside)[convert_flat(flat_idx, order, "C", shape)]


def world_mm(flat_idx, order, affine, shape=SHAPE):
    """(n, 3) world coordinates (mm) of flat indices given in ``order``."""
    ijk = np.array(np.unravel_index(np.asarray(flat_idx), shape, order=order), dtype=float)
    return (np.asarray(affine)[:3, :3] @ ijk + np.asarray(affine)[:3, 3:4]).T


def source_values_at_world(xyz, img_data, img_affine):
    """Nearest-voxel lookup of a source image at world coordinates by direct affine arithmetic (no resampler).
    Returns (values, integral, inside): ``integral`` = the grids are lattice-aligned at these points."""
    inv = np.linalg.inv(np.asarray(img_affine, float))
    src = (inv[:3, :3] @ np.asarray(xyz, float).T + inv[:3, 3:4])
    rnd = np.rint(src)
    integral = bool(np.allclose(src, rnd, atol=1e-6))
    rnd = rnd.astype(np.int64)
    inside = np.all((rnd >= 0) & (rnd < np.array(img_data.shape[:3])[:, None]), axis=0)
    vals = np.zeros(rnd.shape[1], dtype=img_data.dtype)
    vals[inside] = img_data[rnd[0, inside], rnd[1, inside], rnd[2, inside]]
    return vals, integral, inside


def expected_atlas_from_fsl(plan, shape=SHAPE):
    """Independently rebuild the 63-region atlas (C-order columns) from the FSL source images and XML label files
    using physical coordinates only. Returns (expected (63, N) bool, labels, details)."""
    import xml.etree.ElementTree as et
    import nibabel as nib
    inputs = {Path(p).name: Path(p) for p in plan["atlas_inputs"]}
    for p, h in plan["atlas_inputs"].items():
        if _sha(p) != h:
            raise RuntimeError(f"FSL atlas input checksum changed: {p}")
    affine = np.asarray(plan["affine"], float)
    allidx = np.arange(int(np.prod(shape)))
    xyz = world_mm(allidx, "C", affine, shape)
    rows, labels, details = [], [], []
    for stem, region in (("cort", "Cortical"), ("sub", "Subcortical")):
        img = nib.load(str(inputs[f"HarvardOxford-{stem}-maxprob-thr25-2mm.nii.gz"]))
        data = np.asarray(img.dataobj)
        vals, integral, inside = source_values_at_world(xyz, data, img.affine)
        details.append(dict(source=stem, source_shape=list(img.shape), source_affine=img.affine.tolist(),
                            lattice_aligned=integral, target_inside_fraction=float(inside.mean())))
        for lab in et.parse(str(inputs[f"HarvardOxford-{region}.xml"])).findall(".//label"):
            name = lab.text.strip()
            if stem == "sub" and any(x in name.lower() for x in SUB_EXCLUDE):
                continue
            rows.append(vals == int(lab.attrib["index"]) + 1)
            labels.append(name)
            details.append(dict(source=stem, label=name, xml_index=int(lab.attrib["index"]),
                                image_value=int(lab.attrib["index"]) + 1))
    return np.stack(rows), labels, details


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else np.nan


# ------------------------------------------------------------------------------------------------ self test
def _regional_means(flat_img, rows, flat_mask=None):
    out = []
    for r in rows:
        sel = np.flatnonzero(r)
        if flat_mask is not None:
            sel = sel[flat_mask[sel]]
        out.append(flat_img[sel].mean() if sel.size else np.nan)
    return np.array(out)


def orientation_consistent(vol, region_vols, image_order, rows_used, mask=None):
    """True iff regional means from (image flattened in ``image_order``, ``rows_used``) equal the 3D ground truth."""
    truth = np.array([vol[rv & (mask if mask is not None else True)].mean() for rv in region_vols])
    fm = None if mask is None else mask.reshape(-1, order=image_order)
    got = _regional_means(vol.reshape(-1, order=image_order), rows_used, fm)
    return bool(np.allclose(got, truth, equal_nan=True))


def self_test(shape=(6, 5, 4)):
    """Synthetic orientation checks on a non-symmetric grid. Returns list of (name, passed, detail).
    Includes a deliberately incorrect-order configuration whose consistency check must FAIL."""
    res = []
    i, j, k = np.indices(shape)
    vol = (100 * i + 10 * j + k).astype(float)           # unique, coordinate-dependent value per voxel
    regs = np.stack([(i + 2 * j) % 3 == r for r in range(3)] + [(i < 2) & (k > 1)])   # region 3 overlaps 0..2
    atlas_c = regs.reshape(regs.shape[0], -1)               # creator convention (np.ravel, C order)
    mask = (i + j + k) % 5 != 0
    for order in ("C", "F"):
        ok = all(vol[np.unravel_index(f, shape, order=order)] == vol.reshape(-1, order=order)[f]
                 for f in range(vol.size))
        res.append((f"flat->3D coordinate ({order})", ok, ""))
        res.append((f"flatten/reshape round trip ({order})",
                    np.array_equal(vol.reshape(-1, order=order).reshape(shape, order=order), vol), ""))
        res.append((f"regional aggregation correct with atlas_rows(..,'{order}') ({order}-flattened image)",
                    orientation_consistent(vol, regs, order, atlas_rows(atlas_c, order, shape), mask), ""))
    res.append(("convert_flat C->F->C identity",
                np.array_equal(convert_flat(convert_flat(np.arange(vol.size), "C", "F", shape), "F", "C", shape),
                               np.arange(vol.size)), ""))
    wrong = orientation_consistent(vol, regs, "F", atlas_c, mask)   # raw C rows on F-flattened image
    res.append(("deliberately incorrect order (raw C rows on F-flattened image) is detected", not wrong,
                "consistency check returned " + str(wrong)))
    lab = strata(np.arange(vol.size), atlas_c, "F", shape, outside=9)
    exp = np.full(shape, 9)
    for r in range(regs.shape[0] - 1, -1, -1):
        exp[regs[r]] = r
    res.append(("strata: lower index wins overlaps, outside label elsewhere (F-order indices)",
                np.array_equal(lab, exp.reshape(-1, order="F")), ""))
    return res
