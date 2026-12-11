#!/usr/bin/env python3
"""Produce paired, frozen Stage 2 Yeo FC and ReHo representations."""

import argparse
import fcntl
import itertools
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import pandas as pd
from scipy import ndimage, sparse, stats

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from scripts.preprocessing.stage_2.scripts import stage_2 as s2
from scripts.preprocessing.stage_3.emotion_aware.scripts import representation_utils as representations


def require(condition, message):
    if not condition:
        raise ValueError(message)


sha = s2.sha256_file
SHAPE = (91, 109, 91)
CONDITIONS = ("rest", "movie")
NETWORKS = ("visual", "somatomotor", "dorsal_attention", "ventral_attention",
            "limbic", "frontoparietal", "default_mode")
KEYS = (*NETWORKS, "reho")
ATLAS_IMAGE = "Yeo2011_7Networks_MNI152_FreeSurferConformed1mm.nii.gz"
LUT = "Yeo2011_7Networks_ColorLUT.txt"
REFERENCE = "FSL_MNI152_FreeSurferConformed_1mm.nii.gz"
DOC = "https://freesurfer.net/fswiki/CorticalParcellation_Yeo2011"
TOL = 3e-7
DEGENERATE = 1e-12
SHARDS = 60
MATCHED_COUNT = 96
OFFSETS = np.array(list(itertools.product((-1, 0, 1), repeat=3)))


def load(path):
    return json.loads(path.read_text())


def dump(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, indent=2, allow_nan=False)
    temporary.replace(path)


def volume(path, values, affine):
    temporary = path.with_name("." + path.name)
    image = nib.Nifti1Image(values, affine)
    image.set_qform(affine, code=4)
    image.set_sform(affine, code=4)
    nib.save(image, temporary)
    actual = nib.load(temporary)
    require(actual.shape == values.shape and np.array_equal(actual.affine, affine)
            and actual.get_data_dtype() == values.dtype, f"Output geometry or dtype: {path}")
    require(np.array_equal(np.asarray(actual.dataobj), values), f"Output round trip: {path}")
    temporary.replace(path)


def read_grid(path, affine):
    image = nib.load(path)
    require(image.shape == SHAPE and np.array_equal(image.affine, affine)
            and np.allclose(image.header.get_zooms(), 2), f"Grid mismatch: {path}")
    return np.asarray(image.dataobj)


def cohort():
    plan = load(OPTIONS.cohort)
    roster = plan["development"]
    require(len(roster) == len(set(roster)) == 449
            and set(roster) == {pid for pid, row in plan["subjects"].items()
                                if row["group"] == "development" and row["eligible"]},
            "Frozen development cohort mismatch")
    sites = {}
    people = {}
    for pid in roster:
        require(pid and Path(pid).name == pid and pid not in {".", ".."}, "Invalid participant ID")
        row = plan["subjects"][pid]
        folder = OPTIONS.psc_sd_root / pid
        mask = folder / "shared_mask.nii.gz"
        require(sha(mask) == row["shared_mask_sha256"], f"{pid}: cohort mask SHA mismatch")
        sites[pid] = row["site"]
        people[pid] = dict(mask=str(mask), rest=str(folder / "rest_sd.nii.gz"),
                           movie=str(folder / "movie_sd.nii.gz"))
    return people, sites, plan


def unit_rows(values):
    norms = np.empty(len(values))
    for start in range(0, len(values), 4096):
        rows = values[start:start + 4096]
        finite = np.isfinite(rows).all(axis=1)
        rows[~finite] = 0
        scale = np.max(np.abs(rows), axis=1)
        rows -= rows.mean(axis=1, keepdims=True)
        norm = np.sqrt(np.einsum("ij,ij->i", rows, rows))
        good = finite & (norm > DEGENERATE * np.maximum(1, scale) * np.sqrt(rows.shape[1]))
        norms[start:start + len(rows)] = np.where(good, norm, 0)
        np.divide(rows, norm[:, None], out=rows, where=good[:, None])
        rows[~good] = 0
    return norms > 0


def fc(values, eligible, labels, atlas_counts, min_seeds=50):
    outputs = {}
    seeds = {}
    for index, key in enumerate(NETWORKS, 1):
        members = eligible & (labels == index)
        count = int(members.sum())
        coverage = count / max(1, int(atlas_counts[index]))
        seeds[key] = (count, coverage)
        result = np.full(len(values), np.nan, np.float32)
        if count >= min_seeds and coverage >= .5:
            total = np.zeros(values.shape[1])
            for start in range(0, len(values), 4096):
                end = start + 4096
                total += values[start:end][members[start:end]].sum(axis=0)
            norm = np.linalg.norm(total)
            if norm > DEGENERATE * count:
                result[eligible] = (values @ total)[eligible] / norm
            # Direct norm of the leave-one-out reference avoids cancellation.
            own = np.flatnonzero(members)
            for start in range(0, len(own), 4096):
                ids = own[start:start + 4096]
                reference = total - values[ids]
                norms = np.linalg.norm(reference, axis=1)
                good = norms > DEGENERATE * (count - 1)
                result[ids] = np.nan
                result[ids[good]] = (np.einsum("ij,ij->i", values[ids][good], reference[good])
                                     / norms[good])
        check_range(result, -1, 1)
        outputs[key] = np.clip(result, -1, 1)
    return outputs, seeds


def neighborhoods(shape, voxels, eligible):
    grid = np.zeros(shape, bool)
    grid.ravel()[voxels] = eligible
    centers = np.flatnonzero(ndimage.binary_erosion(grid, structure=np.ones((3, 3, 3), bool)))
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    indices = np.searchsorted(voxels, centers[:, None] + OFFSETS @ strides)
    return np.searchsorted(voxels, centers), indices


def reho(values, eligible, centers, neighbors, frames=None):
    n_voxels = len(values)
    frames = np.arange(values.shape[1]) if frames is None else frames
    n_frames = len(frames)
    output = np.full(n_voxels, np.nan, np.float32)
    if not len(centers):
        return output
    ranks = np.zeros((n_voxels, n_frames), np.float32)
    rank_ss = np.zeros(n_voxels)
    selected = np.flatnonzero(eligible)
    for start in range(0, len(selected), 4096):
        ids = selected[start:start + 4096]
        centered = stats.rankdata(values[np.ix_(ids, frames)], axis=1) - (n_frames + 1) / 2
        ranks[ids] = centered
        rank_ss[ids] = np.einsum("ij,ij->i", centered, centered)
    # Each tie correction is n^3-n minus 12 times the centered rank sum of squares.
    # Substitute that identity into Kendall's formula to avoid cancellation.
    denominator = 27 * rank_ss[neighbors].sum(axis=1)
    matrix = sparse.csr_matrix((np.ones(neighbors.size, np.float32),
                                neighbors.ravel(), np.arange(len(centers) + 1) * 27),
                               shape=(len(centers), n_voxels))
    numerator = np.zeros(len(centers))
    for start in range(0, n_frames, 48):
        summed = matrix @ np.ascontiguousarray(ranks[:, start:start + 48])
        numerator += np.einsum("ij,ij->i", summed, summed, dtype=np.float64)
    good = denominator > 0
    output[centers[good]] = numerator[good] / denominator[good]
    check_range(output, 0, 1)
    return np.clip(output, 0, 1)


def check_range(values, low, high):
    finite = values[~np.isnan(values)]
    require(np.isfinite(finite).all() and np.all((finite >= low - TOL) & (finite <= high + TOL)),
            "Estimator output outside mathematical range")


def direct_w(values):
    m, n = values.shape
    totals = sum(stats.rankdata(row) for row in values)
    ties = sum(sum(int(t)**3 - int(t) for t in np.unique(row, return_counts=True)[1]) for row in values)
    return 12 * np.sum((totals - m * (n + 1) / 2)**2) / (m*m*(n**3-n) - m*ties)


def samples(indices, count):
    return indices[np.linspace(0, len(indices) - 1, min(count, len(indices)), dtype=int)]


def maps_for_pair(raw, frames, voxels, labels, counts, verify=False):
    values = [np.ascontiguousarray(x[:, ix]) for x, ix in zip(raw, frames)]
    validity = [unit_rows(x) for x in values]
    eligible = validity[0] & validity[1]
    centers, neighbors = neighborhoods(SHAPE, voxels, eligible)
    results, errors = [], []
    for x, original, ix in zip(values, raw, frames):
        maps, seed_counts = fc(x, eligible, labels, counts)
        maps["reho"] = reho(original, eligible, centers, neighbors, ix)
        error = 0.
        if verify:
            for label, key in enumerate(NETWORKS, 1):
                members = np.flatnonzero(eligible & (labels == label))
                good = np.isfinite(maps[key])
                if not good.any():
                    continue
                seed_data = original[np.ix_(members, ix)]
                z = stats.zscore(seed_data, axis=1)
                outside = samples(np.flatnonzero(good & (labels != label)), 4)
                inside = samples(members[good[members]], 4)
                for target in np.r_[outside, inside]:
                    expected = stats.pearsonr(original[target, ix], z[members != target].mean(axis=0)).statistic
                    delta = abs(float(expected) - float(maps[key][target]))
                    require(delta <= TOL, f"Direct Pearson mismatch for {key}: {delta}")
                    error = max(error, delta)
            for i in samples(np.flatnonzero(np.isfinite(maps["reho"][centers])), 8):
                expected = direct_w(original[np.ix_(neighbors[i], ix)])
                delta = abs(expected - float(maps["reho"][centers[i]]))
                require(delta <= TOL, f"Direct Kendall W mismatch: {delta}")
                error = max(error, delta)
        results.append(maps)
        errors.append(error)
    require(np.array_equal(np.isfinite(results[0]["reho"]), np.isfinite(results[1]["reho"])),
            "Paired ReHo support differs")
    return results, seed_counts, validity, errors


def synthetic_checks():
    x = np.arange(9, dtype=float)
    raw = np.vstack((x, x, -x, np.ones(9), 1 + 1e-15*x, x[::-1]**2))
    good = unit_rows(raw)
    require(np.array_equal(good, [True, True, True, False, False, True]), "Degenerate signal check")
    atlas_labels = np.array([1, 1, 0, 0, 0, 1])
    maps, _ = fc(raw, good, atlas_labels, np.bincount(atlas_labels, minlength=8), min_seeds=2)
    require(np.isclose(maps["visual"][0], stats.pearsonr(raw[0], raw[[1, 5]].sum(0)).statistic),
            "Leave-one-out check")
    atlas_labels[-1] = 0
    maps, _ = fc(raw, good, atlas_labels, np.bincount(atlas_labels, minlength=8), min_seeds=2)
    require(np.allclose(maps["visual"][:3], [1, 1, -1]) and np.isnan(maps["visual"][3:5]).all(),
            "Signed Pearson check")
    shape = (3, 3, 3)
    voxels = np.arange(27)
    centers, neighbors = neighborhoods(shape, voxels, np.ones(27, bool))
    require(np.array_equal(centers, [13]) and np.array_equal(neighbors[0], voxels), "Boundary check")
    require(not len(neighborhoods(shape, voxels[1:], np.ones(26, bool))[0]), "Missing voxel check")
    tied = np.repeat(np.arange(3.), 3)
    identical = np.tile(tied, (27, 1))
    opposing = identical.copy()
    opposing[:13] *= -1
    independent = np.random.default_rng(0).normal(size=(27, 9))
    require(reho(identical, np.ones(27, bool), centers, neighbors)[13] == 1, "Identical ranks check")
    for array in (opposing, independent):
        require(abs(reho(array, np.ones(27, bool), centers, neighbors)[13] - direct_w(array)) < TOL,
                "Direct Kendall W tied/opposing/independent check")
    grid = np.diag([2., 2., 2., 1.])
    ramp = np.arange(125, dtype=np.int16).reshape(5, 5, 5)
    mapped = resample_from_to(nib.Nifti1Image(ramp, np.eye(4)), (shape, grid), order=0)
    require(np.array_equal(np.asarray(mapped.dataobj), ramp[::2, ::2, ::2])
            and np.array_equal(mapped.affine, grid), "Nearest-neighbor geometry check")

SOURCE = ("https://www.freesurfer.net/pub/dist/freesurfer/tutorial_versions_centos6/"
          "freesurfer/average/Yeo_JNeurophysiol11_MNI152/")
ATLAS_HASHES = {
    ATLAS_IMAGE: "a11cfeba3c88e25b6cd9c6d4b542ef67d3587bc674023bb8661447f213329d3f",
    LUT: "f6e68af76dffac569c4e6b5d7cfe13036e5ce0a702192a3774ddae48af985e26",
    REFERENCE: "c22b60e0165ea326bf12a94da98c8b70ead7a3002ca389951a5f3329c3c4e5b6",
    "Yeo_JNeurophysiol11_MNI152_README": "382860a80480732efc53b33fea4ae0987968a8da1d017430c93337265de0376f",
}


def protected_inputs():
    paths = [OPTIONS.cohort, OPTIONS.harvard_oxford, OPTIONS.policy, OPTIONS.stage2_manifest,
             OPTIONS.fsl_t1, OPTIONS.fsl_mask, Path(s2.__file__), Path(representations.__file__),
             Path(__file__), *(ATLAS / name for name in ATLAS_HASHES)]
    return {str(path): sha(path) for path in paths}


def prepare_atlas(run, people, affine, plan):
    for name, expected in ATLAS_HASHES.items():
        require(sha(ATLAS / name) == expected, f"Official FreeSurfer file identity: {name}")
    table = [line.split() for line in (ATLAS / LUT).read_text().splitlines() if line.strip()]
    require([(int(row[0]), row[1]) for row in table] ==
            [(0, "NONE"), *((i, f"7Networks_{i}") for i in range(1, 8))], "LUT mismatch")
    original_image = nib.load(ATLAS / ATLAS_IMAGE)
    image = nib.squeeze_image(original_image)
    reference = nib.load(ATLAS / REFERENCE)
    source = np.asarray(image.dataobj)
    require(image.shape == reference.shape == (256, 256, 256)
            and np.array_equal(image.affine, reference.affine)
            and np.allclose(image.header.get_zooms(), 1)
            and set(np.unique(source)) == set(range(8)), "Unexpected official atlas geometry or labels")
    transform = np.linalg.solve(image.affine, affine)
    require(np.allclose(transform, np.rint(transform), atol=1e-6), "Unexpected source-to-target lattice")
    mapped = np.asarray(resample_from_to(image, (SHAPE, affine), order=0).dataobj).astype(np.uint8)
    require(set(np.unique(mapped)) == set(range(8)), "Resampling changed discrete labels")
    t1_path, brain_path = OPTIONS.fsl_t1, OPTIONS.fsl_mask
    t1 = nib.load(t1_path)
    brain_image = nib.load(brain_path)
    require(t1.shape == brain_image.shape == SHAPE and nib.aff2axcodes(affine) == ("R", "A", "S")
            and np.array_equal(t1.affine, brain_image.affine)
            and np.allclose(np.linalg.solve(t1.affine, affine), np.rint(np.linalg.solve(t1.affine, affine))),
            "FSL reference lattice mismatch")
    anatomical = np.asarray(resample_from_to(t1, (SHAPE, affine), order=1).dataobj, float)
    brain = np.asarray(resample_from_to(brain_image, (SHAPE, affine), order=0).dataobj) > 0
    prior_t1 = np.asarray(resample_from_to(reference, (SHAPE, affine), order=1).dataobj, float)
    correlation = corr(anatomical[brain], prior_t1[brain])
    counts = np.bincount(mapped.ravel(), minlength=8)
    overlap = [float(brain[mapped == i].mean()) for i in range(1, 8)]
    require(correlation is not None and correlation >= .90 and min(overlap) >= .90
            and min(counts[1:]) >= 100, f"Anatomical alignment mismatch: {correlation}, {overlap}")
    sampled = samples(np.array(sorted(people)), 12)
    coverage = {}
    for pid in sampled:
        mask = read_grid(Path(people[pid]["mask"]), affine).astype(bool)
        coverage[str(pid)] = [float(mask[mapped == i].mean()) for i in range(1, 8)]
    volume(run / "yeo7_tight_on_fmri_grid.nii.gz", mapped, affine)
    atlas_doc = dict(version="Yeo et al. 2011 seven-network tight cortical mask",
                     documentation=DOC, source_url=SOURCE, files={
                         name: dict(original_filename=name, sha256=digest, url=SOURCE + name)
                         for name, digest in ATLAS_HASHES.items()},
                     template="MNI152NLin6Asym", interpolation="nearest neighbor",
                     label_mapping=dict(zip(range(1, 8), NETWORKS)), official_lut=table,
                     source_shape=original_image.shape, source_affine=image.affine.tolist(),
                     source_orientation=nib.aff2axcodes(image.affine), target_shape=SHAPE,
                     target_affine=affine.tolist(), target_orientation=nib.aff2axcodes(affine),
                     target_to_source_voxel_transform=transform.tolist(),
                     resampled_sha256=sha(run / "yeo7_tight_on_fmri_grid.nii.gz"),
                     source_label_counts=np.bincount(source.ravel().astype(int), minlength=8).tolist(),
                     resampled_label_counts=counts.tolist(), fsl_t1_sha256=sha(t1_path),
                     fsl_brain_mask_sha256=sha(brain_path),
                     fsl_t1_spatial_r=correlation, network_brain_overlap=overlap,
                     sampled_shared_mask_coverage=coverage, harvard_oxford_labels=plan["atlas_labels"],
                     harvard_oxford_sha256=plan["atlas_sha256"], alignment="PASS")
    dump(run / "atlas_metadata.json", atlas_doc)
    plot_atlas(run, anatomical, mapped)


def plot_atlas(run, anatomical, mapped):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    colors = ["#781286", "#4682b4", "#00760e", "#c43afa", "#dcf8a4", "#e69422", "#cd3e4e"]
    cmap = ListedColormap(colors)
    figure, axes = plt.subplots(2, 3, figsize=(8, 6))
    for axis, (dim, z) in zip(axes.flat, ((0, 34), (0, 54), (1, 42), (1, 65), (2, 37), (2, 54))):
        axis.imshow(np.take(anatomical, z, axis=dim).T, origin="lower", cmap="gray")
        labels = np.take(mapped, z, axis=dim).T
        axis.imshow(np.ma.masked_equal(labels, 0), cmap=cmap, vmin=.5, vmax=7.5,
                    origin="lower", interpolation="nearest", alpha=.75)
        axis.axis("off")
    figure.suptitle("Yeo 7 tight cortical labels on the FSL MNI152 T1")
    figure.savefig(run / "atlas_alignment.png", dpi=130, bbox_inches="tight")
    plt.close(figure)


def prepare(run):
    synthetic_checks()
    people, _, plan = cohort()
    require(sha(OPTIONS.harvard_oxford) == plan["atlas_sha256"]
            and len(plan["atlas_labels"]) == 63, "Frozen Harvard–Oxford atlas mismatch")
    protected = protected_inputs()
    space = os.statvfs(run.parent)
    require(space.f_bavail * space.f_frsize >= 40 * 2**30, "Output filesystem needs at least 40 GiB free")
    run.mkdir()
    prepare_atlas(run, people, np.asarray(plan["affine"]), plan)
    require(protected_inputs() == protected, "Input changed during preparation")
    (run / "participants").mkdir()
    dump(run / "plan.json", dict(participants=sorted(people), protected=protected,
                                 affine=plan["affine"], numerical_tolerance=TOL,
                                 psc_sd_float32_ulp_tolerance=2, job_id=run.name))


def stat_identity(path):
    link, target = path.lstat(), path.stat()
    return [link.st_ino, link.st_size, link.st_mtime_ns, target.st_ino, target.st_size, target.st_mtime_ns]


def reconstruct(pid, person, affine, policy):
    archived = {key: Path(person[key]) for key in ("mask", *CONDITIONS)}
    record_path = archived["mask"].with_name("processing_record.json")
    receipt = load(record_path)
    require(receipt["subject"] == pid and receipt["status"] == "COMPLETE", f"{pid}: Stage 2 receipt")
    row = s2.load_cohort_row(pid, policy)
    paths = {condition: s2.condition_paths(row, condition, policy) for condition in CONDITIONS}
    checks = {path: receipt["output_sha256"][path.name] for path in archived.values()}
    checks.update({path: receipt["provenance"]["input_sha256"][condition][key]
                   for condition, inputs in paths.items() for key, path in inputs.items()})
    snapshots = {str(path): stat_identity(path) for path in [record_path, *checks]}
    require(all(sha(path) == digest for path, digest in checks.items()), f"{pid}: archived input SHA mismatch")
    pair = representations.load_buffered_pair(pid, policy)
    mask = read_grid(archived["mask"], affine)
    require(pair.eligible and np.array_equal(mask, pair.shared_mask)
            and pair.signal_quality == receipt["signal_quality"], f"{pid}: shared mask or receipt mismatch")
    raw, motion = [], []
    voxels = pair.voxel_indices
    for condition in CONDITIONS:
        scan = pair.conditions[condition]
        selected, retained = s2.independent_temporal_indices(scan.paths["confounds"])
        require(np.array_equal(selected, scan.selected_indices) and np.array_equal(retained, scan.retained_indices)
                and np.array_equal(scan.affine, affine) and scan.shape == SHAPE
                and all(scan.diagnostics[k] == receipt["motion_qc"][condition][k]
                        for k in ("rank", "residual_df", "n_contaminated")), f"{pid}: Stage 2 design mismatch")
        archived_sd = read_grid(archived[condition], affine)
        require(archived_sd.dtype == np.float32 and not np.any(archived_sd[~pair.shared_mask]),
                f"{pid}: archived PSC-SD support mismatch")
        x = np.empty((len(voxels), len(retained)), np.float64)
        offset, error = 0, 0.
        for block in pair.residual_blocks(condition):
            end = offset + len(block.voxel_indices)
            require(np.array_equal(voxels[offset:end], block.voxel_indices), f"{pid}: residual traversal")
            x[offset:end] = block.psc.T
            original = archived_sd.ravel()[block.voxel_indices]
            sd = np.sqrt(np.sum(block.psc**2, axis=0) / scan.diagnostics["residual_df"])
            delta = abs(sd - original) / np.spacing(original)
            require(np.isfinite(original).all() and (original > 0).all() and (delta <= 2).all(),
                    f"{pid}/{condition}: reconstructed PSC-SD outside 2 float32 ULP")
            error = max(error, float(delta.max()))
            offset = end
        require(offset == len(voxels), f"{pid}: incomplete residual traversal")
        confounds = pd.read_csv(scan.paths["confounds"], sep="\t", usecols=["framewise_displacement"])
        fd = confounds.framewise_displacement.to_numpy(float)
        motion.append(dict(retained_original_indices=retained.tolist(), retained_frames=len(retained),
                           selected_original_indices=selected.tolist(), mean_fd=float(np.nanmean(fd[selected])),
                           mean_retained_fd=float(np.nanmean(fd[retained])), psc_sd_max_ulp=error,
                           nuisance_rank=scan.diagnostics["rank"]))
        raw.append(x)
    require(all(stat_identity(Path(path)) == stamp for path, stamp in snapshots.items()),
            f"{pid}: protected input changed while processing")
    return raw, voxels, motion, snapshots


def corr(x, y, rank=False):
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 3:
        return None
    a, b = np.asarray(x[good], float), np.asarray(y[good], float)
    if rank:
        a, b = stats.rankdata(a), stats.rankdata(b)
    a -= a.mean()
    b -= b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / norm, -1, 1)) if norm else None


def compare(a, b):
    good = np.isfinite(a) & np.isfinite(b)
    delta = b[good].astype(float) - a[good]
    return dict(common_voxels=int(good.sum()), spatial_r=corr(a, b),
                signed_mean=float(delta.mean()) if len(delta) else None,
                absolute_mean=float(abs(delta).mean()) if len(delta) else None,
                rms_change=float(np.sqrt(np.mean(delta**2))) if len(delta) else None)


def grid_values(values, voxels, dtype):
    grid = np.zeros(SHAPE, dtype=dtype)
    grid.ravel()[voxels] = values
    return grid


def feature_agreement(a, b):
    return {f"regional_{measure}_r": corr(np.array([r[measure] for r in a], float),
                                          np.array([r[measure] for r in b], float))
            for measure in ("mean", "rms")}


def diagnostics(base, raw, voxels, labels, counts, motion, maps, parcels, names, matched):
    comparisons, anatomy, reliability, sensitivity = [], [], [], []
    for key in KEYS:
        a, b = (m[key] for m in maps)
        comparisons.append(dict(**base, representation=key, **compare(a, b)))
        common = np.isfinite(a) & np.isfinite(b)
        for condition, values in [("rest", a), ("movie", b), ("movie_minus_rest", b-a),
                                  ("absolute_movie_minus_rest", abs(b-a))]:
            valid = np.isfinite(values) if condition in CONDITIONS else common
            for name, row in zip(names, representations.regional(values, parcels, valid)):
                anatomy.append(dict(**base, representation=key, condition=condition, region=name, **row))
    retained = [np.array(row["retained_original_indices"]) for row in motion]
    selected = motion[0]["selected_original_indices"]
    midpoint = (selected[0] + selected[-1] + 1) // 2
    first_ix = [np.flatnonzero(ix < midpoint) for ix in retained]
    second_ix = [np.flatnonzero(ix >= midpoint) for ix in retained]
    enough = [min(len(a), len(b)) >= 75 for a, b in zip(first_ix, second_ix)]
    # Within-condition splits can be measured even when the other condition is
    # too short. Pair each half with itself in that case to establish support.
    half_maps = []
    for halves in (first_ix, second_ix):
        if all(enough):
            half_maps.append(maps_for_pair(raw, halves, voxels, labels, counts)[0])
        elif any(enough):
            k = enough.index(True)
            # Duplicated outputs would double ReHo work. Estimate the supported condition once.
            x = np.ascontiguousarray(raw[k][:, halves[k]])
            eligible = unit_rows(x)
            estimates, _ = fc(x, eligible, labels, counts)
            estimates["reho"] = reho(raw[k], eligible, *neighborhoods(SHAPE, voxels, eligible), halves[k])
            pair = [None, None]
            pair[k] = estimates
            half_maps.append(pair)
        else:
            half_maps.append([None, None])
    for key in KEYS:
        pairs = [(condition, half_maps[0][i][key], half_maps[1][i][key])
                 for i, condition in enumerate(CONDITIONS) if enough[i]]
        if all(enough):
            change = [half[1][key] - half[0][key] for half in half_maps]
            pairs.extend([("movie_minus_rest", *change),
                          ("absolute_movie_minus_rest", *[abs(x) for x in change])])
        supported = {row[0]: row[1:] for row in pairs}
        for condition in (*CONDITIONS, "movie_minus_rest", "absolute_movie_minus_rest"):
            i = CONDITIONS.index(condition) if condition in CONDITIONS else None
            frame_a = len(first_ix[i]) if i is not None else min(map(len, first_ix))
            frame_b = len(second_ix[i]) if i is not None else min(map(len, second_ix))
            record = dict(**base, representation=key, condition=condition, first_frames=frame_a,
                          second_frames=frame_b, split_original_index=midpoint)
            if condition not in supported:
                reliability.append(dict(**record, scope="participant", status="FEWER_THAN_75_PER_HALF"))
                continue
            a, b = supported[condition]
            pa, pb = representations.regional_pair(a, b, parcels)
            reliability.append(dict(**record, scope="participant",
                                    status="OK" if (np.isfinite(a) & np.isfinite(b)).any() else "NO_COMMON_SUPPORT",
                                    **compare(a, b), **feature_agreement(pa, pb)))
            for name, r1, r2 in zip(names, pa, pb):
                reliability.append(dict(**record, scope="participant_region", region=name,
                     status="OK" if r1["mean"] is not None else "INSUFFICIENT_REGION_SUPPORT",
                     common_voxels=r1["valid_voxels"], regional_coverage=r1["coverage"],
                     **{f"{half}_{measure}": row[measure] for half, row in (("first", r1), ("second", r2))
                        for measure in ("mean", "rms")}))
    if matched:
        n = min(map(len, retained))
        matched_ix = [samples(np.arange(len(r)), n) for r in retained]
        matched_maps = maps_for_pair(raw, matched_ix, voxels, labels, counts)[0]
        for key in KEYS:
            for condition, original, adjusted, original_ix, selected_ix in zip(
                    CONDITIONS, maps, matched_maps, retained, matched_ix):
                sensitivity.append(dict(**base, representation=key, condition=condition,
                    full_frames=len(original_ix), matched_frames=n,
                    matched_original_indices=str(original_ix[selected_ix].tolist()),
                    **compare(original[key], adjusted[key])))
            a = maps[1][key] - maps[0][key]
            b = matched_maps[1][key] - matched_maps[0][key]
            for condition, first, second in (("movie_minus_rest", a, b),
                                             ("absolute_movie_minus_rest", abs(a), abs(b))):
                sensitivity.append(dict(**base, representation=key, condition=condition,
                                        matched_frames=n, **compare(first, second)))
    return dict(comparisons=comparisons, anatomy=anatomy, reliability=reliability, sensitivity=sensitivity)


def publish(run, pid, affine, voxels, maps, qc, metadata):
    directories = tuple(path / pid for path in OUTPUTS)
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    manifest = []
    mask_bits = np.zeros(len(voxels), np.uint16)
    files = {}
    for i, condition in enumerate(CONDITIONS):
        for j, key in enumerate(KEYS):
            is_reho = key == "reho"
            directory = directories[is_reho]
            values = maps[i][key]
            good = np.isfinite(values)
            mask_path = directory / (f"{condition}_reho_valid_mask.nii.gz" if is_reho
                                     else "fc_validity_bits.nii.gz")
            bit = i*7 + j
            if is_reho:
                volume(mask_path, grid_values(good, voxels, np.uint8), affine)
                files[str(mask_path)] = sha(mask_path)
            else:
                mask_bits[good] |= np.uint16(1 << bit)
            path = directory / (f"{condition}_reho.nii.gz" if is_reho else f"{condition}_{key}_fc.nii.gz")
            if good.any():
                volume(path, grid_values(np.where(good, values, 0), voxels, np.float32), affine)
                files[str(path)] = sha(path)
            manifest.append(dict(participant_id=pid, condition=condition, method="reho27" if is_reho else "yeo7",
                                 network="" if is_reho else key, status=qc[i*8+j]["status"],
                                 path=str(path) if good.any() else "", sha256=files.get(str(path), ""),
                                 validity_mask=str(mask_path), validity_bit=None if is_reho else bit,
                                 common_valid_voxels=qc[i*8+j]["common_valid_voxels"],
                                 validity_mask_sha256=None, producing_job=run.name))
    packed = directories[0] / "fc_validity_bits.nii.gz"
    volume(packed, grid_values(mask_bits, voxels, np.uint16), affine)
    files[str(packed)] = sha(packed)
    for row in manifest:
        row["validity_mask_sha256"] = files[row["validity_mask"]]
    for is_reho, directory in enumerate(directories):
        selected = [r for r in manifest if (r["method"] == "reho27") == bool(is_reho)]
        path = directory / "metadata.json"
        dump(path, dict(**metadata, maps=selected, experiment=str(run), method=selected[0]["method"],
                        spatial_shape=SHAPE, affine=affine.tolist(),
                        common_support="Intersect Rest and Movie validity masks for each representation.",
                        fc_bit_definition="Rest bits 0–6 and Movie bits 7–13 in Yeo label order, low bit first.",
                        validity_outside_mask="Zero-fill invalid map locations. Use validity masks."))
        files[str(path)] = sha(path)
    return manifest, files


def qc_records(base, maps, seed_counts, validity, motion, errors, voxels):
    rows = []
    for i, condition in enumerate(CONDITIONS):
        for key in KEYS:
            values = maps[i][key]
            good = np.isfinite(values)
            valid = values[good].astype(float)
            count, coverage = seed_counts.get(key, (None, None))
            if len(valid):
                status = "COMPLETE"
            elif key == "reho":
                status = "NO_COMPLETE_NONDEGENERATE_NEIGHBORHOOD"
            elif count < 50 or coverage < .5:
                status = "INSUFFICIENT_SEED_SUPPORT"
            else:
                status = "DEGENERATE_REFERENCE"
            summary = {}
            if len(valid):
                quantiles = np.quantile(valid, [.01, .05, .5, .95, .99])
                summary = dict(map_mean=float(valid.mean()), map_sd=float(valid.std()),
                               map_min=float(valid.min()), map_max=float(valid.max()),
                               **dict(zip(("p01", "p05", "p50", "p95", "p99"), quantiles.tolist())))
                if key != "reho":
                    summary["negative_pct"] = float(100 * (valid < 0).mean())
            rows.append(dict(**base, condition=condition, representation=key, status=status,
                 **{k: v for k, v in motion[i].items() if not k.endswith("_indices")},
                 shared_voxels=len(voxels), valid_voxels=len(valid), valid_fraction=len(valid)/len(voxels),
                 degenerate_or_nonfinite_voxels=int((~validity[i]).sum()),
                 paired_eligible_voxels=int((validity[0] & validity[1]).sum()),
                 seed_voxels=count, seed_coverage=coverage,
                 common_valid_voxels=int((good & np.isfinite(maps[1-i][key])).sum()),
                 direct_max_absolute_error=errors[i], **summary))
    return rows


def verify_receipt(receipt, check_inputs=True):
    require(all(Path(path).is_file() and sha(Path(path)) == digest
                for path, digest in receipt["files"].items()), "Output checksum mismatch")
    if check_inputs:
        require(all(stat_identity(Path(path)) == stamp for path, stamp in receipt["inputs"].items()),
                "Protected participant input changed")


def process(run, pid, site, person, policy, affine, atlas, counts, harvard, names, matched):
    receipt_path = run / "participants" / f"{pid}.json"
    if receipt_path.exists():
        verify_receipt(load(receipt_path))
        print(f"{pid} verified existing outputs", flush=True)
        return
    require(not (run / "halt.json").exists(), "Production stopped by another task")
    started = time.monotonic()
    cpu_start = time.process_time()
    raw, voxels, motion, snapshots = reconstruct(pid, person, affine, policy)
    labels = atlas.ravel()[voxels]
    frames = [np.arange(x.shape[1]) for x in raw]
    maps, seeds, valid, errors = maps_for_pair(raw, frames, voxels, labels, counts, verify=True)
    base = dict(participant_id=pid, site=site)
    qc = qc_records(base, maps, seeds, valid, motion, errors, voxels)
    rows = diagnostics(base, raw, voxels, labels, counts, motion, maps,
                       representations.parcels_for_mask(voxels, harvard), names, matched)
    metadata = dict(**base, conditions=dict(zip(CONDITIONS, motion)), shared_mask=person["mask"],
                    cohort_size=449, atlas_metadata=str(run / "atlas_metadata.json"),
                    numerical_tolerance=TOL, verification=errors,
                    estimator_versions=dict(fc="signed Pearson r", reho="tie-corrected Kendall W"))
    require(not (run / "halt.json").exists(), "Production stopped by another task")
    manifest, files = publish(run, pid, affine, voxels, maps, qc, metadata)
    dump(receipt_path, dict(**base, **rows, qc=qc, manifest=manifest, files=files, inputs=snapshots,
                           cpu_seconds=time.process_time()-cpu_start, wall_seconds=time.monotonic()-started,
                           peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(f"{pid} complete in {time.monotonic()-started:.1f}s", flush=True)


def production(run, shard):
    data = load(run / "plan.json")
    people, sites, _ = cohort()
    require(sorted(people) == data["participants"] and protected_inputs() == data["protected"], "Input identity changed")
    require(not (run / "halt.json").exists(), "Production stopped by another task")
    atlas_file = run / "yeo7_tight_on_fmri_grid.nii.gz"
    atlas_doc = load(run / "atlas_metadata.json")
    require(sha(atlas_file) == atlas_doc["resampled_sha256"], "Resampled atlas SHA changed")
    affine = np.asarray(data["affine"])
    atlas = read_grid(atlas_file, affine)
    harvard = np.load(OPTIONS.harvard_oxford, mmap_mode="r", allow_pickle=False)
    counts = np.bincount(atlas.ravel(), minlength=8)
    matched_ids = set(samples(np.array(data["participants"]), MATCHED_COUNT))
    policy = s2.load_policy(OPTIONS.policy)
    policy.update(cohort_qc_table=str(OPTIONS.stage2_manifest), project_root=str(OPTIONS.project_root))
    for pid in data["participants"][shard::SHARDS]:
        try:
            process(run, pid, sites[pid], people[pid], policy, affine, atlas, counts, harvard,
                    atlas_doc["harvard_oxford_labels"], pid in matched_ids)
        except Exception as exc:
            with (run / ".halt.lock").open("a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                if not (run / "halt.json").exists():
                    dump(run / "halt.json", dict(participant_id=pid, error=str(exc),
                                                 job_id=run.name))
            raise


def tsv(run, name, frame):
    path = run / name
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, sep="\t", index=False, na_rep="")
    temporary.replace(path)


def annotated_correlations(frame, fields, metrics):
    rows = []
    for group, data in frame.groupby(fields, sort=True, dropna=False):
        base = dict(zip(fields, group if isinstance(group, tuple) else (group,)))
        for exposure in ("mean_fd", "retained_frames"):
            for metric in metrics:
                if metric not in data:
                    continue
                x, y = data[exposure].to_numpy(float), data[metric].to_numpy(float)
                rows.append(dict(**base, exposure=exposure, metric=metric,
                                 n=int((np.isfinite(x) & np.isfinite(y)).sum()),
                                 spearman_r=corr(x, y, rank=True)))
    return rows


def rank_consistency(frame):
    regional = frame[frame.scope == "participant_region"]
    rows = []
    for (representation, condition, region), rows_for_region in regional.groupby(
            ["representation", "condition", "region"]):
        for measure in ("mean", "rms"):
            a = rows_for_region[f"first_{measure}"].to_numpy(float)
            b = rows_for_region[f"second_{measure}"].to_numpy(float)
            rows.append(dict(scope="across_participant_region", representation=representation,
                             condition=condition, region=region, feature=measure,
                             n=int((np.isfinite(a) & np.isfinite(b)).sum()),
                             spearman_r=corr(a, b, rank=True)))
    return pd.DataFrame(rows)


def representative_plots(run, manifest, qc, comparisons, reliability):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    for axis, data, column, label in (
            (axes[0, 0], qc, "valid_fraction", "Valid fraction of shared mask"),
            (axes[0, 1], qc, "p50", "Median map intensity"),
            (axes[1, 0], comparisons, "spatial_r", "Rest–Movie spatial r"),
            (axes[1, 1], reliability, "spatial_r", "Within-recording split-half spatial r")):
        ys = [data.loc[data.representation == key, column].dropna().to_numpy() for key in KEYS]
        axis.boxplot([y if len(y) else [np.nan] for y in ys], tick_labels=KEYS, showfliers=False)
        axis.tick_params(axis="x", labelrotation=32, labelsize=7)
        axis.set_title(label)
    figure.tight_layout()
    figure.savefig(run / "cohort_qc.png", dpi=140)
    plt.close(figure)
    good = manifest[manifest.status == "COMPLETE"]
    ids = good.groupby("participant_id").size()
    participant = ids[ids == 16].index[0] if (ids == 16).any() else ids.idxmax()
    subset = good[good.participant_id == participant]
    figure, axes = plt.subplots(8, 3, figsize=(8.5, 19))
    for index, key in enumerate(KEYS):
        rows = subset[subset.method == "reho27"] if key == "reho" else subset[subset.network == key]
        if len(rows) != 2:
            for axis in axes[index]:
                axis.axis("off")
            continue
        maps = []
        for condition in CONDITIONS:
            row = rows[rows.condition == condition].iloc[0]
            values = np.asarray(nib.load(row.path).dataobj, float)
            mask = np.asarray(nib.load(row.validity_mask).dataobj)
            valid = mask > 0 if key == "reho" else (mask & (1 << int(row.validity_bit))) != 0
            maps.append(np.where(valid, values, np.nan))
        z = int(np.argmax((np.isfinite(maps[0]) & np.isfinite(maps[1])).sum(axis=(0, 1))))
        for j, (axis, array, title) in enumerate(zip(axes[index], (*maps, maps[1]-maps[0]),
                                                    ("Rest", "Movie", "Movie − Rest"))):
            lower, upper = (-1, 1) if key != "reho" else (0, 1)
            if j == 2:
                lower, upper = (-2, 2) if key != "reho" else (-1, 1)
            artist = axis.imshow(array[:, :, z].T, origin="lower", cmap="viridis" if lower == 0 else "RdBu_r",
                                 vmin=lower, vmax=upper, interpolation="nearest")
            axis.set_title(f"{key.replace('_', ' ')} · {title}", fontsize=8)
            axis.axis("off")
            figure.colorbar(artist, ax=axis, shrink=.6)
    figure.suptitle(f"Representative participant {participant}")
    figure.tight_layout()
    figure.savefig(run / "representative_maps.png", dpi=130)
    plt.close(figure)


def markdown_table(frame, index=True):
    data = (frame.reset_index() if index else frame).round(4).fillna("")
    cells = [list(map(str, data.columns)), ["---"] * len(data.columns)]
    cells.extend([str(value) for value in row] for row in data.itertuples(index=False, name=None))
    return "\n".join("| " + " | ".join(row) + " |" for row in cells)


def final(run):
    plan = load(run / "plan.json")
    require(not (run / "halt.json").exists(), "Production halted. See halt.json and task logs.")
    require(protected_inputs() == plan["protected"], "Protected frozen input changed")
    atlas = load(run / "atlas_metadata.json")
    require(atlas["alignment"] == "PASS" and
            sha(run / "yeo7_tight_on_fmri_grid.nii.gz") == atlas["resampled_sha256"], "Atlas verification")
    receipts = []
    for pid in plan["participants"]:
        path = run / "participants" / f"{pid}.json"
        require(path.is_file(), f"Missing production receipt: {pid}")
        receipt = load(path)
        require(receipt["participant_id"] == pid and len(receipt["manifest"]) == 16, "Participant receipt mismatch")
        verify_receipt(receipt)
        receipts.append(receipt)
    frames = {name: pd.DataFrame([row for receipt in receipts for row in receipt[name]])
              for name in ("manifest", "qc", "anatomy", "comparisons", "reliability", "sensitivity")}
    manifest, qc = frames["manifest"], frames["qc"]
    comparisons, reliability = frames["comparisons"], frames["reliability"]
    subject_splits = reliability[reliability.scope == "participant"]
    ranks = rank_consistency(reliability)
    metrics = ["valid_fraction", "map_mean", "map_sd", "negative_pct", "seed_coverage"]
    motion = annotated_correlations(qc, ["representation", "condition"], metrics)
    motion += annotated_correlations(qc, ["representation", "condition", "site"], metrics)
    nuisance = qc.groupby(["participant_id", "representation", "site"], as_index=False).agg(
        mean_fd=("mean_fd", "mean"), retained_frames=("retained_frames", "min"))
    change_motion = comparisons.merge(nuisance, on=["participant_id", "representation", "site"])
    change_motion["condition"] = "movie_minus_rest"
    change_metrics = ["spatial_r", "signed_mean", "absolute_mean", "rms_change"]
    motion += annotated_correlations(change_motion, ["representation", "condition"], change_metrics)
    motion += annotated_correlations(change_motion, ["representation", "condition", "site"], change_metrics)
    motion = pd.DataFrame(motion)
    for filename, table in (
            ("representation_manifest.tsv", manifest),
            ("network_connectivity_qc.tsv", qc[qc.representation != "reho"]),
            ("regional_homogeneity_qc.tsv", qc[qc.representation == "reho"]),
            ("anatomical_features.tsv", frames["anatomy"]),
            ("split_half_reliability.tsv", pd.concat([reliability, ranks], ignore_index=True)),
            ("rest_movie_comparisons.tsv", comparisons), ("motion_sensitivity.tsv", motion),
            ("matched_frame_sensitivity.tsv", frames["sensitivity"])):
        tsv(run, filename, table)
    anatomy = frames["anatomy"].assign(feature_missing=lambda x: x["mean"].isna())
    site = qc.groupby(["site", "representation", "condition"]).agg(
        participants=("participant_id", "count"), retained_frames=("retained_frames", "median"),
        valid_fraction=("valid_fraction", "median"), seed_coverage=("seed_coverage", "median"),
        negative_pct=("negative_pct", "median"), median_intensity=("p50", "median"),
        mean_fd=("mean_fd", "median")).join(
            subject_splits.groupby(["site", "representation", "condition"]).spatial_r.median().rename("split_half_r"))
    tsv(run, "site_qc.tsv", site.reset_index())
    representative_plots(run, manifest, qc, comparisons, subject_splits)
    completed = manifest[manifest.status == "COMPLETE"].groupby("method").size().to_dict()
    incomplete = manifest[manifest.status != "COMPLETE"].groupby(["method", "status"]).size()
    output_files = {path for receipt in receipts for path in receipt["files"]}
    outputs_size = sum(Path(path).stat().st_size for path in output_files)
    job = run.name
    limits = dict(cpu_hours=sum(x["cpu_seconds"] for x in receipts)/3600,
                  max_task_rss_gib=max(x["peak_rss_kib"] for x in receipts)/2**20,
                  output_bytes=outputs_size, output_files=len(output_files))
    summary = qc.groupby(["representation", "condition"]).agg(
        valid_fraction=("valid_fraction", "median"), seed_coverage=("seed_coverage", "median"),
        retained_frames=("retained_frames", "median"), negative_pct=("negative_pct", "median"),
        map_median=("p50", "median"))
    consistency = subject_splits.groupby(["representation", "condition"]).agg(
        n_spatial=("spatial_r", "count"), spatial_r=("spatial_r", "median"),
        regional_mean_r=("regional_mean_r", "median"), regional_rms_r=("regional_rms_r", "median"))
    rank_summary = ranks.groupby(["representation", "condition", "feature"]).spearman_r.median().unstack()
    consistency = consistency.join(rank_summary.add_prefix("participant_rank_"))
    change = comparisons.groupby("representation")[["spatial_r", "signed_mean", "absolute_mean", "rms_change"]].median()
    missing = anatomy.groupby(["representation", "condition"]).feature_missing.mean()
    matched = frames["sensitivity"].groupby(["representation", "condition"]).agg(
        n=("spatial_r", "count"), spatial_r=("spatial_r", "median"),
        absolute_difference=("absolute_mean", "median"))
    pooled = motion[motion.site.isna()].copy()
    pooled["absolute_r"] = pooled.spearman_r.abs()
    strongest = pooled.dropna(subset=["absolute_r"]).sort_values("absolute_r", ascending=False).head(12)
    weakest = consistency.loc[consistency.index.get_level_values("condition").isin(CONDITIONS), "spatial_r"].dropna()
    weakest_text = ", ".join(f"{k[0]} {k[1]} ({v:.3f})" for k, v in weakest.nsmallest(4).items())
    report = f"""# Stage 3 connectivity and regional homogeneity production

All {len(receipts)} frozen development participants were processed. The manifest contains
{completed.get('yeo7', 0):,} Yeo FC maps and {completed.get('reho27', 0):,} ReHo maps.
It records {len(manifest)-sum(completed.values()):,} unsupported outputs and zero failed outputs.
Output checksums, protected inputs, geometry, PSC-SD reconstruction and sampled direct calculations passed.

## Atlas and numerical validation

The official Yeo 2011 volumetric tight atlas was resampled by nearest neighbor. The
atlas package's conformed anatomy agreed with the FSL MNI152 2 mm reference at
spatial r = {atlas['fsl_t1_spatial_r']:.4f}. Network overlap with the reference brain
mask ranged from {min(atlas['network_brain_overlap']):.2%} to {max(atlas['network_brain_overlap']):.2%}.
The alignment overlay is in [atlas_alignment.png](atlas_alignment.png).
The maximum PSC-SD error was {qc.psc_sd_max_ulp.max():.4f} float32 ULP (limit 2).
The maximum sampled direct estimator discrepancy was {qc.direct_max_absolute_error.max():.3g}
(absolute tolerance {TOL:g}). Both implementations passed the synthetic checks.

## Coverage and intensity

Values below are medians across participants. The QC tables include coverage, intensity
quantiles, condition-specific frame counts and degenerate signal counts. Seeds had to cover
at least 50 voxels and 50% of their network in the target grid. These are predefined
operational QC requirements. ReHo uses complete 27-voxel neighborhoods. The valid
fraction uses the shared participant mask as denominator.

{markdown_table(summary)}

Unsupported output counts

{markdown_table(incomplete.rename('outputs')) if len(incomplete) else 'All requested maps were supported.'}

## Rest–Movie differences and split-half consistency

Differences use only common valid support. First and second halves are assigned by
the midpoint of the original selected volume window, with at least 75 retained
observations in each half. Each half has its own references and temporal ranks.
Regional consistency compares paired features on common support and requires 10
valid voxels and 50% of the original region. Across-participant consistency is Spearman
rank correlation across subjects for each region, summarized below by the median
over the 63 Harvard–Oxford regions. Participant-level agreement and rank agreement
measure within-recording consistency. Independent test–retest reliability remains unmeasured.

{markdown_table(consistency)}

{markdown_table(change)}

Missing Harvard–Oxford feature fractions

{markdown_table(missing.rename('missing_fraction'))}

## Motion and matched-frame sensitivity

Selected-window mean FD and retained frame counts were related to map coverage,
seed coverage, intensity and Rest–Movie change with Spearman correlations.
For paired change summaries, FD is the two-condition average and frame count is
the smaller condition count. The largest absolute pooled associations are shown
below. Site-specific coverage and motion associations are in the accompanying tables.

{markdown_table(strongest.drop(columns=['site', 'absolute_r']), index=False)}

The temporally distributed matched-frame analysis covered {MATCHED_COUNT} deterministically
selected participants. It compares each full map or change with its matched-frame estimate.

{markdown_table(matched)}

## Interpretation and downstream suitability

FC measures within-participant temporal association. ISC measures across-participant
similarity. The FC reference averages equal-weight standardized seed time series
and excludes each target voxel from its own network reference. The signed correlations
reflect the existing Stage 2 preprocessing without additional smoothing, temporal
filtering or global signal regression. Conventional band-limited resting-state FC
uses a different temporal estimator. Movie correlations can reflect shared stimulus-evoked
coactivation as well as functional relationships. These measures support association
interpretations. Intrinsic and causal neural interpretations require other designs.

ReHo measures local synchronization through raw tie-corrected Kendall W.
Short, motion-censored scans constrain consistency. Both representations are technically
suitable as candidate inputs to downstream predictive investigation using their validity
masks. The lowest observed condition-level median split-half spatial agreements were
{weakest_text or 'unavailable'}. Review network support, split-half change consistency
and motion associations when selecting candidate features. Spatial map similarity alone
cannot establish comparative performance. Predictive effectiveness remains unevaluated.

## Execution and storage

Run {job}.
Participant work used {limits['cpu_hours']:.2f} CPU-hours and peaked at
{limits['max_task_rss_gib']:.2f} GiB RSS. The map trees used {outputs_size / 2**30:.2f} GiB
in {len(output_files):,} files. 

- FC maps and bitwise validity masks in `{OUTPUTS[0]}`
- ReHo maps and validity masks in `{OUTPUTS[1]}`
- Consolidated results in `{run}`

[QC distributions](cohort_qc.png) and [representative maps](representative_maps.png)
"""
    (run / "report.md").write_text(report)
    dump(run / "completion.json", dict(participants=len(receipts), maps=completed,
         unsupported_outputs=len(manifest)-sum(completed.values()), failed_outputs=0,
         verification="PASS", atlas=atlas["alignment"], **limits, prep_job_id=plan["job_id"],
         run_id=job, output_directories=list(map(str, OUTPUTS)),
         report=str(run / "report.md"), report_sha256=sha(run / "report.md")))
    print(f"Verified all {len(receipts)} participants. Report SHA-256 {sha(run / 'report.md')}", flush=True)


def main():
    global ATLAS, OPTIONS, OUTPUTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "prepare", "produce", "final"))
    for name in ("run", "cohort", "harvard-oxford", "yeo-root", "fsl-t1", "fsl-mask",
                 "psc-sd-root", "policy", "stage2-manifest", "project-root"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--shard", type=int)
    OPTIONS = parser.parse_args()
    if OPTIONS.mode == "check":
        synthetic_checks()
        return
    for name, path in vars(OPTIONS).items():
        if name not in {"mode", "shard"}:
            if path is None:
                parser.error("--" + name.replace("_", "-") + " is required")
            setattr(OPTIONS, name, path.absolute())
    run = OPTIONS.run
    ATLAS = OPTIONS.yeo_root
    OUTPUTS = (run / "network_connectivity" / "yeo7_v01",
               run / "regional_homogeneity" / "reho27_v01")
    if OPTIONS.mode == "prepare":
        prepare(run)
    elif OPTIONS.mode == "produce":
        require(OPTIONS.shard is None or 0 <= OPTIONS.shard < SHARDS, "Invalid shard")
        shards = range(SHARDS) if OPTIONS.shard is None else (OPTIONS.shard,)
        for shard in shards:
            production(run, shard)
    else:
        final(run)


if __name__ == "__main__":
    main()
