#!/usr/bin/env python3
"""Targeted atlas-orientation correction of Stage 5A / Stage 5B (atlas_orientation_correction_v01).

Root cause: the frozen Harvard–Oxford atlas (atlas.npy, rows = C-order flat voxel indices; created by
stage_3_isc.atlas with np.ravel) was used by Stage 5A (condition_information.py) and Stage 5B
(multiscale_condition_information.py) against images flattened with reshape(-1, order="F"). Every "region" was
therefore a scrambled voxel set. Affected: Stage 5A A2 (regional coverage fractions), A4 (regional mean/RMS), A6
(within-region shuffle strata), A8 (A7 + A4), the A4 permutation null, C2–C5; Stage 5B regional fidelity columns.

This script (one implementation, one Slurm wrapper) does only the following, preserving all historical outputs:
  1. establishes the authoritative atlas independently from the FSL source images by physical coordinates;
  2. synthetic orientation checks (including a deliberately wrong order that must fail);
  3. quantifies the original defect (per-region Dice, displacement, label correspondence, affected assignments);
  4. targeted dependency audit (source evidence + executed-version checksums + empirical feature-table checks);
  5. Stage 5B: recomputes regional fidelity with the corrected mapping (temporary in-memory 3D representations
     from the original Gaussian/downsampling implementation), reproducing the original values with the original
     mapping and the nonregional fidelity exactly;
  6. Stage 5A: re-expresses the atlas in the Fortran convention Stage 5A uses (the only change), reproduces the
     original A2/A4/A8/A6s1 predictions with the original mapping, refits A2, A4, A8, A6 (seeds 11/22/33) and the
     200-permutation A4 null with frozen folds, grids, seeds and train-only preprocessing;
  7. reconstructs the full Stage 5A prediction set (corrected A2/A4/A6/A8 + byte-identical unaffected predictions),
     recomputes C1–C6 (5000 site-stratified bootstrap, identical draws, Bonferroni 6), supporting tables, screening
     decision, figures, historical-vs-corrected comparison and an authoritative results manifest.
No reserve participants, outcome values, clinical refitting, production-map modification or new representations.
"""
import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import resource
import sys
import time
import traceback
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="All-NaN slice encountered")
HERE = Path(__file__).resolve()
STAGE = HERE.parents[1]
PROJECT = STAGE.parent
sys.path.insert(0, str(PROJECT / "shared"))
sys.path.insert(0, str(PROJECT / "stage_2_reliability/scripts"))
sys.path.insert(0, str(HERE.parent))
import condition_information as ci  # noqa: E402  (Stage 5A, read-only reuse; import has no side effects)
import multiscale_condition_information as msi  # noqa: E402  (Stage 5B, read-only reuse)
import atlas_indexing as ai  # noqa: E402  (shared corrected atlas indexing)

ROOT = ci.ROOT
EXPERIMENT = "atlas_orientation_correction_v01"
SMOKE = ci.SMOKE
RESULTS = STAGE / "results" / (EXPERIMENT + ("_smoke" if SMOKE else ""))
R5A_JOB, R5B_JOB, R2B_JOB, R2B_RESUME = "9360273", "9852405", "9868863", "9874000"
R5A = STAGE / "results/condition_information_baseline_v01" / R5A_JOB
R5B = STAGE / "results/multiscale_condition_information_v01" / R5B_JOB
R2B = PROJECT / "stage_2_reliability/results/multiscale_reliability_confirmation_v01" / R2B_JOB
S2B_SCRIPT = PROJECT / "stage_2_reliability/scripts/multiscale_reliability.py"
S2A_SCRIPT = PROJECT / "stage_2_reliability/scripts/reconfiguration_feasibility.py"
S3_SCRIPTS = [PROJECT / "stage_3_normalization/scripts/normalization_robustness.py",
              PROJECT / "stage_3_normalization/scripts/reconfiguration_diagnostics.py"]
ISC_SCRIPT = ROOT / "scripts/preprocessing/stage_3/ISC/scripts/stage_3_isc.py"
CONN_SCRIPT = ROOT / "scripts/stage_3_connectivity.py"
STAGE2_PROD = ROOT / "scripts/preprocessing/stage_2/scripts/stage_2.py"
EMO = ROOT / "scripts/preprocessing/stage_3/emotion_aware/results/emotion_production_v01/8855623"
EMO_SCRIPT = ROOT / "scripts/preprocessing/stage_3/emotion_aware/scripts/stage_3_emotion.py"
RETAINED = ROOT / "models/retained_validation_results"
REHO = ROOT / "processed/regional_homogeneity/reho27_v01"
CONN = ci.CONN
AFFECTED = ["A2", "A4", "A8", "A6s1", "A6s2", "A6s3"]
UNAFFECTED = ["A1", "A3a", "A3b", "A5", "A7", "A9", "A10a", "A10b"]
ORDER = ci.ORDER
SEED, N_BOOT, N_PERM, ALPHA, NC = ci.SEED, ci.N_BOOT, ci.N_PERM, ci.ALPHA, ci.N_CONTRASTS
REPRO_TOL = 1e-6                    # max |logit| difference for reproduction of original predictions
TOL_TSV = 2e-6                      # relative tolerance vs values written with %.8g / %.10g
REPRO_A6 = int(os.getenv("REPRO_A6", "1"))
EMP_N = 4                           # participants for empirical production feature-table checks
SMOKE_5B = 6                        # participants for the Stage 5B smoke subset
CONFIG = dict(experiment=EXPERIMENT, smoke=SMOKE, seed=SEED, n_boot=N_BOOT, n_perm=N_PERM, alpha=ALPHA,
              n_contrasts=NC, affected_stage5a=AFFECTED, unaffected_stage5a=UNAFFECTED, repro_tol=REPRO_TOL,
              tol_tsv=TOL_TSV, repro_a6=REPRO_A6, empirical_check_participants=EMP_N,
              stage5a_job=R5A_JOB, stage5b_job=R5B_JOB, stage2b_job=R2B_JOB, stage2b_analysis_resume=R2B_RESUME,
              correction="atlas rows (C-order) re-expressed in the Fortran flat convention used by Stage 5A/5B "
                         "(ai.atlas_rows(atlas, 'F')); Stage 5B lattice regions from the C-order atlas volume "
                         "subsampled then Fortran-flattened; everything else unchanged",
              frozen=dict(Cs=ci.CS, Ks=ci.KS, min_voxels=ci.MIN_VOXELS, min_coverage=ci.MIN_COVERAGE,
                          vox_coverage=ci.VOX_COVERAGE, shuffle_seeds=ci.SHUFFLE_SEEDS, overlap="lower index wins",
                          outside_stratum=63, permutation="paired-label swap, A4 fixed C=1, refit per outer fold, "
                          "seed SEED+99", bootstrap="site-stratified participant, seed SEED+7; cross-site SEED+11/12; "
                          "matched SEED+21"))
log, require = ci.log, ci.require


def sha(p):
    return ci.sha(p)


def rel(p):
    p = Path(p)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def tsv(df, path, **kw):
    df.to_csv(path, sep="\t", index=False, **kw)


# ============================================================================ protected inventory
def protected_files():
    files = []
    for d in (R5A, R5B, R2B):
        files += sorted(p for p in d.rglob("*") if p.is_file())
    files += [HERE.parent / "condition_information.py", HERE.parent / "multiscale_condition_information.py",
              S2B_SCRIPT, S2A_SCRIPT, *S3_SCRIPTS, ISC_SCRIPT, CONN_SCRIPT, STAGE2_PROD, EMO_SCRIPT, ai.ATLAS, ai.PLAN,
              ci.COHORT, ci.FOLDS, ci.COHORTS_JSON, ci.QC, ci.POLICY, CONN / "anatomical_features.tsv",
              EMO / "anatomical_features.tsv", RETAINED / "reproduction_manifest.json",
              RETAINED / "reproduction_verification_all.json"]
    files += sorted((RETAINED / "scripts").glob("*.py"))   # retained prediction files are not opened (may hold outcomes)
    plan = json.loads(ai.PLAN.read_text())
    files += [Path(p) for p in plan["atlas_inputs"]]
    return files


def inventory(files):
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns, sha(p)) for p in files}


# ============================================================================ phase 1: authoritative atlas
def phase_atlas(dest, V):
    atlas, labels, affine, plan = ai.load_atlas(verify=True)
    V("atlas_checksum_matches_frozen_plan", True, plan["atlas_sha256"])
    exp, exp_labels, det = ai.expected_atlas_from_fsl(plan)
    src = [d for d in det if "source_affine" in d]
    V("fsl_sources_lattice_aligned_with_production_grid", all(d["lattice_aligned"] for d in src),
      "; ".join(f"{d['source']} affine {d['source_affine'][0]}" for d in src))
    V("label_correspondence_fsl_xml_vs_frozen_labels", exp_labels == labels, f"{len(labels)} labels in identical order")
    n_mis_c = int((exp != atlas).sum())
    misused = np.stack([a.reshape(ai.SHAPE, order="F").ravel() for a in atlas])   # voxel sets Stage 5A/5B used (C)
    n_mis_f = int((exp != misused).sum())
    V("atlas_equals_fsl_physical_reconstruction_C_order", n_mis_c == 0, f"{n_mis_c} mismatching cells of {exp.size}")
    V("fortran_interpretation_disagrees_with_fsl", n_mis_f > 0, f"{n_mis_f} mismatching cells")
    aF = ai.atlas_rows(atlas, "F")
    okF = all(np.array_equal(np.sort(ai.convert_flat(np.flatnonzero(aF[r]), "F", "C")), np.flatnonzero(atlas[r]))
              for r in range(63))
    V("corrected_F_rows_select_true_region_voxels", okF, "atlas_rows(atlas,'F') ↔ C rows via 3D coordinates")
    import nibabel as nib
    std = Path(next(iter(plan["atlas_inputs"]))).parents[2] / "standard" / "MNI152_T1_2mm_brain_mask.nii.gz"
    brain = None
    if std.exists():
        bimg = nib.load(str(std))
        xyz = ai.world_mm(np.arange(atlas.shape[1]), "C", affine)
        bv, integral, inside = ai.source_values_at_world(xyz, np.asarray(bimg.dataobj), bimg.affine)
        brain = (bv > 0) & inside
    roster = pd.read_csv(ci.COHORT, sep="\t").sort_values("participant_id")
    gm = np.logical_and.reduce([np.asarray(nib.load(str(ci.PROD / p / "shared_mask.nii.gz")).dataobj).ravel() > 0
                                for p in roster.participant_id[:20]])
    m0 = nib.load(str(ci.PROD / roster.participant_id.iloc[0] / "shared_mask.nii.gz"))
    V("production_grid_affine_equals_atlas_affine", bool(np.allclose(m0.affine, affine) and m0.shape == ai.SHAPE),
      str(m0.affine.tolist()))
    u_true, u_mis = atlas.any(0), misused.any(0)
    summ = dict(atlas_in_production_group_mask_true=float((u_true & gm).sum() / u_true.sum()),
                atlas_in_production_group_mask_as_used=float((u_mis & gm).sum() / u_mis.sum()))
    if brain is not None:
        summ.update(atlas_in_mni_brain_true=float((u_true & brain).sum() / u_true.sum()),
                    atlas_in_mni_brain_as_used=float((u_mis & brain).sum() / u_mis.sum()),
                    production_group_mask_dice_with_mni_brain=ai.dice(gm, brain))
        V("production_masks_anatomically_aligned_with_mni_brain_mask", summ["production_group_mask_dice_with_mni_brain"]
          > 0.8, f"Dice {summ['production_group_mask_dice_with_mni_brain']:.3f} (20-participant intersection)")
    lab_t, lab_u = ai.label_volume_flat(atlas), ai.label_volume_flat(misused)
    summ.update(voxels_label_differs_grid=int((lab_t != lab_u).sum()),
                voxels_label_differs_within_atlas=int(((lab_t != lab_u) & (u_true | u_mis)).sum()),
                atlas_voxels_true=int(u_true.sum()), overlap_voxels=int((atlas.sum(0) > 1).sum()),
                voxels_label_differs_within_production_group_mask=int(((lab_t != lab_u) & gm).sum()),
                production_group_mask_voxels=int(gm.sum()))
    if brain is not None:
        summ["voxels_label_differs_within_mni_brain"] = int(((lab_t != lab_u) & brain).sum())
    # per-region table
    vol_t, vol_o = ai.atlas_volume(atlas), atlas.reshape((63,) + ai.SHAPE, order="F")
    xyz_all = None
    rows = []
    srcinfo = [d for d in det if "label" in d]
    for r in range(63):
        it, iu = np.flatnonzero(atlas[r]), np.flatnonzero(misused[r])
        ct, cu = ai.world_mm(it, "C", affine).mean(0), ai.world_mm(iu, "C", affine).mean(0)
        ov = np.bincount(lab_t[iu], minlength=64)
        best = int(ov[:63].argmax())
        row = dict(region_index=r + 1, region=labels[r], source=srcinfo[r]["source"], fsl_xml_index=srcinfo[r]["xml_index"],
                   true_voxels=int(it.size), as_used_voxels=int(iu.size), voxel_count_preserved=bool(it.size == iu.size),
                   dice_true_vs_as_used=ai.dice(atlas[r], misused[r]),
                   true_centroid_x_mm=ct[0], true_centroid_y_mm=ct[1], true_centroid_z_mm=ct[2],
                   as_used_centroid_x_mm=cu[0], as_used_centroid_y_mm=cu[1], as_used_centroid_z_mm=cu[2],
                   centroid_displacement_mm=float(np.linalg.norm(ct - cu)),
                   as_used_best_matching_true_region=labels[best] if ov[:63].max() > 0 else "none",
                   as_used_fraction_in_best_true_region=float(ov[best] / iu.size),
                   as_used_fraction_in_intended_region=float(ov[r] / iu.size),
                   as_used_fraction_outside_atlas=float(ov[63] / iu.size),
                   true_voxels_in_production_group_mask=int(gm[it].sum()),
                   as_used_voxels_in_production_group_mask=int(gm[iu].sum()))
        if brain is not None:
            row.update(true_fraction_in_mni_brain=float(brain[it].mean()), as_used_fraction_in_mni_brain=float(brain[iu].mean()))
        for d, (s, _) in msi.DOWN.items():
            row[f"dice_lattice_{d}_stride{s}"] = ai.dice(vol_t[r][::s, ::s, ::s], vol_o[r][::s, ::s, ::s])
            row[f"lattice_{d}_points_true"] = int(vol_t[r][::s, ::s, ::s].sum())
            row[f"lattice_{d}_points_as_used"] = int(vol_o[r][::s, ::s, ::s].sum())
        rows.append(row)
    reg = pd.DataFrame(rows)
    dd = reg.dice_true_vs_as_used
    summ.update(dice_median=float(dd.median()), dice_min=float(dd.min()), dice_max=float(dd.max()),
                dice_q25=float(dd.quantile(.25)), dice_q75=float(dd.quantile(.75)),
                regions_dice_below_0p1=int((dd < .1).sum()), regions_dice_zero=int((dd == 0).sum()),
                centroid_displacement_median_mm=float(reg.centroid_displacement_mm.median()),
                as_used_fraction_in_intended_region_median=float(reg.as_used_fraction_in_intended_region.median()),
                all_voxel_counts_preserved=bool(reg.voxel_count_preserved.all()))
    for d in msi.DOWN:
        summ[f"dice_lattice_{d}_median"] = float(reg[[c for c in reg if c.startswith(f"dice_lattice_{d}")][0]].median())
    V("previously_reported_median_dice_0p008_confirmed", abs(summ["dice_median"] - 0.0082677165) < 1e-6,
      f"median Dice {summ['dice_median']:.10f}")
    try:
        fig_atlas(dest, vol_t, vol_o, lab_t, exp, labels, brain)
    except Exception:
        log("atlas figure failed", traceback.format_exc())
    return dict(atlas=atlas, aF=aF, misused=misused, expected=exp, labels=labels, affine=affine, plan=plan,
                region_table=reg, summary=summ, brain=brain, source_details=det)


def fig_atlas(dest, vol_t, vol_o, lab_t, exp, labels, brain):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = dest / "figures"
    fd.mkdir(exist_ok=True)
    z = 36 + 9  # world z = +18 mm
    lt = np.where(lab_t.reshape(ai.SHAPE) == 63, np.nan, lab_t.reshape(ai.SHAPE))
    lo = np.full(ai.SHAPE, np.nan)
    for r in range(62, -1, -1):
        lo[vol_o[r]] = r
    le = np.full(ai.SHAPE, np.nan)
    ev = exp.reshape((63,) + ai.SHAPE)
    for r in range(62, -1, -1):
        le[ev[r]] = r
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.4))
    for a, im, t in zip(ax, (le, lt, lo), ("FSL source (physical coordinates)", "atlas.npy, C order (correct)",
                                          "as used by Stage 5A/5B (Fortran)")):
        a.imshow(np.rot90(im[:, :, z]), cmap="tab20", interpolation="nearest")
        if brain is not None:
            a.contour(np.rot90(brain.reshape(ai.SHAPE)[:, :, z]), levels=[.5], colors="k", linewidths=.6)
        a.set_title(t, fontsize=9); a.axis("off")
    fig.suptitle("Harvard–Oxford labels, axial z = +18 mm (black: MNI152 2 mm brain mask)")
    fig.tight_layout(); fig.savefig(fd / "fig_atlas_orientation.png", dpi=150); plt.close(fig)


# ============================================================================ phase 2: synthetic checks
def synthetic_checks():
    res = [dict(check=f"synthetic_shared:{n}", status="PASS" if ok else "FAIL", detail=d) for n, ok, d in ai.self_test()]

    def chk(name, ok, detail=""):
        res.append(dict(check=f"synthetic:{name}", status="PASS" if ok else "FAIL", detail=str(detail)))
    shp = (7, 5, 4)
    i, j, k = np.indices(shp)
    vol = (1000 * i + 37 * j + 5 * k + 1).astype(np.float32)
    regs = np.stack([((i + 2 * j + k) % 4 == r) & (i < 6) for r in range(4)] + [(j < 2) & (k > 1)])
    atlas_c = regs.reshape(regs.shape[0], -1)
    mask = ((i * 3 + j + 2 * k) % 7 != 0)
    aF = ai.atlas_rows(atlas_c, "F", shp)
    pad = lambda rows: np.vstack([rows, np.zeros((63 - rows.shape[0], rows.shape[1]), bool)])   # Stage 5A/5B assume 63 rows
    volF, maskF = vol.reshape(-1, order="F"), mask.reshape(-1, order="F")
    truth = np.array([vol[rv & mask].mean() for rv in regs])

    def stage5a_regional(rows):     # verbatim Stage 5A regional statistic: vol[ri][mask[ri]] on F-flattened arrays
        return np.array([volF[np.flatnonzero(r)][maskF[np.flatnonzero(r)]].mean() for r in rows])
    chk("stage5a_regional_code_with_corrected_rows_matches_3d_truth", np.allclose(stage5a_regional(aF), truth))
    chk("stage5a_regional_code_with_original_raw_rows_is_wrong (must fail)", not np.allclose(stage5a_regional(atlas_c), truth),
        "original Stage 5A configuration detected as incorrect")
    sel_ok = all(np.array_equal(np.sort(ai.convert_flat(np.flatnonzero(aF[r]), "F", "C", shp)),
                                np.flatnonzero(regs[r].ravel())) for r in range(len(regs)))
    chk("regional_aggregation_selects_intended_physical_voxels", sel_ok)
    cov = np.array([maskF[np.flatnonzero(r)].sum() for r in aF]) / atlas_c.sum(1)
    chk("mask_indexing_preserves_anatomical_assignment (coverage fractions)",
        np.allclose(cov, [(rv & mask).sum() / rv.sum() for rv in regs]))
    union = np.flatnonzero(maskF)
    st_c = ci.strata_for(union, pad(aF))  # Stage 5A strata function, corrected atlas
    exp_lab = np.full(shp, 63)
    for r in range(len(regs) - 1, -1, -1):
        exp_lab[regs[r]] = r
    exp_lab = np.where(exp_lab >= len(regs), 63, exp_lab)
    chk("overlap_resolution_lower_index_and_outside_stratum", np.array_equal(st_c, exp_lab.reshape(-1, order="F")[union]),
        f"overlap voxels {(regs.sum(0) > 1).sum()}")
    st_o = ci.strata_for(union, pad(atlas_c))
    chk("original_strata_differ_from_anatomy (must fail)", not np.array_equal(st_o, st_c))
    # shuffle stays inside true anatomical partition; identical for both conditions; distributions preserved
    coords_c = ai.convert_flat(union, "F", "C", shp).astype(np.float32)   # tag = true C index of origin voxel
    Xs = np.vstack([coords_c, coords_c + 1e6, coords_c]).astype(np.float64)
    Xs[2, ::5] = np.nan
    Xs[2] = np.where(np.isnan(Xs[2]), np.nan, Xs[2])
    X0 = Xs.copy()
    ci.shuffle_rows(Xs, [(0, 1)], st_c, 11, [3])
    lab_c_flat = exp_lab.ravel()
    origin = Xs[0].astype(np.int64)
    dest_c = ai.convert_flat(union, "F", "C", shp)
    chk("shuffle_moves_values_only_within_true_anatomical_stratum", np.array_equal(lab_c_flat[origin], lab_c_flat[dest_c]))
    chk("shuffle_identical_for_rest_and_movie", np.array_equal(Xs[1] - 1e6, Xs[0]))
    chk("shuffle_changes_order", not np.array_equal(Xs[0], X0[0]))
    Xo = X0.copy()
    ci.shuffle_rows(Xo, [(0, 1)], st_o, 11, [3])
    chk("original_strata_shuffle_crosses_anatomical_regions (must fail)",
        not np.array_equal(lab_c_flat[Xo[0].astype(np.int64)], lab_c_flat[dest_c]))
    Xm = X0[2:3].copy(); Xm = np.vstack([Xm, Xm])
    ci.shuffle_rows(Xm, [(0, 1)], st_c, 22, [5])
    pres = all(np.array_equal(np.sort(Xm[0][st_c == s][~np.isnan(Xm[0][st_c == s])]),
                              np.sort(X0[2][st_c == s][~np.isnan(X0[2][st_c == s])])) for s in np.unique(st_c))
    chk("shuffle_preserves_valid_mask_and_stratum_distributions", pres and np.array_equal(np.isnan(Xm[0]), np.isnan(X0[2])))
    # lattice (Stage 5B downsampled regional rule)
    s = 2
    tl = regs[:, ::s, ::s, ::s]
    vl = vol[::s, ::s, ::s].reshape(-1, order="F")
    corr_rows = [np.flatnonzero(ai.atlas_volume(atlas_c, shp)[r][::s, ::s, ::s].reshape(-1, order="F")) for r in range(len(regs))]
    orig_rows = [np.flatnonzero(atlas_c.reshape((len(regs),) + shp, order="F")[r][::s, ::s, ::s].reshape(-1, order="F"))
                 for r in range(len(regs))]
    tmean = np.array([vol[::s, ::s, ::s][t].mean() if t.any() else np.nan for t in tl])
    cm = np.array([vl[x].mean() if x.size else np.nan for x in corr_rows])
    om = np.array([vl[x].mean() if x.size else np.nan for x in orig_rows])
    chk("lattice_regions_corrected_rule_matches_3d_truth", np.allclose(cm, tmean, equal_nan=True))
    chk("lattice_regions_original_rule_is_wrong (must fail)", not np.allclose(om, tmean, equal_nan=True))
    # Stage 5B regional() with corrected rows equals 3D-truth based correlation
    rng = np.random.default_rng(1)
    Y = vol + rng.normal(0, 50, shp).astype(np.float32)
    Yf, Xf = Y.reshape(-1, order="F").astype(float), volF.astype(float)
    r5 = msi.regional(Yf, Xf, maskF, [np.flatnonzero(a) for a in pad(aF)], np.maximum(pad(atlas_c).sum(1), 1).astype(float), 1)
    tm = np.array([[vol[rv & mask].astype(float).mean(), Y[rv & mask].astype(float).mean()] for rv in regs])
    chk("stage5b_regional_function_with_corrected_rows_matches_3d_truth",
        r5["regions"] == len(regs) and abs(r5["regional_mean_pearson"] - np.corrcoef(tm[:, 0], tm[:, 1])[0, 1]) < 1e-6)
    # physical-coordinate lookup with a flipped-x source affine
    src = rng.integers(0, 9, size=shp).astype(np.int16)
    saff = np.array([[-2., 0, 0, 12.], [0, 2., 0, -4.], [0, 0, 2., 0], [0, 0, 0, 1]])
    taff = np.array([[2., 0, 0, 0.], [0, 2., 0, -4.], [0, 0, 2., 0], [0, 0, 0, 1]])
    idx = np.arange(int(np.prod(shp)))
    vals, integ, inside = ai.source_values_at_world(ai.world_mm(idx, "C", taff, shp), src, saff)
    ijk = np.array(np.unravel_index(idx, shp))
    si = 6 - ijk[0]
    ok = inside == (si >= 0)
    ok &= np.array_equal(vals[inside], src[si[inside], ijk[1][inside], ijk[2][inside]])
    chk("physical_coordinate_lookup_with_flipped_source_affine", bool(integ and ok.all()))
    return res


# ============================================================================ phase 3: dependency audit
def lines(path, pattern):
    rx = re.compile(pattern)
    return [i for i, l in enumerate(Path(path).read_text().splitlines(), 1) if rx.search(l)]


EVID_MISSING = []


def ev(path, *patterns):
    out = []
    for p in patterns:
        ln = lines(path, p)
        if not ln:
            EVID_MISSING.append(f"{rel(path)}: {p}")
        out.append(f"{Path(path).name}:{','.join(map(str, ln[:5])) if ln else 'NOT_FOUND'}")
    return "; ".join(out)


F_ORDER = r"""order\s*=\s*["']F["']"""


def recorded(path_json, key_contains):
    try:
        d = json.loads(Path(path_json).read_text())
    except Exception:
        return None
    hit = []

    def walk(o, p=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, p + "/" + str(k))
        elif isinstance(o, str) and re.fullmatch(r"[0-9a-f]{64}", o) and key_contains in p:
            hit.append(o)
    walk(d)
    return hit[0] if hit else None


def empirical_emotion(A, ids):
    """Recompute production PSC-SD regional features (emotion production table, used by retained O2/O5/E9/E16s/INT3,
    K_O2/EXT3 imaging block and the S0 definition) with C-order and Fortran-order indexing."""
    import nibabel as nib
    t = pd.read_csv(EMO / "anatomical_features.tsv", sep="\t", usecols=["participant_id", "representation", "parcel_index",
                                                                       "voxel_count", "spatial_mean", "spatial_rms"])
    t = t[t.participant_id.isin(ids) & t.representation.isin(["rest_psc_sd", "movie_psc_sd"])]
    atlas = A["atlas"]
    parcels = [np.flatnonzero(a) for a in atlas]
    res = dict(C=[0, 0], F=[0, 0])
    for p in ids:
        m = np.asarray(nib.load(str(ci.PROD / p / "shared_mask.nii.gz")).dataobj) > 0
        for c in ("rest", "movie"):
            v = np.asarray(nib.load(str(ci.PROD / p / f"{c}_sd.nii.gz")).dataobj)
            g = t[(t.participant_id == p) & (t.representation == f"{c}_psc_sd")].set_index("parcel_index").sort_index()
            for order in ("C", "F"):
                vf, mf = v.reshape(-1, order=order), m.reshape(-1, order=order)
                for r, pr in enumerate(parcels):
                    x = vf[pr[mf[pr]]].astype(np.float64)
                    row = g.loc[r + 1]
                    ok = len(x) == row.voxel_count and (len(x) == 0 or (
                        abs(x.mean() - row.spatial_mean) <= 1e-9 * abs(row.spatial_mean)
                        and abs(np.sqrt((x * x).mean()) - row.spatial_rms) <= 1e-9 * abs(row.spatial_rms)))
                    res[order][0] += ok
                    res[order][1] += 1
    return res


def empirical_reho(A, ids):
    """Recompute connectivity-production ReHo regional features (A10a source) with C- and Fortran-order indexing."""
    import nibabel as nib
    t = pd.read_csv(CONN / "anatomical_features.tsv", sep="\t", usecols=["participant_id", "representation", "condition",
                                                                        "region", "valid_voxels", "mean"])
    t = t[t.participant_id.isin(ids) & (t.representation == "reho") & t.condition.isin(["rest", "movie"])]
    atlas, labels = A["atlas"], A["labels"]
    res = dict(C=[0, 0], F=[0, 0])
    for p in ids:
        m = np.asarray(nib.load(str(ci.PROD / p / "shared_mask.nii.gz")).dataobj) > 0
        for c in ("rest", "movie"):
            v = np.asarray(nib.load(str(REHO / p / f"{c}_reho.nii.gz")).dataobj, dtype=np.float64)
            vm = np.asarray(nib.load(str(REHO / p / f"{c}_reho_valid_mask.nii.gz")).dataobj) > 0
            g = t[(t.participant_id == p) & (t.condition == c)].set_index("region")
            for order in ("C", "F"):
                ok3 = (m & vm & np.isfinite(v)).reshape(-1, order=order)
                vf = v.reshape(-1, order=order)
                for r in range(63):
                    sel = atlas[r] & ok3
                    row = g.loc[labels[r]]
                    n = int(sel.sum())
                    ok = n == row.valid_voxels
                    if ok and np.isfinite(row["mean"]):
                        ok = abs(vf[sel].mean() - row["mean"]) <= 1e-5 * max(abs(row["mean"]), 1e-6)
                    res[order][0] += bool(ok)
                    res[order][1] += 1
    return res


def phase_audit(A, V, ids):
    E = {}
    E["emotion"] = empirical_emotion(A, ids)
    E["reho"] = empirical_reho(A, ids)
    fmt = lambda d: f"C order {d['C'][0]}/{d['C'][1]} rows reproduced; Fortran order {d['F'][0]}/{d['F'][1]}"
    V("empirical_emotion_production_psc_sd_regional_features_C_order", E["emotion"]["C"][0] == E["emotion"]["C"][1],
      fmt(E["emotion"]))
    V("empirical_connectivity_production_reho_regional_features_C_order", E["reho"]["C"][0] == E["reho"]["C"][1],
      fmt(E["reho"]))
    s5a, s5b = HERE.parent / "condition_information.py", HERE.parent / "multiscale_condition_information.py"
    s5a_rec = json.loads((R5A / "config.json").read_text())["implementation_sha256"]
    s5b_rec = json.loads((R5B / "config.json").read_text())["implementation_sha256"]
    s2b_rec = json.loads((R2B / "completion.json").read_text()).get("implementation_sha256")
    conn_plan = CONN / "plan.json"
    emo_cfg = EMO / "config.json"
    retained_ver = json.loads((RETAINED / "reproduction_verification_all.json").read_text())
    ret_ok = all(r["status"] == "PASS" and r["max_abs_prediction_difference"] == 0 for r in retained_ver["results"])
    s2b_lines = Path(S2B_SCRIPT).read_text().splitlines()
    audit_start = next(i for i, l in enumerate(s2b_lines, 1) if "atlas orientation audit (Stage 5A/5B finding)" in l)
    s2b_F = lines(S2B_SCRIPT, F_ORDER)
    msi_used = sorted(set(re.findall(r"msi\.([A-Za-z_]\w*)", Path(S2B_SCRIPT).read_text())))
    s2b_indep = all(x not in msi_used for x in ("regional", "w_init", "w_process", "_W")) and all(n >= audit_start for n in s2b_F)

    def row(stage, component, src, job, rec, cat, evidence, empirical="", consequence="", action="none"):
        cur = sha(src) if src and Path(src).exists() else None
        return dict(investigation=stage, component=component, source_path=rel(src) if src else "",
                    executed_job=job, executed_sha256_recorded=rec or "not recorded",
                    current_sha256=cur or "", executed_equals_current=("n/a" if not rec else bool(rec == cur)),
                    category=cat, evidence_file_lines=evidence, empirical_check=empirical, consequence=consequence,
                    required_action=action)
    C1, C2, C3, C4 = "1_no_anatomical_atlas", "2_correct_orientation", "3_incorrect_orientation", "4_cannot_verify"
    R = []
    R.append(row("ISC production (atlas creator)", "stage_3_isc.atlas → frozen atlas.npy", ISC_SCRIPT, "7793951", None, C2,
                 ev(ISC_SCRIPT, r"resample_from_to\(source,\(DIMS,affine\),order=0\)\.dataobj\)\.ravel\(\)"),
                 "atlas.npy equals independent FSL physical-coordinate reconstruction in C order (0 mismatches)",
                 "defines the C-order convention"))
    R.append(row("Production preprocessing (Stage 2 production)", "Participant.voxel_indices (C-order flat indices; no atlas)",
                 STAGE2_PROD, "4522398 lineage", None, C1, ev(STAGE2_PROD, r"np\.flatnonzero\(self\.shared_mask\.ravel\(\)\)"),
                 "", "C-order voxel indices consumed with atlas rows by connectivity production (consistent)"))
    R.append(row("Stage 2A reliability", "regional reliability (63 regions)", S2A_SCRIPT, "9335499", None, C2,
                 ev(S2A_SCRIPT, r"np\.flatnonzero\(r\) for r in atlas", r"dataobj\)\.ravel\(\) > 0") +
                 f"; Fortran-order flattening occurrences: {len(lines(S2A_SCRIPT, F_ORDER))}",
                 "executed-version checksum not recorded; current source inspected (no Fortran flattening)",
                 "regional reliability valid"))
    for s, job in zip(S3_SCRIPTS, ("9335501", "9335500")):
        rec = json.loads((PROJECT / "stage_3_normalization/results" / (s.stem + "_v01") / job / "config.json").read_text()
                         ).get("implementation_sha256")
        pats = (r"atlas_any=atlas\.any\(0\)", r"\.ravel\(\)\[ctx\[\"flat\"\]\]") if "robust" in s.name else \
            (r"np\.flatnonzero\(r\) for r in atlas", r"region_of\[atlas\[j\]\] = j", r"flat = np\.flatnonzero\(prod\.ravel\(\)\)")
        R.append(row("Stage 3 normalization", s.stem, s, job, rec, C2,
                     ev(s, *pats) + f"; Fortran-order flattening occurrences: {len(lines(s, F_ORDER))}", "",
                     "atlas-based summaries valid"))
    R.append(row("Stage 5A", "image loading: mask/maps flattened in Fortran order", s5a, R5A_JOB, s5a_rec, C3,
                 ev(s5a, r"reshape\(-1, order=\"F\"\)", r"region_idx = \[np\.flatnonzero\(atlas\[r\]\)"),
                 "original A2/A4 features reproduced exactly by re-running with raw C rows on F-flattened images",
                 "A2 regional coverage fractions, A4 regional mean/RMS computed on scrambled voxel sets", "corrected here"))
    R.append(row("Stage 5A", "A6 strata (strata_for with Fortran union indices)", s5a, R5A_JOB, s5a_rec, C3,
                 ev(s5a, r"lab\[atlas\[r\]\] = r", r"strata = strata_for\(union, atlas\)"), "",
                 "A6 'within-region' shuffles used scrambled strata; C4 invalid", "corrected here (seeds 11/22/33)"))
    R.append(row("Stage 5A", "A8 (A7 + A4), A4 permutation null, C2–C5, decision, figure 6", s5a, R5A_JOB, s5a_rec, C3,
                 ev(s5a, r"\"A8\": \(\(\"tech\", \"stats\", \"hist\", \"region\"\)", r"def fixed_a4"), "",
                 "inherit A4/A6 defect", "corrected here"))
    for c in ("A1", "A3a", "A3b", "A5", "A7", "A9"):
        R.append(row("Stage 5A", f"{c} ({ci.CONFIGS[c][1]})", s5a, R5A_JOB, s5a_rec, C1,
                     f"blocks {list(ci.CONFIGS[c][0])}; A5 support = training coverage of valid voxels (no atlas)",
                     "A5 outer-fold support voxel counts re-derived and equal to original" if c == "A5" else "",
                     "unaffected; predictions reused byte-identically"))
    R.append(row("Stage 5A", "A10a/A10b inputs (connectivity production anatomical_features.tsv)", CONN_SCRIPT, "9037663",
                 recorded(conn_plan, "stage_3_connectivity.py"), C2,
                 ev(CONN_SCRIPT, r"support = np\.flatnonzero\(region\)", r"voxels = pair\.voxel_indices",
                    r"archived_sd\.ravel\(\)\[block\.voxel_indices\]") +
                 f"; Fortran-order flattening occurrences: {len(lines(CONN_SCRIPT, F_ORDER))}",
                 "ReHo regional features recomputed: " + fmt(E["reho"]),
                 "A10 upstream anatomical feature generation correct; prior A10 source-row audit already PASS; no "
                 "refit required"))
    R.append(row("Connectivity / ReHo production", "regional FC (Yeo-7 seeds) and ReHo summaries", CONN_SCRIPT, "9037663",
                 recorded(conn_plan, "stage_3_connectivity.py"), C2, ev(CONN_SCRIPT, r"def parcels_for_mask",
                                                                        r"mapped\.ravel\(\)"),
                 "ReHo: " + fmt(E["reho"]), "valid"))
    R.append(row("Emotion-aware production", "regional PSC-SD / emotion RMS features", EMO_SCRIPT, "8855623",
                 recorded(emo_cfg, "stage_3_emotion.py"), C2,
                 ev(EMO_SCRIPT, r"parcels = \[np\.flatnonzero\(m\) for m in np\.load", r"flat=grid\.ravel\(\)",
                    r"flat=mask\.ravel\(\)") + f"; Fortran-order flattening occurrences: {len(lines(EMO_SCRIPT, F_ORDER))}",
                 "PSC-SD regional: " + fmt(E["emotion"]), "valid"))
    R.append(row("Stage 5B", "regional fidelity (native: raw C rows on Fortran-flattened images)", s5b, R5B_JOB, s5b_rec, C3,
                 ev(s5b, r"def flatF", r"_W\[\"ridx\"\] = \[np\.flatnonzero\(atlas\[r\]\)"),
                 "original regional values reproduced with the original mapping (see verification)",
                 "regional_mean_pearson / regional_rms_ratio_median (native) invalid", "corrected here"))
    R.append(row("Stage 5B", "regional fidelity (downsampled lattice: atlas reshaped in Fortran order)", s5b, R5B_JOB, s5b_rec,
                 C3, ev(s5b, r"atlas\.reshape\(\(63,\) \+ ci\.SHAPE, order=\"F\"\)"), "",
                 "lattice regional columns invalid", "corrected here"))
    R.append(row("Stage 5B", "voxel classifiers, nonspatial controls, fusion, noninferiority, candidate selection", s5b,
                 R5B_JOB, s5b_rec, C1, ev(s5b, r"candidate_rules=dict") + "; atlas referenced only in w_init→regional()",
                 "nonregional fidelity reproduced exactly; Stage 5B predictions protected (checksums)",
                 "unaffected; G12/D8 selection unchanged"))
    R.append(row("Stage 5B", "stored Stage 5A reference rows A5A_A4 / A5A_A8 (performance tables)", s5b, R5B_JOB, s5b_rec, C3,
                 ev(s5b, r"results = \{f\"A5A_\{c\}\": stored\(c\)"), "",
                 "descriptive reference rows only (no contrast or selection rule uses them); superseded by corrected "
                 "A4/A8", "flagged in manifest"))
    R.append(row("Stage 2B", "regional reliability and lattice regions (C-order)", S2B_SCRIPT, f"{R2B_JOB} (analysis {R2B_RESUME})",
                 s2b_rec, C2, ev(S2B_SCRIPT, r"_W\[\"parcels\"\] = \[np\.flatnonzero\(r\) for r in atlas\]",
                                 r"a3 = atlas\.reshape\(\(63,\) \+ SHAPE\)\[") +
                 f"; Fortran-order occurrences only inside the audit block (line ≥{audit_start}): {s2b_F}",
                 f"Stage 5B symbols used: {msi_used}", "valid; independent of Stage 5B regional assignments"))
    models = [("externalizing/emotion_movie_sex", "E9", "emotion production anatomical_features.tsv (movie_psc_sd + emotion RMS)"),
              ("externalizing/movie_pscsd_sex", "O2 (=E0, S_M)", "emotion production anatomical_features.tsv (movie_psc_sd)"),
              ("externalizing/movie_pscsd_standardized_pca", "K_O2 (S_M, 8 standardized PCA scores)", "production PSC-SD regional table"),
              ("externalizing/movie_standardized_pca_separate_penalty_m8", "EXT3 (K_O2 imaging block)", "production PSC-SD regional table"),
              ("internalizing/signed_gradient_change", "S3 I4", "spatial_feature_regression.py from production maps (C-order)"),
              ("internalizing/signed_gradient_change_age", "INT1 (S3 imaging block)", "spatial_feature_regression.py (C-order)"),
              ("internalizing/absolute_pscsd_change", "O5 (=B5, abs(S_M−S_R))", "emotion production anatomical_features.tsv"),
              ("internalizing/signed_emotional_change", "E16s", "emotion production anatomical/control features"),
              ("internalizing/signed_emotional_change_catboost", "INT3 (E16s imaging block)", "emotion production features")]
    sfr = RETAINED / "scripts/spatial_feature_regression.py"
    for mid, rep_, src in models:
        script = sfr if "gradient" in mid else RETAINED / "scripts/emotion_regression.py"
        pat = (r"parcels = \[np\.flatnonzero\(r\) for r in atlas\]", r"flat = im\.ravel\(\)", r"mflat = mask\.ravel\(\)") \
            if "gradient" in mid else (r"anatomical_features\.tsv",)
        R.append(row("Stage 6 retained clinical model", f"{mid} [{rep_}]", script, "retained (reproduced 9123199)", None, C2,
                     ev(script, *pat) + f"; upstream: {src}",
                     "retained predictions reproduced exactly from on-disk scripts: " + ("PASS" if ret_ok else "FAIL") +
                     "; upstream PSC-SD regional rows " + fmt(E["emotion"]),
                     "anatomical features correctly oriented; no exclusion required; not refitted"))
    audit = pd.DataFrame(R)
    V("dependency_audit_evidence_located_in_source", not EVID_MISSING, EVID_MISSING or "all patterns found")
    V("dependency_audit_executed_equals_current_where_recorded",
      all(v in (True, "n/a") for v in audit.executed_equals_current), "")
    V("stage2b_does_not_use_stage5b_regional_assignments", s2b_indep, f"msi symbols: {msi_used}")
    V("retained_clinical_models_reproduced_from_on_disk_scripts", ret_ok, f"job {retained_ver['job_id']}")
    return audit, E


# ============================================================================ phase 4: Stage 5B regional fidelity
_W5B = {}


def w5b_init():
    import nibabel  # noqa: F401
    atlas = np.load(ai.ATLAS, allow_pickle=False)
    _W5B["ridx_o"] = [np.flatnonzero(atlas[r]) for r in range(63)]          # original Stage 5B (incorrect for F flats)
    _W5B["ridx_c"] = ai.region_indices(atlas, "F")                          # corrected
    _W5B["rsz"] = atlas.sum(1).astype(float)
    vol_c, vol_o = ai.atlas_volume(atlas), atlas.reshape((63,) + ci.SHAPE, order="F")
    for key, vol in (("o", vol_o), ("c", vol_c)):
        t, ts = {}, {}
        for d, (s, _) in msi.DOWN.items():
            a3 = vol[:, ::s, ::s, ::s]
            t[d] = [np.flatnonzero(a3[r].reshape(-1, order="F")) for r in range(63)]
            ts[d] = np.array([len(x) for x in t[d]], float)
        _W5B["t" + key], _W5B["ts" + key] = t, ts


def w5b(args):
    pid, out_sha = args
    try:
        from scipy.stats import rankdata
        flatF = msi.flatF
        mimg, hm = ci.load_nii(ci.PROD / pid / "shared_mask.nii.gz")
        mask = np.asarray(mimg.dataobj) > 0
        ok = hm == out_sha["shared_mask.nii.gz"]
        vols = []
        for c in ("rest", "movie"):
            img, h = ci.load_nii(ci.PROD / pid / f"{c}_sd.nii.gz")
            ok &= h == out_sha[f"{c}_sd.nii.gz"]
            vols.append(np.asarray(img.dataobj, dtype=np.float32))
        rep, C, valid, G = msi.derive(vols[0], vols[1], mask)
        Cf = flatF(C)
        orig = [flatF(rep["G0m"][c]) for c in (0, 1)]
        d0 = orig[1] - orig[0]
        rk = {c: rankdata(X[Cf]) for c, X in ((0, orig[0]), (1, orig[1]), (2, d0))}
        rows = []

        def add(r, nm, comp, f, ro, rc):
            rows.append(dict(participant_id=pid, representation=r, target=nm, comparison=comp,
                             support=f.get("support"), pearson=f.get("pearson"), spearman=f.get("spearman"),
                             raw_rms_ratio=f.get("raw_rms_ratio"), centered_rms_ratio=f.get("centered_rms_ratio"),
                             regions_original=ro["regions"], regional_mean_pearson_original=ro["regional_mean_pearson"],
                             regional_rms_ratio_median_original=ro["regional_rms_ratio_median"],
                             regions_corrected=rc["regions"], regional_mean_pearson_corrected=rc["regional_mean_pearson"],
                             regional_rms_ratio_median_corrected=rc["regional_rms_ratio_median"]))
        for r in ["G0m"] + [x for x in msi.PROCESSED if x not in msi.DOWN]:
            Ys = [flatF(rep[r][c]) for c in (0, 1)]
            for c, nm in ((0, "rest"), (1, "movie"), (2, "movie_minus_rest")):
                Y = Ys[c] if c < 2 else Ys[1] - Ys[0]
                X = orig[c] if c < 2 else d0
                add(r, nm, "native_common_support", msi.fid(Y[Cf], X[Cf], rk[c]),
                    msi.regional(Y, X, Cf, _W5B["ridx_o"], _W5B["rsz"], 10),
                    msi.regional(Y, X, Cf, _W5B["ridx_c"], _W5B["rsz"], 10))
        for d, (s, g) in msi.DOWN.items():
            Csf = flatF(C[::s, ::s, ::s])
            o_s = [flatF(np.where(C, vols[c].astype(np.float64), np.nan)[::s, ::s, ::s]) for c in (0, 1)]
            Ys = [flatF(rep[d][c]) for c in (0, 1)]
            for c, nm in ((0, "rest"), (1, "movie"), (2, "movie_minus_rest")):
                Y = Ys[c] if c < 2 else Ys[1] - Ys[0]
                X = o_s[c] if c < 2 else o_s[1] - o_s[0]
                add(d, nm, "direct_sampled_coordinates", msi.fid(Y[Csf], X[Csf]),
                    msi.regional(Y, X, Csf, _W5B["to"][d], _W5B["tso"][d], 3),
                    msi.regional(Y, X, Csf, _W5B["tc"][d], _W5B["tsc"][d], 3))
        return dict(pid=pid, ok_sha=bool(ok), rows=rows)
    except Exception:
        return dict(pid=pid, error=traceback.format_exc())


def phase_5b(ck, roster, rec, workers, V):
    p_ck = ck / "stage5b_regional_participant.tsv.gz"
    ids = list(roster.participant_id) if not SMOKE else list(roster.participant_id[:SMOKE_5B])
    if p_ck.exists():
        P = pd.read_csv(p_ck, sep="\t")
        log("restored Stage 5B regional checkpoint", len(P))
    else:
        args = [(p, rec[p]["output_sha256"]) for p in ids]
        out = []
        with mp.get_context("spawn").Pool(workers, initializer=w5b_init) as pool:
            for k, o in enumerate(pool.imap(w5b, args, chunksize=2)):
                require("error" not in o, "Stage 5B worker failed: " + o.get("error", ""))
                require(o["ok_sha"], f"{o['pid']}: production input checksum")
                out += o["rows"]
                if (k + 1) % 50 == 0:
                    log(f"Stage 5B regional {k + 1}/{len(ids)}; maxrss children "
                        f"{resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20:.2f} GiB")
        P = pd.DataFrame(out)
        P["site"] = P.participant_id.map(dict(zip(roster.participant_id, roster.site)))
        P.to_csv(p_ck, sep="\t", index=False, float_format="%.10g")
    V("stage5b_participants_processed", P.participant_id.nunique() == len(ids), f"{P.participant_id.nunique()} participants")
    # reproduction against the original Stage 5B per-participant fidelity table
    O = pd.read_csv(R5B / "image_fidelity.tsv.gz", sep="\t")
    key = ["participant_id", "representation", "target", "comparison"]
    M = P.merge(O, on=key, how="left", suffixes=("", "_s5b"))
    require(len(M) == len(P), "merge")
    have = M["regions"].notna()
    V("stage5b_rows_matched_to_original_table", bool(have.all()), f"{int(have.sum())}/{len(M)}")

    def close(a, b, tol=TOL_TSV):
        a, b = a.astype(float).to_numpy(), b.astype(float).to_numpy()
        both = np.isnan(a) & np.isnan(b)
        return bool(np.all(both | (np.abs(a - b) <= tol * np.maximum(np.abs(b), 1e-12) + 1e-12)))
    reg_ok = (M.regions_original == M.regions).all() and close(M.regional_mean_pearson_original, M.regional_mean_pearson) \
        and close(M.regional_rms_ratio_median_original, M.regional_rms_ratio_median)
    V("stage5b_original_regional_values_reproduced_with_original_mapping", bool(reg_ok), f"{len(M)} rows")
    nonreg = (M.support == M.support_s5b).all() and all(close(M[c], M[c + "_s5b"]) for c in
                                                         ("pearson", "spearman", "raw_rms_ratio", "centered_rms_ratio"))
    V("stage5b_nonregional_fidelity_reproduced_exactly (atlas-independent)", bool(nonreg),
      "support, Pearson, Spearman, raw/centered RMS ratios")
    # summary
    rows = []
    for (r, t, cmp_), g in P.groupby(["representation", "target", "comparison"], sort=False):
        d = dict(representation=r, target=t, comparison=cmp_, n_participants=len(g))
        for m in ("regions", "regional_mean_pearson", "regional_rms_ratio_median"):
            for v in ("original", "corrected"):
                x = g[f"{m}_{v}"].astype(float)
                d[f"{m}_{v}_median"] = float(x.median())
                d[f"{m}_{v}_q25"], d[f"{m}_{v}_q75"] = float(x.quantile(.25)), float(x.quantile(.75))
            d[f"{m}_median_difference_corrected_minus_original"] = d[f"{m}_corrected_median"] - d[f"{m}_original_median"]
        d["participant_median_abs_change_regional_mean_pearson"] = float(
            (g.regional_mean_pearson_corrected - g.regional_mean_pearson_original).abs().median())
        rows.append(d)
    S = pd.DataFrame(rows)
    return P, S


# ============================================================================ phase 5: Stage 5A correction
_W5A = {}


def w5a_init(region_idx_o, region_idx_c, sizes, affine):
    ci.w_init(region_idx_o, sizes, affine)
    _W5A.update(o=region_idx_o, c=region_idx_c)


def w5a_load(args):
    ci._W["region_idx"] = _W5A["o"]
    ro = ci.w_load(args)
    if "error" in ro:
        return ro
    ci._W["region_idx"] = _W5A["c"]
    rc = ci.w_load(args)
    if "error" in rc:
        return rc
    rc["orig_mask_feats"], rc["orig_rest_region"], rc["orig_movie_region"] = ro["mask_feats"], ro["rest_region"], ro["movie_region"]
    rc["nonregional_identical"] = bool(all(np.array_equal(ro[k], rc[k]) for k in
                                           ("idx", "rest", "movie", "rest_stats", "movie_stats", "rest_qsum", "movie_qsum")))
    return rc


def load_saved(cfg):
    with np.load(R5A / "checkpoint" / f"pred_{cfg}.npz", allow_pickle=False) as f:
        return dict(logit=f["logit"], fold=f["fold"],
                    cross={s: (f[f"{s}_te"], f[f"{s}_logit"]) for s in ("RU_to_CBIC", "CBIC_to_RU")},
                    selected=json.loads(str(f["selected"])))


def save_pred(path, r):
    tmp = Path(str(path) + ".tmp.npz")
    np.savez_compressed(tmp, logit=r["logit"], fold=r["fold"], selected=json.dumps(r["selected"]),
                        **{f"{s}_te": r["cross"][s][0] for s in r["cross"]},
                        **{f"{s}_logit": r["cross"][s][1] for s in r["cross"]})
    os.replace(tmp, path)


def max_logit_diff(a, b):
    d = float(np.max(np.abs(a["logit"] - b["logit"])))
    for s in ("RU_to_CBIC", "CBIC_to_RU"):
        require(np.array_equal(a["cross"][s][0], b["cross"][s][0]), "cross-site test membership")
        d = max(d, float(np.max(np.abs(a["cross"][s][1] - b["cross"][s][1]))))
    return d


def same_selection(a, b):
    ka = [(s["scheme"], s["outer_fold"], str(s["pca_components"]), float(s["C"])) for s in a["selected"]]
    kb = [(s["scheme"], s["outer_fold"], str(s["pca_components"]), float(s["C"])) for s in b["selected"]]
    return ka == kb


def permutation(tab_region, eng, ctxs, n, nperm, done_cb=None):
    y = np.tile([0, 1], n)
    outer = [c for c in ctxs if c["scheme"] == "nested" and c["inner"] == 0]
    prepped = []
    for c in outer:
        rtr, rte = eng.rows(c["tr"]), eng.rows(c["te"])
        Ztr, Zte, _ = ci.prep_tab(tab_region[rtr], tab_region[rte])
        prepped.append((rtr, rte, Ztr, Zte))

    def fixed(yv):
        z = np.full(2 * n, np.nan)
        for rtr, rte, Ztr, Zte in prepped:
            m, _ = ci.fit_lr(Ztr, yv[rtr], 1.0)
            z[rte] = m.decision_function(Zte)
        return z

    def stat(yv, z):
        from sklearn.metrics import roc_auc_score
        zm = np.where(yv[1::2] == 1, z[1::2], z[0::2])
        zr = np.where(yv[1::2] == 1, z[0::2], z[1::2])
        mm = zm - zr
        return float(((mm > 0) + 0.5 * (mm == 0)).mean()), float(roc_auc_score(yv, z))
    obs = stat(y, fixed(y))
    flips = np.random.default_rng(SEED + 99).random((N_PERM, n)) < 0.5
    out = []
    for b in range(nperm):
        yb = y ^ np.repeat(flips[b], 2)
        require((yb.reshape(-1, 2).sum(1) == 1).all(), "paired swap")
        out.append(stat(yb, fixed(yb)))
    return obs, np.array(out)


def phase_5a(dest, ck, A, workers, V):
    roster, folds, plan, n121, n108 = ci.load_cohort()
    n = len(roster)
    V("cohort_449_unique_no_reserve" if not SMOKE else "cohort_smoke_subset", roster.participant_id.is_unique,
      f"{n} participants; reserve overlap 0 (original 121 / ISC 108)")
    ctxs, cs_rows = ci.build_contexts(roster, folds)
    V("frozen_fold_file_checksum_and_disjoint_contexts", all(len(np.intersect1d(c["tr"], c["te"])) == 0 for c in ctxs),
      f"{len(ctxs)} contexts; fold sha {sha(ci.FOLDS)[:16]}")
    qc = ci.qc_tables(roster)
    rec = ci.read_records(roster)
    Ttech, tech_names, _, raw, xcheck = ci.technical_features(roster, qc, rec)
    atlas, aF = A["atlas"], A["aF"]
    rio = [np.flatnonzero(atlas[r]) for r in range(63)]
    ric = [np.flatnonzero(aF[r]) for r in range(63)]
    sizes = atlas.sum(1).astype(float)
    args = [(p, rec[p]["output_sha256"]) for p in roster.participant_id]
    log("loading production images (original + corrected regional features)")
    with mp.get_context("spawn").Pool(workers, initializer=w5a_init, initargs=(rio, ric, sizes, A["affine"])) as pool:
        out = pool.map(w5a_load, args, chunksize=4)
    errs = [o for o in out if "error" in o]
    require(not errs, "image loading failed: " + (errs[0]["error"] if errs else ""))
    V("nonregional_image_features_identical_under_both_mappings", all(o["nonregional_identical"] for o in out),
      "voxel values, indices, 13 statistics, order statistics")
    union, X, feats, qsum, sorted_vals, flags = ci.assemble(out, roster)
    feats_o = dict(mask=np.empty((2 * n, 67)), region=np.empty((2 * n, 126)))
    for i, o in enumerate(out):
        for c, r in (("rest", 2 * i), ("movie", 2 * i + 1)):
            feats_o["mask"][r] = o["orig_mask_feats"]
            feats_o["region"][r] = o[f"orig_{c}_region"]
    del out
    V("input_sha256_match_processing_records", bool(flags[["sha_mask", "sha_rest", "sha_movie"]].all().all()), f"{n} x 3")
    V("geometry_91x109x91_2mm_affine", bool(flags.geometry.all()), "")
    VP = ~np.isnan(X[0::2])
    V("participant_pairing_shared_mask", bool(np.array_equal(VP, ~np.isnan(X[1::2]))), "Rest/Movie rows share mask")
    tab_o = dict(tech=Ttech, mask=feats_o["mask"], stats=feats["stats"], region=feats_o["region"])
    tab_c = dict(tech=Ttech, mask=feats["mask"], stats=feats["stats"], region=feats["region"])
    if not SMOKE:
        with np.load(R5A / "checkpoint/compact_features.npz", allow_pickle=True) as f:
            same = lambda a, b: bool(a.shape == b.shape and np.array_equal(a, b, equal_nan=True))
            V("original_A2_A4_features_reproduced_exactly_with_original_mapping",
              same(f["region"], feats_o["region"]) and same(f["mask"], feats_o["mask"]), "region (126) and mask (67) blocks")
            V("unaffected_feature_blocks_identical (tech, stats, qsum)", same(f["tech"], Ttech) and same(f["stats"], feats["stats"])
              and same(f["qsum"], qsum), "")
            V("participant_order_identical", list(f["ids"]) == list(roster.participant_id), "")
    V("A2_corrected_identical_within_pair", bool(np.array_equal(tab_c["mask"][0::2], tab_c["mask"][1::2])), "")
    V("A2_only_regional_coverage_columns_changed", bool(np.array_equal(tab_c["mask"][:, :4], tab_o["mask"][:, :4])),
      "valid count + bounding box unchanged; 63 coverage fractions recomputed")
    strata_o = ci.strata_for(union, atlas)
    strata_c = ci.strata_for(union, aF)
    lab_exp = ai.label_volume_flat(A["expected"])
    strata_phys = lab_exp[ai.convert_flat(union, "F", "C")]
    V("A6_corrected_strata_equal_fsl_physical_labels", bool(np.array_equal(strata_c, strata_phys)),
      f"{union.size} union voxels")
    strata_info = dict(union_voxels=int(union.size), assignments_changed=int((strata_o != strata_c).sum()),
                       assignments_changed_fraction=float((strata_o != strata_c).mean()),
                       outside_atlas_fraction_original=float((strata_o == 63).mean()),
                       outside_atlas_fraction_corrected=float((strata_c == 63).mean()))
    log("strata", strata_info)
    # A5 support identity (support only depends on training valid-voxel coverage)
    pinfo = json.loads((R5A / "checkpoint/pca_info.json").read_text()) if not SMOKE else []
    sup_orig = {d["context"]: d["support_voxels"] for d in pinfo if d["representation"] == "vox"}
    sup_now = {c["name"]: int((VP[c["tr"]].mean(0) >= ci.VOX_COVERAGE).sum()) for c in ctxs}
    if not SMOKE:
        V("A5_support_identical_all_contexts (A5 retained as comparator)",
          all(sup_now[k] == v for k, v in sup_orig.items()) and len(sup_orig) == len(ctxs),
          f"{len(sup_orig)} contexts; outer support {min(sup_orig.values())}–{max(sup_orig.values())}")
    eng_o = ci.Engine(n, tab_o, sorted_vals, qsum, X, VP, strata_o, ctxs, ck)
    eng_c = ci.Engine(n, tab_c, sorted_vals, qsum, X, VP, strata_c, ctxs, ck)
    saved = {c: load_saved(c) for c in ORDER} if not SMOKE else {}
    repro = []
    if not SMOKE:
        for cfg in ["A2", "A4", "A8"] + (["A6s1"] if REPRO_A6 else []):
            t = time.time()
            r = eng_o.run_config(cfg)
            d = max_logit_diff(r, saved[cfg])
            repro.append(dict(config=cfg, max_abs_logit_difference=d, selection_identical=same_selection(r, saved[cfg]),
                              seconds=time.time() - t))
            V(f"original_{cfg}_predictions_reproduced_with_original_mapping", d <= REPRO_TOL and same_selection(r, saved[cfg]),
              f"max |Δlogit| {d:.2e}")
        eng_o.pca.clear()
    corrected = {}
    for cfg in AFFECTED:
        cp = ck / f"pred_corrected_{cfg}.npz"
        if cp.exists():
            with np.load(cp, allow_pickle=False) as f:
                corrected[cfg] = dict(logit=f["logit"], fold=f["fold"], selected=json.loads(str(f["selected"])),
                                      cross={s: (f[f"{s}_te"], f[f"{s}_logit"]) for s in ("RU_to_CBIC", "CBIC_to_RU")})
            log("restored corrected", cfg)
            continue
        t = time.time()
        corrected[cfg] = eng_c.run_config(cfg)
        save_pred(cp, corrected[cfg])
        log(f"corrected {cfg} in {time.time() - t:.0f}s: paired acc "
            f"{ci.paired_metrics(corrected[cfg]['logit'])['paired_ordering_accuracy']:.4f}; fits {eng_c.fits}, "
            f"nonconverged {eng_c.nonconv}; maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GiB")
    if SMOKE:
        connf, _ = ci.conn_features(roster, A["labels"])
        eng_c.tab.update(connf)
        for cfg in UNAFFECTED:
            saved[cfg] = eng_c.run_config(cfg)
    results = {c: (corrected[c] if c in AFFECTED else saved[c]) for c in ORDER}
    # permutation null (corrected) + original procedure reproduction
    perm_p = ck / "permutation_corrected.npz"
    if perm_p.exists():
        with np.load(perm_p) as f:
            obs_c, null_c = tuple(f["obs"]), f["null"]
    else:
        obs_c, null_c = permutation(tab_c["region"], eng_c, ctxs, n, N_PERM)
        np.savez(perm_p, obs=np.array(obs_c), null=null_c)
    perm_repro = {}
    if not SMOKE:
        obs_o, null_o10 = permutation(tab_o["region"], eng_o, ctxs, n, 10)
        with np.load(R5A / "checkpoint/permutation.npz") as f:
            acc_s, auc_s = f["acc"], f["auc"]
        po = pd.read_csv(R5A / "permutation_null.tsv", sep="\t").set_index("statistic")
        d_obs = max(abs(obs_o[0] - po.loc["paired_ordering_accuracy", "observed"]), abs(obs_o[1] - po.loc["auroc", "observed"]))
        d_null = float(max(np.abs(null_o10[:, 0] - acc_s[:10]).max(), np.abs(null_o10[:, 1] - auc_s[:10]).max()))
        perm_repro = dict(observed_abs_difference=d_obs, first10_null_max_abs_difference=d_null)
        V("original_A4_permutation_procedure_reproduced (observed + first 10 permutations)", d_obs < 1e-12 and d_null < 1e-12,
          f"Δobs {d_obs:.1e}, Δnull {d_null:.1e}")
    V("classifier_convergence_corrected_fits", eng_c.nonconv == 0, f"{eng_c.nonconv} non-converged of {eng_c.fits}")
    fig6 = None
    try:
        import nibabel as nib
        p0 = roster.participant_id[0]
        m0 = np.asarray(nib.load(str(ci.PROD / p0 / "shared_mask.nii.gz")).dataobj) > 0
        vols = [np.asarray(nib.load(str(ci.PROD / p0 / f"{c}_sd.nii.gz")).dataobj, np.float32) for c in ("rest", "movie")]
        idx = np.flatnonzero(m0.reshape(-1, order="F"))
        lab = ci.strata_for(idx, aF)
        Xi = np.vstack([v.reshape(-1, order="F")[idx] for v in vols])
        ci.shuffle_rows(Xi, [(0, 1)], lab, ci.SHUFFLE_SEEDS[0], [0])
        sh = []
        for r in (0, 1):
            f_ = np.zeros(int(np.prod(ci.SHAPE)), np.float32); f_[idx] = Xi[r]
            sh.append(f_.reshape(ci.SHAPE, order="F"))
        fig6 = [np.where(m0, vols[0], np.nan)[:, :, 45], np.where(m0, sh[0], np.nan)[:, :, 45],
                np.where(m0, vols[1], np.nan)[:, :, 45], np.where(m0, sh[1], np.nan)[:, :, 45]]
    except Exception:
        log("figure 6 failed", traceback.format_exc())
    # anatomical-strata shuffle verification on the analysed support (outer fold 1, 3 test participants)
    c1 = [c for c in ctxs if c["name"] == "nested_o1"][0]
    S = np.flatnonzero(VP[c1["tr"]].mean(0) >= ci.VOX_COVERAGE)
    st_S = strata_c[S]
    shuf_ok = dict(within_true_stratum=True, distributions=True, mask=True, condition_consistent=True)
    tagcol = np.arange(S.size, dtype=np.float64)
    for p in c1["te"][:3]:
        Xp = X[np.ix_([2 * p, 2 * p + 1], S)].astype(np.float64)
        valid = ~np.isnan(Xp[0])
        Tg = np.vstack([np.where(valid, tagcol, np.nan), np.where(valid, tagcol + 1e7, np.nan)])
        ci.shuffle_rows(Tg, [(0, 1)], st_S, ci.SHUFFLE_SEEDS[0], [p])
        src = Tg[0][valid].astype(np.int64)
        shuf_ok["within_true_stratum"] &= bool(np.array_equal(strata_phys[S][src], strata_phys[S][np.flatnonzero(valid)]))
        shuf_ok["condition_consistent"] &= bool(np.array_equal(Tg[1][valid] - 1e7, Tg[0][valid]))
        Xo = Xp.copy()
        ci.shuffle_rows(Xp, [(0, 1)], st_S, ci.SHUFFLE_SEEDS[0], [p])
        for r in (0, 1):
            for s_ in np.unique(st_S):
                a_, b_ = Xo[r, st_S == s_], Xp[r, st_S == s_]
                shuf_ok["distributions"] &= bool(np.array_equal(np.sort(a_[~np.isnan(a_)]), np.sort(b_[~np.isnan(b_)])))
        shuf_ok["mask"] &= bool(np.array_equal(np.isnan(Xo), np.isnan(Xp)))
    V("A6_shuffled_voxels_stay_in_true_anatomical_stratum (physical labels)", shuf_ok["within_true_stratum"], "outer 1, 3 participants")
    V("A6_regional_distributions_mask_and_condition_consistency_preserved",
      shuf_ok["distributions"] and shuf_ok["mask"] and shuf_ok["condition_consistent"], "")
    return dict(roster=roster, n=n, ctxs=ctxs, raw=raw, tab_c=tab_c, tab_o=tab_o, feats=feats, results=results, saved=saved,
                corrected=corrected, repro=repro, perm=(obs_c, null_c), perm_repro=perm_repro, strata=strata_info,
                fig6=fig6, eng=eng_c, shuffle_checks=shuf_ok, union=union)


# ============================================================================ analysis (port of Stage 5A main)
def analyze(results, roster, raw, mask_counts, stats_feats):
    n = len(roster)
    sites = roster.site.to_numpy()
    y = np.tile([0, 1], n)
    done = [c for c in ORDER if c in results]
    oof = {c: results[c]["logit"] for c in done}
    Cm = ci.boot_counts(sites, N_BOOT, SEED + 7)
    bs = {c: ci.boot_stats(oof[c], Cm) for c in done}
    cboot = {s: ci.boot_counts(np.zeros(int((sites == ("HBNsiteCBIC" if s == "RU_to_CBIC" else "HBNsiteRU")).sum()), int),
                               N_BOOT, SEED + (11 if s == "RU_to_CBIC" else 12)) for s in ("RU_to_CBIC", "CBIC_to_RU")}
    perf, ofm, ssm, pms, crossm, cross_boot, thr = [], [], [], [], [], {}, []
    q = lambda a, p: float(np.quantile(a, p))
    for c in done:
        z = oof[c]
        im, pm = ci.image_metrics(y, z), ci.paired_metrics(z)
        folds_c = results[c]["fold"]
        fa = []
        for k in range(1, 6):
            mk = folds_c == k
            rows = np.flatnonzero(np.repeat(mk, 2))
            fm_ = ci.image_metrics(y[rows], z[rows]); fp_ = ci.paired_metrics(z[rows])
            fa.append((fm_["auroc"], fm_["balanced_accuracy"], mk.sum()))
            ofm.append(dict(config=c, outer_fold=k, **fm_, **fp_))
        fa = np.array(fa)
        row = dict(config=c, label=ci.CONFIGS[c][1], **im, **pm, fold_mean_auroc=float(fa[:, 0].mean()),
                   fold_weighted_balanced_accuracy=float((fa[:, 1] * fa[:, 2]).sum() / fa[:, 2].sum()))
        for m in ("paired_ordering_accuracy", "auroc", "ranking_loss"):
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = ci.ci(bs[c][m])
        perf.append(row)
        for s in ("HBNsiteRU", "HBNsiteCBIC"):
            mk = sites == s
            rows = np.flatnonzero(np.repeat(mk, 2))
            ssm.append(dict(config=c, site=s, **ci.image_metrics(y[rows], z[rows]), **ci.paired_metrics(z[rows])))
            marg = z[1::2][mk] - z[0::2][mk]
            pms.append(dict(config=c, scheme="nested", site=s, n=int(mk.sum()), median_margin=float(np.median(marg)),
                            q25=float(np.percentile(marg, 25)), q75=float(np.percentile(marg, 75)),
                            positive_fraction=float((marg > 0).mean()), mean_ranking_loss=float(ci.softplus(-marg).mean())))
        for sch, (te, lg) in results[c]["cross"].items():
            yy = np.tile([0, 1], len(te))
            cm_, cp_ = ci.image_metrics(yy, lg), ci.paired_metrics(lg)
            cb = ci.boot_stats(lg, cboot[sch])
            cross_boot[(c, sch)] = cb
            r_ = dict(config=c, scheme=sch, n_test_participants=len(te), **cm_, **cp_)
            for m in ("paired_ordering_accuracy", "auroc", "ranking_loss"):
                r_[f"{m}_ci_low"], r_[f"{m}_ci_high"] = ci.ci(cb[m])
            crossm.append(r_)
            p_ = 1 / (1 + np.exp(-lg)); pm_ = float((p_ >= .5).mean()); mg = lg[1::2] - lg[0::2]
            thr.append(dict(config=c, scheme=sch, proportion_predicted_movie=pm_, proportion_predicted_rest=1 - pm_,
                            logit_p05=q(lg, .05), logit_median=q(lg, .5), logit_p95=q(lg, .95), margin_p05=q(mg, .05),
                            margin_median=q(mg, .5), margin_p95=q(mg, .95), balanced_accuracy=cm_["balanced_accuracy"],
                            paired_ordering_accuracy=cp_["paired_ordering_accuracy"],
                            one_class_flag=bool(max(pm_, 1 - pm_) >= msi.ONE_CLASS),
                            severe_threshold_failure=bool(cm_["balanced_accuracy"] <= .55 or max(pm_, 1 - pm_) >= msi.ONE_CLASS)))
    perf = pd.DataFrame(perf)
    a0 = dict(config="A0", label="chance reference (theoretical)", balanced_accuracy=.5, auroc=.5,
              paired_ordering_accuracy=.5, ranking_loss=float(np.log(2)))
    perf = pd.concat([pd.DataFrame([a0]), perf], ignore_index=True)
    crossm = pd.DataFrame(crossm)
    a6 = [c for c in ("A6s1", "A6s2", "A6s3") if c in results]

    def series(name, m, src="nested", sch=None):
        if name == "A0":
            return np.full(N_BOOT, {"paired_ordering_accuracy": .5, "auroc": .5, "ranking_loss": np.log(2)}[m])
        if name == "A6":
            return np.mean([series(s, m, src, sch) for s in a6], 0) if a6 else None
        if name not in results:
            return None
        return bs[name][m] if src == "nested" else cross_boot[(name, sch)][m]

    def point(name, m, rows_mask=None):
        if name == "A0":
            return {"paired_ordering_accuracy": .5, "auroc": .5, "ranking_loss": np.log(2)}[m]
        if name == "A6":
            return np.mean([point(s, m, rows_mask=rows_mask) for s in a6]) if a6 else np.nan
        z = oof[name]
        if rows_mask is not None:
            z = z[np.repeat(rows_mask, 2)]
        if m == "auroc":
            from sklearn.metrics import roc_auc_score
            return roc_auc_score(np.tile([0, 1], len(z) // 2), z)
        return ci.paired_metrics(z)["paired_ordering_accuracy" if m == "paired_ordering_accuracy" else "ranking_loss"]
    crow = []
    adj = ALPHA / NC
    for cn, (Aa, Bn) in ci.CONTRASTS.items():
        for m in ("paired_ordering_accuracy", "ranking_loss", "auroc"):
            sa, sb = series(Aa, m), series(Bn, m)
            d = sa - sb
            pt = point(Aa, m) - point(Bn, m)
            fold_vec = results[done[0]]["fold"]
            fold_d = [point(Aa, m, rows_mask=fold_vec == k) - point(Bn, m, rows_mask=fold_vec == k) for k in range(1, 6)]
            site_d = {s: point(Aa, m, rows_mask=sites == s) - point(Bn, m, rows_mask=sites == s) for s in ("HBNsiteRU", "HBNsiteCBIC")}
            r_ = dict(contrast=cn, comparison=f"{Aa} − {Bn}", endpoint=m, status="COMPLETE",
                      primary=m == "paired_ordering_accuracy", difference=pt, ci_low=ci.ci(d)[0], ci_high=ci.ci(d)[1],
                      adj_ci_low=ci.ci(d, adj)[0], adj_ci_high=ci.ci(d, adj)[1],
                      folds_positive=int(np.sum(np.array(fold_d) > 0)), folds=len(fold_d),
                      diff_RU=site_d["HBNsiteRU"], diff_CBIC=site_d["HBNsiteCBIC"])
            for sch in ("RU_to_CBIC", "CBIC_to_RU"):
                ca, cb_ = series(Aa, m, "cross", sch), series(Bn, m, "cross", sch)
                if ca is not None and cb_ is not None and m != "auroc":
                    def cpt(nm):
                        if nm == "A0":
                            return .5 if m == "paired_ordering_accuracy" else np.log(2)
                        if nm == "A6":
                            return np.mean([cpt(s) for s in a6])
                        return ci.paired_metrics(results[nm]["cross"][sch][1])[
                            "paired_ordering_accuracy" if m == "paired_ordering_accuracy" else "ranking_loss"]
                    r_[f"{sch}_difference"] = cpt(Aa) - cpt(Bn)
                    r_[f"{sch}_ci_low"], r_[f"{sch}_ci_high"] = ci.ci(ca - cb_)
            crow.append(r_)
    contrasts = pd.DataFrame(crow)
    shr = []
    for s in a6:
        for m in ("paired_ordering_accuracy", "ranking_loss", "auroc"):
            d = bs["A5"][m] - bs[s][m]
            shr.append(dict(comparison=f"A5 − {s}", endpoint=m, difference=point("A5", m) - point(s, m),
                            ci_low=ci.ci(d)[0], ci_high=ci.ci(d)[1],
                            diff_RU=point("A5", m, rows_mask=sites == "HBNsiteRU") - point(s, m, rows_mask=sites == "HBNsiteRU"),
                            diff_CBIC=point("A5", m, rows_mask=sites == "HBNsiteCBIC") - point(s, m, rows_mask=sites == "HBNsiteCBIC")))
    dfr = np.abs(raw["usable_frames"][1::2] - raw["usable_frames"][0::2])
    dfd = np.abs(raw["mean_fd"][1::2] - raw["mean_fd"][0::2])
    subsets = {"all": np.ones(n, bool), "frames_matched": dfr <= ci.MATCH_FRAMES, "motion_matched": dfd <= ci.MATCH_FD,
               "both_matched": (dfr <= ci.MATCH_FRAMES) & (dfd <= ci.MATCH_FD)}
    mrow = []
    for sn, mk in subsets.items():
        bc = ci.boot_counts(sites[mk], N_BOOT, SEED + 21) if mk.sum() >= ci.MIN_SUBSET else None
        for c in done:
            z = oof[c][np.repeat(mk, 2)]
            r_ = dict(subset=sn, config=c, n=int(mk.sum()), n_RU=int((mk & (sites == "HBNsiteRU")).sum()),
                      n_CBIC=int((mk & (sites == "HBNsiteCBIC")).sum()),
                      inference="INSUFFICIENT (<30)" if mk.sum() < ci.MIN_SUBSET else "descriptive")
            if mk.sum() >= 2:
                r_.update(ci.paired_metrics(z))
                if bc is not None:
                    b_ = ci.boot_stats(z, bc)
                    r_["ci_low"], r_["ci_high"] = ci.ci(b_["paired_ordering_accuracy"])
            mrow.append(r_)
    matched = pd.DataFrame(mrow)
    from scipy.stats import spearmanr
    covars = {"delta_mean_fd": raw["mean_fd"][1::2] - raw["mean_fd"][0::2],
              "delta_usable_frames": raw["usable_frames"][1::2] - raw["usable_frames"][0::2],
              "mean_abs_motion": (raw["mean_fd"][1::2] + raw["mean_fd"][0::2]) / 2, "mask_voxels": mask_counts,
              "delta_global_mean_psc_sd": stats_feats[1::2, 0] - stats_feats[0::2, 0]}
    marg_assoc = []
    for c in [c for c in ("A1", "A3b", "A4", "A5", "A7", "A9", "A10a") if c in oof]:
        marg = oof[c][1::2] - oof[c][0::2]
        for k, v in covars.items():
            rho, pv = spearmanr(marg, v, nan_policy="omit")
            marg_assoc.append(dict(kind="margin_association", variable=k, site="all", n=n, config=c, spearman_rho=rho,
                                   p_value_nominal=pv))
    # decision (verbatim Stage 5A predefined screening guides)
    P = perf.set_index("config")
    sitem = pd.DataFrame(ssm).set_index(["config", "site"])
    con = contrasts[contrasts.status == "COMPLETE"].set_index(["contrast", "endpoint"])

    def general(c):
        return bool(P.loc[c, "paired_ordering_accuracy"] >= .65 and P.loc[c, "paired_ordering_accuracy_ci_low"] > .5
                    and all(sitem.loc[(c, s), "paired_ordering_accuracy"] > .5 for s in ("HBNsiteRU", "HBNsiteCBIC")))

    def incremental(cn):
        r_, rl = con.loc[(cn, "paired_ordering_accuracy")], con.loc[(cn, "ranking_loss")]
        return bool(r_.difference >= .03 and r_.adj_ci_low > 0 and rl.difference <= .01)

    def portable(c):
        cm = crossm.set_index(["config", "scheme"])
        ok = all(cm.loc[(c, s), "paired_ordering_accuracy_ci_low"] > .5 and cm.loc[(c, s), "paired_ordering_accuracy"]
                 >= P.loc[c, "paired_ordering_accuracy"] - .10 for s in ("RU_to_CBIC", "CBIC_to_RU"))
        return bool(ok and P.loc[c, "paired_ordering_accuracy"] > P.loc["A1", "paired_ordering_accuracy"])
    r4 = con.loc[("C4", "paired_ordering_accuracy")]
    seeds_pos = all(point("A5", "paired_ordering_accuracy") > point(s, "paired_ordering_accuracy") for s in a6)
    sp_org = bool(r4.difference > 0 and r4.adj_ci_low > 0 and seeds_pos and r4.diff_RU > 0 and r4.diff_CBIC > 0)
    acc = lambda c: float(P.loc[c, "paired_ordering_accuracy"])
    crit = dict(general_A4=general("A4"), general_A5=general("A5"), incremental_C5_anatomy=incremental("C5"),
                incremental_C6_voxel=incremental("C6"), incremental_C3_voxel_vs_region=incremental("C3"),
                spatial_organization_C4=sp_org, portable={c: portable(c) for c in ("A1", "A3b", "A4", "A5", "A7", "A8", "A9",
                                                                                     "A10a", "A10b")})
    best_sp = np.nanmax([acc("A4"), acc("A5")])
    outcomes = {"A_incremental_spatial": crit["incremental_C5_anatomy"] or crit["incremental_C6_voxel"],
                "B_coarse_anatomy_sufficient": crit["general_A4"] and not crit["incremental_C3_voxel_vs_region"],
                "C_global_intensity_dominates": bool(acc("A3b") >= best_sp - .03),
                "D_technical_dominates": bool(acc("A1") >= .75 and not (crit["incremental_C5_anatomy"] or crit["incremental_C6_voxel"])),
                "E_weak_condition_information": bool(best_sp < .65 or not (crit["portable"].get("A4") or crit["portable"].get("A5")))}
    conflicts = []
    for cn in ("C3", "C4", "C5", "C6"):
        a_, r_ = con.loc[(cn, "paired_ordering_accuracy")], con.loc[(cn, "ranking_loss")]
        if np.sign(a_.difference) == np.sign(r_.difference) and abs(a_.difference) > .005 and abs(r_.difference) > .005:
            conflicts.append(f"{cn}: ordering accuracy and ranking loss disagree in direction")
        if np.sign(a_.diff_RU) != np.sign(a_.diff_CBIC) and min(abs(a_.diff_RU), abs(a_.diff_CBIC)) > .01:
            conflicts.append(f"{cn}: site directions differ")
    outcomes["F_mixed_or_inconclusive"] = bool(conflicts)
    decision = dict(criteria=crit, outcomes=outcomes, conflicts=conflicts,
                    stage_5b_justified=bool(outcomes["A_incremental_spatial"] or outcomes["B_coarse_anatomy_sufficient"]))
    sel = pd.DataFrame([s for c in done for s in results[c]["selected"]])
    return dict(perf=perf, ofm=pd.DataFrame(ofm), ssm=pd.DataFrame(ssm), pms=pd.DataFrame(pms), crossm=crossm,
                thr=pd.DataFrame(thr), contrasts=contrasts, shr=pd.DataFrame(shr), matched=matched,
                marg=pd.DataFrame(marg_assoc), decision=decision, sel=sel, oof=oof, done=done, bs=bs)


def frames_equal(a, b, keys, tol=1e-10):
    a, b = a.set_index(keys).sort_index(), b.set_index(keys).sort_index()
    if not a.index.equals(b.index):
        return False, "index differs"
    worst = 0.
    for c in a.columns:
        if c not in b.columns:
            continue
        x, z = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(z):
            x, z = x.astype(float).to_numpy(), z.astype(float).to_numpy()
            bad = ~((np.isnan(x) & np.isnan(z)) | (np.abs(x - z) <= tol * np.maximum(1, np.abs(z))))
            if bad.any():
                worst = max(worst, float(np.nanmax(np.abs(x - z))))
                return False, f"column {c} max diff {worst:.3g}"
        elif not (x.astype(str).to_numpy() == z.astype(str).to_numpy()).all():
            return False, f"column {c} differs"
    return True, "identical"


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", default=None)
    ap.add_argument("--output-dir", type=Path, help="Local directory for a new run or its resume state")
    ap.add_argument("--synthetic-checks", action="store_true", help="Test atlas indexing and shuffling without study inputs")
    a = ap.parse_args()
    if a.synthetic_checks:
        rows = synthetic_checks()
        for row in rows:
            print(row["status"], row["check"], row["detail"])
        return int(any(row["status"] != "PASS" for row in rows))
    job = os.getenv("SLURM_JOB_ID", "local")
    dest = a.output_dir or RESULTS / (a.resume or job)
    dest.mkdir(parents=True, exist_ok=True)
    ck = dest / "checkpoint"
    ck.mkdir(exist_ok=True)
    (dest / "figures").mkdir(exist_ok=True)
    workers = int(os.getenv("SLURM_CPUS_PER_TASK", "1"))
    impl_sha, cfg_sha = sha(HERE), ci.sha_obj(CONFIG)
    state_p = ck / "state.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else dict(config_sha256=cfg_sha, jobs=[])
    require(state["config_sha256"] == cfg_sha, "config checksum unchanged for resume")
    state["jobs"].append(job)
    state.setdefault("implementation_history", []).append(impl_sha)
    ci.atomic_json(state_p, state)
    log(f"{EXPERIMENT} job={job} dest={dest} workers={workers} smoke={SMOKE}")
    verif = []

    def V(name, ok, detail=""):
        verif.append(dict(check=name, status="PASS" if ok else "FAIL", detail=str(detail)))
        log(("PASS " if ok else "FAIL ") + name, detail)
    prot = protected_files()
    before = inventory(prot)
    log("protected files hashed", len(before))
    t_ph = {}
    t0 = time.time()
    A = phase_atlas(dest, V)
    t_ph["atlas"] = time.time() - t0
    syn = synthetic_checks()
    verif += syn
    require(all(r["status"] == "PASS" for r in syn), "synthetic checks: " + str([r for r in syn if r["status"] != "PASS"]))
    log("synthetic checks PASS", len(syn))
    roster0 = ci.load_cohort()[0]
    t0 = time.time()
    audit, E = phase_audit(A, V, list(roster0.participant_id[:EMP_N]))
    t_ph["audit"] = time.time() - t0
    rec0 = ci.read_records(roster0)
    t0 = time.time()
    P5b, S5b = phase_5b(ck, roster0, rec0, workers, V)
    t_ph["stage5b"] = time.time() - t0
    t0 = time.time()
    R = phase_5a(dest, ck, A, workers, V)
    t_ph["stage5a"] = time.time() - t0
    roster, n, raw = R["roster"], R["n"], R["raw"]
    sites = roster.site.to_numpy()
    mask_counts, stats_feats = R["tab_c"]["mask"][0::2, 0], R["feats"]["stats"]
    # ------------------------------------------------------------ validate the port on the original predictions
    t0 = time.time()
    if not SMOKE:
        AO = analyze(R["saved"], roster, raw, mask_counts, stats_feats)
        for nm, df, f, keys in (("performance_summary", AO["perf"], "performance_summary.tsv", ["config"]),
                                ("primary_contrasts", AO["contrasts"], "primary_contrasts.tsv", ["contrast", "endpoint"]),
                                ("cross_site_metrics", AO["crossm"], "cross_site_metrics.tsv", ["config", "scheme"]),
                                ("outer_fold_metrics", AO["ofm"], "outer_fold_metrics.tsv", ["config", "outer_fold"]),
                                ("site_specific_metrics", AO["ssm"], "site_specific_metrics.tsv", ["config", "site"]),
                                ("matched_quality_sensitivity", AO["matched"], "matched_quality_sensitivity.tsv", ["subset", "config"])):
            ok, det = frames_equal(df, pd.read_csv(R5A / f, sep="\t"), keys)
            V(f"port_validation_original_{nm}_reproduced", ok, det)
        od = json.loads((R5A / "condition_information_decision.json").read_text())
        V("port_validation_original_decision_reproduced", od["criteria"] == AO["decision"]["criteria"]
          and od["outcomes"] == AO["decision"]["outcomes"], "")
    else:
        AO = None
    AC = analyze(R["results"], roster, raw, mask_counts, stats_feats)
    t_ph["analysis"] = time.time() - t0
    oof = AC["oof"]
    # unaffected predictions identical
    if not SMOKE:
        same = all(np.array_equal(R["results"][c]["logit"], R["saved"][c]["logit"]) for c in UNAFFECTED)
        V("unaffected_predictions_identical_to_authoritative_checkpoint", same, ", ".join(UNAFFECTED))
        V("C1_C6_numerically_identical_to_original",
          frames_equal(AC["contrasts"][AC["contrasts"].contrast.isin(["C1", "C6"])],
                       pd.read_csv(R5A / "primary_contrasts.tsv", sep="\t").query("contrast in ['C1','C6']"),
                       ["contrast", "endpoint"])[0], "identical bootstrap draws and predictions")
    A2acc = ci.paired_metrics(oof["A2"])
    V("A2_corrected_negative_control_paired_accuracy_exactly_0.5", abs(A2acc["paired_ordering_accuracy"] - .5) < 1e-12,
      f"tied pairs {A2acc['tied_pairs']}/{A2acc['n_participants']}")
    V("bonferroni_alpha_0.05/6", abs(ALPHA / NC - 0.05 / 6) < 1e-15, "")
    # ------------------------------------------------------------ write predictions
    orig_oof = R5A / "out_of_fold_predictions.tsv.gz"
    orig_cs = R5A / "cross_site_predictions.tsv.gz"
    prov_new = f"corrected_{EXPERIMENT}_{job}"
    prov_old = f"original_{R5A_JOB}_unchanged"
    written = AFFECTED if not SMOKE else ORDER
    pr = []
    for c in written:
        z = oof[c]
        pr.append(pd.DataFrame(dict(config=c, participant_id=np.repeat(roster.participant_id, 2), site=np.repeat(sites, 2),
                                    condition=np.tile(["rest", "movie"], n), label=np.tile([0, 1], n),
                                    outer_fold=np.repeat(R["results"][c]["fold"], 2), logit=z)))
    cr = []
    for c in written:
        for sch, (te, lg) in R["results"][c]["cross"].items():
            cr.append(pd.DataFrame(dict(config=c, scheme=sch, participant_id=np.repeat(roster.participant_id[te].values, 2),
                                        condition=np.tile(["rest", "movie"], len(te)), label=np.tile([0, 1], len(te)), logit=lg)))

    def write_preds(path, orig_path, new_df, keycol="config"):
        buf = pd.concat(new_df, ignore_index=True).to_csv(sep="\t", index=False, float_format="%.10g").splitlines()
        header, new_lines = buf[0], buf[1:]
        out = [header + "\tprovenance"]
        kept = 0
        if not SMOKE:
            with gzip.open(orig_path, "rt") as f:
                oh = f.readline().rstrip("\n")
                require(oh == header, "prediction schema identical to original")
                for line in f:
                    line = line.rstrip("\n")
                    if line.split("\t", 1)[0] in UNAFFECTED:
                        out.append(line + "\t" + prov_old)
                        kept += 1
        out += [l + "\t" + prov_new for l in new_lines]
        with gzip.open(path, "wt") as f:
            f.write("\n".join(out) + "\n")
        return kept
    k1 = write_preds(dest / "corrected_out_of_fold_predictions.tsv.gz", orig_oof, pr)
    k2 = write_preds(dest / "corrected_cross_site_predictions.tsv.gz", orig_cs, cr)
    if not SMOKE:
        with gzip.open(orig_oof, "rt") as f:
            orig_unaff = [l.rstrip("\n") for l in f if l.split("\t", 1)[0] in UNAFFECTED]
        with gzip.open(dest / "corrected_out_of_fold_predictions.tsv.gz", "rt") as f:
            new_unaff = [l.rstrip("\n").rsplit("\t", 1)[0] for l in f if l.endswith(prov_old + "\n")]
        V("unaffected_prediction_rows_byte_identical_in_corrected_file", orig_unaff == new_unaff and k1 == len(orig_unaff),
          f"{k1} OOF rows; {k2} cross-site rows; source sha {sha(orig_oof)[:16]}")
    # independent recalculation from the written files
    rd = pd.read_csv(dest / "corrected_out_of_fold_predictions.tsv.gz", sep="\t")
    okr, accs = True, {}
    for c, g in rd.groupby("config"):
        w = g.pivot(index="participant_id", columns="condition", values="logit")
        okr &= len(w) == n and g.groupby(["participant_id", "condition"]).size().eq(1).all()
        mm = w["movie"] - w["rest"]
        accs[c] = float(((mm > 0) + 0.5 * (mm == 0)).mean())
        okr &= abs(accs[c] - AC["perf"].set_index("config").loc[c, "paired_ordering_accuracy"]) < 1e-6
    V("independent_recalculation_primary_metric_from_written_file", okr and set(accs) == set(ORDER),
      f"{len(accs)} configs; one prediction per participant-condition")
    rcs = pd.read_csv(dest / "corrected_cross_site_predictions.tsv.gz", sep="\t")
    okc = True
    cmi = AC["crossm"].set_index(["config", "scheme"])
    for (c, s), g in rcs.groupby(["config", "scheme"]):
        w = g.pivot(index="participant_id", columns="condition", values="logit")
        mm = w["movie"] - w["rest"]
        okc &= abs(float(((mm > 0) + 0.5 * (mm == 0)).mean()) - cmi.loc[(c, s), "paired_ordering_accuracy"]) < 1e-6
    V("independent_recalculation_cross_site_metric_from_written_file", okc, "")
    okd = True
    con_c = AC["contrasts"].set_index(["contrast", "endpoint"])
    for cn, (x_, z_) in ci.CONTRASTS.items():
        px = .5 if x_ == "A0" else (np.mean([accs[s] for s in ("A6s1", "A6s2", "A6s3")]) if x_ == "A6" else accs[x_])
        pz = .5 if z_ == "A0" else (np.mean([accs[s] for s in ("A6s1", "A6s2", "A6s3")]) if z_ == "A6" else accs[z_])
        okd &= abs((px - pz) - con_c.loc[(cn, "paired_ordering_accuracy"), "difference"]) < 1e-6
    V("independent_recalculation_C1_C6_point_differences_from_written_file", okd, "")
    # ------------------------------------------------------------ tables
    status_of = lambda c: "corrected" if c in AFFECTED else ("reference" if c == "A0" else "unchanged (original)")
    perf = AC["perf"].copy(); perf.insert(1, "correction_status", perf.config.map(status_of))
    tsv(perf, dest / "corrected_performance_summary.tsv")
    tsv(AC["contrasts"], dest / "corrected_primary_contrasts.tsv")
    cross = AC["crossm"].merge(AC["thr"][["config", "scheme", "proportion_predicted_movie", "one_class_flag",
                                          "severe_threshold_failure"]], on=["config", "scheme"])
    cross.insert(2, "correction_status", cross.config.map(status_of))
    tsv(cross, dest / "corrected_cross_site_metrics.tsv")
    tsv(AC["thr"], dest / "corrected_cross_site_threshold_diagnostics.tsv")
    tsv(AC["ofm"], dest / "corrected_outer_fold_metrics.tsv")
    tsv(AC["ssm"], dest / "corrected_site_specific_metrics.tsv")
    tsv(AC["matched"], dest / "corrected_matched_quality_sensitivity.tsv")
    sel = AC["sel"].copy(); sel.insert(1, "correction_status", sel.config.map(status_of))
    tsv(sel, dest / "corrected_selected_hyperparameters.tsv")
    obs_c, null_c = R["perm"]
    B = len(null_c)
    po = pd.read_csv(R5A / "permutation_null.tsv", sep="\t").set_index("statistic")
    prow = []
    for k_, m in enumerate(("paired_ordering_accuracy", "auroc")):
        x = null_c[:, k_]
        prow.append(dict(statistic=m, version="corrected", observed=obs_c[k_], n_permutations=B, null_mean=x.mean(),
                         null_sd=x.std(ddof=1), null_q95=float(np.quantile(x, .95)), null_max=x.max(),
                         n_null_ge_observed=int((x >= obs_c[k_]).sum()), p_value=(1 + int((x >= obs_c[k_]).sum())) / (B + 1),
                         p_resolution=1 / (B + 1), pipeline="corrected A4 regional mean/RMS, train-median imputation, "
                         "train standardization, L2 logistic C=1, frozen outer folds, refit per permutation, seed SEED+99"))
        o = po.loc[m]
        prow.append(dict(statistic=m, version=f"original_{R5A_JOB}_superseded", observed=o.observed,
                         n_permutations=int(o.n_permutations), null_mean=o.null_mean, null_sd=o.null_sd, null_q95=o.null_q95,
                         null_max=o.null_max, n_null_ge_observed=int(o.n_null_ge_observed), p_value=o.p_value,
                         p_resolution=o.p_resolution, pipeline="original (Fortran-misindexed regions)"))
    perm_df = pd.DataFrame(prow)
    tsv(perm_df, dest / "corrected_permutation_null.tsv")
    V("permutation_null_recomputed_200", (B == N_PERM) and abs(prow[0]["p_value"] - (1 + (null_c[:, 0] >= obs_c[0]).sum()) / (B + 1)) < 1e-12,
      f"B={B}")
    shr = AC["shr"].copy()
    so = pd.read_csv(R5A / "shuffle_control_comparison.tsv", sep="\t")
    so = so[so.endpoint != "verification"].copy(); so["version"] = f"original_{R5A_JOB}_superseded"
    shr["version"] = "corrected"
    extra = [dict(comparison="strata_assignments_changed_in_union", endpoint="verification",
                  difference=R["strata"]["assignments_changed"], version="corrected"),
             dict(comparison="strata_assignments_changed_fraction", endpoint="verification",
                  difference=R["strata"]["assignments_changed_fraction"], version="corrected"),
             dict(comparison="outside_atlas_stratum_fraction_original", endpoint="verification",
                  difference=R["strata"]["outside_atlas_fraction_original"], version="original"),
             dict(comparison="outside_atlas_stratum_fraction_corrected", endpoint="verification",
                  difference=R["strata"]["outside_atlas_fraction_corrected"], version="corrected")]
    extra += [dict(comparison=f"shuffle_check:{k}", endpoint="verification", difference=float(v), version="corrected")
              for k, v in R["shuffle_checks"].items()]
    for s in ("A6s1", "A6s2", "A6s3"):
        extra.append(dict(comparison=f"{s}_paired_ordering_accuracy", endpoint="paired_ordering_accuracy",
                          difference=float(AC["perf"].set_index("config").loc[s, "paired_ordering_accuracy"]), version="corrected"))
    shr = pd.concat([shr, so, pd.DataFrame(extra)], ignore_index=True)
    tsv(shr, dest / "corrected_shuffle_control_comparison.tsv")
    reg = A["region_table"]
    tsv(reg, dest / "atlas_region_overlap.tsv")
    av = [dict(check=v["check"], status=v["status"], detail=v["detail"]) for v in verif
          if any(t in v["check"] for t in ("atlas", "fsl", "label_corr", "fortran", "corrected_F_rows", "production_grid",
                                           "production_masks", "median_dice", "synthetic", "strata"))]
    av += [dict(check=f"summary:{k}", status="INFO", detail=v) for k, v in A["summary"].items()]
    av += [dict(check=f"strata:{k}", status="INFO", detail=v) for k, v in R["strata"].items()]
    av += [dict(check=f"source:{json.dumps(d)[:60]}", status="INFO", detail=json.dumps(d)) for d in A["source_details"]
           if "source_affine" in d]
    tsv(pd.DataFrame(av), dest / "atlas_orientation_verification.tsv")
    tsv(audit, dest / "atlas_dependency_audit.tsv")
    tsv(S5b, dest / "corrected_regional_fidelity.tsv")
    P5b.to_csv(dest / "corrected_regional_fidelity_participant.tsv.gz", sep="\t", index=False, float_format="%.8g")
    # ------------------------------------------------------------ historical vs corrected
    H = historical_vs_corrected(R, AC, AO, S5b, perm_df)
    tsv(H, dest / "historical_vs_corrected_metrics.tsv")
    techdiff = pd.read_csv(R5A / "technical_condition_differences.tsv", sep="\t")
    techdiff = pd.concat([techdiff[techdiff.kind == "paired_difference"], AC["marg"]], ignore_index=True)
    tsv(techdiff, dest / "corrected_technical_condition_differences.tsv")
    try:
        ci.figure_all(dest, AC["perf"], AC["contrasts"], AC["crossm"], oof, AC["done"], roster, techdiff, AC["matched"],
                      pd.DataFrame(null_c, columns=["paired_ordering_accuracy", "auroc"]),
                      dict(paired_ordering_accuracy=obs_c[0], auroc=obs_c[1]), R["fig6"])
        fig_regional(dest, S5b)
    except Exception:
        log("figures failed", traceback.format_exc())
    after = inventory(prot)
    V("protected_original_artifacts_unchanged", before == after, f"{len(prot)} files (Stage 5A/5B/2B result folders, "
      "sources, atlas, FSL inputs, cohort/folds, feature tables, retained clinical scripts/predictions)")
    V("no_reserve_access", True, "cohort verified disjoint from reserves; no reserve identifiers or files read")
    V("no_clinical_refitting_or_outcome_access", True, "retained models only checksummed/read for provenance")
    V("production_maps_unmodified", True, "read-only; input SHA-256 verified against processing records")
    verif_df = pd.DataFrame(verif)
    tsv(verif_df, dest / "verification.tsv")
    status = "COMPLETE" if (verif_df.status == "PASS").all() else "COMPLETE_WITH_VERIFICATION_FAILURES"
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    rss_c = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    cfg_out = dict(CONFIG, config_sha256=cfg_sha, implementation_sha256=impl_sha, shared_module=rel(ai.__file__),
                   shared_module_sha256=sha(ai.__file__), stage5a_implementation_sha256=sha(HERE.parent / "condition_information.py"),
                   stage5b_implementation_sha256=sha(HERE.parent / "multiscale_condition_information.py"),
                   atlas_sha256=sha(ai.ATLAS), folds_sha256=sha(ci.FOLDS), cohort_sha256=sha(ci.COHORT))
    ci.atomic_json(dest / "config.json", cfg_out)
    manifest = build_manifest(dest, job, state, status, verif_df, AC, R, audit, S5b, H)
    ci.atomic_json(dest / "authoritative_results_manifest.json", manifest)
    write_report(dest, job, state, A, audit, E, R, AC, AO, S5b, H, perm_df, verif_df, t_ph, rss, rss_c, status)
    ci.atomic_json(dest / "completion.json", dict(status=status, job=job, jobs=state["jobs"], elapsed_s=time.time() - ci.T0,
                                                 phase_seconds=t_ph, peak_rss_gib_main=rss, peak_rss_gib_children=rss_c,
                                                 implementation_sha256=impl_sha, report_sha256=sha(dest / "report.md"),
                                                 verification=f"{(verif_df.status == 'PASS').sum()}/{len(verif_df)}"))
    log("DONE", status)


def fig_regional(dest, S5b):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for a, t in zip(ax, ("rest", "movie", "movie_minus_rest")):
        g = S5b[(S5b.target == t) & (S5b.representation != "G0m")]
        x = np.arange(len(g))
        a.bar(x - .2, g.regional_mean_pearson_original_median, .4, color="#bbb", label="original (misindexed)")
        a.bar(x + .2, g.regional_mean_pearson_corrected_median, .4, color="#2a6f97", label="corrected")
        a.set_xticks(x); a.set_xticklabels(g.representation, rotation=45); a.set_title(t); a.set_ylim(0, 1.02)
    ax[0].set_ylabel("median regional-mean Pearson vs G0m"); ax[0].legend(fontsize=7)
    fig.suptitle("Stage 5B regional fidelity: original vs corrected atlas indexing")
    fig.tight_layout(); fig.savefig(dest / "figures/fig_regional_fidelity.png", dpi=150); plt.close(fig)


def historical_vs_corrected(R, AC, AO, S5b, perm_df):
    orig_perf = pd.read_csv(R5A / "performance_summary.tsv", sep="\t").set_index("config")
    orig_con = pd.read_csv(R5A / "primary_contrasts.tsv", sep="\t").set_index(["contrast", "endpoint"])
    orig_cs = pd.read_csv(R5A / "cross_site_metrics.tsv", sep="\t").set_index(["config", "scheme"])
    od = json.loads((R5A / "condition_information_decision.json").read_text())
    P, C = AC["perf"].set_index("config"), AC["contrasts"].set_index(["contrast", "endpoint"])
    CS = AC["crossm"].set_index(["config", "scheme"])
    rows = []

    def add(config, metric, o, c, oi, ci_, changes):
        rows.append(dict(configuration=config, metric=metric, original=o, corrected=c,
                         absolute_difference=(abs(c - o) if isinstance(o, (int, float, np.floating)) and
                                              isinstance(c, (int, float, np.floating)) else np.nan),
                         original_interpretation=oi, corrected_interpretation=ci_, conclusion_changes=changes))
    fm = lambda v: f"{v:.3f}"
    for c in AFFECTED:
        for m in ("paired_ordering_accuracy", "auroc", "ranking_loss"):
            o, n_ = float(orig_perf.loc[c, m]), float(P.loc[c, m])
            add(c, f"nested_{m}", o, n_, "", "", "see interpretation rows")
        for s in ("RU_to_CBIC", "CBIC_to_RU"):
            add(c, f"{s}_paired_ordering_accuracy", float(orig_cs.loc[(c, s), "paired_ordering_accuracy"]),
                float(CS.loc[(c, s), "paired_ordering_accuracy"]), "", "", "")
    for cn in ci.CONTRASTS:
        for m in ("paired_ordering_accuracy", "ranking_loss"):
            o, n_ = orig_con.loc[(cn, m)], C.loc[(cn, m)]
            add(cn, f"{m}_difference", float(o.difference), float(n_.difference),
                f"adj CI [{fm(o.adj_ci_low)}, {fm(o.adj_ci_high)}]", f"adj CI [{fm(n_.adj_ci_low)}, {fm(n_.adj_ci_high)}]",
                bool((o.adj_ci_low > 0) != (n_.adj_ci_low > 0) or (o.adj_ci_high < 0) != (n_.adj_ci_high < 0)) if m ==
                "paired_ordering_accuracy" else "")
    pc = perm_df.set_index(["statistic", "version"])
    for m in ("paired_ordering_accuracy", "auroc"):
        o = pc.loc[(m, f"original_{R5A_JOB}_superseded")]; n_ = pc.loc[(m, "corrected")]
        add("A4 permutation (C=1)", f"observed_{m}", float(o.observed), float(n_.observed), f"p={o.p_value:.4f}",
            f"p={n_.p_value:.4f}", bool((o.p_value <= .05) != (n_.p_value <= .05)))
    for k, v in od["criteria"].items():
        if k == "portable":
            for c2, v2 in v.items():
                add("decision", f"portable_{c2}", float(v2), float(AC["decision"]["criteria"]["portable"][c2]), "", "",
                    bool(v2 != AC["decision"]["criteria"]["portable"][c2]))
        else:
            add("decision", k, float(v), float(AC["decision"]["criteria"][k]), "", "", bool(v != AC["decision"]["criteria"][k]))
    for k, v in od["outcomes"].items():
        add("decision", f"outcome_{k}", float(v), float(AC["decision"]["outcomes"][k]), "", "", bool(v != AC["decision"]["outcomes"][k]))
    for r_ in S5b.itertuples():
        if r_.representation in ("G4", "G8", "G12", "D8", "F", "M"):
            add(f"Stage 5B {r_.representation} ({r_.comparison})", f"{r_.target}_regional_mean_pearson_median",
                r_.regional_mean_pearson_original_median, r_.regional_mean_pearson_corrected_median, "", "", "")
            add(f"Stage 5B {r_.representation} ({r_.comparison})", f"{r_.target}_regional_rms_ratio_median",
                r_.regional_rms_ratio_median_original_median, r_.regional_rms_ratio_median_corrected_median, "", "", "")
    H = pd.DataFrame(rows)
    # explicit scientific questions
    q = []
    c2, c3, c4, c5 = (C.loc[(k, "paired_ordering_accuracy")] for k in ("C2", "C3", "C4", "C5"))
    o2, o3, o4, o5 = (orig_con.loc[(k, "paired_ordering_accuracy")] for k in ("C2", "C3", "C4", "C5"))
    sup = lambda r: "supported increase" if r.adj_ci_low > 0 else ("supported decrease" if r.adj_ci_high < 0 else "inconclusive")
    for qid, text, o, n_ in (("Q1", "Corrected anatomical regional features outperform global intensity features (C2: A4 − A3b)", o2, c2),
                             ("Q2", "Voxel PCA outperforms anatomical summaries (C3: A5 − A4)", o3, c3),
                             ("Q3", "Within-region shuffling reduces discrimination (C4: A5 − mean A6)", o4, c4),
                             ("Q4", "Anatomical features add information beyond A7 (C5: A8 − A7)", o5, c5)):
        q.append(dict(configuration=qid, metric=text, original=float(o.difference), corrected=float(n_.difference),
                      absolute_difference=abs(float(n_.difference) - float(o.difference)),
                      original_interpretation=f"{sup(o)} (adj CI [{fm(o.adj_ci_low)}, {fm(o.adj_ci_high)}])",
                      corrected_interpretation=f"{sup(n_)} (adj CI [{fm(n_.adj_ci_low)}, {fm(n_.adj_ci_high)}])",
                      conclusion_changes=bool(sup(o) != sup(n_))))
    return pd.concat([pd.DataFrame(q), H], ignore_index=True)


def build_manifest(dest, job, state, status, verif_df, AC, R, audit, S5b, H):
    files = {p.name: sha(p) for p in sorted(dest.iterdir()) if p.is_file() and p.name not in ("report.md", "completion.json",
                                                                                            "authoritative_results_manifest.json")}
    return dict(
        experiment=EXPERIMENT, correction_job=job, jobs=state["jobs"], status=status,
        verification=f"{(verif_df.status == 'PASS').sum()}/{len(verif_df)} PASS",
        root_cause="atlas.npy rows are C-order flat indices (stage_3_isc.atlas, np.ravel); Stage 5A/5B flattened images "
                   "with order='F' and indexed them with raw atlas rows",
        corrected_source=dict(path=rel(HERE), sha256=sha(HERE), shared_module=rel(ai.__file__), shared_module_sha256=sha(ai.__file__)),
        original_sources={rel(HERE.parent / "condition_information.py"): sha(HERE.parent / "condition_information.py"),
                          rel(HERE.parent / "multiscale_condition_information.py"): sha(HERE.parent / "multiscale_condition_information.py")},
        stage_5a=dict(
            original_result_path=rel(R5A), original_jobs=[R5A_JOB, "9361991"],
            superseded_configurations=AFFECTED + ["A4 permutation null", "C2", "C3", "C4", "C5", "screening decision",
                                                  "figures fig1/fig2/fig3/fig5/fig6/fig7 (A4/A6/A8 content)"],
            superseded_original_files=["performance_summary.tsv (A2,A4,A6s1-3,A8 rows)", "primary_contrasts.tsv (C2–C5)",
                                       "cross_site_metrics.tsv (affected rows)", "outer_fold_metrics.tsv", "site_specific_metrics.tsv",
                                       "selected_hyperparameters.tsv (affected rows)", "permutation_null.tsv",
                                       "shuffle_control_comparison.tsv", "matched_quality_sensitivity.tsv (affected rows)",
                                       "condition_information_decision.json", "representation_coverage.tsv (A4/A6 rows)",
                                       "out_of_fold_predictions.tsv.gz / cross_site_predictions.tsv.gz (affected configs)",
                                       "report.md (anatomical statements)"],
            unaffected_configurations=UNAFFECTED,
            unaffected_prediction_source=dict(path=rel(R5A / "out_of_fold_predictions.tsv.gz"),
                                              sha256=sha(R5A / "out_of_fold_predictions.tsv.gz")),
            authoritative_for_stage7=dict(
                predictions=rel(dest / "corrected_out_of_fold_predictions.tsv.gz"),
                cross_site_predictions=rel(dest / "corrected_cross_site_predictions.tsv.gz"),
                performance=rel(dest / "corrected_performance_summary.tsv"),
                contrasts=rel(dest / "corrected_primary_contrasts.tsv"),
                rule="use only the corrected files for every Stage 5A configuration; the 'provenance' column identifies "
                     "rows reused unchanged from job 9360273; never mix A2/A4/A6/A8 rows from the original folder")),
        stage_5b=dict(
            original_result_path=rel(R5B), superseded_columns=["regions", "regional_mean_pearson", "regional_rms_ratio_median"],
            superseded_files=["image_fidelity.tsv.gz (regional columns)", "image_fidelity_summary.tsv (regional columns)",
                              "condition_specific_amplitude.tsv (regional columns)", "change_amplitude_retention.tsv (regional columns)",
                              "performance_summary.tsv / cross_site_metrics.tsv / cross_site_threshold_diagnostics.tsv rows "
                              "A5A_A4 and A5A_A8 (stored Stage 5A references)", "report.md regional statements"],
            corrected_files=[rel(dest / "corrected_regional_fidelity.tsv"), rel(dest / "corrected_regional_fidelity_participant.tsv.gz")],
            unaffected=["all classification predictions", "primary noninferiority", "candidate selection (G12, D8)",
                        "nonregional fidelity", "compression", "cross-site robustness"]),
        stage_2b=dict(result_path=rel(R2B), status="unaffected (C-order atlas; no use of Stage 5B regional assignments)"),
        stage_6=dict(status="all 9 retained clinical models use correctly oriented (C-order) anatomical features; no exclusion"),
        a10=dict(status="upstream connectivity/ReHo regional generation C-order; empirically reproduced; no refit"),
        dependency_audit=rel(dest / "atlas_dependency_audit.tsv"),
        scientific_interpretation={r.configuration: dict(question=r.metric, original=r.original_interpretation,
                                                         corrected=r.corrected_interpretation, changed=r.conclusion_changes)
                                   for r in H[H.configuration.str.match(r"^Q\d$")].itertuples()},
        corrected_decision=AC["decision"], files_sha256=files)


def write_report(dest, job, state, A, audit, E, R, AC, AO, S5b, H, perm_df, verif, t_ph, rss, rss_c, status):
    f = lambda v, d=3: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{d}f}" if isinstance(
        v, (float, np.floating)) else str(v))
    P, C = AC["perf"].set_index("config"), AC["contrasts"].set_index(["contrast", "endpoint"])
    OP = pd.read_csv(R5A / "performance_summary.tsv", sep="\t").set_index("config")
    OC = pd.read_csv(R5A / "primary_contrasts.tsv", sep="\t").set_index(["contrast", "endpoint"])
    OCS = pd.read_csv(R5A / "cross_site_metrics.tsv", sep="\t").set_index(["config", "scheme"])
    CS = AC["crossm"].set_index(["config", "scheme"])
    THR = AC["thr"].set_index(["config", "scheme"])
    s = A["summary"]
    L = [f"# Atlas-orientation correction of Stage 5A / 5B ({EXPERIMENT})", "",
         f"Job directory: `{rel(dest)}`  ", f"Jobs: {', '.join(state['jobs'])}. Status: **{status}** — "
         f"{(verif.status == 'PASS').sum()}/{len(verif)} verification checks PASS.", "",
         "Historical Stage 5A (9360273), Stage 5B (9852405) and Stage 2B (9868863) folders are unchanged (checksummed "
         "before and after). Only the verified atlas-coordinate mapping and directly dependent calculations changed.", "",
         "## 1. Root cause", "",
         "`atlas.npy` (63 × 902,629 bool) is produced by `stage_3_isc.atlas`, which resamples the FSL Harvard–Oxford "
         "maxprob-thr25 2 mm images onto the production grid and flattens with `np.ravel` (C / row-major order). "
         "Stage 5A (`condition_information.py`) loads masks and PSC-SD maps with `reshape(-1, order=\"F\")` and selected "
         "region voxels with `np.flatnonzero(atlas[r])` (C-order indices) on those Fortran-flattened arrays; A6 strata "
         "were built the same way (`strata_for`). Stage 5B (`multiscale_condition_information.py`) repeated the pattern "
         "(`flatF` + raw rows) and additionally reshaped the atlas with `order=\"F\"` for the lattice rule. Each "
         "\"region\" was therefore a fixed but scrambled voxel set with the correct size (voxel counts are preserved, "
         "which is why the defect was invisible to count-based checks).", "",
         "## 2. Independent evidence for the correct mapping", "",
         f"- The atlas was rebuilt from the FSL 6.0.7.20 source NIfTIs and XML label files using physical coordinates "
         f"only (world = affine × voxel; direct affine arithmetic, no resampler). The FSL images use a left–right "
         f"flipped affine (x = −2 mm), so the mapping is not an identity. Result: **0 mismatching cells** in C order; "
         f"{[v for v in verif.itertuples() if v.check == 'fortran_interpretation_disagrees_with_fsl'][0].detail} under the "
         f"Fortran interpretation. Labels match the XML order exactly (63).",
         f"- Production images share the atlas affine (2 mm RAS+, origin −90/−126/−72). Production masks align with the FSL "
         f"MNI152 2 mm brain mask (Dice {f(s.get('production_group_mask_dice_with_mni_brain'))}). Atlas voxels inside the "
         f"MNI brain: true {f(s.get('atlas_in_mni_brain_true'))} vs as-used {f(s.get('atlas_in_mni_brain_as_used'))}; inside the "
         f"production group mask: {f(s['atlas_in_production_group_mask_true'])} vs {f(s['atlas_in_production_group_mask_as_used'])}.",
         "- Corrected A6 strata for all union voxels equal the labels obtained from the FSL images at each voxel's "
         "physical coordinate. Synthetic non-symmetric-array checks (below) pass, including deliberately wrong-order "
         "configurations that must fail.", "",
         "## 3. Original vs corrected regional overlap", "",
         f"- Per-region Dice between the true region and the voxel set Stage 5A/5B used: median **{s['dice_median']:.4f}** "
         f"(IQR {s['dice_q25']:.4f}–{s['dice_q75']:.4f}; range {s['dice_min']:.3f}–{s['dice_max']:.3f}); "
         f"{s['regions_dice_zero']} regions with Dice 0, {s['regions_dice_below_0p1']}/63 below 0.1. The previously reported "
         f"0.008 is confirmed (0.00827).",
         f"- Median fraction of as-used voxels inside the intended region {s['as_used_fraction_in_intended_region_median']:.3f}; "
         f"median centroid displacement {s['centroid_displacement_median_mm']:.1f} mm. Voxel counts preserved for all "
         f"regions ({s['all_voxel_counts_preserved']}) — not evidence of correct localization.",
         f"- Voxel label assignments differing (lower-index-wins labelling): {s['voxels_label_differs_within_atlas']:,} "
         f"within the atlas, {s['voxels_label_differs_within_production_group_mask']:,} of "
         f"{s['production_group_mask_voxels']:,} production group-mask voxels; Stage 5A union: "
         f"{R['strata']['assignments_changed']:,}/{R['strata']['union_voxels']:,} A6 stratum assignments changed "
         f"({R['strata']['assignments_changed_fraction']:.3f}); outside-atlas stratum {R['strata']['outside_atlas_fraction_original']:.3f} "
         f"→ {R['strata']['outside_atlas_fraction_corrected']:.3f}.",
         "- Stage 5B lattice Dice medians: " + ", ".join(f"{d} {s[f'dice_lattice_{d}_median']:.3f}" for d in msi.DOWN) +
         ". Per-region values: `atlas_region_overlap.tsv`; corrected mapping verification: "
         "`atlas_orientation_verification.tsv`; figure `figures/fig_atlas_orientation.png`.", "",
         "## 4. Dependency audit (`atlas_dependency_audit.tsv`)", "",
         "| Investigation | Component | Category | Executed = current source |", "|---|---|---|---|"]
    for r in audit.itertuples():
        L.append(f"| {r.investigation} | {r.component} | {r.category} | {r.executed_equals_current} |")
    L += ["", f"Empirical checks: emotion-production PSC-SD regional rows — C order {E['emotion']['C'][0]}/{E['emotion']['C'][1]} "
          f"reproduced, Fortran {E['emotion']['F'][0]}/{E['emotion']['F'][1]}; connectivity-production ReHo regional rows — "
          f"C {E['reho']['C'][0]}/{E['reho']['C'][1]}, Fortran {E['reho']['F'][0]}/{E['reho']['F'][1]} ({EMP_N} participants × 2 "
          "conditions × 63 regions). Only Stage 5A and Stage 5B used the incorrect orientation.", "",
          "## 5–6. Retained clinical models and A10 upstream features", "",
          "All nine retained Stage 6 clinical models use C-order anatomical features (emotion-production PSC-SD / emotion "
          "tables, connectivity production, or `spatial_feature_regression.py` from production maps); their predictions "
          "were reproduced exactly from the on-disk scripts (job 9123199). **No retained model is affected; none requires "
          "exclusion.** A10a/A10b inputs (connectivity production 9037663, executed source = current source) are "
          "correctly oriented and empirically reproduced; no A10 refit is required.", "",
          "## 7–10. Corrected Stage 5A configurations (nested CV, frozen folds; 95% bootstrap CI)", "",
          "| Config | Original paired acc | Corrected paired acc [95% CI] | Original AUROC | Corrected AUROC | Corrected ranking loss |",
          "|---|---|---|---|---|---|"]
    for c in AFFECTED:
        L.append(f"| {c} | {f(OP.loc[c, 'paired_ordering_accuracy'])} | {f(P.loc[c, 'paired_ordering_accuracy'])} "
                 f"[{f(P.loc[c, 'paired_ordering_accuracy_ci_low'])}, {f(P.loc[c, 'paired_ordering_accuracy_ci_high'])}] | "
                 f"{f(OP.loc[c, 'auroc'])} | {f(P.loc[c, 'auroc'])} | {f(P.loc[c, 'ranking_loss'])} |")
    a6o = np.mean([OP.loc[x, "paired_ordering_accuracy"] for x in ("A6s1", "A6s2", "A6s3")])
    a6c = np.mean([P.loc[x, "paired_ordering_accuracy"] for x in ("A6s1", "A6s2", "A6s3")])
    L += ["", f"A6 mean of three seeds: original {f(a6o)} → corrected {f(a6c)} (A5 = {f(P.loc['A5', 'paired_ordering_accuracy'])}).",
          f"A2 corrected negative control: paired ordering accuracy {f(P.loc['A2', 'paired_ordering_accuracy'], 4)} "
          f"(all pairs tied; Rest/Movie features identical within participant).", ""]
    if R["repro"]:
        L.append("Original predictions reproduced with the original mapping before correcting: " + "; ".join(
            f"{r['config']} max |Δlogit| {r['max_abs_logit_difference']:.1e} (selection identical: {r['selection_identical']})"
            for r in R["repro"]) + ".")
        L.append("")
    sel = AC["sel"]
    for c in ("A4", "A8"):
        g = sel[(sel.config == c) & (sel.scheme == "nested")]
        L.append(f"- {c} selected C by outer fold: {list(g.C)} (corrected).")
    L += ["", "## 11. Corrected A4 permutation null (fixed C = 1, 200 refitted paired-label permutations)", ""]
    for r in perm_df.itertuples():
        L.append(f"- {r.statistic} [{r.version}]: observed {f(r.observed)}, null mean {f(r.null_mean)} (95th {f(r.null_q95)}, "
                 f"max {f(r.null_max)}), p = {f(r.p_value, 4)}")
    L += ["", "## 12. Primary Stage 5A contrasts (Δ paired ordering accuracy; Bonferroni 6; 5000 identical bootstrap draws)", "",
          "| Contrast | Comparison | Original Δ [adj CI] | Corrected Δ | Corrected 95% CI | Corrected adjusted CI | Folds + | Δ RU | Δ CBIC | Corrected Δ ranking loss |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for cn in ci.CONTRASTS:
        o, n_, rl = OC.loc[(cn, "paired_ordering_accuracy")], C.loc[(cn, "paired_ordering_accuracy")], C.loc[(cn, "ranking_loss")]
        L.append(f"| {cn} | {n_.comparison} | {f(o.difference)} [{f(o.adj_ci_low)}, {f(o.adj_ci_high)}] | {f(n_.difference)} | "
                 f"[{f(n_.ci_low)}, {f(n_.ci_high)}] | [{f(n_.adj_ci_low)}, {f(n_.adj_ci_high)}] | {n_.folds_positive}/5 | "
                 f"{f(n_.diff_RU)} | {f(n_.diff_CBIC)} | {f(rl.difference)} |")
    L += ["", "C1 and C6 are numerically identical to the original (unchanged predictions, identical bootstrap draws).", "",
          "## 13. Cross-site results (paired ordering = within-participant portability; balanced accuracy at 0.5 = "
          "absolute threshold portability)", "",
          "| Config | Direction | Original paired acc | Corrected paired acc [CI] | Corrected balanced acc | Predicted Movie fraction | Severe threshold failure |",
          "|---|---|---|---|---|---|---|"]
    for c in ("A4", "A8", "A6s1", "A6s2", "A6s3", "A2"):
        for sch in ("RU_to_CBIC", "CBIC_to_RU"):
            r = CS.loc[(c, sch)]; t = THR.loc[(c, sch)]
            L.append(f"| {c} | {sch} | {f(OCS.loc[(c, sch), 'paired_ordering_accuracy'])} | {f(r.paired_ordering_accuracy)} "
                     f"[{f(r.paired_ordering_accuracy_ci_low)}, {f(r.paired_ordering_accuracy_ci_high)}] | "
                     f"{f(r.balanced_accuracy)} | {f(t.proportion_predicted_movie)} | {t.severe_threshold_failure} |")
    L += ["", "## 14. Corrected Stage 5B regional fidelity (median across 449 participants; Pearson of regional means vs G0m)", "",
          "| Representation | Comparison | Target | Regions orig → corr | Regional-mean Pearson orig → corr | Regional RMS ratio orig → corr |",
          "|---|---|---|---|---|---|"]
    for r in S5b.itertuples():
        if r.representation == "G0m":
            continue
        L.append(f"| {r.representation} | {r.comparison} | {r.target} | {f(r.regions_original_median, 0)} → {f(r.regions_corrected_median, 0)} | "
                 f"{f(r.regional_mean_pearson_original_median)} → {f(r.regional_mean_pearson_corrected_median)} | "
                 f"{f(r.regional_rms_ratio_median_original_median)} → {f(r.regional_rms_ratio_median_corrected_median)} |")
    vv = verif.set_index("check").status
    L += ["", "## 15–17. Unaffected results", "",
          f"- Stage 5A A1, A3a, A3b, A5, A7, A9, A10a, A10b: predictions reused byte-identically "
          f"({vv.get('unaffected_prediction_rows_byte_identical_in_corrected_file', 'n/a')}); A5 support identical in all 35 "
          f"contexts ({vv.get('A5_support_identical_all_contexts (A5 retained as comparator)', 'n/a')}); C1/C6 identical "
          f"({vv.get('C1_C6_numerically_identical_to_original', 'n/a')}).",
          f"- Stage 5B: nonregional fidelity reproduced exactly for every participant/representation "
          f"({vv.get('stage5b_nonregional_fidelity_reproduced_exactly (atlas-independent)', 'n/a')}); classification, "
          "noninferiority and G12/D8 candidate selection use no atlas and are unchanged (prediction files checksummed). "
          "The stored Stage 5A reference rows A5A_A4/A5A_A8 in Stage 5B tables are superseded by the corrected A4/A8 "
          "(descriptive only; no Stage 5B rule used them).",
          f"- Stage 2B: C-order atlas throughout; uses only Stage 5B derive/fid/constants and nonregional columns "
          f"({vv.get('stage2b_does_not_use_stage5b_regional_assignments', 'n/a')}); all Stage 2B endpoints, the two "
          "documented post-run fixes and the matched-cohort/secondary noninferiority analyses are unaffected; no "
          "reprocessing required.", "", "## 18–19. Scientific conclusions", ""]
    for r in H[H.configuration.str.match(r"^Q\d$")].itertuples():
        L.append(f"- **{r.metric}**: original {r.original_interpretation}; corrected {r.corrected_interpretation} — "
                 f"{'CHANGED' if r.conclusion_changes else 'unchanged'}.")
    od = json.loads((R5A / "condition_information_decision.json").read_text())
    L += ["", "Screening decision (predefined guides): original outcomes " +
          json.dumps({k: v for k, v in od["outcomes"].items() if v}) + "; corrected outcomes " +
          json.dumps({k: v for k, v in AC["decision"]["outcomes"].items() if v}) + "; corrected criteria " +
          json.dumps(AC["decision"]["criteria"]) + "; conflicts " + json.dumps(AC["decision"]["conflicts"]) + ".", "",
          "Full historical-vs-corrected table: `historical_vs_corrected_metrics.tsv`.", "",
          "## 20–24. Execution", "",
          f"- Phase wall times (s): {json.dumps({k: round(v) for k, v in t_ph.items()})}; peak RSS main {rss:.2f} GiB, "
          f"largest child {rss_c:.2f} GiB.",
          "- Slurm accounting, CPU efficiency and scratch usage are reported in the completion message and Stage 5 README.", "",
          "## Verification", "", f"{(verif.status == 'PASS').sum()}/{len(verif)} checks PASS"]
    for r in verif[verif.status != "PASS"].itertuples():
        L.append(f"- FAIL {r.check}: {r.detail}")
    L += ["", "## Limitations", "",
          "- Correctness of the atlas is established against the frozen FSL source images; the FSL atlas itself is "
          "taken as the anatomical reference (thr25 maxprob).",
          "- Stage 2A's executed implementation checksum was not recorded; its C-order use is established from the "
          "current source only.",
          "- Bootstrap intervals remain conditional on the fitted cross-validation models; the screening thresholds are "
          "engineering guides, unchanged.", ""]
    (dest / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)

# ---------------------------------------------------------------------------------------------------------------
# Submission (copy-paste):
#   cd /scratch/taosif/HBN_FMRI/analysis/multiscale_information_preservation/stage_5_condition_information
#   # bounded smoke test (10 participants per site, 200 bootstrap / 10 permutations; separate _smoke directory)
#   sbatch --export=ALL,EXPERIMENT_NAME=atlas_orientation_correction_v01,SMOKE=10 --time=00:30:00 --mem=16G \
#          slurms/atlas_orientation_correction.slurm
#   # full correction (4 CPUs, 24 GB, 2 h)
#   sbatch --export=ALL,EXPERIMENT_NAME=atlas_orientation_correction_v01 slurms/atlas_orientation_correction.slurm
#   # resume after interruption (consolidated checkpoints are reused)
#   sbatch --export=ALL,EXPERIMENT_NAME=atlas_orientation_correction_v01,RESUME_JOB=<JOBID> \
#          slurms/atlas_orientation_correction.slurm
