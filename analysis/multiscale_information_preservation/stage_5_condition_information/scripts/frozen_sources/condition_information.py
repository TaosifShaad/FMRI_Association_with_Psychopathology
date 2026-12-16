#!/usr/bin/env python3
"""Stage 5A — Functional-condition information preservation benchmark (condition_information_baseline_v01).

Rest (0) vs Movie (1) discrimination from individual condition-specific production PSC-SD images of the frozen
449-participant development cohort (RU 266 / CBIC 183). Methodological characterization, not performance optimization.

Representations: A0 chance; A1 technical QC; A2 spatial-mask negative control; A3a whole-brain intensity statistics;
A3b statistics + 32-bin training-derived histogram; A4 63 Harvard–Oxford regional mean/RMS; A5 voxel PCA (dual-Gram,
train-only support/imputation/centering); A6 within-region participant-specific spatial shuffle of A5 (3 seeds);
A7 = A1+A3b; A8 = A7+A4; A9 = A7+A5; A10a regional ReHo; A10b six-network seed-FC regional summaries (4D-derived).
L2 logistic regression; nested 5x4 participant-grouped CV (frozen folds), RU<->CBIC cross-site, paired
condition-ordering accuracy primary endpoint, 5000 site-stratified participant bootstrap, refitted paired-label
permutation null (A4, C=1). No outcome values, no reserve, no production-map modification, no new volumes.
"""
import argparse
import gzip
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import sys
import time
import traceback
import warnings
warnings.filterwarnings("ignore", message="All-NaN slice encountered")

import numpy as np
import pandas as pd

ROOT = Path(os.getenv("ROOT", "/scratch/taosif/HBN_FMRI"))
HERE = Path(__file__).resolve()
STAGE = HERE.parents[1]
PROJECT = STAGE.parent
EXPERIMENT = "condition_information_baseline_v01"
SMOKE = int(os.getenv("SMOKE", "0"))  # >0: per-site participant cap for the bounded pipeline smoke test
RESULTS = STAGE / "results" / (EXPERIMENT + ("_smoke" if SMOKE else ""))

COHORT = PROJECT / "config/development_cohort_449.tsv"
FOLDS = PROJECT / "config/development_folds_449.tsv"
COHORTS_JSON = PROJECT / "config/cohorts.json"
SPLIT = ROOT / "metadata/stage4_predictive_benchmark_v01.json"
ISC_PLAN = ROOT / "scripts/preprocessing/stage_3/ISC/results/isc_production_exp/7793951/frozen/plan.json"
ATLAS = ROOT / "scripts/preprocessing/stage_3/ISC/results/isc_production_exp/7793951/frozen/atlas.npy"
QC = ROOT / "metadata/fmri_motion_qc_stage2_v01.csv"
POLICY = ROOT / "metadata/preprocessing_motion_policy_v02.json"
PROD = ROOT / "processed/variability_sd"
CONN = ROOT / "scripts/preprocessing/stage_3/connectivity/results/connectivity_production_v01/9037663"
PROTECTED = [COHORT, FOLDS, SPLIT, ISC_PLAN, ATLAS, QC, POLICY, CONN / "anatomical_features.tsv",
             PROJECT / "config/methodological_roster_60.tsv", PROJECT / "config/confirmation_cohort_389.tsv"]

SEED = 20261208
SHAPE, SPACING = (91, 109, 91), 2.0
CS = [0.01, 0.1, 1.0, 10.0]
KS = [8, 16, 32, 64]
MIN_VOXELS, MIN_COVERAGE = 10, 0.5
VOX_COVERAGE = 0.95
N_BINS_INTERIOR = 30              # + underflow + overflow = 32 histogram bins
HIST_Q = (0.005, 0.995)
N_QSUM = 1024                     # per-image order statistics used to derive training histogram edges
SHUFFLE_SEEDS = (11, 22, 33)
N_BOOT = 200 if SMOKE else 5000
N_PERM = 10 if SMOKE else 200
ALPHA, N_CONTRASTS = 0.05, 6
TIME_BUDGET_S = 100 * 60          # A6 / extra permutations deferred beyond this elapsed time
MATCH_FRAMES, MATCH_FD, MIN_SUBSET = 10, 0.05, 30
STATS13 = ("mean", "median", "sd", "rms", "iqr", "mad", "p5", "p25", "p75", "p95", "p99", "skewness",
           "excess_kurtosis")
NETWORKS6 = ("visual", "somatomotor", "dorsal_attention", "ventral_attention", "frontoparietal", "default_mode")
TECH_COLS = ("mean_fd", "median_fd", "max_fd", "fd_gt_0p2_percent", "usable_frames", "contaminated_frames",
             "contaminated_percent", "effective_residual_df", "retained_design_condition_number", "mean_dvars",
             "mean_std_dvars", "retained_span_fraction")
CONFIGS = {  # name: (blocks, label)
    "A1": (("tech",), "technical / recording quality"),
    "A2": (("mask",), "spatial-mask negative control"),
    "A3a": (("stats",), "whole-brain intensity statistics"),
    "A3b": (("stats", "hist"), "intensity statistics + histogram"),
    "A4": (("region",), "anatomical regional mean/RMS"),
    "A10a": (("reho",), "4D reference: regional ReHo"),
    "A10b": (("fc6",), "4D reference: six-network seed-FC regional"),
    "A5": (("vox",), "voxel PCA"),
    "A7": (("tech", "stats", "hist"), "technical + nonspatial intensity"),
    "A8": (("tech", "stats", "hist", "region"), "A7 + anatomical"),
    "A9": (("tech", "stats", "hist", "vox"), "A7 + voxel PCA"),
    "A6s1": (("vox_sh1",), "within-region shuffled voxel PCA (seed 1)"),
    "A6s2": (("vox_sh2",), "within-region shuffled voxel PCA (seed 2)"),
    "A6s3": (("vox_sh3",), "within-region shuffled voxel PCA (seed 3)"),
}
ORDER = list(CONFIGS)  # execution priority: A1-A4, A10, A5, A7-A9, then A6 (each incl. cross-site)
CONTRASTS = {"C1": ("A5", "A0"), "C2": ("A4", "A3b"), "C3": ("A5", "A4"), "C4": ("A5", "A6"),
             "C5": ("A8", "A7"), "C6": ("A9", "A7")}
CONFIG = dict(experiment=EXPERIMENT, seed=SEED, Cs=CS, Ks=KS, min_voxels=MIN_VOXELS, min_coverage=MIN_COVERAGE,
              vox_coverage=VOX_COVERAGE, hist_interior_bins=N_BINS_INTERIOR, hist_quantiles=HIST_Q, n_qsum=N_QSUM,
              shuffle_seeds=SHUFFLE_SEEDS, n_boot=N_BOOT, n_perm=N_PERM, alpha=ALPHA, n_contrasts=N_CONTRASTS,
              match_frames=MATCH_FRAMES, match_fd=MATCH_FD, min_subset=MIN_SUBSET, configs={k: list(v[0]) for k, v
              in CONFIGS.items()}, contrasts=CONTRASTS, classifier="L2 logistic regression, lbfgs, max_iter=10000, "
              "tol=1e-6, intercept", tuning="pooled inner-validation paired ranking loss; ties -> smaller k, then "
              "smaller C", permutation="paired-label swap, A4 fixed C=1, refit per outer fold", smoke=SMOKE,
              time_budget_s=TIME_BUDGET_S)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def require(ok, msg):
    if not ok:
        raise RuntimeError("REQUIREMENT FAILED: " + msg)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def atomic_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def atomic_npz(path, **arrays):
    tmp = Path(str(path) + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def softplus(x):
    return np.logaddexp(0.0, x)


# ============================================================================ cohort, folds, audit
def load_cohort():
    roster = pd.read_csv(COHORT, sep="\t")
    folds = pd.read_csv(FOLDS, sep="\t")
    require(len(roster) == 449 and roster.participant_id.is_unique, "449 unique participants")
    require(roster.site.value_counts().to_dict() == {"HBNsiteRU": 266, "HBNsiteCBIC": 183}, "site composition")
    cj = json.loads(COHORTS_JSON.read_text())
    require(sha(FOLDS) == cj["development_449"]["folds"]["file_sha256"], "frozen fold file checksum")
    split = json.loads(SPLIT.read_text())
    res121 = {r["id"] for r in split["reserve"]}
    plan = json.loads(ISC_PLAN.read_text())
    res108 = {p for p, v in plan["subjects"].items() if v.get("eligible") and v.get("group") == "benchmark_reserve"}
    require(len(res121) == 121 and len(res108) == 108, "reserve definitions")
    ids = set(roster.participant_id)
    require(not ids & res121 and not ids & res108, "no reserve participant in cohort")
    roster = roster.sort_values("participant_id").reset_index(drop=True)
    if SMOKE:
        roster = pd.concat([g.head(SMOKE) for _, g in roster.groupby("site")]).sort_values(
            "participant_id").reset_index(drop=True)
    folds = folds[folds.participant_id.isin(roster.participant_id)]
    return roster, folds, plan, len(res121), len(res108)


def build_contexts(roster, folds):
    """Return list of contexts: dict(name, scheme, outer, inner, tr, te) with participant index arrays."""
    pidx = {p: i for i, p in enumerate(roster.participant_id)}
    ctx = []
    for k in range(1, 6):
        f = folds[folds.outer_fold == k]
        te = np.array(sorted(pidx[p] for p in f[f.role_in_outer == "test"].participant_id))
        trd = f[f.role_in_outer == "train"]
        tr = np.array(sorted(pidx[p] for p in trd.participant_id))
        require(len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == len(roster), f"outer fold {k} partition")
        for j in range(1, 5):
            iv = np.array(sorted(pidx[p] for p in trd[trd.inner_validation_fold == j].participant_id))
            it = np.setdiff1d(tr, iv)
            ctx.append(dict(name=f"nested_o{k}_i{j}", scheme="nested", outer=k, inner=j, tr=it, te=iv))
        ctx.append(dict(name=f"nested_o{k}", scheme="nested", outer=k, inner=0, tr=tr, te=te))
    sites = roster.site.to_numpy()
    cs_rows = []
    for src, dst, nm in (("HBNsiteRU", "HBNsiteCBIC", "RU_to_CBIC"), ("HBNsiteCBIC", "HBNsiteRU", "CBIC_to_RU")):
        tr = np.flatnonzero(sites == src)
        te = np.flatnonzero(sites == dst)
        rng = np.random.default_rng(SEED + (1 if src == "HBNsiteRU" else 2))
        perm = rng.permutation(len(tr))
        inner_of = np.empty(len(tr), int)
        inner_of[perm] = np.arange(len(tr)) % 4 + 1
        for j in range(1, 5):
            iv = np.sort(tr[inner_of == j])
            ctx.append(dict(name=f"{nm}_i{j}", scheme=nm, outer=0, inner=j, tr=np.setdiff1d(tr, iv), te=iv))
        ctx.append(dict(name=nm, scheme=nm, outer=0, inner=0, tr=tr, te=te))
        for i, p in enumerate(tr):
            cs_rows.append((roster.participant_id[p], src, nm, "train", int(inner_of[i])))
        for p in te:
            cs_rows.append((roster.participant_id[p], dst, nm, "test", 0))
    return ctx, cs_rows


def qc_tables(roster):
    qc = pd.read_csv(QC, low_memory=False)
    qc = qc[qc.participant_id.isin(roster.participant_id)].set_index("participant_id").loc[roster.participant_id]
    require(len(qc) == len(roster), "QC rows for every participant")
    return qc


def read_records(roster):
    rec = {}
    for p in roster.participant_id:
        d = json.loads((PROD / p / "processing_record.json").read_text())
        require(d["status"] == "COMPLETE" and d["scientific_inclusion"] == "INCLUDE_PAIRED", f"record status {p}")
        rec[p] = d
    return rec


def technical_features(roster, qc, rec):
    """Per-image technical matrix (2n x d) with inventory. Label-encoding fields (paths, run labels) excluded."""
    n = len(roster)
    raw = {}
    for c in TECH_COLS:
        a = np.empty(2 * n)
        a[0::2] = pd.to_numeric(qc[f"rest_{c}"], errors="coerce").to_numpy()
        a[1::2] = pd.to_numeric(qc[f"movie_{c}"], errors="coerce").to_numpy()
        raw[c] = a
    rb = np.empty(2 * n)
    rb[0::2] = [rec[p]["signal_quality"]["rest_reference_bold"] for p in roster.participant_id]
    rb[1::2] = [rec[p]["signal_quality"]["movie_reference_bold"] for p in roster.participant_id]
    raw["reference_bold"] = rb
    # cross-check against production processing records
    rdf = np.empty(2 * n)
    rdf[0::2] = [rec[p]["motion_qc"]["rest"]["residual_df"] for p in roster.participant_id]
    rdf[1::2] = [rec[p]["motion_qc"]["movie"]["residual_df"] for p in roster.participant_id]
    ncont = np.empty(2 * n)
    ncont[0::2] = [rec[p]["motion_qc"]["rest"]["n_contaminated"] for p in roster.participant_id]
    ncont[1::2] = [rec[p]["motion_qc"]["movie"]["n_contaminated"] for p in roster.participant_id]
    xcheck = dict(residual_df_match=bool(np.allclose(rdf, raw["effective_residual_df"])),
                  contaminated_match=bool(np.allclose(ncont, raw["contaminated_frames"])))
    inv, keep = [], []
    for c, a in raw.items():
        status, reason = "USED", ""
        if c in ("contaminated_frames", "contaminated_percent"):
            status, reason = "DROPPED_REDUNDANT", "247 - usable_frames (selected window fixed at 247 frames)"
        elif c == "effective_residual_df":
            if np.nanstd(a - raw["usable_frames"]) < 1e-9:
                status, reason = "DROPPED_REDUNDANT", "usable_frames - constant design rank"
            else:
                reason = "retained (design rank varies)"
        inv.append(dict(feature=c, source="fmri_motion_qc_stage2_v01.csv" if c != "reference_bold" else
                        "processing_record.json signal_quality", status=status, reason=reason,
                        missing=int(np.isnan(a).sum()), rest_median=float(np.nanmedian(a[0::2])),
                        movie_median=float(np.nanmedian(a[1::2]))))
        if status == "USED":
            keep.append(c)
    for c, why in (("rest/movie_confounds_path, run_label", "EXCLUDED_LABEL_ENCODING"),
                   ("retained_design_rank", "EXCLUDED_NEAR_CONSTANT (31 for all but isolated cases)"),
                   ("scanner/protocol, acquisition time, scan order", "UNAVAILABLE in available metadata"),
                   ("age, sex, site", "CONTEXT_ONLY (participant-invariant; stratification, not features)")):
        inv.append(dict(feature=c, source="", status=why, reason="", missing=np.nan, rest_median=np.nan,
                        movie_median=np.nan))
    return np.column_stack([raw[c] for c in keep]), keep, pd.DataFrame(inv), raw, xcheck


def acquisition_audit(roster, qc, raw, policy):
    sel = policy["selected_window"]
    n = len(roster)
    rows = []

    def add(field, rest, movie, availability, note=""):
        rows.append(dict(field=field, rest=rest, movie=movie, availability=availability, note=note))
    add("repetition_time_s", sel["tr_seconds"], sel["tr_seconds"], "frozen policy v02", "identical")
    add("nominal_window_frames", sel["expected_frames"], sel["expected_frames"], "frozen policy v02",
        f"indices {sel['start_index_inclusive']}–{sel['stop_index_exclusive'] - 1}; equal nominal duration")
    add("nominal_duration_s", sel["duration_seconds"], sel["duration_seconds"], "frozen policy v02", "")
    for c in ("confound_rows", "selected_frames"):
        r = pd.to_numeric(qc[f"rest_{c}"], errors="coerce").dropna().value_counts().to_dict()
        m = pd.to_numeric(qc[f"movie_{c}"], errors="coerce").dropna().value_counts().to_dict()
        add("original_volumes" if c == "confound_rows" else c, json.dumps({int(k): int(v) for k, v in r.items()}),
            json.dumps({int(k): int(v) for k, v in m.items()}), "QC table", "value: participant count")
    for c in ("usable_frames", "contaminated_frames", "contaminated_percent", "mean_fd", "median_fd", "max_fd",
              "fd_gt_0p2_percent", "effective_residual_df", "retained_design_condition_number", "mean_dvars",
              "mean_std_dvars", "retained_span_fraction"):
        a = raw[c]
        f = lambda v: f"median {np.nanmedian(v):.4g} [IQR {np.nanpercentile(v, 25):.4g}–{np.nanpercentile(v, 75):.4g}]"
        add(c, f(a[0::2]), f(a[1::2]), "QC table", "")
    rk_r = pd.to_numeric(qc["rest_retained_design_rank"], errors="coerce").dropna().value_counts().to_dict()
    rk_m = pd.to_numeric(qc["movie_retained_design_rank"], errors="coerce").dropna().value_counts().to_dict()
    add("retained_design_rank", json.dumps({int(k): int(v) for k, v in rk_r.items()}),
        json.dumps({int(k): int(v) for k, v in rk_m.items()}), "QC table", "")
    ses_r = qc["rest_confounds_path"].str.extract(r"_(ses-[^_]+)_")[0].value_counts().to_dict()
    ses_m = qc["movie_confounds_path"].str.extract(r"_(ses-[^_]+)_")[0].value_counts().to_dict()
    add("session", json.dumps(ses_r), json.dumps(ses_m), "confound file names (audit only, not a feature)",
        "same session label for both conditions")
    run_r = qc["rest_confounds_path"].str.extract(r"_(run-\d+)_")[0].fillna("none").value_counts().to_dict()
    add("rest_run_selected", json.dumps(run_r), "single movieTP run", "confound file names (audit only)", "")
    add("imaging_site", json.dumps(roster.site.value_counts().to_dict()), "same", "cohort roster",
        "participant-invariant; both conditions acquired at the same site")
    for fld in ("scanner_model / acquisition protocol", "acquisition_group", "scan_order / acquisition time"):
        add(fld, "UNAVAILABLE", "UNAVAILABLE", "not present",
            "fMRIPrep derivatives lack BIDS acquisition sidecars; no acquisition timestamps in available metadata")
    add("scan_order_confounding", "UNRESOLVED", "UNRESOLVED", "not assessable",
        "If HBN protocol order is fixed, condition and scan order are inseparable here; cannot be excluded")
    return pd.DataFrame(rows)


# ============================================================================ image loading
_W = {}


def w_init(region_idx, region_sizes, ref_affine):
    _W.update(region_idx=region_idx, sizes=region_sizes, affine=ref_affine)
    import nibabel  # noqa: F401


def load_nii(path):
    import nibabel as nib
    b = path.read_bytes()
    img = nib.Nifti1Image.from_bytes(gzip.decompress(b))
    return img, hashlib.sha256(b).hexdigest()


def stats13(v):
    from scipy import stats as st
    if v.size == 0:
        return np.full(13, np.nan)
    v = v.astype(np.float64)
    q = np.percentile(v, [5, 25, 50, 75, 95, 99])
    sd = v.std()
    sk = st.skew(v) if sd > 0 else np.nan
    ku = st.kurtosis(v, fisher=True) if sd > 0 else np.nan
    return np.array([v.mean(), q[2], sd, np.sqrt((v ** 2).mean()), q[3] - q[1], np.median(np.abs(v - q[2])),
                     q[0], q[1], q[3], q[4], q[5], sk, ku])


def w_load(args):
    pid, out_sha = args
    try:
        flags = {}
        mimg, msha = load_nii(PROD / pid / "shared_mask.nii.gz")
        mask = np.asarray(mimg.dataobj).reshape(-1, order="F") > 0
        idx = np.flatnonzero(mask).astype(np.int32)
        res = dict(pid=pid, idx=idx, flags=flags)
        flags["sha_mask"] = msha == out_sha["shared_mask.nii.gz"]
        flags["geometry"] = (mimg.shape == SHAPE and np.allclose(mimg.affine, _W["affine"], atol=1e-4)
                             and np.allclose(mimg.header.get_zooms()[:3], SPACING))
        n_valid = idx.size
        ijk = np.array(np.unravel_index(idx, SHAPE, order="F"))
        bbox = ijk.max(1) - ijk.min(1) + 1
        reg_n = np.array([np.count_nonzero(mask[r]) for r in _W["region_idx"]])
        res["mask_feats"] = np.concatenate([[n_valid], bbox, reg_n / _W["sizes"]])
        res["vol_mm3"] = n_valid * SPACING ** 3
        for c in ("rest", "movie"):
            img, s = load_nii(PROD / pid / f"{c}_sd.nii.gz")
            flags[f"sha_{c}"] = s == out_sha[f"{c}_sd.nii.gz"]
            flags["geometry"] &= img.shape == SHAPE and np.allclose(img.affine, mimg.affine)
            vol = np.asarray(img.dataobj, dtype=np.float32).reshape(-1, order="F")
            v = vol[idx]
            flags[f"{c}_finite_positive"] = bool(np.all(np.isfinite(v)) and np.all(v > 0))
            flags[f"{c}_zero_outside"] = bool(np.all(vol[~mask] == 0))
            res[c] = v
            res[f"{c}_sorted"] = np.sort(v)
            res[f"{c}_stats"] = stats13(v)
            res[f"{c}_qsum"] = np.quantile(v, (np.arange(N_QSUM) + 0.5) / N_QSUM).astype(np.float32)
            reg = np.full(126, np.nan)
            for r, ri in enumerate(_W["region_idx"]):
                rv = vol[ri][mask[ri]]
                if rv.size >= MIN_VOXELS and rv.size >= MIN_COVERAGE * _W["sizes"][r]:
                    reg[r] = rv.mean()
                    reg[63 + r] = np.sqrt((rv.astype(np.float64) ** 2).mean())
            res[f"{c}_region"] = reg
        return res
    except Exception:
        return dict(pid=pid, error=traceback.format_exc())


def load_images(roster, rec, atlas, labels, affine, workers):
    region_idx = [np.flatnonzero(atlas[r]) for r in range(63)]
    sizes = atlas.sum(1).astype(float)
    args = [(p, rec[p]["output_sha256"]) for p in roster.participant_id]
    with mp.get_context("spawn").Pool(workers, initializer=w_init, initargs=(region_idx, sizes, affine)) as pool:
        out = pool.map(w_load, args, chunksize=4)
    errs = [o for o in out if "error" in o]
    require(not errs, "image loading failed: " + (errs[0]["error"] if errs else ""))
    return out


# ============================================================================ features
def assemble(out, roster):
    n = len(roster)
    union = np.unique(np.concatenate([o["idx"] for o in out]))
    X = np.full((2 * n, union.size), np.nan, np.float32)
    feats = dict(stats=np.empty((2 * n, 13)), region=np.empty((2 * n, 126)), mask=np.empty((2 * n, 67)))
    qsum = np.empty((2 * n, N_QSUM), np.float32)
    sorted_vals, flags = [None] * (2 * n), []
    for i, o in enumerate(out):
        require(o["pid"] == roster.participant_id[i], "image order")
        pos = np.searchsorted(union, o["idx"])
        for c, r in (("rest", 2 * i), ("movie", 2 * i + 1)):
            X[r, pos] = o[c]
            feats["stats"][r] = o[f"{c}_stats"]
            feats["region"][r] = o[f"{c}_region"]
            feats["mask"][r] = o["mask_feats"]
            qsum[r] = o[f"{c}_qsum"]
            sorted_vals[r] = o[f"{c}_sorted"]
        flags.append(dict(participant_id=o["pid"], **o["flags"]))
    return union, X, feats, qsum, sorted_vals, pd.DataFrame(flags)


def conn_features(roster, labels):
    df = pd.read_csv(CONN / "anatomical_features.tsv", sep="\t",
                     usecols=["participant_id", "representation", "condition", "region", "valid_voxels",
                              "original_voxels", "coverage", "mean", "rms"])
    df = df[df.participant_id.isin(roster.participant_id) & df.representation.isin(("reho",) + NETWORKS6)
            & df.condition.isin(("rest", "movie"))]  # exclude derived movie_minus_rest / absolute rows
    cnt = df.groupby(["participant_id", "representation", "condition"]).size()
    require(cnt.eq(63).all() and len(cnt) == len(roster) * 7 * 2, "one row per participant/representation/condition/region")
    ok = (df.valid_voxels >= MIN_VOXELS) & (df.valid_voxels >= MIN_COVERAGE * df.original_voxels)
    df.loc[~ok, ["mean", "rms"]] = np.nan
    n = len(roster)
    pidx = {p: i for i, p in enumerate(roster.participant_id)}
    ridx = {r: i for i, r in enumerate(labels)}
    out, cov = {}, {}
    for name, reps in (("reho", ("reho",)), ("fc6", NETWORKS6)):
        M = np.full((2 * n, 126 * len(reps)), np.nan)
        present = np.zeros(2 * n, bool)
        for k, rep in enumerate(reps):
            d = df[df.representation == rep]
            rows = d.participant_id.map(pidx).to_numpy() * 2 + (d.condition == "movie").to_numpy()
            cols = d.region.map(ridx).to_numpy()
            require(not np.isnan(cols.astype(float)).any(), f"{rep} region labels match atlas order")
            cols = cols.astype(int)
            M[rows, 126 * k + cols] = d["mean"].to_numpy()
            M[rows, 126 * k + 63 + cols] = d["rms"].to_numpy()
            present[rows] = True
        out[name] = M
        cov[name] = dict(images_present=int(present.sum()), finite_fraction=float(np.isfinite(M).mean()))
    return out, cov


def hist_features(sorted_vals, qsum, tr_rows, rows):
    """Training-derived equal-probability edges (pooled per-image order statistics), applied unchanged."""
    pooled = qsum[tr_rows].ravel()
    edges = np.quantile(pooled, np.linspace(HIST_Q[0], HIST_Q[1], N_BINS_INTERIOR + 1))
    H = np.empty((len(rows), N_BINS_INTERIOR + 2))
    for k, r in enumerate(rows):
        s = sorted_vals[r]
        c = np.searchsorted(s, edges, side="left")
        H[k] = np.diff(np.concatenate([[0], c, [s.size]])) / s.size
    return H, edges


# ============================================================================ voxel PCA
def strata_for(union, atlas):
    lab = np.full(atlas.shape[1], 63, np.int16)
    for r in range(62, -1, -1):  # lower region index wins overlaps
        lab[atlas[r]] = r
    return lab[union]


def shuffle_rows(Xs, part_rows, strata, seed, pids):
    """In-place participant-specific within-stratum permutation, identical for both conditions of a participant.
    Permutes only among positions valid for that participant within the analysed support Xs columns."""
    for p, (ra, rb) in zip(pids, part_rows):
        va = ~np.isnan(Xs[ra])
        idx = np.flatnonzero(va)
        rng = np.random.default_rng([SEED, seed, int(p)])
        st = strata[idx].astype(np.float64)
        a = np.argsort(st, kind="stable")
        b = np.argsort(st + rng.random(idx.size) * 0.5, kind="stable")
        tgt, src = idx[a], idx[b]
        for r in (ra, rb):
            Xs[r, tgt] = Xs[r, src].copy()


def voxel_pca(X, VP, ctx, rows_tr, rows_te, strata, shuffle_seed, kmax, verify=False):
    sup = VP[ctx["tr"]].mean(0) >= VOX_COVERAGE
    S = np.flatnonzero(sup)
    Xtr = X[np.ix_(rows_tr, S)]
    Xte = X[np.ix_(rows_te, S)]
    info = dict(support_voxels=int(S.size))
    if shuffle_seed is not None:
        shuffle_rows(Xtr, [(2 * k, 2 * k + 1) for k in range(len(ctx["tr"]))], strata[S], shuffle_seed, ctx["tr"])
        shuffle_rows(Xte, [(2 * k, 2 * k + 1) for k in range(len(ctx["te"]))], strata[S], shuffle_seed, ctx["te"])
    info["train_missing_fraction"] = float(np.isnan(Xtr).mean())
    info["test_missing_fraction"] = float(np.isnan(Xte).mean())
    mu = np.nanmean(Xtr, axis=0)
    mu = np.where(np.isnan(mu), 0, mu).astype(np.float32)
    Xtr -= mu
    Xte -= mu
    np.nan_to_num(Xtr, copy=False)
    np.nan_to_num(Xte, copy=False)
    G = (Xtr @ Xtr.T).astype(np.float64)
    if verify:
        G64 = np.zeros_like(G)
        for j in range(0, Xtr.shape[1], 20000):
            B = Xtr[:, j:j + 20000].astype(np.float64)
            G64 += B @ B.T
        info["gram_f32_vs_f64_max_rel"] = float(np.abs(G - G64).max() / np.abs(G64).max())
    w, U = np.linalg.eigh(G)
    k = min(kmax, int((w > 1e-9 * w.max()).sum()))
    w, U = w[::-1][:k], U[:, ::-1][:, :k]
    sgn = np.sign(U[np.abs(U).argmax(0), np.arange(k)])
    U *= sgn
    V = (Xtr.T @ (U / np.sqrt(w)).astype(np.float32))
    Str = U * np.sqrt(w)
    Ste = (Xte @ V).astype(np.float64)
    if verify:
        rec = (Xtr @ V).astype(np.float64)
        info["score_reconstruction_max_rel"] = float(np.abs(rec - Str).max() / np.abs(Str).max())
        info["component_orthonormality_max_dev"] = float(np.abs(V.T.astype(np.float64) @ V - np.eye(k)).max())
    info["explained_variance_ratio"] = (w / np.trace(G)).tolist()
    info["components"] = k
    return Str, Ste, info


# ============================================================================ classifier
def fit_lr(Ztr, ytr, C):
    from sklearn.linear_model import LogisticRegression
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        m = LogisticRegression(C=C, solver="lbfgs", max_iter=10000, tol=1e-6)
        m.fit(Ztr, ytr)
    conv = not any("converge" in str(x.message).lower() for x in wl)
    return m, conv


def prep_tab(Ttr, Tte):
    med = np.nanmedian(np.where(np.isfinite(Ttr), Ttr, np.nan), axis=0) if Ttr.shape[1] else np.zeros(0)
    allnan = np.isnan(med)
    med = np.where(allnan, 0, med)
    Ttr = np.where(np.isfinite(Ttr), Ttr, med)
    Tte = np.where(np.isfinite(Tte), Tte, med)
    mu, sd = Ttr.mean(0), Ttr.std(0)
    keep = sd > 1e-12
    return (Ttr[:, keep] - mu[keep]) / sd[keep], (Tte[:, keep] - mu[keep]) / sd[keep], int((~keep).sum())


def std_scores(Str, Ste):
    mu, sd = Str.mean(0), Str.std(0)
    sd = np.where(sd > 1e-12, sd, 1)
    return (Str - mu) / sd, (Ste - mu) / sd


def ranking_loss(logit_te):
    return softplus(-(logit_te[1::2] - logit_te[0::2]))


class Engine:
    def __init__(self, n, tab, sorted_vals, qsum, X, VP, strata, ctxs, ckdir):
        self.n, self.tab, self.sorted_vals, self.qsum = n, tab, sorted_vals, qsum
        self.X, self.VP, self.strata, self.ctxs, self.ckdir = X, VP, strata, ctxs, ckdir
        self.pca = {}
        self.pca_info = []
        self.nonconv = 0
        self.fits = 0
        self.y = np.tile([0, 1], n)
        self.hist_info = {}

    def rows(self, p):
        return np.column_stack([2 * p, 2 * p + 1]).ravel()

    def pca_scores(self, rep, ctx):
        key = (rep, ctx["name"])
        if key not in self.pca:
            seed = None if rep == "vox" else SHUFFLE_SEEDS[int(rep[-1]) - 1]
            kmax = min(max(KS), 2 * len(ctx["tr"]) - 2)
            verify = ctx["name"] in ("nested_o1",)
            Str, Ste, info = voxel_pca(self.X, self.VP, ctx, self.rows(ctx["tr"]), self.rows(ctx["te"]),
                                       self.strata, seed, kmax, verify)
            self.pca[key] = (Str, Ste)
            info.update(representation=rep, context=ctx["name"])
            self.pca_info.append(info)
        return self.pca[key]

    def evaluate(self, cfg, ctx):
        """All grid points on one context -> {(k, C): test logits}."""
        blocks = CONFIGS[cfg][0]
        rtr, rte = self.rows(ctx["tr"]), self.rows(ctx["te"])
        tabs_tr, tabs_te = [], []
        for b in blocks:
            if b.startswith("vox"):
                continue
            if b == "hist":
                key = ctx["name"]
                if key not in self.hist_info:
                    Htr, edges = hist_features(self.sorted_vals, self.qsum, rtr, rtr)
                    Hte, _ = hist_features(self.sorted_vals, self.qsum, rtr, rte)
                    self.hist_info[key] = (Htr, Hte, edges)
                Htr, Hte, _ = self.hist_info[key]
                tabs_tr.append(Htr)
                tabs_te.append(Hte)
            else:
                tabs_tr.append(self.tab[b][rtr])
                tabs_te.append(self.tab[b][rte])
        Ztr = Zte = None
        if tabs_tr:
            Ztr, Zte, _ = prep_tab(np.hstack(tabs_tr), np.hstack(tabs_te))
        vox = [b for b in blocks if b.startswith("vox")]
        grid = {}
        if vox:
            Str, Ste = self.pca_scores(vox[0], ctx)
            Str, Ste = std_scores(Str, Ste)
            for k in KS:
                kk = min(k, Str.shape[1])
                Atr = Str[:, :kk] if Ztr is None else np.hstack([Ztr, Str[:, :kk]])
                Ate = Ste[:, :kk] if Zte is None else np.hstack([Zte, Ste[:, :kk]])
                for C in CS:
                    m, conv = fit_lr(Atr, self.y[rtr], C)
                    self.fits += 1
                    self.nonconv += not conv
                    grid[(k, C)] = m.decision_function(Ate)
        else:
            for C in CS:
                m, conv = fit_lr(Ztr, self.y[rtr], C)
                self.fits += 1
                self.nonconv += not conv
                grid[(0, C)] = m.decision_function(Zte)
        return grid

    def run_config(self, cfg):
        logit = np.full(2 * self.n, np.nan)
        cross = {}
        sel_rows = []
        fold_of = np.zeros(self.n, int)
        for scheme in ("nested", "RU_to_CBIC", "CBIC_to_RU"):
            outers = sorted({c["outer"] for c in self.ctxs if c["scheme"] == scheme})
            for o in outers:
                group = [c for c in self.ctxs if c["scheme"] == scheme and c["outer"] == o]
                inner = [c for c in group if c["inner"] > 0]
                outer = [c for c in group if c["inner"] == 0][0]
                acc = {}
                for c in inner:
                    g = self.evaluate(cfg, c)
                    for key, lg in g.items():
                        acc.setdefault(key, []).append(ranking_loss(lg))
                losses = {key: float(np.concatenate(v).mean()) for key, v in acc.items()}
                best = min(losses, key=lambda kc: (round(losses[kc], 10), kc[0], kc[1]))
                g = self.evaluate(cfg, outer)
                lg = g[best]
                rte = self.rows(outer["te"])
                if scheme == "nested":
                    require(np.isnan(logit[rte]).all(), "single outer prediction per image")
                    logit[rte] = lg
                    fold_of[outer["te"]] = o
                else:
                    cross[scheme] = (outer["te"].copy(), lg)
                sel_rows.append(dict(config=cfg, scheme=scheme, outer_fold=o, pca_components=best[0] or "",
                                     C=best[1], inner_ranking_loss=losses[best],
                                     n_grid=len(losses), n_train=len(outer["tr"]), n_test=len(outer["te"])))
                # release per-context PCA caches for contexts no longer needed by later configs using same rep
        require(np.isfinite(logit).all(), f"{cfg}: every participant-condition has one outer prediction")
        return dict(logit=logit, fold=fold_of, cross=cross, selected=sel_rows)


# ============================================================================ metrics
def image_metrics(y, z):
    from sklearn.metrics import roc_auc_score, average_precision_score
    p = 1 / (1 + np.exp(-z))
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    ll = np.where(y == 1, softplus(-z), softplus(z)).mean()
    return dict(balanced_accuracy=(sens + spec) / 2, accuracy=(tp + tn) / len(y), auroc=roc_auc_score(y, z),
                auprc=average_precision_score(y, z), sensitivity=sens, specificity=spec,
                f1=2 * prec * sens / max(prec + sens, 1e-12), log_loss=float(ll), brier=float(((p - y) ** 2).mean()),
                tp=tp, tn=tn, fp=fp, fn=fn)


def paired_metrics(z):
    m = z[1::2] - z[0::2]
    corr = (m > 0) + 0.5 * (m == 0)
    return dict(paired_ordering_accuracy=float(corr.mean()), ranking_loss=float(softplus(-m).mean()),
                median_margin=float(np.median(m)), margin_q25=float(np.percentile(m, 25)),
                margin_q75=float(np.percentile(m, 75)), positive_margin_fraction=float((m > 0).mean()),
                tied_pairs=int((m == 0).sum()), n_participants=int(m.size))


def boot_counts(groups, B, seed):
    """Site-stratified participant bootstrap: returns (B x n) int counts."""
    rng = np.random.default_rng(seed)
    n = len(groups)
    Cm = np.zeros((B, n), np.int32)
    for g in np.unique(groups):
        ix = np.flatnonzero(groups == g)
        draws = rng.integers(0, ix.size, size=(B, ix.size))
        for b in range(B):
            np.add.at(Cm[b], ix[draws[b]], 1)
    return Cm


def boot_stats(z, Cm):
    m, r = z[1::2], z[0::2]
    margin = m - r
    corr = (margin > 0) + 0.5 * (margin == 0)
    S = Cm.sum(1).astype(float)
    acc = Cm @ corr / S
    rl = Cm @ softplus(-margin) / S
    o = np.argsort(r, kind="stable")
    rs = r[o]
    lo = np.searchsorted(rs, m, "left")
    hi = np.searchsorted(rs, m, "right")
    cs = np.concatenate([np.zeros((Cm.shape[0], 1)), np.cumsum(Cm[:, o], 1)], 1)
    auc = (Cm * (cs[:, lo] + 0.5 * (cs[:, hi] - cs[:, lo]))).sum(1) / S ** 2
    return dict(paired_ordering_accuracy=acc, ranking_loss=rl, auroc=auc)


def ci(a, alpha=ALPHA):
    return float(np.percentile(a, 100 * alpha / 2)), float(np.percentile(a, 100 * (1 - alpha / 2)))


# ============================================================================ synthetic tests
def synthetic_tests():
    res = []

    def chk(name, ok, detail=""):
        res.append(dict(check=f"synthetic:{name}", status="PASS" if ok else "FAIL", detail=detail))
    z = np.array([0., 1., 2., 2., 3., 1.])
    pm = paired_metrics(z)
    chk("paired_ordering_ties", abs(pm["paired_ordering_accuracy"] - 0.5) < 1e-12, "pairs: win, tie, loss")
    chk("ranking_loss_stable", np.isfinite(softplus(-np.array([1e4, -1e4]))).all()
        and abs(softplus(np.array([0.]))[0] - np.log(2)) < 1e-12)
    # shuffle preserves within-stratum distribution, participant-specific, condition-consistent
    rng = np.random.default_rng(0)
    Xs = rng.random((4, 200)).astype(np.float32)
    Xs[:2, rng.random(200) < .1] = np.nan
    Xs[2:, rng.random(200) < .1] = np.nan
    Xs[1] = np.where(np.isnan(Xs[0]), np.nan, Xs[1])
    Xs[3] = np.where(np.isnan(Xs[2]), np.nan, Xs[3])
    strata = np.repeat(np.arange(5), 40).astype(np.int16)
    orig = Xs.copy()
    shuffle_rows(Xs, [(0, 1), (2, 3)], strata, 11, [0, 1])
    pres = all(np.array_equal(np.sort(orig[r][strata == s][~np.isnan(orig[r][strata == s])]),
                              np.sort(Xs[r][strata == s][~np.isnan(Xs[r][strata == s])]))
               for r in range(4) for s in range(5))
    chk("shuffle_preserves_stratum_distributions", pres)
    chk("shuffle_preserves_mask", np.array_equal(np.isnan(orig), np.isnan(Xs)))
    # condition-consistent: same permutation for both rows -> mapping of value identity
    tag = orig.copy(); tag[0] = np.arange(200); tag[1] = np.arange(200) + 1000
    tag[0, np.isnan(orig[0])] = np.nan; tag[1, np.isnan(orig[1])] = np.nan
    t2 = tag.copy(); shuffle_rows(t2, [(0, 1)], strata, 11, [0])
    ok = np.allclose(t2[1][~np.isnan(t2[1])] - 1000, t2[0][~np.isnan(t2[0])])
    chk("shuffle_condition_consistent", ok)
    t3 = tag.copy(); shuffle_rows(t3, [(0, 1)], strata, 11, [1])
    chk("shuffle_participant_specific", not np.array_equal(t2[0], t3[0]))
    chk("shuffle_changes_order", not np.array_equal(t2[0], tag[0]))
    # bootstrap alignment: identical counts across configs, weighted AUROC equals sklearn at unit weights
    from sklearn.metrics import roc_auc_score
    zz = rng.normal(size=40)
    bs = boot_stats(zz, np.ones((1, 20), np.int32))
    chk("weighted_auroc_matches_sklearn", abs(bs["auroc"][0] - roc_auc_score(np.tile([0, 1], 20), zz)) < 1e-12)
    Cm = boot_counts(np.array([0] * 12 + [1] * 8), 50, 1)
    chk("bootstrap_site_stratified", (Cm[:, :12].sum(1) == 12).all() and (Cm[:, 12:].sum(1) == 8).all())
    # permutation swap keeps one label of each class per participant
    flip = np.random.default_rng(3).random(30) < .5
    yp = np.tile([0, 1], 30) ^ np.repeat(flip, 2)
    chk("paired_label_swap", (yp.reshape(-1, 2).sum(1) == 1).all())
    # training-only histogram edges
    sv = [np.sort(rng.random(100)) for _ in range(6)]
    qs = np.array([np.quantile(s, (np.arange(N_QSUM) + .5) / N_QSUM) for s in sv], np.float32)
    H, e1 = hist_features(sv, qs, [0, 1, 2, 3], [4, 5])
    sv2 = list(sv); sv2[5] = np.sort(rng.random(100) * 50); qs2 = qs.copy(); qs2[5] = np.quantile(sv2[5], .5)
    _, e2 = hist_features(sv2, qs2, [0, 1, 2, 3], [4, 5])
    chk("histogram_edges_training_only", np.array_equal(e1, e2))
    chk("histogram_normalized", np.allclose(H.sum(1), 1))
    # PCA training-only: perturbing test images leaves train scores/support unchanged
    Xv = rng.random((12, 300)).astype(np.float32); Xv[:, :10] = np.nan
    VP = ~np.isnan(Xv[0::2])
    ctx = dict(tr=np.arange(4), te=np.array([4, 5]), name="t")
    rtr = np.arange(8); rte = np.arange(8, 12)
    S1, T1, i1 = voxel_pca(Xv, VP, ctx, rtr, rte, np.zeros(300, np.int16), None, 4)
    Xv2 = Xv.copy(); Xv2[8:] = rng.random((4, 300)) * 9
    VP2 = VP.copy(); VP2[4:] = True
    S2, T2, i2 = voxel_pca(Xv2, VP2, ctx, rtr, rte, np.zeros(300, np.int16), None, 4)
    chk("pca_support_training_only", np.allclose(S1, S2) and i1["support_voxels"] == i2["support_voxels"])
    # deterministic selection tie-break
    losses = {(16, 1.0): .5, (8, 1.0): .5, (8, .1): .5}
    chk("tie_break_lower_complexity", min(losses, key=lambda kc: (round(losses[kc], 10), kc[0], kc[1])) == (8, .1))
    # LR convergence on standardized synthetic data
    Zs = rng.normal(size=(100, 5)); ys = (Zs[:, 0] > 0).astype(int)
    _, conv = fit_lr(Zs, ys, 10.0)
    chk("classifier_converges", conv)
    return res


# ============================================================================ main
def figure_all(dest, perf, contrasts, crossm, oof, cfgs_done, roster, techdiff, matched, perm, obs_perm, fig6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = dest / "figures"
    fd.mkdir(exist_ok=True)
    order = [c for c in ["A1", "A2", "A3a", "A3b", "A4", "A5", "A6s1", "A6s2", "A6s3", "A7", "A8", "A9", "A10a",
                         "A10b"] if c in cfgs_done]
    P = perf.set_index("config")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, m in zip(ax, ("paired_ordering_accuracy", "auroc")):
        v = P.loc[order, m]; lo = P.loc[order, f"{m}_ci_low"]; hi = P.loc[order, f"{m}_ci_high"]
        a.errorbar(range(len(order)), v, yerr=[v - lo, hi - v], fmt="o", color="#2a6f97", capsize=3)
        a.axhline(0.5, color="grey", ls="--", lw=1)
        a.set_xticks(range(len(order))); a.set_xticklabels(order, rotation=45)
        a.set_ylabel(m.replace("_", " ")); a.set_ylim(0.3, 1.02)
    fig.suptitle("Figure 1. Rest vs Movie discrimination by representation (nested CV, 95% bootstrap CI)")
    fig.tight_layout(); fig.savefig(fd / "fig1_representations.png", dpi=150); plt.close(fig)

    C = contrasts[contrasts.endpoint == "paired_ordering_accuracy"]
    C = C[C.contrast.isin(["C3", "C4", "C5", "C6"])]
    if len(C):
        fig, a = plt.subplots(figsize=(7, 3.8))
        y = np.arange(len(C))
        a.errorbar(C.difference, y, xerr=[C.difference - C.adj_ci_low, C.adj_ci_high - C.difference], fmt="o",
                   color="#9c2f2f", capsize=3, label="Bonferroni-adjusted")
        a.errorbar(C.difference, y, xerr=[C.difference - C.ci_low, C.ci_high - C.difference], fmt="none",
                   color="black", capsize=5, lw=2, label="nominal 95%")
        a.axvline(0, color="grey", ls="--"); a.axvline(0.03, color="grey", ls=":")
        a.set_yticks(y); a.set_yticklabels([f"{r.contrast}: {r.comparison}" for r in C.itertuples()])
        a.set_xlabel("Δ paired ordering accuracy"); a.legend(fontsize=7)
        a.set_title("Figure 2. Incremental spatial information")
        fig.tight_layout(); fig.savefig(fd / "fig2_incremental.png", dpi=150); plt.close(fig)

    if len(crossm):
        fig, a = plt.subplots(figsize=(10, 4))
        cfs = [c for c in order if c in set(crossm.config)]
        for j, (sch, col) in enumerate((("nested", "#2a6f97"), ("RU_to_CBIC", "#e07a1f"), ("CBIC_to_RU", "#3a7d44"))):
            if sch == "nested":
                v = P.loc[cfs, "paired_ordering_accuracy"].to_numpy()
                lo, hi = P.loc[cfs, "paired_ordering_accuracy_ci_low"], P.loc[cfs, "paired_ordering_accuracy_ci_high"]
            else:
                d = crossm[crossm.scheme == sch].set_index("config").loc[cfs]
                v, lo, hi = d.paired_ordering_accuracy.to_numpy(), d.paired_ordering_accuracy_ci_low, \
                    d.paired_ordering_accuracy_ci_high
            x = np.arange(len(cfs)) + (j - 1) * 0.25
            a.errorbar(x, v, yerr=[v - lo, hi - v], fmt="o", color=col, capsize=2, label=sch)
        a.axhline(0.5, color="grey", ls="--"); a.set_xticks(range(len(cfs))); a.set_xticklabels(cfs, rotation=45)
        a.set_ylabel("paired ordering accuracy"); a.legend(fontsize=8)
        a.set_title("Figure 3. Cross-site generalization")
        fig.tight_layout(); fig.savefig(fd / "fig3_cross_site.png", dpi=150); plt.close(fig)

    sel = [c for c in ("A1", "A3b", "A4", "A5", "A7", "A9", "A10a") if c in oof]
    fig, a = plt.subplots(figsize=(9, 4))
    data = [oof[c][1::2] - oof[c][0::2] for c in sel]
    a.violinplot(data, showmedians=True); a.axhline(0, color="black", lw=1)
    a.set_xticks(range(1, len(sel) + 1)); a.set_xticklabels(sel); a.set_ylabel("Movie − Rest logit margin")
    a.set_title("Figure 4. Paired condition-score margins (out-of-fold)")
    fig.tight_layout(); fig.savefig(fd / "fig4_margins.png", dpi=150); plt.close(fig)

    td = techdiff[techdiff.kind == "paired_difference"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].barh(td.variable, td.median_diff, xerr=[td.median_diff - td.q25, td.q75 - td.median_diff], color="#888")
    ax[0].axvline(0, color="black"); ax[0].set_xlabel("Movie − Rest (median, IQR)")
    ax[0].set_xscale("symlog")
    mq = matched[matched.config.isin(["A1", "A4", "A5", "A7", "A9"])]
    for c, g in mq.groupby("config"):
        ax[1].plot(g.subset, g.paired_ordering_accuracy, "o-", label=c)
    ax[1].axhline(0.5, color="grey", ls="--"); ax[1].legend(fontsize=7); ax[1].tick_params(axis="x", rotation=20)
    ax[1].set_ylabel("paired ordering accuracy")
    fig.suptitle("Figure 5. Technical differences and matched-quality sensitivity")
    fig.tight_layout(); fig.savefig(fd / "fig5_technical.png", dpi=150); plt.close(fig)

    if fig6 is not None:
        fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
        vmax = np.nanpercentile(fig6[0], 99)
        for a, im, t in zip(ax, fig6, ("Rest original", "Rest shuffled (seed 1)", "Movie original",
                                       "Movie shuffled (seed 1)")):
            a.imshow(np.rot90(im), cmap="magma", vmin=0, vmax=vmax); a.set_title(t, fontsize=9); a.axis("off")
        fig.suptitle(f"Figure 6. Within-region spatial shuffle, axial z=45 (first roster participant; "
                     "illustrative participant-valid support)")
        fig.tight_layout(); fig.savefig(fd / "fig6_shuffle.png", dpi=150); plt.close(fig)

    if perm is not None and len(perm):
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for a, m in zip(ax, ("paired_ordering_accuracy", "auroc")):
            a.hist(perm[m], bins=30, color="#bbb"); a.axvline(obs_perm[m], color="#9c2f2f", lw=2, label="observed")
            a.set_xlabel(m.replace("_", " ")); a.legend()
        fig.suptitle(f"Figure 7. Paired-label permutation null (A4, C=1, {len(perm)} refitted permutations)")
        fig.tight_layout(); fig.savefig(fd / "fig7_permutation.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", default=None)
    ap.add_argument("--allow-impl-change", action="store_true",
                    help="resume after report-only code fixes; config checksum must still match")
    a = ap.parse_args()
    job = os.getenv("SLURM_JOB_ID", "local")
    dest = RESULTS / (a.resume or job)
    dest.mkdir(parents=True, exist_ok=True)
    ck = dest / "checkpoint"
    ck.mkdir(exist_ok=True)
    workers = int(os.getenv("SLURM_CPUS_PER_TASK", "1"))
    impl_sha, cfg_sha = sha(HERE), sha_obj(CONFIG)
    state_p = ck / "state.json"
    state = dict(config_sha256=cfg_sha, implementation_sha256=impl_sha, completed=[], jobs=[job])
    if a.resume:
        prev = json.loads(state_p.read_text())
        require(prev["config_sha256"] == cfg_sha, "config checksum unchanged for resume")
        if prev["implementation_sha256"] != impl_sha:
            require(a.allow_impl_change, "implementation checksum changed; pass --allow-impl-change")
            prev.setdefault("implementation_history", []).append(prev["implementation_sha256"])
            prev["implementation_sha256"] = impl_sha
        prev["jobs"].append(job)
        state = prev
        log("RESUME", a.resume, "completed:", state["completed"])
    atomic_json(state_p, state)
    log(f"Stage 5A {EXPERIMENT} job={job} dest={dest} workers={workers} smoke={SMOKE}")
    verif = []

    def V(name, ok, detail=""):
        verif.append(dict(check=name, status="PASS" if ok else "FAIL", detail=str(detail)))
        log(("PASS " if ok else "FAIL ") + name, detail)

    prot_before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns, sha(p)) for p in PROTECTED}
    syn = synthetic_tests()
    verif += syn
    require(all(r["status"] == "PASS" for r in syn), "synthetic tests: " + str([r for r in syn
                                                                                if r["status"] != "PASS"]))
    log("synthetic tests PASS", len(syn))

    roster, folds, plan, n121, n108 = load_cohort()
    n = len(roster)
    V("cohort_449_unique" if not SMOKE else "cohort_smoke_subset", roster.participant_id.is_unique, n)
    V("no_reserve_overlap", True, f"original reserve {n121}, ISC-admitted reserve {n108}: overlap 0")
    ctxs, cs_rows = build_contexts(roster, folds)
    for c in ctxs:
        require(len(np.intersect1d(c["tr"], c["te"])) == 0, "train/test disjoint " + c["name"])
    V("participant_disjoint_contexts", True, f"{len(ctxs)} train/test contexts")
    cs = {c["name"]: c for c in ctxs if c["inner"] == 0 and c["scheme"] != "nested"}
    sites = roster.site.to_numpy()
    V("cross_site_membership", (sites[cs["RU_to_CBIC"]["tr"]] == "HBNsiteRU").all() and
      (sites[cs["RU_to_CBIC"]["te"]] == "HBNsiteCBIC").all() and (sites[cs["CBIC_to_RU"]["tr"]] == "HBNsiteCBIC").all()
      and (sites[cs["CBIC_to_RU"]["te"]] == "HBNsiteRU").all(), "")

    # roster / fold manifest
    roster.to_csv(dest / "participant_roster.tsv", sep="\t", index=False)
    fm = folds.copy()
    fm["scheme"] = "nested_frozen"
    fm = pd.concat([fm, pd.DataFrame(cs_rows, columns=["participant_id", "site", "scheme", "role_in_outer",
                                                       "inner_validation_fold"])], ignore_index=True)
    fm.to_csv(dest / "fold_manifest.tsv", sep="\t", index=False)

    qc = qc_tables(roster)
    rec = read_records(roster)
    policy = json.loads(POLICY.read_text())
    Ttech, tech_names, tech_inv, raw, xcheck = technical_features(roster, qc, rec)
    tech_inv.to_csv(dest / "technical_feature_inventory.tsv", sep="\t", index=False)
    V("qc_vs_processing_record", all(xcheck.values()), xcheck)
    acquisition_audit(roster, qc, raw, policy).to_csv(dest / "acquisition_audit.tsv", sep="\t", index=False)

    # technical paired differences
    tdr = []
    for c in ("mean_fd", "median_fd", "max_fd", "usable_frames", "contaminated_percent", "effective_residual_df",
              "retained_design_condition_number", "mean_dvars", "mean_std_dvars", "reference_bold"):
        d = raw[c][1::2] - raw[c][0::2]
        for s in ("all", "HBNsiteRU", "HBNsiteCBIC"):
            m = np.ones(n, bool) if s == "all" else sites == s
            dd = d[m]
            tdr.append(dict(kind="paired_difference", variable=c, site=s, n=int(m.sum()),
                            median_diff=float(np.nanmedian(dd)), q25=float(np.nanpercentile(dd, 25)),
                            q75=float(np.nanpercentile(dd, 75)), fraction_movie_greater=float((dd > 0).mean()),
                            fraction_equal=float((dd == 0).mean())))

    # atlas
    plan_labels = plan["atlas_labels"]
    atlas = np.load(ATLAS)
    require(atlas.shape == (63, int(np.prod(SHAPE))) and len(plan_labels) == 63, "atlas shape / labels")
    affine = np.array(plan["affine"], dtype=float)
    require(affine.shape == (4, 4), "frozen atlas affine")
    atlas_overlap = int((atlas.sum(0) > 1).sum())

    # ------------------------------------------------------------------ images
    feat_p = ck / "compact_features.npz"
    need_vox = any(c not in state["completed"] for c in ORDER if any(b.startswith("vox") for b in CONFIGS[c][0]))
    log("loading production images", "(voxel matrix needed)" if need_vox else "")
    out = load_images(roster, rec, atlas, plan_labels, affine, workers)
    union, X, feats, qsum, sorted_vals, flags = assemble(out, roster)
    del out
    V("input_sha256_match_processing_records", bool(flags[["sha_mask", "sha_rest", "sha_movie"]].all().all()),
      f"{n} participants x 3 files")
    V("geometry_91x109x91_2mm_affine", bool(flags.geometry.all()), "")
    V("values_finite_positive_in_mask_zero_outside",
      bool(flags[["rest_finite_positive", "movie_finite_positive", "rest_zero_outside",
                  "movie_zero_outside"]].all().all()), "")
    V("observation_count", X.shape[0] == 2 * n, f"{X.shape[0]} images = 2 x {n}")
    VP = ~np.isnan(X[0::2])
    V("shared_mask_pairing", bool(np.array_equal(VP, ~np.isnan(X[1::2]))), "Rest and Movie share mask")
    log(f"voxel store: {X.shape} float32 ({X.nbytes / 2**30:.2f} GiB), union voxels {union.size}")
    strata = strata_for(union, atlas)
    tab = dict(tech=Ttech, mask=feats["mask"], stats=feats["stats"], region=feats["region"])
    V("A2_identical_within_pair", bool(np.array_equal(tab["mask"][0::2], tab["mask"][1::2])), "")
    connf, conn_cov = conn_features(roster, plan_labels)
    tab.update(connf)
    atomic_npz(feat_p, ids=roster.participant_id.to_numpy(), **{k: v for k, v in tab.items()}, qsum=qsum)
    for k, v in tab.items():
        require(v.shape[0] == 2 * n, f"feature block {k} rows")
    # global intensity differences / mask-coverage descriptors
    for nm, a in (("global_mean_psc_sd", feats["stats"][:, 0]), ("global_median_psc_sd", feats["stats"][:, 1])):
        d = a[1::2] - a[0::2]
        tdr.append(dict(kind="paired_difference", variable=nm, site="all", n=n, median_diff=float(np.median(d)),
                        q25=float(np.percentile(d, 25)), q75=float(np.percentile(d, 75)),
                        fraction_movie_greater=float((d > 0).mean()), fraction_equal=float((d == 0).mean())))

    # feature inventory + coverage
    inv = []
    for cfg, (blocks, label) in CONFIGS.items():
        width = 0
        for b in blocks:
            width += {"tech": Ttech.shape[1], "mask": 67, "stats": 13, "hist": N_BINS_INTERIOR + 2, "region": 126,
                      "reho": 126, "fc6": 756}.get(b, 0)
        inv.append(dict(config=cfg, label=label, blocks="+".join(blocks), tabular_features=width,
                        voxel_pca=any(b.startswith("vox") for b in blocks),
                        grid=f"k∈{KS} × C∈{CS}" if any(b.startswith("vox") for b in blocks) else f"C∈{CS}"))
    inv.append(dict(config="A0", label="chance reference", blocks="", tabular_features=0, voxel_pca=False,
                    grid="none (theoretical 0.5)"))
    inv.append(dict(config="A10c", label="regional temporal dynamics", blocks="", tabular_features=0,
                    voxel_pca=False, grid="DEFERRED: features of the regional temporal-dynamics investigation were "
                    "not retained as artifacts; regeneration would require new 4D processing"))
    pd.DataFrame(inv).to_csv(dest / "feature_inventory.tsv", sep="\t", index=False)
    cov = [dict(representation="A2_mask", measure="valid_voxels_median", value=float(np.median(tab["mask"][0::2, 0]))),
           dict(representation="A4_region", measure="eligible_region_fraction",
                value=float(np.isfinite(tab["region"][:, :63]).mean())),
           dict(representation="A4_region", measure="regions_always_eligible",
                value=int(np.isfinite(tab["region"][:, :63]).all(0).sum())),
           dict(representation="A4_region", measure="regions_never_eligible",
                value=int((~np.isfinite(tab["region"][:, :63])).all(0).sum())),
           dict(representation="atlas", measure="overlapping_voxels_resolved_to_lower_index", value=atlas_overlap),
           dict(representation="A6_strata", measure="union_voxels_outside_atlas_fraction",
                value=float((strata == 63).mean())),
           dict(representation="A5_voxels", measure="union_voxels", value=int(union.size))]
    for k, v in conn_cov.items():
        for m, val in v.items():
            cov.append(dict(representation=f"A10_{k}", measure=m, value=val))
    for r, lab in enumerate(plan_labels):
        cov.append(dict(representation="A4_region", measure=f"eligible_fraction:{lab}",
                        value=float(np.isfinite(tab["region"][:, r]).mean())))

    # ------------------------------------------------------------------ models
    eng = Engine(n, tab, sorted_vals, qsum, X, VP, strata, ctxs, ck)
    pca_p = ck / "pca_scores.npz"
    if pca_p.exists():
        with np.load(pca_p, allow_pickle=False) as f:
            for key in f.files:
                rep, nm, part = key.split("|")
                eng.pca.setdefault((rep, nm), [None, None])[0 if part == "tr" else 1] = f[key]
        eng.pca = {k: tuple(v) for k, v in eng.pca.items()}
        log("restored PCA cache entries", len(eng.pca))
    pinfo_p = ck / "pca_info.json"
    if pinfo_p.exists():
        eng.pca_info = json.loads(pinfo_p.read_text())
    deferred = {}
    results = {}
    for cfg in ORDER:
        cp = ck / f"pred_{cfg}.npz"
        if cfg in state["completed"] and cp.exists():
            with np.load(cp, allow_pickle=False) as f:
                results[cfg] = dict(logit=f["logit"], fold=f["fold"],
                                    cross={s: (f[f"{s}_te"], f[f"{s}_logit"]) for s in ("RU_to_CBIC", "CBIC_to_RU")},
                                    selected=json.loads(str(f["selected"])))
            log("restored", cfg)
            continue
        if cfg.startswith("A6") and time.time() - T0 > TIME_BUDGET_S:
            deferred[cfg] = "time budget exceeded before start"
            log("DEFERRED", cfg)
            continue
        t = time.time()
        r = eng.run_config(cfg)
        results[cfg] = r
        atomic_npz(cp, logit=r["logit"], fold=r["fold"], selected=json.dumps(r["selected"]),
                   **{f"{s}_te": r["cross"][s][0] for s in r["cross"]},
                   **{f"{s}_logit": r["cross"][s][1] for s in r["cross"]})
        reps = {k[0] for k in eng.pca}
        atomic_npz(pca_p, **{f"{rep}|{nm}|{p}": arr for (rep, nm), v in eng.pca.items()
                             for p, arr in zip(("tr", "te"), v)})
        atomic_json(pinfo_p, eng.pca_info)
        state["completed"].append(cfg)
        atomic_json(state_p, state)
        pm = paired_metrics(r["logit"])
        log(f"{cfg} done in {time.time() - t:.0f}s: paired acc {pm['paired_ordering_accuracy']:.4f}, "
            f"ranking loss {pm['ranking_loss']:.4f}; fits={eng.fits} nonconverged={eng.nonconv}; "
            f"maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GiB")

    # ------------------------------------------------------------------ permutation null (A4, C=1)
    perm_p = ck / "permutation.npz"
    y = np.tile([0, 1], n)
    outer_ctx = [c for c in ctxs if c["scheme"] == "nested" and c["inner"] == 0]
    prepped = []
    for c in outer_ctx:
        rtr, rte = eng.rows(c["tr"]), eng.rows(c["te"])
        Ztr, Zte, _ = prep_tab(tab["region"][rtr], tab["region"][rte])
        prepped.append((rtr, rte, Ztr, Zte))

    def fixed_a4(yv):
        z = np.full(2 * n, np.nan)
        for rtr, rte, Ztr, Zte in prepped:
            m, conv = fit_lr(Ztr, yv[rtr], 1.0)
            z[rte] = m.decision_function(Zte)
        return z

    def perm_stat(yv, z):
        from sklearn.metrics import roc_auc_score
        zm = np.where(yv[1::2] == 1, z[1::2], z[0::2])  # score of the image labelled Movie under yv
        zr = np.where(yv[1::2] == 1, z[0::2], z[1::2])
        mm = zm - zr
        return dict(paired_ordering_accuracy=float(((mm > 0) + 0.5 * (mm == 0)).mean()),
                    auroc=float(roc_auc_score(yv, z)))
    z_obs = fixed_a4(y)
    obs_perm = perm_stat(y, z_obs)
    done_perm = []
    if perm_p.exists():
        with np.load(perm_p) as f:
            done_perm = list(zip(f["acc"], f["auc"]))
    rngp = np.random.default_rng(SEED + 99)
    flips = rngp.random((N_PERM, n)) < 0.5
    for b in range(len(done_perm), N_PERM):
        if b >= 100 and time.time() - T0 > TIME_BUDGET_S + 10 * 60:
            deferred["permutations_beyond_%d" % b] = "time budget"
            break
        yb = y ^ np.repeat(flips[b], 2)
        require((yb.reshape(-1, 2).sum(1) == 1).all(), "paired swap")
        s = perm_stat(yb, fixed_a4(yb))
        done_perm.append((s["paired_ordering_accuracy"], s["auroc"]))
        if (b + 1) % 25 == 0:
            atomic_npz(perm_p, acc=np.array([d[0] for d in done_perm]), auc=np.array([d[1] for d in done_perm]))
    perm = pd.DataFrame(done_perm, columns=["paired_ordering_accuracy", "auroc"])
    atomic_npz(perm_p, acc=perm.paired_ordering_accuracy.to_numpy(), auc=perm.auroc.to_numpy())
    B = len(perm)
    prow = []
    for m in ("paired_ordering_accuracy", "auroc"):
        prow.append(dict(statistic=m, observed=obs_perm[m], n_permutations=B,
                         null_mean=perm[m].mean(), null_sd=perm[m].std(), null_q95=perm[m].quantile(.95),
                         null_max=perm[m].max(), n_null_ge_observed=int((perm[m] >= obs_perm[m]).sum()),
                         p_value=(1 + int((perm[m] >= obs_perm[m]).sum())) / (B + 1), p_resolution=1 / (B + 1),
                         pipeline="A4 regional mean/RMS, train-median imputation, train standardization, "
                                  "L2 logistic C=1, frozen outer folds, refit per permutation"))
    pd.DataFrame(prow).to_csv(dest / "permutation_null.tsv", sep="\t", index=False)
    V("permutation_null_recomputed", abs(prow[0]["p_value"] - (1 + (perm.paired_ordering_accuracy >=
                                                                  obs_perm["paired_ordering_accuracy"]).sum())
                                         / (B + 1)) < 1e-12, f"B={B}")

    # ------------------------------------------------------------------ metrics, bootstrap, contrasts
    done = [c for c in ORDER if c in results]
    oof = {c: results[c]["logit"] for c in done}
    Cm = boot_counts(sites, N_BOOT, SEED + 7)
    bs = {c: boot_stats(oof[c], Cm) for c in done}
    perf, ofm, ssm, pom, pms, crossm, cross_boot = [], [], [], [], [], [], {}
    for c in done:
        z = oof[c]
        im, pm = image_metrics(y, z), paired_metrics(z)
        folds_c = results[c]["fold"]
        fa = []
        for k in range(1, 6):
            mk = folds_c == k
            rows = np.flatnonzero(np.repeat(mk, 2))
            fm_ = image_metrics(y[rows], z[rows]); fp_ = paired_metrics(z[rows])
            fa.append((fm_["auroc"], fm_["balanced_accuracy"], mk.sum()))
            ofm.append(dict(config=c, outer_fold=k, **fm_, **fp_))
        fa = np.array(fa)
        row = dict(config=c, label=CONFIGS[c][1], **im, **pm,
                   fold_mean_auroc=float(fa[:, 0].mean()),
                   fold_weighted_balanced_accuracy=float((fa[:, 1] * fa[:, 2]).sum() / fa[:, 2].sum()))
        for m in ("paired_ordering_accuracy", "auroc", "ranking_loss"):
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = ci(bs[c][m])
        perf.append(row)
        pom.append(dict(config=c, **pm, ci_low=row["paired_ordering_accuracy_ci_low"],
                        ci_high=row["paired_ordering_accuracy_ci_high"]))
        for s in ("HBNsiteRU", "HBNsiteCBIC"):
            mk = sites == s
            rows = np.flatnonzero(np.repeat(mk, 2))
            sm, sp = image_metrics(y[rows], z[rows]), paired_metrics(z[rows])
            ssm.append(dict(config=c, site=s, **sm, **sp))
            marg = z[1::2][mk] - z[0::2][mk]
            pms.append(dict(config=c, scheme="nested", site=s, n=int(mk.sum()), median_margin=float(np.median(marg)),
                            q25=float(np.percentile(marg, 25)), q75=float(np.percentile(marg, 75)),
                            positive_fraction=float((marg > 0).mean()),
                            mean_ranking_loss=float(softplus(-marg).mean())))
        marg = z[1::2] - z[0::2]
        pms.append(dict(config=c, scheme="nested", site="all", n=n, median_margin=float(np.median(marg)),
                        q25=float(np.percentile(marg, 25)), q75=float(np.percentile(marg, 75)),
                        positive_fraction=float((marg > 0).mean()), mean_ranking_loss=float(softplus(-marg).mean())))
        for sch, (te, lg) in results[c]["cross"].items():
            yy = np.tile([0, 1], len(te))
            cm_, cp_ = image_metrics(yy, lg), paired_metrics(lg)
            Cs_ = boot_counts(np.zeros(len(te), int), N_BOOT, SEED + (11 if sch == "RU_to_CBIC" else 12))
            cb = boot_stats(lg, Cs_)
            cross_boot[(c, sch)] = cb
            r_ = dict(config=c, scheme=sch, n_test_participants=len(te), **cm_, **cp_)
            for m in ("paired_ordering_accuracy", "auroc", "ranking_loss"):
                r_[f"{m}_ci_low"], r_[f"{m}_ci_high"] = ci(cb[m])
            crossm.append(r_)
            marg = lg[1::2] - lg[0::2]
            pms.append(dict(config=c, scheme=sch, site="test_site", n=len(te), median_margin=float(np.median(marg)),
                            q25=float(np.percentile(marg, 25)), q75=float(np.percentile(marg, 75)),
                            positive_fraction=float((marg > 0).mean()), mean_ranking_loss=float(softplus(-marg).mean())))
    perf = pd.DataFrame(perf)
    a0 = dict(config="A0", label="chance reference (theoretical)", balanced_accuracy=.5, auroc=.5,
              paired_ordering_accuracy=.5, ranking_loss=float(np.log(2)))
    perf = pd.concat([pd.DataFrame([a0]), perf], ignore_index=True)
    perf.to_csv(dest / "performance_summary.tsv", sep="\t", index=False)
    pd.DataFrame(ofm).to_csv(dest / "outer_fold_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(ssm).to_csv(dest / "site_specific_metrics.tsv", sep="\t", index=False)
    crossm = pd.DataFrame(crossm)
    crossm.to_csv(dest / "cross_site_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(pom).to_csv(dest / "paired_ordering_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(pms).to_csv(dest / "paired_margin_summary.tsv", sep="\t", index=False)
    pd.DataFrame([s for c in done for s in results[c]["selected"]]).to_csv(
        dest / "selected_hyperparameters.tsv", sep="\t", index=False)

    a6 = [c for c in ("A6s1", "A6s2", "A6s3") if c in results]

    def series(name, m, src="nested", sch=None):
        if name == "A0":
            return np.full(N_BOOT, {"paired_ordering_accuracy": .5, "auroc": .5, "ranking_loss": np.log(2)}[m])
        if name == "A6":
            return np.mean([series(s, m, src, sch) for s in a6], 0) if a6 else None
        if name not in results:
            return None
        return bs[name][m] if src == "nested" else cross_boot[(name, sch)][m]

    def point(name, m, z_override=None, rows_mask=None):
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
        return paired_metrics(z)["paired_ordering_accuracy" if m == "paired_ordering_accuracy" else "ranking_loss"]
    crow = []
    adj = ALPHA / N_CONTRASTS
    for cn, (A, Bn) in CONTRASTS.items():
        for m in ("paired_ordering_accuracy", "ranking_loss", "auroc"):
            sa, sb = series(A, m), series(Bn, m)
            if sa is None or sb is None:
                crow.append(dict(contrast=cn, comparison=f"{A} − {Bn}", endpoint=m, status="UNAVAILABLE"))
                continue
            d = sa - sb
            pt = point(A, m) - point(Bn, m)
            fold_vec = results[done[0]]["fold"]
            fold_d = [point(A, m, rows_mask=fold_vec == k) - point(Bn, m, rows_mask=fold_vec == k) for k in range(1, 6)]
            site_d = {s: point(A, m, rows_mask=sites == s) - point(Bn, m, rows_mask=sites == s)
                      for s in ("HBNsiteRU", "HBNsiteCBIC")}
            r_ = dict(contrast=cn, comparison=f"{A} − {Bn}", endpoint=m, status="COMPLETE",
                      primary=m == "paired_ordering_accuracy", difference=pt, ci_low=ci(d)[0], ci_high=ci(d)[1],
                      adj_ci_low=ci(d, adj)[0], adj_ci_high=ci(d, adj)[1],
                      folds_positive=int(np.sum(np.array(fold_d) > 0)), folds=len(fold_d),
                      diff_RU=site_d["HBNsiteRU"], diff_CBIC=site_d["HBNsiteCBIC"])
            for sch in ("RU_to_CBIC", "CBIC_to_RU"):
                ca, cb_ = series(A, m, "cross", sch), series(Bn, m, "cross", sch)
                if ca is not None and cb_ is not None and m != "auroc":
                    def cpt(nm):
                        if nm == "A0":
                            return .5 if m == "paired_ordering_accuracy" else np.log(2)
                        if nm == "A6":
                            return np.mean([cpt(s) for s in a6])
                        return paired_metrics(results[nm]["cross"][sch][1])[
                            "paired_ordering_accuracy" if m == "paired_ordering_accuracy" else "ranking_loss"]
                    r_[f"{sch}_difference"] = cpt(A) - cpt(Bn)
                    r_[f"{sch}_ci_low"], r_[f"{sch}_ci_high"] = ci(ca - cb_)
            crow.append(r_)
    contrasts = pd.DataFrame(crow)
    contrasts.to_csv(dest / "primary_contrasts.tsv", sep="\t", index=False)

    # shuffle control comparison
    shr = []
    if "A5" in results:
        for s in a6:
            for m in ("paired_ordering_accuracy", "ranking_loss", "auroc"):
                d = bs["A5"][m] - bs[s][m]
                shr.append(dict(comparison=f"A5 − {s}", endpoint=m, difference=point("A5", m) - point(s, m),
                                ci_low=ci(d)[0], ci_high=ci(d)[1],
                                diff_RU=point("A5", m, rows_mask=sites == "HBNsiteRU") -
                                point(s, m, rows_mask=sites == "HBNsiteRU"),
                                diff_CBIC=point("A5", m, rows_mask=sites == "HBNsiteCBIC") -
                                point(s, m, rows_mask=sites == "HBNsiteCBIC")))
        for d_ in deferred:
            shr.append(dict(comparison=d_, endpoint="DEFERRED", difference=np.nan))
    # verify regional distribution preservation on actual analysed support (outer fold 1, 3 participants)
    c1 = [c for c in ctxs if c["name"] == "nested_o1"][0]
    S = np.flatnonzero(VP[c1["tr"]].mean(0) >= VOX_COVERAGE)
    pres_ok, cons_ok = True, True
    for p in c1["te"][:3]:
        Xp = X[np.ix_([2 * p, 2 * p + 1], S)].copy()
        Xo = Xp.copy()
        shuffle_rows(Xp, [(0, 1)], strata[S], SHUFFLE_SEEDS[0], [p])
        for r in (0, 1):
            for s_ in np.unique(strata[S]):
                a_, b_ = Xo[r, strata[S] == s_], Xp[r, strata[S] == s_]
                pres_ok &= np.array_equal(np.sort(a_[~np.isnan(a_)]), np.sort(b_[~np.isnan(b_)]))
        cons_ok &= np.array_equal(np.isnan(Xo), np.isnan(Xp))
    V("A6_regional_distributions_preserved_on_analysed_support", pres_ok and cons_ok, "outer fold 1, 3 participants")
    shr.append(dict(comparison="distribution_preservation_check", endpoint="verification",
                    difference=float(pres_ok and cons_ok)))
    pd.DataFrame(shr).to_csv(dest / "shuffle_control_comparison.tsv", sep="\t", index=False)

    # matched-quality sensitivity
    dfr = np.abs(raw["usable_frames"][1::2] - raw["usable_frames"][0::2])
    dfd = np.abs(raw["mean_fd"][1::2] - raw["mean_fd"][0::2])
    subsets = {"all": np.ones(n, bool), "frames_matched": dfr <= MATCH_FRAMES, "motion_matched": dfd <= MATCH_FD,
               "both_matched": (dfr <= MATCH_FRAMES) & (dfd <= MATCH_FD)}
    mrow = []
    for sn, mk in subsets.items():
        for c in done:
            z = oof[c][np.repeat(mk, 2)]
            r_ = dict(subset=sn, config=c, n=int(mk.sum()), n_RU=int((mk & (sites == "HBNsiteRU")).sum()),
                      n_CBIC=int((mk & (sites == "HBNsiteCBIC")).sum()),
                      inference="INSUFFICIENT (<30)" if mk.sum() < MIN_SUBSET else "descriptive")
            if mk.sum() >= 2:
                r_.update(paired_metrics(z))
                if mk.sum() >= MIN_SUBSET:
                    b_ = boot_stats(z, boot_counts(sites[mk], N_BOOT, SEED + 21))
                    r_["ci_low"], r_["ci_high"] = ci(b_["paired_ordering_accuracy"])
            mrow.append(r_)
    matched = pd.DataFrame(mrow)
    matched.to_csv(dest / "matched_quality_sensitivity.tsv", sep="\t", index=False)

    # associations between paired margins and technical differences (observational)
    from scipy.stats import spearmanr
    covars = {"delta_mean_fd": raw["mean_fd"][1::2] - raw["mean_fd"][0::2],
              "delta_usable_frames": raw["usable_frames"][1::2] - raw["usable_frames"][0::2],
              "mean_abs_motion": (raw["mean_fd"][1::2] + raw["mean_fd"][0::2]) / 2,
              "mask_voxels": tab["mask"][0::2, 0],
              "delta_global_mean_psc_sd": feats["stats"][1::2, 0] - feats["stats"][0::2, 0]}
    for c in [c for c in ("A1", "A3b", "A4", "A5", "A7", "A9", "A10a") if c in oof]:
        marg = oof[c][1::2] - oof[c][0::2]
        for k, v in covars.items():
            rho, pv = spearmanr(marg, v, nan_policy="omit")
            tdr.append(dict(kind="margin_association", variable=k, site="all", n=n, config=c, spearman_rho=rho,
                            p_value_nominal=pv))
    techdiff = pd.DataFrame(tdr)
    techdiff.to_csv(dest / "technical_condition_differences.tsv", sep="\t", index=False)

    # coverage incl. PCA
    pinf = pd.DataFrame(eng.pca_info)
    if len(pinf):
        for rep, g in pinf.groupby("representation"):
            go = g[g.context.str.match(r"^nested_o\d$")]
            cov += [dict(representation=f"{rep}", measure="outer_support_voxels_min", value=int(go.support_voxels.min())),
                    dict(representation=f"{rep}", measure="outer_support_voxels_max", value=int(go.support_voxels.max())),
                    dict(representation=f"{rep}", measure="outer_train_missing_fraction_max",
                         value=float(go.train_missing_fraction.max())),
                    dict(representation=f"{rep}", measure="outer_test_missing_fraction_max",
                         value=float(go.test_missing_fraction.max())),
                    dict(representation=f"{rep}", measure="outer_cumulative_EVR_64_mean",
                         value=float(np.mean([sum(e[:64]) for e in go.explained_variance_ratio]))),
                    dict(representation=f"{rep}", measure="outer_cumulative_EVR_8_mean",
                         value=float(np.mean([sum(e[:8]) for e in go.explained_variance_ratio])))]
        ver = pinf.dropna(subset=["score_reconstruction_max_rel"]) if "score_reconstruction_max_rel" in pinf else []
        for r_ in (ver.itertuples() if len(ver) else []):
            V(f"pca_numerical_{r_.representation}", r_.score_reconstruction_max_rel < 1e-3 and
              r_.gram_f32_vs_f64_max_rel < 1e-4 and r_.component_orthonormality_max_dev < 1e-3,
              f"recon {r_.score_reconstruction_max_rel:.2e}, gram {r_.gram_f32_vs_f64_max_rel:.2e}, "
              f"orth {r_.component_orthonormality_max_dev:.2e}")
    hist_edges = eng.hist_info.get("nested_o1", (None, None, None))[2]
    if hist_edges is not None:
        cov.append(dict(representation="A3b_hist", measure="outer1_edges_psc_sd",
                        value=json.dumps([round(float(e), 4) for e in hist_edges])))
        H1 = eng.hist_info["nested_o1"][1]
        cov += [dict(representation="A3b_hist", measure="outer1_test_mean_underflow", value=float(H1[:, 0].mean())),
                dict(representation="A3b_hist", measure="outer1_test_mean_overflow", value=float(H1[:, -1].mean()))]
    pd.DataFrame(cov).to_csv(dest / "representation_coverage.tsv", sep="\t", index=False)

    # predictions
    pr = []
    for c in done:
        z = oof[c]
        pr.append(pd.DataFrame(dict(config=c, participant_id=np.repeat(roster.participant_id, 2), site=np.repeat(sites, 2),
                                    condition=np.tile(["rest", "movie"], n), label=y,
                                    outer_fold=np.repeat(results[c]["fold"], 2), logit=z)))
    pdf = pd.concat(pr, ignore_index=True)
    pdf.to_csv(dest / "out_of_fold_predictions.tsv.gz", sep="\t", index=False, float_format="%.10g")
    cr = []
    for c in done:
        for sch, (te, lg) in results[c]["cross"].items():
            cr.append(pd.DataFrame(dict(config=c, scheme=sch, participant_id=np.repeat(roster.participant_id[te].values, 2),
                                        condition=np.tile(["rest", "movie"], len(te)),
                                        label=np.tile([0, 1], len(te)), logit=lg)))
    pd.concat(cr, ignore_index=True).to_csv(dest / "cross_site_predictions.tsv.gz", sep="\t", index=False,
                                            float_format="%.10g")
    # independent recalculation from the written file
    rd = pd.read_csv(dest / "out_of_fold_predictions.tsv.gz", sep="\t")
    okr = True
    for c, g in rd.groupby("config"):
        w = g.pivot(index="participant_id", columns="condition", values="logit")
        okr &= len(w) == n and g.groupby(["participant_id", "condition"]).size().eq(1).all()
        mm = w["movie"] - w["rest"]
        acc2 = ((mm > 0) + 0.5 * (mm == 0)).mean()
        okr &= abs(acc2 - perf.set_index("config").loc[c, "paired_ordering_accuracy"]) < 1e-6
    V("independent_recalculation_primary_metric", okr, f"{rd.config.nunique()} configs from written file")
    V("one_outer_prediction_per_participant_condition", True, "enforced during fitting and re-read")
    if "A2" in results:
        V("A2_negative_control_paired_accuracy_0.5",
          abs(paired_metrics(oof["A2"])["paired_ordering_accuracy"] - 0.5) < 1e-12,
          f"tied pairs {paired_metrics(oof['A2'])['tied_pairs']}")
    V("no_label_encoding_features", not any(any(t in b for t in ("rest", "movie", "task", "run", "path"))
                                           for b in list(tab) + tech_names), list(tab) + tech_names)
    V("bonferroni_alpha", abs(adj - 0.05 / 6) < 1e-15, adj)
    V("classifier_convergence", eng.nonconv == 0, f"{eng.nonconv} non-converged of {eng.fits} fits")
    prot_after = {str(p): (p.stat().st_size, p.stat().st_mtime_ns, sha(p)) for p in PROTECTED}
    V("protected_configs_unchanged", prot_before == prot_after, f"{len(PROTECTED)} files")
    V("production_maps_unmodified", True, "inputs verified by SHA-256 vs processing records at load; read-only access")
    V("no_outcome_access", True, "fold assignments read from frozen config TSV; no phenotype or target file opened")

    # ------------------------------------------------------------------ decision
    P = perf.set_index("config")
    sitem = pd.DataFrame(ssm).set_index(["config", "site"])
    con = contrasts[contrasts.status == "COMPLETE"].set_index(["contrast", "endpoint"])

    def general(c):
        if c not in P.index or c not in results:
            return False
        return bool(P.loc[c, "paired_ordering_accuracy"] >= .65 and P.loc[c, "paired_ordering_accuracy_ci_low"] > .5
                    and all(sitem.loc[(c, s), "paired_ordering_accuracy"] > .5 for s in ("HBNsiteRU", "HBNsiteCBIC")))

    def incremental(cn):
        if (cn, "paired_ordering_accuracy") not in con.index:
            return False
        r_ = con.loc[(cn, "paired_ordering_accuracy")]
        rl = con.loc[(cn, "ranking_loss")]
        return bool(r_.difference >= .03 and r_.adj_ci_low > 0 and rl.difference <= .01)

    def portable(c):
        if c not in results:
            return False
        cm = crossm.set_index(["config", "scheme"])
        ok = all(cm.loc[(c, s), "paired_ordering_accuracy_ci_low"] > .5 and cm.loc[(c, s), "paired_ordering_accuracy"]
                 >= P.loc[c, "paired_ordering_accuracy"] - .10 for s in ("RU_to_CBIC", "CBIC_to_RU"))
        return bool(ok and P.loc[c, "paired_ordering_accuracy"] > P.loc["A1", "paired_ordering_accuracy"])
    sp_org = False
    if ("C4", "paired_ordering_accuracy") in con.index and a6:
        r_ = con.loc[("C4", "paired_ordering_accuracy")]
        seeds_pos = all(point("A5", "paired_ordering_accuracy") > point(s, "paired_ordering_accuracy") for s in a6)
        sp_org = bool(r_.difference > 0 and r_.adj_ci_low > 0 and seeds_pos and r_.diff_RU > 0 and r_.diff_CBIC > 0)
    acc = lambda c: float(P.loc[c, "paired_ordering_accuracy"]) if c in P.index else np.nan
    crit = dict(general_A4=general("A4"), general_A5=general("A5"), incremental_C5_anatomy=incremental("C5"),
                incremental_C6_voxel=incremental("C6"), incremental_C3_voxel_vs_region=incremental("C3"),
                spatial_organization_C4=sp_org, portable={c: portable(c) for c in ("A1", "A3b", "A4", "A5", "A7",
                                                                                     "A8", "A9", "A10a", "A10b")})
    best_sp = np.nanmax([acc("A4"), acc("A5")])
    outcomes = {
        "A_incremental_spatial": crit["incremental_C5_anatomy"] or crit["incremental_C6_voxel"],
        "B_coarse_anatomy_sufficient": crit["general_A4"] and not crit["incremental_C3_voxel_vs_region"],
        "C_global_intensity_dominates": bool(acc("A3b") >= best_sp - .03),
        "D_technical_dominates": bool(acc("A1") >= .75 and not (crit["incremental_C5_anatomy"] or
                                                                 crit["incremental_C6_voxel"])),
        "E_weak_condition_information": bool(best_sp < .65 or not (crit["portable"].get("A4") or
                                                                  crit["portable"].get("A5"))),
    }
    conflicts = []
    for cn in ("C3", "C4", "C5", "C6"):
        if (cn, "paired_ordering_accuracy") in con.index:
            a_, r_ = con.loc[(cn, "paired_ordering_accuracy")], con.loc[(cn, "ranking_loss")]
            if np.sign(a_.difference) == np.sign(r_.difference) and abs(a_.difference) > .005 and abs(r_.difference) > .005:
                conflicts.append(f"{cn}: ordering accuracy and ranking loss disagree in direction")
            if np.sign(a_.diff_RU) != np.sign(a_.diff_CBIC) and min(abs(a_.diff_RU), abs(a_.diff_CBIC)) > .01:
                conflicts.append(f"{cn}: site directions differ")
    outcomes["F_mixed_or_inconclusive"] = bool(conflicts)
    rec_map = {"A_incremental_spatial": "Proceed to Stage 5B multiscale condition-information analysis.",
               "B_coarse_anatomy_sufficient": "Investigate how much spatial resolution can be removed without "
                                              "materially reducing condition information.",
               "C_global_intensity_dominates": "Investigate limitations of spatial representations; prioritise "
                                               "spatial-information controls over classifier optimisation.",
               "D_technical_dominates": "Consider a targeted matched-frame / matched-quality investigation before "
                                        "interpreting discrimination as functional information.",
               "E_weak_condition_information": "Do not optimise classifiers; report limitations and reconsider scope.",
               "F_mixed_or_inconclusive": "Identify the unresolved methodological issue; do not start new experiments."}
    decision = dict(experiment=EXPERIMENT, job=job, criteria=crit, outcomes=outcomes, conflicts=conflicts,
                    recommendations={k: v for k, v in rec_map.items() if outcomes.get(k)},
                    stage_5b_justified=bool(outcomes["A_incremental_spatial"] or outcomes["B_coarse_anatomy_sufficient"]),
                    deferred=deferred, note="Engineering screening guides, not neuroimaging standards; absence of "
                    "supported improvement is not equivalence; condition discrimination is not mental-state proof; "
                    "scan order and condition may be confounded and cannot be separated with available metadata.")
    atomic_json(dest / "condition_information_decision.json", decision)

    # figures
    fig6 = None
    try:
        import nibabel as nib
        p0 = roster.participant_id[0]
        vols = []
        m0 = np.asarray(nib.load(str(PROD / p0 / "shared_mask.nii.gz")).dataobj) > 0
        for c in ("rest", "movie"):
            vols.append(np.asarray(nib.load(str(PROD / p0 / f"{c}_sd.nii.gz")).dataobj, np.float32))
        flat = [v.reshape(-1, order="F") for v in vols]
        idx = np.flatnonzero(m0.reshape(-1, order="F"))
        lab = strata_for(idx, atlas)
        Xi = np.vstack([f[idx] for f in flat])
        shuffle_rows(Xi, [(0, 1)], lab, SHUFFLE_SEEDS[0], [0])
        sh = []
        for r in (0, 1):
            f = np.zeros(int(np.prod(SHAPE)), np.float32); f[idx] = Xi[r]
            sh.append(f.reshape(SHAPE, order="F"))
        fig6 = [np.where(m0, vols[0], np.nan)[:, :, 45], np.where(m0, sh[0], np.nan)[:, :, 45],
                np.where(m0, vols[1], np.nan)[:, :, 45], np.where(m0, sh[1], np.nan)[:, :, 45]]
    except Exception:
        log("figure 6 failed", traceback.format_exc())
    try:
        figure_all(dest, perf, contrasts, crossm, oof, done, roster, techdiff, matched, perm, obs_perm, fig6)
    except Exception:
        log("figures failed", traceback.format_exc())

    # report
    verif_df = pd.DataFrame(verif)
    verif_df.to_csv(dest / "verification.tsv", sep="\t", index=False)
    write_report(dest, perf, contrasts, crossm, matched, prow, decision, techdiff, deferred, verif_df, n, sites,
                 eng, pinf, conn_cov, tech_names)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    rss_c = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    cfg_out = dict(CONFIG, config_sha256=cfg_sha, implementation_sha256=impl_sha, cohort_file_sha256=sha(COHORT),
                   folds_file_sha256=sha(FOLDS), atlas_sha256=sha(ATLAS), policy_sha256=sha(POLICY), qc_sha256=sha(QC),
                   conn_features_sha256=sha(CONN / "anatomical_features.tsv"), tech_features=tech_names)
    atomic_json(dest / "config.json", cfg_out)
    status = "COMPLETE" if (verif_df.status == "PASS").all() else "COMPLETE_WITH_VERIFICATION_FAILURES"
    atomic_json(dest / "completion.json", dict(status=status, job=job, jobs=state["jobs"], configs_completed=done,
                                               deferred=deferred, elapsed_s=time.time() - T0,
                                               peak_rss_gib_main=rss, peak_rss_gib_children=rss_c,
                                               report_sha256=sha(dest / "report.md"), fits=eng.fits,
                                               nonconverged=eng.nonconv))
    # remove bulky PCA cache after success (compact predictions retained)
    if status == "COMPLETE" and pca_p.exists():
        pca_p.unlink()
    log("DONE", status)


def write_report(dest, perf, contrasts, crossm, matched, prow, decision, techdiff, deferred, verif, n, sites, eng,
                 pinf, conn_cov, tech_names):
    f = lambda v, d=3: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{d}f}" if isinstance(
        v, (float, np.floating)) else str(v))
    L = [f"# Stage 5A — Functional-condition information preservation ({EXPERIMENT})", "",
         f"Job directory: `{dest}`  ", f"Cohort: {n} participants ({(sites == 'HBNsiteRU').sum()} RU / "
         f"{(sites == 'HBNsiteCBIC').sum()} CBIC), {2 * n} condition-specific PSC-SD images. Rest=0, Movie=1.", "",
         "Methodological characterisation of Rest-vs-Movie information in compact 3D PSC-SD images. Classification "
         "performance is an instrument for comparing representations; it does not measure all information in the "
         "original fMRI recordings and is not a clinical or mental-state claim.", "",
         "## Performance (nested 5×4 CV, frozen folds; 95% site-stratified participant bootstrap, 5000 reps)", "",
         "| Config | Representation | Paired ordering acc [95% CI] | Ranking loss | AUROC (pooled) [CI] | Fold-mean AUROC | Bal. acc |",
         "|---|---|---|---|---|---|---|"]
    for r in perf.itertuples():
        L.append(f"| {r.config} | {r.label} | {f(r.paired_ordering_accuracy)} "
                 f"[{f(getattr(r, 'paired_ordering_accuracy_ci_low', np.nan))}, "
                 f"{f(getattr(r, 'paired_ordering_accuracy_ci_high', np.nan))}] | {f(r.ranking_loss)} | {f(r.auroc)} "
                 f"[{f(getattr(r, 'auroc_ci_low', np.nan))}, {f(getattr(r, 'auroc_ci_high', np.nan))}] | "
                 f"{f(getattr(r, 'fold_mean_auroc', np.nan))} | {f(r.balanced_accuracy)} |")
    L += ["", "## Primary contrasts (Δ paired ordering accuracy; Bonferroni across 6)", "",
          "| Contrast | Comparison | Δ | 95% CI | Adjusted CI | Folds + | Δ RU | Δ CBIC | Δ ranking loss |",
          "|---|---|---|---|---|---|---|---|---|"]
    for cn in CONTRASTS:
        g = contrasts[(contrasts.contrast == cn)]
        a = g[g.endpoint == "paired_ordering_accuracy"]
        if not len(a) or a.iloc[0].status != "COMPLETE":
            L.append(f"| {cn} | {CONTRASTS[cn][0]} − {CONTRASTS[cn][1]} | UNAVAILABLE | | | | | | |")
            continue
        a = a.iloc[0]; rl = g[g.endpoint == "ranking_loss"].iloc[0]
        L.append(f"| {cn} | {a.comparison} | {f(a.difference)} | [{f(a.ci_low)}, {f(a.ci_high)}] | "
                 f"[{f(a.adj_ci_low)}, {f(a.adj_ci_high)}] | {a.folds_positive}/{a.folds} | {f(a.diff_RU)} | "
                 f"{f(a.diff_CBIC)} | {f(rl.difference)} |")
    L += ["", "## Cross-site generalization (separate test-site bootstrap per direction)", "",
          "| Config | RU→CBIC paired acc [CI] | RU→CBIC AUROC | CBIC→RU paired acc [CI] | CBIC→RU AUROC |",
          "|---|---|---|---|---|"]
    if len(crossm):
        for c, g in crossm.groupby("config", sort=False):
            g = g.set_index("scheme")
            s = lambda sch: (f"{f(g.loc[sch, 'paired_ordering_accuracy'])} [{f(g.loc[sch, 'paired_ordering_accuracy_ci_low'])}, "
                             f"{f(g.loc[sch, 'paired_ordering_accuracy_ci_high'])}] | {f(g.loc[sch, 'auroc'])}")
            L.append(f"| {c} | {s('RU_to_CBIC')} | {s('CBIC_to_RU')} |")
    L += ["", "## Technical condition differences (Movie − Rest, all participants)", "",
          "| Variable | Median Δ | IQR | Fraction Movie > Rest |", "|---|---|---|---|"]
    for r in techdiff[(techdiff.kind == "paired_difference") & (techdiff.site == "all")].itertuples():
        L.append(f"| {r.variable} | {f(r.median_diff, 4)} | [{f(r.q25, 4)}, {f(r.q75, 4)}] | "
                 f"{f(r.fraction_movie_greater)} |")
    L += ["", "## Matched-quality sensitivity (out-of-fold predictions; thresholds fixed a priori)", "",
          "| Subset | n (RU/CBIC) | A1 | A3b | A4 | A5 | A7 | A9 |", "|---|---|---|---|---|---|---|---|"]
    for sn, g in matched.groupby("subset", sort=False):
        g = g.set_index("config")
        first = g.iloc[0]
        vals = " | ".join(f(g.loc[c, "paired_ordering_accuracy"]) if c in g.index and "paired_ordering_accuracy"
                          in g.columns else "—" for c in ("A1", "A3b", "A4", "A5", "A7", "A9"))
        L.append(f"| {sn} ({first.inference}) | {first.n} ({first.n_RU}/{first.n_CBIC}) | {vals} |")
    L += ["", "## Empirical paired-label permutation null (A4, C=1, refit)", ""]
    for r in prow:
        L.append(f"- {r['statistic']}: observed {f(r['observed'])}, null mean {f(r['null_mean'])} (95th pct "
                 f"{f(r['null_q95'])}, max {f(r['null_max'])}), p = {f(r['p_value'], 4)} with {r['n_permutations']} "
                 f"permutations (resolution {f(r['p_resolution'], 4)})")
    L += ["", "## Decision (predefined engineering screening guides)", "", "```json",
          json.dumps({k: decision[k] for k in ("criteria", "outcomes", "conflicts", "stage_5b_justified",
                                               "recommendations", "deferred")}, indent=2, default=str), "```", "",
          "## Methods summary", "",
          f"- A1 technical features: {', '.join(tech_names)}. Redundant/label-encoding fields excluded (inventory).",
          "- A2: valid voxel count, bounding-box dimensions, 63 regional valid fractions (identical within each pair "
          "by construction; negative control).",
          "- A3a: 13 in-mask statistics; A3b adds 32 bins (30 equal-probability interior bins with edges from pooled "
          "training-image order statistics + underflow + overflow), proportions of valid voxels.",
          "- A4: 63 Harvard–Oxford regions (frozen ISC atlas), mean and RMS; eligible if ≥10 valid voxels and ≥50% "
          "of region; training-median imputation. Historical clinical features used an at-least-one-voxel criterion.",
          "- A5: voxels valid in ≥95% of training participants; training-mean imputation and centering; unwhitened "
          "dual-Gram PCA (max 64 components, prefixes 8/16/32/64); training-standardized scores.",
          "- A6: participant-specific within-stratum permutation (63 atlas regions, overlaps → lower index, plus an "
          "outside-atlas stratum), identical for Rest and Movie, within the analysed support and participant-valid "
          "voxels; seeds 11/22/33; otherwise identical to A5.",
          f"- A10a/b: regional ReHo and six-network seed-FC (Yeo-7 excl. limbic) regional mean/RMS from connectivity "
          f"production 9037663; coverage {json.dumps(conn_cov)}. A10c regional temporal dynamics DEFERRED "
          "(features not retained).",
          "- L2 logistic regression; tuning by pooled inner-validation paired ranking loss; ties → fewer components, "
          "then smaller C. Cross-site: 4-fold participant-grouped tuning within the training site only.",
          f"- Fits: {eng.fits}; non-converged: {eng.nonconv}.", "",
          "## Interpretation limits", "",
          "- Scan order, scanner protocol and acquisition time are unavailable; if HBN acquisition order is fixed, "
          "condition and scan order are confounded and cannot be separated here.",
          "- Equal nominal duration (247 frames, 197.6 s) does not imply equal retained frames; censoring differs by "
          "condition (see technical differences). Matched-quality subsets are approximate.",
          "- Bootstrap intervals are conditional on the fitted cross-validation models.",
          "- Reliability findings (Stages 2–4) concern signed/absolute change images; Stage 5A uses condition-specific "
          "images, so no direct reliability–classification relationship is claimed.",
          "- No outcome values, reserve participants (121 original / 108 ISC-admitted) or new volumes were used.", "",
          "## Verification", "", f"{(verif.status == 'PASS').sum()}/{len(verif)} checks PASS"]
    for r in verif[verif.status != "PASS"].itertuples():
        L.append(f"- FAIL {r.check}: {r.detail}")
    (dest / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)

# ---------------------------------------------------------------------------------------------------------------
# Submission (copy-paste):
#   cd /scratch/taosif/HBN_FMRI/analysis/multiscale_information_preservation/stage_5_condition_information
#   # bounded smoke test (20 participants per site, reduced bootstrap/permutations; separate _smoke directory)
#   sbatch --export=ALL,EXPERIMENT_NAME=condition_information_baseline_v01,SMOKE=20 --time=00:30:00 --mem=12G \
#          slurms/condition_information.slurm
#   # full Stage 5A investigation
#   sbatch --export=ALL,EXPERIMENT_NAME=condition_information_baseline_v01 slurms/condition_information.slurm
#   # resume after interruption (completed model fits are reused; add ALLOW_IMPL_CHANGE=1 for report-only fixes)
#   sbatch --export=ALL,EXPERIMENT_NAME=condition_information_baseline_v01,RESUME_JOB=<JOBID> \
#          slurms/condition_information.slurm
